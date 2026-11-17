"""V1에서 GPU(CUDA)로 돌리는 계산 모음 — 담당: kwonyeonghun (권영훈)

GPU를 쓸 수 있으면 GPU로, 없으면 같은 계산의 CPU 구현으로 자동 전환합니다. (강제로 CPU: 환경변수 V1_DEVICE=cpu)

  fit_ease_gpu        (XᵀX + λI) 역행렬을 GPU 촐레스키 분해로 계산
  fit_bpr             BPR-MF 학습 — gnoesj_mf.fit_bpr와 같은 모델·손실·설정
  fit_ials            implicit ALS — gnoesj_mf.fit_ials와 같은 수식 (초기값도 동일)
  load_st_embeddings  문장 임베딩 — gnoesj_features.load_st_embeddings와 같은 텍스트·캐시 파일
  lgb_device_params   LightGBM이 GPU로 학습되는지 확인하고 설정을 돌려줌

GPU로 옮기지 않은 것: RP3beta·ItemKNN·동시구매·UserKNN(scipy 희소 행렬 곱, 수 초), GF-CF의 희소 SVD,
TF-IDF→LSA(scikit-learn), 후보·feature 조립(pandas). 모두 CPU 전용 라이브러리이고 합쳐서 2~3분입니다.
"""
import os
import time

import numpy as np

SEED = 42


def cuda_ok() -> bool:
    if os.environ.get("V1_DEVICE", "").lower() == "cpu":
        return False
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def device_name() -> str:
    if not cuda_ok():
        return "cpu"
    import torch

    return f"cuda ({torch.cuda.get_device_name(0)})"


# ───────────────────────── EASE ─────────────────────────
def fit_ease_gpu(X, lam: float) -> np.ndarray:
    """B = I - P·diag(1/diag(P)),  P = (XᵀX + λI)⁻¹.  반환: (items x items) float32, 대각 0."""
    import torch

    G = torch.from_numpy((X.T @ X).toarray().astype(np.float32, copy=False)).cuda()  # 희소 곱은 CPU가 빠름(2초)
    G.diagonal().add_(lam)
    L = torch.linalg.cholesky(G)
    del G
    P = torch.cholesky_inverse(L)
    del L
    P.div_(-P.diagonal().clone())  # 열 j를 -P_jj로 나눔 → B_ij = -P_ij / P_jj
    P.diagonal().zero_()
    B = np.ascontiguousarray(P.cpu().numpy())  # torch가 전치 뷰를 돌려줘 F-순서가 됨 → C-순서로 맞춰야 뒤의 희소×밀집 곱이 빠름
    del P
    torch.cuda.empty_cache()
    return B


# ───────────────────────── BPR-MF ─────────────────────────
def fit_bpr(X, dim=128, epochs=60, lr=5e-3, reg=1e-5, batch=8192, seed=SEED, eval_fn=None, eval_every=10):
    """x_ui = p_u·q_i + b_i,  max Σ log σ(x_ui − x_uj) − reg·‖Θ‖².  반환: (P, Q, b) numpy."""
    if not cuda_ok():
        from gnoesj_mf import fit_bpr as cpu_fit

        return cpu_fit(X, dim, epochs, lr, reg, batch, seed, eval_fn, eval_every)
    import torch

    dev = torch.device("cuda")
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    n_users, n_items = X.shape
    Xc = X.tocoo()
    u_all = torch.from_numpy(Xc.row.astype(np.int64)).to(dev)
    i_all = torch.from_numpy(Xc.col.astype(np.int64)).to(dev)
    P = torch.nn.Parameter(torch.randn(n_users, dim, device=dev, generator=g) * 0.01)
    Q = torch.nn.Parameter(torch.randn(n_items, dim, device=dev, generator=g) * 0.01)
    b = torch.nn.Parameter(torch.zeros(n_items, device=dev))
    opt = torch.optim.Adam([P, Q, b], lr=lr)
    for ep in range(1, epochs + 1):
        t, tot = time.time(), 0.0
        perm = torch.randperm(len(u_all), device=dev, generator=g)
        for s in range(0, len(perm), batch):
            idx = perm[s:s + batch]
            u, i = u_all[idx], i_all[idx]
            j = torch.randint(0, n_items, (len(idx),), device=dev, generator=g)
            pu, qi, qj = P[u], Q[i], Q[j]
            x = (pu * (qi - qj)).sum(1) + b[i] - b[j]
            loss = -torch.nn.functional.logsigmoid(x).mean() + reg * (
                pu.square().sum() + qi.square().sum() + qj.square().sum()) / len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        if eval_fn and (ep % eval_every == 0 or ep == epochs):
            Pn, Qn, bn = P.detach().cpu().numpy(), Q.detach().cpu().numpy(), b.detach().cpu().numpy()
            print(f"  epoch {ep:>3}  loss={tot / len(perm):.4f}  Recall@20={eval_fn(lambda us: Pn[us] @ Qn.T + bn):.5f}"
                  f"  ({time.time() - t:.1f}s/epoch)", flush=True)
    out = P.detach().cpu().numpy(), Q.detach().cpu().numpy(), b.detach().cpu().numpy()
    del P, Q, b, opt
    torch.cuda.empty_cache()
    return out


# ───────────────────────── iALS ─────────────────────────
def _als_half(R, Y, alpha, reg, batch, nnz_chunk=40_000):
    """한쪽 factor Y(cuda) 고정 후 다른 쪽 정확해: (YᵀY + α·Σ y yᵀ + λI) x = (1+α)·Σ y"""
    import torch

    dev, d = Y.device, Y.shape[1]
    YtY = Y.T @ Y
    eye = reg * torch.eye(d, device=dev)
    out = torch.zeros((R.shape[0], d), device=dev)
    indptr, indices = R.indptr, R.indices
    for s in range(0, R.shape[0], batch):
        e = min(s + batch, R.shape[0])
        a, z = indptr[s], indptr[e]
        if a == z:
            continue
        counts = np.diff(indptr[s:e + 1])
        row = torch.from_numpy(np.repeat(np.arange(e - s), counts)).to(dev)
        cols = torch.from_numpy(indices[a:z].astype(np.int64)).to(dev)
        A = torch.zeros((e - s, d, d), device=dev)
        rhs = torch.zeros((e - s, d), device=dev)
        for c in range(0, len(cols), nnz_chunk):  # 외적 텐서가 GPU 메모리를 넘지 않게 나눠서 누적
            Yi, r = Y[cols[c:c + nnz_chunk]], row[c:c + nnz_chunk]
            A.index_add_(0, r, Yi[:, :, None] * Yi[:, None, :])
            rhs.index_add_(0, r, Yi)
        out[s:e] = torch.linalg.solve(YtY + alpha * A + eye, (1 + alpha) * rhs)
    return out


def fit_ials(X, dim=64, alpha=10.0, reg=1.0, iters=12, seed=SEED, batch=512, eval_fn=None, eval_every=4):
    """implicit ALS (Hu·Koren·Volinsky 2008). 반환: (P users x dim, Q items x dim) numpy."""
    if not cuda_ok():
        from gnoesj_mf import fit_ials as cpu_fit

        return cpu_fit(X, dim, alpha, reg, iters, seed, batch, eval_fn, eval_every)
    import torch

    rng = np.random.default_rng(seed)
    X = X.tocsr().astype(np.float32)
    Xt = X.T.tocsr()
    P = torch.from_numpy((rng.standard_normal((X.shape[0], dim)) * 0.01).astype(np.float32)).cuda()
    Q = torch.from_numpy((rng.standard_normal((X.shape[1], dim)) * 0.01).astype(np.float32)).cuda()
    for it in range(1, iters + 1):
        t = time.time()
        P = _als_half(X, Q, alpha, reg, batch)
        Q = _als_half(Xt, P, alpha, reg, batch)
        if eval_fn and (it % eval_every == 0 or it == iters):
            Pn, Qn = P.cpu().numpy(), Q.cpu().numpy()
            print(f"  iter {it:>3}  Recall@20={eval_fn(lambda us: Pn[us] @ Qn.T):.5f}  ({time.time() - t:.0f}s/iter)",
                  flush=True)
    out = P.cpu().numpy(), Q.cpu().numpy()
    del P, Q
    torch.cuda.empty_cache()
    return out


# ───────────────────────── 문장 임베딩 ─────────────────────────
def item_texts():
    """gnoesj_features.load_st_embeddings와 같은 텍스트: 상품명 | 카테고리 | 브랜드 | 특징 5개."""
    from src.data import load_item_meta

    meta = load_item_meta(["title", "categories", "store", "features"])
    cats = meta["categories"].map(lambda c: " > ".join(c[1:]) if isinstance(c, list) else "")
    feats = meta["features"].map(lambda f: "; ".join(f[:5]) if isinstance(f, list) else "")
    return (meta["title"].fillna("") + " | " + cats + " | " + meta["store"].fillna("") + " | " + feats).tolist()


def encode_texts(texts, model_name="BAAI/bge-small-en-v1.5", batch_size=256):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cuda" if cuda_ok() else "cpu")
    model.max_seq_length = 256
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        show_progress_bar=False).astype(np.float32)


def load_st_embeddings(model_name="BAAI/bge-small-en-v1.5"):
    """공개 사전학습 문장 임베딩(규칙상 허용). 캐시 파일은 gnoesj_features와 공유."""
    from src.config import OUTPUT_DIR

    cache = OUTPUT_DIR / f"gnoesj_item_st_{model_name.split('/')[-1]}.npy"
    if cache.exists():
        return np.load(cache)
    E = encode_texts(item_texts(), model_name)
    OUTPUT_DIR.mkdir(exist_ok=True)
    np.save(cache, E)
    return E


# ───────────────────────── LightGBM ─────────────────────────
def lgb_device_params() -> dict:
    """LightGBM GPU(OpenCL) 학습이 실제로 되는지 작은 데이터로 확인. 안 되면 CPU 설정({})."""
    if os.environ.get("V1_DEVICE", "").lower() == "cpu":
        return {}
    try:
        import lightgbm as lgb

        rng = np.random.default_rng(0)
        Xs, ys = rng.standard_normal((20000, 10)).astype(np.float32), rng.integers(0, 2, 20000)
        lgb.train(dict(objective="binary", device_type="gpu", verbose=-1, num_leaves=15),
                  lgb.Dataset(Xs, ys), num_boost_round=3)
        return {"device_type": "gpu"}
    except Exception as e:  # GPU 빌드가 아니거나 OpenCL 장치가 없음
        print(f"[gpu] LightGBM GPU 사용 불가 → CPU로 학습합니다 ({str(e)[:80]})", flush=True)
        return {}


# ───────────────────────── Mult-VAE (Liang et al., WWW 2018) ─────────────────────────
class _MultVAE:
    """구조 [N_ITEMS → 600 → 200 → 600 → N_ITEMS], tanh, 입력 dropout 0.5, multinomial likelihood."""

    def __new__(cls, n_items, hid=600, lat=200, drop=0.5):
        import torch
        import torch.nn.functional as Fn

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lat = lat
                self.drop = torch.nn.Dropout(drop)
                self.e1, self.e2 = torch.nn.Linear(n_items, hid), torch.nn.Linear(hid, 2 * lat)
                self.d1, self.d2 = torch.nn.Linear(lat, hid), torch.nn.Linear(hid, n_items)
                for m in (self.e1, self.e2, self.d1, self.d2):
                    torch.nn.init.xavier_normal_(m.weight)
                    torch.nn.init.normal_(m.bias, std=0.001)

            def forward(self, x):
                h = self.drop(Fn.normalize(x, dim=1))
                h = self.e2(torch.tanh(self.e1(h)))
                mu, logvar = h[:, :self.lat], h[:, self.lat:]
                z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
                return self.d2(torch.tanh(self.d1(z))), mu, logvar

        return Net()


def fit_multvae(X, epochs=200, beta_cap=0.2, lr=1e-3, batch=500, seed=SEED, eval_fn=None, eval_every=20):
    """반환: GPU 위의 학습된 모델(평가 모드). 점수는 vae_scores(model, X_rows)."""
    import torch

    dev = torch.device("cuda" if cuda_ok() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = X.tocsr().astype(np.float32)
    rows = np.flatnonzero(np.diff(X.indptr) > 0)
    model = _MultVAE(X.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps_per_epoch = int(np.ceil(len(rows) / batch))
    anneal_steps = max(1, int(0.8 * epochs * steps_per_epoch))  # β를 학습의 80% 지점까지 0 → beta_cap으로
    Xd = torch.from_numpy(X[rows].toarray()).to(dev)  # (이력 있는 유저 x 아이템) dense, 약 2.8GB
    step = 0
    for ep in range(1, epochs + 1):
        model.train()
        t = time.time()
        perm = torch.from_numpy(rng.permutation(len(rows))).to(dev)
        for s in range(0, len(perm), batch):
            xb = Xd[perm[s:s + batch]]
            logits, mu, logvar = model(xb)
            nll = -(torch.log_softmax(logits, 1) * xb).sum(1).mean()
            kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)).mean()
            beta = min(beta_cap, beta_cap * step / anneal_steps)
            loss = nll + beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        if eval_fn and (ep % eval_every == 0 or ep == epochs):
            model.eval()
            print(f"  epoch {ep:>3}  beta={beta:.3f}  Recall@20={eval_fn(lambda us: vae_scores(model, X[us])):.5f}"
                  f"  ({time.time() - t:.1f}s/epoch)", flush=True)
    del Xd
    torch.cuda.empty_cache()
    model.eval()
    return model


def vae_scores(model, Xrows) -> np.ndarray:
    """유저 이력 행(희소) → 아이템 logit (dense numpy)."""
    import torch

    dev = next(model.parameters()).device
    with torch.no_grad():
        x = torch.from_numpy(Xrows.toarray().astype(np.float32)).to(dev)
        return model(x)[0].float().cpu().numpy()
