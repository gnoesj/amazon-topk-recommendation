"""후보 목록 재정렬기 (24단계) — 담당: gnoesj (최재성)

지금 랭커(LightGBM)는 후보를 하나씩 따로 점수 매긴다. 이 재정렬기는 유저의 후보 목록 전체(평균 330개)를
한 번에 넣고 후보끼리 self-attention으로 참고하게 해서, "이 유저 후보들 사이의 맥락"을 점수에 반영한다.
  - 입력: 후보별 feature 78개 (gnoesj_listrank_export.py가 만든 표준화 값)
  - 구조: MLP 임베딩 → Transformer encoder (위치 인코딩 없음, 집합 입력) → 후보별 점수 + 후보 단독 점수(skip)
  - 손실: 유저 단위 softmax (정답 후보들의 평균 −log p) — 순위를 직접 학습
  - 평가: B 유저 Recall@20, LightGBM과 paired bootstrap, 두 모델 순위 평균 블렌드
의존성: numpy, torch. GPU가 있으면 자동으로 사용한다. 데이터 디렉터리는 --data (기본 outputs/).

    python scripts/gnoesj_listrank.py --subset 2000 --epochs 2      # 작게 디버깅 (CPU)
    python scripts/gnoesj_listrank.py --epochs 20                    # 본 학습 (GPU)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

K = 20


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class Lists:
    def __init__(self, path, subset=None, seed=0):
        d = np.load(path)
        self.X, self.y, self.off = d["X"], d["y"], d["off"]
        self.lgb = d["lgb"] if "lgb" in d else None
        self.denom = d["denom"] if "denom" in d else None
        n = len(self.off) - 1
        self.idx = np.arange(n)
        if subset and subset < n:
            self.idx = np.sort(np.random.default_rng(seed).choice(n, subset, replace=False))
        self.len = (self.off[1:] - self.off[:-1])[self.idx]

    def batches(self, bs, shuffle, rng=None):
        order = np.arange(len(self.idx))
        if shuffle:
            # 길이가 비슷한 목록끼리 묶어서 padding 낭비를 줄인다
            order = order[np.argsort(self.len + rng.uniform(0, 30, len(order)))]
            chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
            rng.shuffle(chunks)
        else:
            chunks = [order[i:i + bs] for i in range(0, len(order), bs)]
        for c in chunks:
            yield self.idx[c]

    def tensor(self, ids, device):
        L = int(max(self.off[i + 1] - self.off[i] for i in ids))
        d = self.X.shape[1]
        x = np.zeros((len(ids), L, d), np.float32)
        y = np.zeros((len(ids), L), np.float32)
        pad = np.ones((len(ids), L), bool)
        for j, i in enumerate(ids):
            s, e = self.off[i], self.off[i + 1]
            x[j, :e - s] = self.X[s:e]
            y[j, :e - s] = self.y[s:e]
            pad[j, :e - s] = False
        t = lambda a: torch.from_numpy(a).to(device, non_blocking=True)  # noqa: E731
        return t(x), t(y), t(pad)


class SetRanker(nn.Module):
    def __init__(self, d_in, d=128, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.point = nn.Sequential(nn.GELU(), nn.Linear(d, 1))

    def forward(self, x, pad):
        h = self.inp(x)
        z = self.enc(h, src_key_padding_mask=pad)
        return (self.out(z) + self.point(h)).squeeze(-1).masked_fill(pad, -1e4)


def listwise_loss(s, y):
    logp = torch.log_softmax(s, dim=1)
    return (-(y * logp).sum(1) / y.sum(1).clamp(min=1)).mean()


def topk_hits(D, scores):
    """목록별 상위 20개 중 정답 수."""
    h = np.zeros(len(D.idx), np.float32)
    for j, i in enumerate(D.idx):
        s, e = D.off[i], D.off[i + 1]
        top = np.argpartition(-scores[s:e], min(K, e - s - 1))[:K] if e - s > K else np.arange(e - s)
        h[j] = D.y[s:e][top].sum()
    return h


@torch.no_grad()
def predict(model, D, device, bs=128):
    model.eval()
    out = np.zeros(len(D.X), np.float32)
    for ids in D.batches(bs, shuffle=False):
        x, _, pad = D.tensor(ids, device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            s = model(x, pad).float().cpu().numpy()
        for j, i in enumerate(ids):
            a, b = D.off[i], D.off[i + 1]
            out[a:b] = s[j, :b - a]
    return out


def within_rank(D, score):
    """목록 안 순위(높을수록 1에 가까움) — 점수 스케일이 다른 두 모델을 섞을 때 사용."""
    r = np.zeros(len(score), np.float32)
    for i in D.idx:
        s, e = D.off[i], D.off[i + 1]
        r[s:e] = (-score[s:e]).argsort().argsort() / max(e - s, 1)
    return -r


def paired(h0, h1, den, name, n=2000):
    d = h1 - h0
    idx = np.random.default_rng(0).integers(0, len(d), (n, len(d)))
    boots = d[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    log(f"[paired] {name}: {d.sum() / den.sum():+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]  P(≤0)={(boots <= 0).mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "outputs"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--subset", type=int, default=None, help="디버깅용: 학습·평가 목록 수 제한")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(args.data)
    TR = Lists(data / "gnoesj_lr_train.npz", args.subset)
    VA = Lists(data / "gnoesj_lr_valid.npz", args.subset)
    feats = json.loads((data / "gnoesj_lr_meta.json").read_text(encoding="utf-8"))["feats"]
    log(f"device={device}, 학습 목록 {len(TR.idx):,} / 평가 목록 {len(VA.idx):,}, feature {len(feats)}")

    den = VA.denom[VA.idx]
    h_lgb = topk_hits(VA, VA.lgb)
    log(f"LightGBM (B 유저) Recall@20 = {h_lgb.sum() / den.sum():.5f}")

    model = SetRanker(len(feats), args.d, args.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(TR.idx) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    rng = np.random.default_rng(args.seed)
    best, best_pred, bad = -1, None, 0
    for ep in range(args.epochs):
        model.train()
        t, tot, nb = time.time(), 0.0, 0
        for ids in TR.batches(args.bs, shuffle=True, rng=rng):
            x, y, pad = TR.tensor(ids, device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = listwise_loss(model(x, pad).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, nb = tot + loss.item(), nb + 1
        pred = predict(model, VA, device)
        r = topk_hits(VA, pred).sum() / den.sum()
        log(f"epoch {ep + 1}: loss {tot / nb:.4f}  B Recall@20 {r:.5f}  ({time.time() - t:.0f}s)")
        if r > best:
            best, best_pred, bad = r, pred, 0
            torch.save(model.state_dict(), data / "gnoesj_lr_model.pt")
        else:
            bad += 1
            if bad >= args.patience:
                break

    h_tf = topk_hits(VA, best_pred)
    log(f"재정렬기 최고 Recall@20 = {h_tf.sum() / den.sum():.5f}  (LightGBM {h_lgb.sum() / den.sum():.5f})")
    paired(h_lgb, h_tf, den, "재정렬기 − LightGBM")
    rl, rt = within_rank(VA, VA.lgb), within_rank(VA, best_pred)
    for w in (0.3, 0.5, 0.7):
        hb = topk_hits(VA, (1 - w) * rl + w * rt)
        log(f"블렌드 (재정렬기 비중 {w}) Recall@20 = {hb.sum() / den.sum():.5f}")
        paired(h_lgb, hb, den, f"블렌드 w={w} − LightGBM")
    np.save(data / "gnoesj_lr_pred_valid.npy", best_pred)


if __name__ == "__main__":
    main()
