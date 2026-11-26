"""V13 유저별 상위 100 '점수' 내보내기 (최상윤) — 팀 앙상블 점수 결합(sean237333_ens_ztop100.py) 입력용.

왜 필요한가: V13의 mix13.py는 팀 앙상블용으로 v13_ranks100.pkl을 저장하지만 순위만 있고 점수가 없다.
  상위 100 점수의 유저별 z 결합(실험 27·27b: 상위 100 RRF보다 같거나 높음)에는 점수가 필요하다.
무엇을 하나: mix13.py와 똑같은 계산(같은 함수 MF.blend·R._avg_subsamples·R._blend, decision.json의 w_mlp)으로
  최종 점수를 다시 만들고, 유저마다 이미 산 상품을 뺀 상위 100개를 순위·점수와 함께 저장한다. V13 코드는 고치지 않는다.
검사: 상위 20이 V13 제출 CSV와 집합이 같아야 저장한다(다르면 중단).

실행 (V13을 돌린 저장소 루트, 예: dm_v13/ 에서, V13 본 실행이 끝난 뒤):
    python <이 파일 경로> --v13-dir scripts/V13_FreedomRCandidates
출력: outputs/V13/v13_top100_scores.csv.gz  (user_id, item_id, rank, score)  — git에 넣지 말 것
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 이 폴더에도 ranker.py 등 같은 이름 모듈이 있으므로 import 경로에서 빼고 V13 폴더를 앞에 둔다
sys.path = [p for p in sys.path if Path(p or ".").resolve() != HERE]


def setup_paths(v13_dir: Path) -> None:
    if not (v13_dir / "mix13.py").exists():
        raise SystemExit(f"V13 폴더가 아님: {v13_dir} (mix13.py 없음)")
    sys.path.insert(0, str(v13_dir.parents[1]))   # 저장소 루트 (src/)
    sys.path.insert(0, str(v13_dir))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v13-dir", default="scripts/V13_FreedomRCandidates")
    ap.add_argument("--top", type=int, default=100)
    a = ap.parse_args()
    setup_paths(Path(a.v13_dir).resolve())

    import json

    import numpy as np
    import pandas as pd

    import multifold as MF
    import ranker as R
    import v13cfg as C
    from src.data import load_test_users, load_train, user_item_sets

    t0 = time.time()
    if C.SMOKE:
        raise SystemExit("V13_SMOKE=1 상태 — 본 실행 결과에만 쓴다")
    dec_path = C.OUT / "decision.json"
    if not dec_path.exists():
        raise SystemExit(f"{dec_path} 없음 — V13 본 실행(local 단계)이 끝난 뒤 실행할 것")
    wm = json.loads(dec_path.read_text())["w_mlp"]

    def b(X: pd.DataFrame) -> pd.DataFrame:   # mix13.py와 같은 식
        return pd.DataFrame({"pred": MF.blend(X, 0.0, wm).to_numpy(), "old": X["old"].to_numpy()}, index=X.index)

    Qb = b(pd.read_pickle(C.OUT / "pred_Q.pkl"))
    Pb = R._avg_subsamples([b(pd.read_pickle(C.OUT / f"pred_P{s}.pkl")) for s in C.P_SUBS], len(C.P_SUBS))
    mix = R._blend(Qb, Pb, 0.5)
    key = mix.index.to_numpy()
    df = pd.DataFrame({"user_id": key // 100000, "item_id": key % 100000, "score": mix["pred"].to_numpy(np.float64)})
    print(f"{time.strftime('%H:%M:%S')} 혼합 점수 {len(df):,}행 (w_mlp={wm}, {time.time() - t0:.0f}s)", flush=True)

    seen = user_item_sets(load_train())
    keep = np.fromiter((it not in seen.get(u, ()) for u, it in zip(df.user_id.to_numpy(), df.item_id.to_numpy())),
                       bool, len(df))
    df = df[keep].sort_values(["user_id", "score"], ascending=[True, False], kind="stable")
    df["rank"] = df.groupby("user_id").cumcount() + 1
    T = df[df["rank"] <= a.top].reset_index(drop=True)

    test_users = {int(x) for x in load_test_users()}
    n = T.groupby("user_id").size()
    if set(n.index) != test_users or n.min() < a.top:
        raise SystemExit(f"유저 집합·개수 이상: 유저 {len(n):,}명, 최소 {n.min()}개")

    subs = sorted((C.OUT.parents[1] / "submissions").glob("*kwonyeonghun_V13_frrcand*.csv"))
    if not subs:
        raise SystemExit("V13 제출 CSV가 submissions/에 없음 — mix13 단계가 끝났는지 확인")
    sub = pd.read_csv(subs[-1])
    want = {int(u): set(int(x) for x in s.split()) for u, s in zip(sub.user_id, sub.item_id)}
    got = {int(u): set(g.item_id.tolist()[:20]) for u, g in T.groupby("user_id")}
    same = np.mean([got[u] == want[u] for u in test_users])
    print(f"{time.strftime('%H:%M:%S')} 상위 20 vs {subs[-1].name}: 집합 같은 유저 {same * 100:.2f}%", flush=True)
    if same < 1.0:
        raise SystemExit("상위 20이 V13 제출과 다름 — 저장하지 않음")

    out = C.OUT / "v13_top100_scores.csv.gz"
    T[["user_id", "item_id", "rank", "score"]].to_csv(out, index=False, float_format="%.7g")
    print(f"{time.strftime('%H:%M:%S')} 저장: {out} ({out.stat().st_size / 1e6:.1f}MB, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
