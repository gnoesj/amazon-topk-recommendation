"""[1단계] 탐색적 데이터 분석(EDA) — 담당: gnoesj (최재성)

목적: 데이터 특성을 보고 어떤 추천 방식이 맞을지, 어떤 신호(feature)가 쓸모 있을지 근거를 만든다.

  A. 기본 통계 / 희소성 / 롱테일 (L12 Long Tail, Utility matrix)
  B. 시간 패턴 (같은 날 여러 리뷰? 유저 활동 기간?)
  C. 메타데이터 (결측률, Department·브랜드·카테고리)
  D. 신호 검증: validation 정답 아이템이 유저의 train 이력과 얼마나 '닮았는지'
     → 같은 브랜드 / 같은 Department / 같은 leaf 카테고리 / 시점 근접
     → 무작위 아이템(인기도 가중)과 비교한 lift 로 판단

    python scripts/gnoesj_01_eda.py          # 결과를 화면에 출력 (outputs/gnoesj_01_eda.txt에도 저장)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import N_ITEMS, N_USERS, OUTPUT_DIR, SEED  # noqa: E402
from src.data import load_item_meta, load_train  # noqa: E402
from src.split import split_per_user  # noqa: E402

DAY = 86_400_000
_lines = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _lines.append(s)


def q(s: pd.Series, qs=(0, .25, .5, .75, .9, .99, 1)):
    return "  ".join(f"p{int(x * 100)}={s.quantile(x):g}" for x in qs) + f"  mean={s.mean():.2f}"


def norm_dept(d):
    if not isinstance(d, str) or not d.strip():
        return None
    d = d.strip().lower().replace("'", "")
    for k, v in [("unisex", "unisex"), ("women", "women"), ("woman", "women"), ("men", "men"), ("girl", "girls"),
                 ("boy", "boys"), ("baby", "baby"), ("kid", "kids")]:
        if k in d:
            return v
    return d


def main():
    tr_all = load_train()
    meta = load_item_meta(["item_id", "title", "categories", "store", "price", "details", "average_rating",
                           "rating_number", "main_category"])

    # ───────────────────── A. 기본 통계 ─────────────────────
    p("=" * 70, "\nA. 기본 통계 / 희소성 / 롱테일\n" + "=" * 70)
    n = len(tr_all)
    p(f"유저 {N_USERS:,} · 아이템 {N_ITEMS:,} · interaction {n:,}")
    p(f"희소도(채워진 비율) = {n / (N_USERS * N_ITEMS):.5%}")
    uc = tr_all.groupby("user_id").size()
    ic = tr_all.groupby("item_id").size().reindex(range(N_ITEMS), fill_value=0)
    p("유저당 interaction:", q(uc))
    p("아이템당 interaction:", q(ic))
    p(f"interaction 5개 이하 유저 비율 = {(uc <= 5).mean():.1%},  아이템 중 5개 이하 = {(ic <= 5).mean():.1%}")
    s = np.sort(ic.to_numpy())[::-1]
    cum = np.cumsum(s) / s.sum()
    for frac in (0.01, 0.1, 0.2, 0.5):
        p(f"  상위 {frac:>4.0%} 아이템이 전체 interaction의 {cum[int(N_ITEMS * frac) - 1]:.1%} 차지")
    p("rating 분포:", tr_all["rating"].value_counts(normalize=True).sort_index().round(3).to_dict())

    # ───────────────────── B. 시간 패턴 ─────────────────────
    p("\n" + "=" * 70, "\nB. 시간 패턴\n" + "=" * 70)
    years = pd.to_datetime(tr_all["timestamp"], unit="ms").dt.year
    p("연도별 interaction 비율:", years.value_counts(normalize=True).sort_index().round(3).to_dict())
    t = tr_all.sort_values(["user_id", "timestamp"])
    gap = t.groupby("user_id")["timestamp"].diff().dropna() / DAY
    p("같은 유저의 연속 리뷰 간격(일):", q(gap))
    p(f"  간격 0일(같은 날) = {(gap < 1).mean():.1%},  7일 이내 = {(gap < 7).mean():.1%},  1년 이상 = {(gap > 365).mean():.1%}")
    span = (t.groupby("user_id")["timestamp"].agg(lambda x: x.max() - x.min()) / DAY)
    p("유저 활동 기간(첫 리뷰~마지막 리뷰, 일):", q(span))

    # ───────────────────── C. 메타데이터 ─────────────────────
    p("\n" + "=" * 70, "\nC. 메타데이터\n" + "=" * 70)
    meta["dept"] = meta["details"].map(lambda d: norm_dept((d or {}).get("Department")))
    meta["leaf"] = meta["categories"].map(lambda c: " > ".join(c[1:]) if isinstance(c, list) and len(c) > 1 else None)
    meta["cat2"] = meta["categories"].map(lambda c: " > ".join(c[1:3]) if isinstance(c, list) and len(c) > 2 else None)
    meta["first_avail"] = pd.to_datetime(meta["details"].map(lambda d: (d or {}).get("Date First Available")),
                                         format="%B %d, %Y", errors="coerce")
    p(f"store 결측 {meta['store'].isna().mean():.1%} · 고유 store {meta['store'].nunique():,}개")
    p(f"Department 결측 {meta['dept'].isna().mean():.1%} · 분포:",
      meta["dept"].value_counts(normalize=True).head(8).round(3).to_dict())
    p(f"leaf 카테고리 고유 {meta['leaf'].nunique():,}개 · 2단계 카테고리 예:",
      meta["cat2"].value_counts().head(6).to_dict())
    p(f"price 결측 {meta['price'].isna().mean():.1%} ·", q(meta["price"].dropna(), (0, .5, .9, 1)))
    p(f"Date First Available 파싱 성공 {meta['first_avail'].notna().mean():.1%}")
    m = tr_all.merge(meta[["item_id", "first_avail"]], on="item_id")
    lag = (pd.to_datetime(m["timestamp"], unit="ms") - m["first_avail"]).dt.days.dropna()
    p("리뷰 시점 - 상품 출시일(일):", q(lag, (0.01, .25, .5, .75, .99)))

    # ───────────────────── D. 신호 검증 (lift) ─────────────────────
    p("\n" + "=" * 70, "\nD. 신호 검증: val 정답 아이템 vs 무작위 아이템 (유저별 10% 랜덤 홀드아웃)\n" + "=" * 70)
    tr, va = split_per_user(tr_all)
    rng = np.random.default_rng(SEED)
    pop = np.bincount(tr["item_id"], minlength=N_ITEMS).astype(float)
    # 비교군: 인기도에 비례해 뽑은 아이템 (인기 효과를 빼고 '개인화 신호'만 보기 위해)
    rand = va[["user_id"]].copy()
    rand["item_id"] = rng.choice(N_ITEMS, size=len(rand), p=pop / pop.sum())
    rand["timestamp"] = va["timestamp"].to_numpy()

    item_attr = meta.set_index("item_id")[["store", "dept", "leaf", "cat2"]]
    hist = tr.join(item_attr, on="item_id")
    sets = {c: hist.dropna(subset=[c]).groupby("user_id")[c].apply(set) for c in ["store", "dept", "leaf", "cat2"]}
    user_ts = tr.groupby("user_id")["timestamp"].apply(np.sort)
    item_ts = tr.groupby("item_id")["timestamp"].apply(np.sort)

    def rates(df):
        d = df.join(item_attr, on="item_id")
        out = {}
        for c in ["store", "dept", "leaf", "cat2"]:
            S = sets[c]
            out[f"같은 {c}"] = np.mean([isinstance(v, str) and v in S.get(u, ()) for u, v in zip(d["user_id"], d[c])])
        # 아이템이 '유저의 어떤 리뷰 시점' ±w일 안에 다른 사람들에게 리뷰된 적이 있는지
        for w in (3, 30, 180):
            hits = []
            for u, i in zip(df["user_id"], df["item_id"]):
                uts, its = user_ts.get(u), item_ts.get(i)
                if uts is None or its is None:
                    hits.append(False)
                    continue
                lo = np.searchsorted(its, uts - w * DAY)
                hi = np.searchsorted(its, uts + w * DAY)
                hits.append(bool((hi > lo).any()))
            out[f"유저 리뷰 시점±{w}일에 리뷰된 아이템"] = np.mean(hits)
        return out

    rv, rr = rates(va), rates(rand)
    p(f"{'신호':<34}{'정답':>8}{'무작위(인기가중)':>16}{'lift':>8}")
    for k in rv:
        p(f"{k:<34}{rv[k]:>8.1%}{rr[k]:>16.1%}{rv[k] / max(rr[k], 1e-9):>8.2f}")

    # 정답 아이템의 train 인기도 (cold item 비중)
    vp = pop[va["item_id"]]
    p(f"\n정답 아이템의 train 등장 횟수: p10={np.quantile(vp, .1):g} p50={np.median(vp):g} p90={np.quantile(vp, .9):g}"
      f"  · train 0회(완전 cold) {np.mean(vp == 0):.2%}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "gnoesj_01_eda.txt").write_text("\n".join(_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
