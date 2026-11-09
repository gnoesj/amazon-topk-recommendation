"""제출 파일 생성 + 형식 검증 (제출 횟수를 형식 오류로 날리지 않기 위해)."""
from datetime import datetime

import pandas as pd

from .config import K, N_ITEMS, SUBMISSION_DIR


def validate(recs: dict[int, list[int]], test_users, seen: dict[int, set[int]] | None = None, k: int = K):
    test_users = set(int(u) for u in test_users)
    missing = test_users - recs.keys()
    extra = recs.keys() - test_users
    assert not missing, f"추천이 없는 test 유저 {len(missing)}명 (예: {sorted(missing)[:5]})"
    assert not extra, f"test에 없는 유저 {len(extra)}명 포함"
    for u, items in recs.items():
        assert len(items) == k, f"user {u}: 아이템 {len(items)}개 (정확히 {k}개여야 함)"
        assert len(set(items)) == k, f"user {u}: 중복 아이템 존재"
        assert all(0 <= int(i) < N_ITEMS for i in items), f"user {u}: 범위 밖 item_id"
    if seen is not None:
        n_seen = sum(len(set(items) & seen.get(u, set())) for u, items in recs.items())
        if n_seen:
            print(f"[경고] train에 이미 있는 아이템을 {n_seen}개 추천했습니다 (절대 정답이 될 수 없음).")


def save_submission(recs: dict[int, list[int]], test_users, name: str, seen=None) -> str:
    validate(recs, test_users, seen)
    SUBMISSION_DIR.mkdir(exist_ok=True)
    path = SUBMISSION_DIR / f"{datetime.now():%m%d_%H%M}_{name}.csv"
    df = pd.DataFrame({
        "user_id": list(test_users),
        "item_id": [" ".join(map(str, recs[int(u)])) for u in test_users],
    })
    df.to_csv(path, index=False)
    print(f"저장 완료: {path}")
    return str(path)
