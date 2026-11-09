"""프로젝트 공통 설정: 데이터 경로, 상수, 시드."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMP = "ssu-data-science-amazon-top-k-recommendation"


def _find_data_dir() -> Path:
    # 1) 환경변수 DATA_DIR  2) Kaggle Notebook  3) 저장소의 data/ 폴더
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    kaggle = Path("/kaggle/input") / COMP
    if kaggle.exists():
        return kaggle
    return ROOT / "data" / COMP


DATA_DIR = _find_data_dir()
SUBMISSION_DIR = ROOT / "submissions"
OUTPUT_DIR = ROOT / "outputs"  # 임베딩, 중간 결과 캐시 (git 제외)

N_USERS = 36_043  # user_id: 0 ~ 36042
N_ITEMS = 19_547  # item_id: 0 ~ 19546
K = 20            # Recall@20
SEED = 42         # 팀 전체가 같은 검증 분할을 쓰도록 고정
VAL_RATIO = 0.1   # 유저별 10% 홀드아웃 (주최 측 권장)
