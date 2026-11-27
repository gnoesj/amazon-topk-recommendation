# 최재성 님께 — V13 관련 (최상윤, 11/27 작성 · 11/27 20:30 정정)

## 정정 (11/27 20:30)

- 처음에 "z 결합 파일과 상위 100 RRF를 나란히 제출하자"고 썼는데, **철회합니다.**
  - 재성이 상위 100 RRF가 LB 0.08540으로 떨어졌어요.
  - 제 z 결합 파일은 그것과 유저당 0.47개만 달라서 같은 이유로 떨어질 가능성이 커요. 제출하지 않을게요.
- 팀 결합은 재성이 정리한 대로 **권영훈 방식(짝은 상위 20)** 으로 가는 데 동의해요.

## 물어보고 싶은 것

**V13 1차·2차를 평균낼 때 점수로 할지, 순위로 할지?**
- 순위로 평균하면 V13이 저장하는 `v13_ranks100.pkl` / `v13b_ranks100.pkl`로 충분해요. 이 경우 아래 부탁은 필요 없어요.
- 점수로 평균하면 각 실행의 점수가 필요한데, `v13_ranks100.pkl`에는 **순위만 있고 점수가 없어요** (`mix13.py` 53~56행). 그때는 아래 스크립트를 써 주세요.

## (점수로 평균할 때만) 노드에서 실행

각 실행의 저장소 루트(1차 `dm_v13/`, 2차 `dm_v13b/`)에서 mix 단계가 끝난 뒤:
```bash
git fetch origin
git show origin/sean237333:scripts/sean237333_V6_SubsampleScale_RankerEnsemble/sean237333_v13_top100_export.py > /tmp/v13_top100_export.py
python /tmp/v13_top100_export.py --v13-dir scripts/V13_FreedomRCandidates
```

이 스크립트가 하는 일:
- V13 코드는 고치지 않아요.
- `mix13.py`와 같은 함수와 같은 비중(`decision.json`의 `w_mlp`)으로 최종 점수를 다시 계산해요.
- 상위 20이 그 실행의 제출 CSV와 같을 때만 `outputs/V13/v13_top100_scores.csv.gz`(약 50MB)를 저장해요.

**성공했을 때:** 마지막에 아래 두 줄이 나와요.
```
상위 20 vs ..._kwonyeonghun_V13_frrcand_....csv: 집합 같은 유저 100.00%
저장: .../outputs/V13/v13_top100_scores.csv.gz
```

**멈췄을 때:**

| 메시지 | 뜻 |
|---|---|
| `decision.json 없음` | local 단계 전이에요 (2차는 1차의 decision.json을 복사했는지 확인) |
| `V13 제출 CSV가 submissions/에 없음` | mix 단계가 아직이에요 |
| `상위 20이 V13 제출과 다름` | 계산이 어긋난 거예요. 저장하지 않으니 로그를 보내 주세요 |

결과 파일은 데이터·예측 파일이라 git에는 넣지 말고 팀 안에서 직접 보내 주세요.

전체 계획은 `docs/sean237333_final_week_plan.md`에 있어요.
