# 최재성 님께 — V13 끝난 뒤 부탁 (최상윤, 11/27)

V13을 노드에서 돌려 주셔서 고마워요. V13이 끝나면 아래 두 가지만 부탁드려요. 3분 정도 걸립니다.

## 왜 필요한가

- V13이 팀 앙상블용으로 저장하는 `outputs/V13/v13_ranks100.pkl`에는 **순위만 있고 점수가 없어요** (`mix13.py` 53~56행).
- 로컬에서 결합 방식을 비교해 보니, 상위 100 **점수**를 유저별 z점수로 바꿔 더하는 방식이 상위 100 RRF보다 세 경우 모두 같거나 높았어요.
  - 상위 100 RRF 대비: +0.19% / +0.60%(CI>0) / +0.01%
  - 상위 20 RRF(지금 팀 최고 방식) 대비: 최대 +0.97%
  - 근거: `docs/sean237333_progress.md` §4-46
- 그래서 최종 V13 + v3 앙상블을 이 방식으로 만들려면 V13의 상위 100 점수가 필요해요.

## 1. 노드에서 실행 (V13 mix 단계가 끝난 뒤)

V13을 돌린 저장소 루트(`dm_v13/`)에서:
```bash
git fetch origin
git show origin/sean237333:scripts/sean237333_V6_SubsampleScale_RankerEnsemble/sean237333_v13_top100_export.py > /tmp/v13_top100_export.py
python /tmp/v13_top100_export.py --v13-dir scripts/V13_FreedomRCandidates
```

이 스크립트가 하는 일:
- V13 코드는 고치지 않아요.
- `mix13.py`와 같은 함수와 같은 비중(`decision.json`의 `w_mlp`)으로 최종 점수를 다시 계산해요.
- 유저마다 이미 산 상품을 빼고 상위 100개를 순위·점수와 함께 저장해요.

**성공했을 때:** 마지막에 아래 두 줄이 나와요. 파일은 약 50MB입니다.
```
상위 20 vs ..._kwonyeonghun_V13_frrcand_....csv: 집합 같은 유저 100.00%
저장: .../outputs/V13/v13_top100_scores.csv.gz
```

**멈췄을 때:**

| 메시지 | 뜻 |
|---|---|
| `decision.json 없음` | V13이 아직 local 단계 전이에요 |
| `V13 제출 CSV가 submissions/에 없음` | mix 단계가 아직이에요 |
| `상위 20이 V13 제출과 다름` | 계산이 어긋난 거예요. 저장하지 않으니 로그를 보내 주세요 |

## 2. 보내 줄 파일

- `outputs/V13/v13_top100_scores.csv.gz`
- V13 제출 CSV (`submissions/MMDD_HHMM_kwonyeonghun_V13_frrcand_mlp..._w0.5.csv`)
- `outputs/V13/gate.json`, `outputs/V13/decision.json`

데이터·예측 파일이라 **git에는 넣지 말고** 팀 안에서 직접 보내 주세요(대회 규칙: 팀 밖 공유·데이터 재배포 금지).

## 3. 오늘(11/27) 제출 관련

- 재성이 상위 100 RRF(`1126_2317_gnoesj_ens_v12v3_top100_w1.csv`)와 제 z 결합 파일은 같은 입력(V12 상위 100 + 원래 제출 v3 순서로 맞춘 v3 상위 100)으로 만든 거예요. 결합 방식만 달라요.
- z 결합 파일: `scripts/sean237333_V6_SubsampleScale_RankerEnsemble/results/1127_0021_sean237333_ens_z_v12v3_top100.csv`
  - 팀 최고와 유저당 1.19개 다르고, 재성이 상위 100 RRF와는 0.47개 달라요.
- 둘을 같은 날 나란히 제출하면, V13 최종 앙상블을 어느 방식으로 만들지 판단하는 데 도움이 돼요.
- 이 대회는 LB가 100% public이라 LB에서 오른 설정이 그대로 최종 점수가 돼요.

전체 마감 주간 계획은 `docs/sean237333_final_week_plan.md`에 있어요.
