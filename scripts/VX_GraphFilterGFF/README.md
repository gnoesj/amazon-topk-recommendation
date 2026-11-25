# VX — 학습 없는 그래프 필터 GFF (GF-CF·Turbo-CF·BSPM·ChebyCF 계열) (권영훈)

> **결과: 단일 모델은 강했지만 랭커에서는 효과 없음, 제출하지 않음** (11/19) · 단일 Recall@20 GF-CF 대비 +10.0%, EASE 대비 +9.0% · 랭커 확인 실험 **−0.13%** (P = 0.57) · 번호 없는 실험
> 같은 날 FREEDOM 특징은 같은 확인 실험에서 +1.05%였고 V10이 되었습니다(`scripts/V10_FreedomGraphFeature/`).

## 1. 필터 계열 비교 (`analysis/spectral_probe.py`, `results/V10_spectral.log`)

학습 없는 그래프 필터들(GF-CF, Turbo-CF, BSPM, ChebyCF)은 모두 "정규화한 상품-상품 행렬의 고윳값마다 가중치를 주는 필터"입니다. 그래서 하나의 틀에서 비교했습니다.
- R̃ = D_u^{-a} X D_i^{-b}, P̃ = R̃ᵀR̃ = V Λ Vᵀ (상품 19,547개 → 정확한 고유분해)
- 점수 s_u = R̃_u V h(Λ) Vᵀ ⊙ d_i^γ + α·(X_u D_i^{-b}) V_k V_kᵀ ⊙ d_i^b
- 정규화 a·b, 필터 모양 h(λ^1~4, BSPM 확산 exp(t(λ−1)) 등), α, k, γ를 **A 유저**로 고르고 **B 유저**로 평가했습니다.

| fold 42 B 유저, 단일 모델 | Recall@20 |
|---|---|
| EASE (λ=200, 파이프라인 설정) | 0.04565 |
| GF-CF (파이프라인 설정 a=b=0.5, α=0.3, k=256) | 0.04521 |
| **GFF (A 유저로 선택: a=0.3, b=0.5, h(λ)=λ, α=0.1, k=128, γ=0.3)** | **0.04973** (GF-CF +10.0%, EASE +9.0%, 둘 다 P < 0.001) |

- 유저 정규화를 GF-CF보다 약하게(a 0.5 → 0.3) 하고, 차수 보정(γ=0.3)으로 인기 상품을 조금 더 올린 설정이 가장 좋았습니다.
- 저역 통과 항(α)이 없을 때는 고차 필터(λ^1.5~λ², BSPM 확산)가 1차보다 좋았습니다. 하지만 α를 더하면 다섯 가지 정규화 설정 모두에서 1차 필터(h(λ)=λ)가 A 유저 최고였습니다.

## 2. 랭커 확인 실험 (`gff.py`, `analysis/gff_gate.py`, `results/V10_gff_gate.log`)

학습 fold 3개(42·1·2, A 유저, 오답 20% 표본)로 XGBoost를 시드 2개씩 학습했습니다.

| XGBoost, fold 3개 (fold 42 B 유저) | Recall@20 |
|---|---|
| V9 특징 98개 | 0.07812 |
| + s_gff, r_gff | 0.07802 (**−0.13%**, 95% 신뢰구간 [−0.00140, +0.00116], P = 0.57) |

- GFF 점수는 특징 중요도 3위(0.087)였지만 점수는 오르지 않았습니다.
- 후보 안 정답 중 GFF 전체 순위 20위 안은 17.5%, 100위 안은 41.5%였습니다.

## 해석

- GFF가 가진 정보는 협업 신호뿐이라, 기존 특징(EASE, GF-CF, RP3β, BPR, iALS, Mult-VAE)이 이미 거의 다 갖고 있었습니다. 단일 모델이 9% 강해도 랭커가 새로 배울 것이 없었습니다.
- 반대로 FREEDOM은 상품 텍스트·속성 그래프를 협업 신호와 함께 전파해서, 랭커가 모르는 정보를 주었습니다.
- 이 대비가 이후 판단 기준이 되었습니다. 단일 모델 성능이 아니라 **랭커가 모르는 정보인가**를 봅니다(V12 README 0절).

## 파일·재현

| 경로 | 내용 |
|---|---|
| `analysis/spectral_probe.py` | 필터 계열 비교, A 유저로 설정 선택 (약 22분) |
| `gff.py` | 선택한 GFF 모델 (특징 계산) |
| `analysis/gff_gate.py` | fold 3개 XGBoost 확인 실험 (약 10분) |
| `multifold.py`, `ranker.py`, `nn_ranker.py`, `features.py`, `gpu.py`, `ease.py`, `gnoesj_base/` | V10과 동일 |

```bash
python scripts/VX_GraphFilterGFF/analysis/spectral_probe.py
python scripts/VX_GraphFilterGFF/analysis/gff_gate.py   # 사전 조건: V9 fold 표본 파일 (fold 42·1·2)
```
