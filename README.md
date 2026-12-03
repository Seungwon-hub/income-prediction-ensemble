# Income Prediction with Boosting Stacking Ensemble

패턴인식 수업 팀 프로젝트 (Team 11, 4인, 2026.04–2026.06) · 이화여자대학교
**성능 상위 팀으로 선정되어 수업 최종 발표 진행**

인구·직업 정보(나이, 학력, 직업, 근로시간, 자본 이득 등)로 연 소득이 $50K를 넘는지 예측하는 이진 분류 과제입니다. 단일 모델 5종을 팀원별로 튜닝한 뒤, 상위 부스팅 모델 3개를 묶은 **Stacking 앙상블**을 최종 제출 모델로 선택했습니다.

| 최종 모델 | F1 | AUC | (F1 + AUC) / 2 |
|---|---|---|---|
| Stacking (XGBoost + LightGBM + CatBoost → Logistic Regression) | 0.7288 | 0.9291 | **0.8289** |

<sub>Stratified 5-Fold OOF 기준. 평가지표 (F1 + AUC) / 2는 과제 공식 지표입니다.</sub>

## My Role (김승원, 팀장)

| 담당 | 내용 | 노트북 |
|---|---|---|
| 팀 운영 | 역할 분담, 공통 검증 기준(Stratified 5-Fold, seed 42, (F1+AUC)/2)에 맞춘 결과 비교, 최종 제출 코드·보고서 통합 | 전체 |
| EDA | 변수별 분포, 범주별 고소득 비율, 클래스 불균형, 결측 패턴 분석 | `01_eda.ipynb` |
| 전처리·파생변수 | 결측치 처리, 국가 → 대륙 축소, `is_married`·`is_investor`·`age_group` 등 파생변수 설계 | `02_preprocessing.ipynb` |
| Stacking 앙상블 | base model 조합 3가지 비교, OOF 기반 threshold 최적화, 최종 제출 모델 선정 | `04_stacking_ensemble.ipynb` |

단일 모델 튜닝은 팀원별로 나눠 진행했습니다 (`03_single_models.ipynb` 상단 표 참고).

## Pipeline

```
train.csv (39,073건) / test.csv (9,769건)
  └─ 01 EDA: 분포·불균형(76:24)·결측 패턴 확인
       └─ 02 전처리: 결측 처리 → 범주 축소 → 파생변수 → 로그 변환
            └─ 03 단일 모델: LR · RF · XGBoost · LightGBM · CatBoost (Optuna 튜닝)
                 └─ 04 Stacking: XGB + LGBM + Cat → Logistic Regression
                      └─ OOF로 threshold 선택(0.647) → prediction.csv
```

## Key Ideas

**1. 결측치를 지우지 않고 범주로 남김**
workclass(2,213건)와 occupation(2,223건)은 결측 개수가 거의 같아 같은 사람에게서 함께 비는 것으로 보고, 최빈값 대체 대신 `Unknown` 범주로 처리했습니다. native_country(678건)는 비중이 큰 United-States로 채웠습니다.

**2. 도메인 기반 파생변수**

| 변수 | 정의 | 근거 |
|---|---|---|
| `is_married` | 배우자 동거 여부 | 기혼(Married-civ-spouse) 그룹의 고소득 비율(약 0.44)이 전체 평균(0.24)의 약 1.8배 |
| `is_investor` | capital_gain 또는 loss > 0 | 투자 활동 여부 자체가 소득 신호 |
| `age_group`, 근로시간 구간 | 연령·근로시간 구간화 | 소득과의 비선형 관계 반영 |
| `capital_*_log` | log1p 변환 | 75% 이상이 0인 극단적 왜도 완화 |

`is_married`는 이후 XGBoost·LightGBM·CatBoost 피처 중요도에서 모두 1위를 기록했습니다.

![feature importance](results/fi_xgboost.png)

**3. 앙상블 조합은 넣을수록 좋은 게 아니었음**

| Stacking 구성 | F1 | AUC | (F1+AUC)/2 |
|---|---|---|---|
| XGB + LGBM + Cat + RF + LR | 0.7283 | 0.9285 | 0.8284 |
| **XGB + LGBM + Cat** | **0.7288** | **0.9291** | **0.8289** |
| XGB + LGBM + Cat + AdaBoost | 0.7281 | 0.9289 | 0.8285 |

성능이 낮은 모델을 더하면 오히려 점수가 떨어져, 상위 부스팅 3개만 쓰는 간결한 구성을 선택했습니다.

**4. 불균형 대응은 threshold로**
클래스 비율이 76:24라 기본 임계값 0.5는 F1에 불리합니다. OOF 예측 확률로 F1이 최대가 되는 임계값(0.647)을 찾아 test 예측에 적용했습니다.

## Results

단일 모델 비교 (20% holdout, threshold 0.5):

| 모델 | F1 | AUC | (F1+AUC)/2 |
|---|---|---|---|
| Logistic Regression | 0.6618 | 0.9079 | 0.7848 |
| RandomForest | 0.6829 | 0.9216 | 0.8023 |
| LightGBM | 0.7020 | 0.9220 | 0.8120 |
| CatBoost | 0.7070 | 0.9281 | 0.8175 |
| Soft Voting (5개 모델) | 0.7134 | 0.9277 | 0.8206 |
| XGBoost | 0.7267 | 0.9292 | 0.8280 |

<sub>단일 모델은 holdout·threshold 0.5 기준, Stacking은 OOF·threshold 0.647 기준이라 검증 방식이 다릅니다.</sub>

Base model OOF 예측 확률 간 상관관계:

![oof correlation](results/oof_corr_base_models.png)

## Lessons Learned

- **base model들이 서로 너무 비슷함:** XGBoost·LightGBM·CatBoost의 OOF 예측 상관이 0.96 이상이라, Stacking의 AUC(0.9291)는 XGBoost 단독 OOF AUC(0.9293)와 거의 같습니다. F1 개선은 주로 threshold 최적화에서 나왔습니다.
- **threshold 선택이 조금 낙관적:** 임계값을 고른 OOF 데이터로 점수도 함께 계산했으므로, 실제 test 점수는 이보다 약간 낮을 수 있습니다. 중첩 교차검증으로 임계값을 고르면 더 엄밀합니다.
- **다양성 확보가 다음 과제:** 성격이 다른 모델(예: 신경망, k-NN)이나 다른 피처셋으로 학습한 base model을 섞으면 Stacking 효과를 더 키울 수 있습니다.

## Repository Structure

```
income-prediction-ensemble/
├── notebooks/
│   ├── 01_eda.ipynb                # EDA·결측 분석
│   ├── 02_preprocessing.ipynb      # 전처리·파생변수 (김승원)
│   ├── 03_single_models.ipynb      # 단일 모델 5종 튜닝 (팀원별)
│   └── 04_stacking_ensemble.ipynb  # 최종 Stacking 모델 (김승원)
├── data/README.md                  # 데이터 설명 (원본 미포함)
├── results/                        # 주요 그래프
├── docs/report.pdf                 # 최종 보고서 (43쪽)
└── requirements.txt
```

## How to Run

1. `data/README.md`를 보고 `train.csv`, `test.csv`를 `data/raw/`에 넣습니다.
2. 패키지를 설치합니다.
   ```bash
   pip install -r requirements.txt
   ```
3. `notebooks/`에서 01 → 04 순서로 실행합니다. 02가 `data/processed/`를 만들고, 04가 `outputs/prediction.csv`를 만듭니다.

## Team

김승원(팀장) · 박솔비 · [성]은별 · [이름]
