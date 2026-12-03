# Data

수업에서 제공한 데이터라 저장소에는 포함하지 않았습니다. 데이터는 UCI **Adult (Census Income)** 데이터셋을 기반으로 하며, 원본은 아래에서 받을 수 있습니다.

- [UCI Machine Learning Repository – Adult](https://archive.ics.uci.edu/dataset/2/adult)

## 폴더 구조

```
data/
├── raw/
│   ├── train.csv        # 39,073행 × 15열 (income 포함)
│   └── test.csv         # 9,769행 × 14열 (income 없음)
└── processed/           # 02 노트북 실행 시 생성
    ├── train_1st_preprocessing.csv
    └── test_1st_preprocessing.csv
```

## 변수

| 변수 | 설명 | 결측 (train) |
|---|---|---|
| `id` | 식별자 (학습에서 제외, 제출 시 유지) | |
| `age` | 나이 | |
| `workclass` | 고용 형태 (민간, 자영업, 정부 등) | 2,213 |
| `education` | 최종 학력 (02에서 제거) | |
| `education_num` | 학력의 수치형 표현 | |
| `marital_status` | 결혼 상태 (02에서 `is_married`로 변환) | |
| `occupation` | 직업군 | 2,223 |
| `relationship` | 가구 내 관계 | |
| `race` | 인종 | |
| `sex` | 성별 | |
| `capital_gain` / `capital_loss` | 자본 이득 / 손실 | |
| `hours_per_week` | 주당 근로시간 | |
| `native_country` | 출신 국가 (02에서 대륙 5개로 축소) | 678 |
| `income` | 타깃: `>50K` = 1, `<=50K` = 0 (비율 약 24 : 76) | |

## 제출 형식

`outputs/prediction.csv` — `id`, `y_cls`(0/1), `y_prob`(>50K 확률)
