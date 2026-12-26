# 📈 Multimodal Stock Trader (The Eye, The Ear, The Brain)

> **20일 캔들차트 이미지(CNN) + 금융 뉴스 감성 분석(FinBERT) + 기술적 지표를 결합한 멀티모달 주가 추세 예측 및 실전형 자동매매 백테스팅 프로젝트**

본 프로젝트는 대학 실무 프로젝트(P-실무프로젝트, A+)로 진행했던 초기 프로토타입(`v1`)의 **데이터 누수(Data Leakage), 과적합, 거래비용 미반영, 변수 불균형** 문제를 직접 진단하고, 금융 시계열 검증 원칙에 맞춰 파이프라인 전체를 처음부터 재설계(`v2`)한 포트폴리오입니다.

---

## 1. 프로젝트 기획 의도 & 시스템 아키텍처

인간 투자자는 심리적 편향과 정보 과부하에 취약하며, 기존 단일 모달 AI 모델은 가격 수치 또는 텍스트 중 한쪽 정보만 활용하는 한계가 있습니다. 이를 해결하기 위해 전문 트레이더의 의사결정 구조를 모방한 3-모듈 멀티모달 아키텍처를 설계했습니다.

* **👁️ The Eye (시각 정보 처리):** 최근 20거래일 OHLCV로 축·라벨을 제거한 순수 캔들차트 이미지를 생성하고, 사전학습된 `ResNet18`으로 가격 패턴 특징 추출
* **👂 The Ear (언어 정보 처리):** Google News RSS로 실제 발행일 기준 영문 금융 뉴스를 수집하고, 금융 특화 NLP 모델(`ProsusAI/finbert`)로 일별 감성 점수 및 최근 3일 이동평균(주말·휴일 뉴스 반영) 산출
* **🧠 The Brain (멀티모달 융합 및 매매):** 이미지 특징(`512→16`)과 수치·뉴스 특징(`7→8`)의 차원 균형을 맞춰 결합한 뒤 상승 확률(`Prob_Up`)을 출력하고, 확신 구간 필터(Deadzone Buffer)로 불필요한 매매를 억제

```mermaid
flowchart LR
    subgraph Data["1. Data Collection (TSLA, 2023-2025)"]
        A["yfinance OHLCV<br/>(주가 및 거래량)"]
        B["Google News RSS<br/>(3,531건 일별 영문 뉴스)"]
    end

    subgraph Feature["2. Feature Engineering"]
        A --> C["The Eye<br/>20일 무축 캔들차트<br/>(224x224 PNG)"]
        A --> D["Technical Indicators<br/>RSI, SMA5/20 이격도,<br/>5일 변동성, 거래량 변화율"]
        B --> E["The Ear<br/>ProsusAI/finbert<br/>3일 이동평균 감성점수 & 뉴스량"]
    end

    subgraph Model["3. The Brain (TunedMultimodalNet v2.2)"]
        C --> F["Frozen ResNet18<br/>(512 -> 16 dim)"]
        D --> G["Tabular+News MLP<br/>(7 -> 8 dim)"]
        E --> G
        F --> H["Concat & Linear Head<br/>(24 -> 1, Trainable: 8,345 params)"]
        G --> H
    end

    subgraph Trade["4. Realistic Backtesting"]
        H --> I["5-Day Trend Prob_Up"]
        I --> J["Deadzone Buffer<br/>(Buy >= 0.51 / Sell <= 0.49)"]
        J --> K["Portfolio Simulation<br/>(편도 거래비용 0.15% 반영)"]
    end
```

---

## 2. 프로젝트 진화 과정 (`v1` → `v2.2` 문제 해결 기록)

초기 버전(`v1`)에서 테슬라 모의투자 수익률 `+269.21%`를 기록했으나, 코드 재검토 과정에서 **시계열 무작위 분할로 인한 심각한 데이터 누수**를 발견했습니다. 이후 누수를 원천 차단하고 단계별 가설 검증을 통해 모델을 개선했습니다.

| 단계 | 핵심 설계 및 변경 사항 | 주요 결과 (TSLA Out-of-Sample) | 진단 및 다음 개선 액션 |
| :--- | :--- | :--- | :--- |
| **v1 (초기 학교 버전)** | `random_split`, 한국어 뉴스+영어 VADER, 뉴스 날짜 `-01` 고정, 수수료 0% | ROI `+269.21%`, MDD `-45.96%`, Sharpe `1.76` | 인접 20일 차트 중복으로 **데이터 누수** 발생 → 시간순 분할로 전면 재구축 |
| **v2.0 (`03`)** | **시간순 분할(70/15/15)**, FinBERT 적용, 3분류(`±0.5%`), ResNet `layer4` 학습 | Test Acc `31.82%`, Macro-F1 `30.62%`, Val Loss `1.11→1.18` | 학습 데이터(511일) 대비 파라미터 과다(약 840만 개)로 **심각한 과적합** 발생 |
| **v2.1 (`03_1`)** | **ResNet18 100% 동결** (`8,345` 파라미터), 기획안 원안 **2진 분류(t+1)** | Val Loss `0.679` (기준선 `0.693` 하회), Test Acc `40.00%`, AUC `0.4160` | 과적합은 해소되었으나 **1일 등락 노이즈** 및 **국면 전환(Regime Shift)**에 취약 |
| **v2.2 (`03_2`)** | **타겟을 5영업일 추세(t+5)로 확장** + **5일 Purged Split** 적용 | **Test Acc `62.50%`, Macro-F1 `57.07%`, ROC-AUC `0.6160`** | 일간 노이즈 제거로 유의미한 방향성 신호 포착 → 실전형 백테스팅 검증 진행 |

---

## 3. 소거 연구 (Ablation Study) — 모달리티별 실제 기여도 검증

`v2.2` (5일 추세, Purged 시간순 테스트 104거래일) 환경에서 차트 이미지와 뉴스 감성을 각각 제거하며 실제 기여도를 검증했습니다.

| 모델 구성 | Test Accuracy (%) | Macro-F1 (%) | ROC-AUC | Best Val Loss |
| :--- | :---: | :---: | :---: | :---: |
| **Full (Chart + Indicators + News)** | `62.50%` | `57.07%` | `0.6160` | `0.6866` |
| **No News (Chart + Indicators)** | `59.62%` | `57.72%` | `0.6184` | `0.6850` |
| **No Chart (Indicators + News)** | **`63.46%`** | **`59.64%`** | **`0.6264`** | **`0.6845`** |

* **핵심 발견:** 예상과 달리 `ResNet18` 차트 이미지를 제외한 **기술적 지표 + FinBERT 뉴스(`No Chart`) 조합이 모든 평가 지표에서 1위**를 기록했습니다. 이는 일반 사물 이미지(ImageNet)로 사전학습된 CNN을 동결해 사용할 경우, 캔들차트 특유의 금융 도메인 패턴을 충분히 추출하지 못하고 오히려 약간의 노이즈로 작용할 수 있음을 실험적으로 입증한 결과입니다.

---

## 4. 실전형 백테스팅 결과 (`04_backtest_evaluation.ipynb`)

* **검증 기간:** `2025-07-25 ~ 2025-12-19` (104 거래일, 학습·검증과 완전히 분리된 Out-of-Sample 구간)
* **시뮬레이션 조건:** 초기 자본 `$10,000`, 포지션 변경 시 **편도 거래비용 `0.15%`**(수수료 `0.10%` + 슬리피지 `0.05%`) 차감, 당일 종가 신호로 익일 수익률 반영

| 전략 | 최종 수익률 (ROI) | 최종 자산 ($) | 최대 낙폭 (MDD) | 샤프 지수 (Sharpe) | 매매 횟수 | 시장 노출도 | 총 거래비용 ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Buy & Hold (Benchmark)** | `+54.40%` | `$15,440.01` | `-16.50%` | `2.41` | `1회` | `100.0%` | `$15.00` |
| **v2.1 (1-Day, Th=0.50)** | `+8.92%` | `$10,892.36` | `-8.48%` | `0.93` | `25회` | `35.6%` | `$380.19` |
| **v2.2 (5-Day, Th=0.50)** | `+32.87%` | `$13,286.63` | `-13.12%` | `2.06` | `23회` | `72.1%` | `$404.30` |
| **v2.2 (5-Day, Band 0.49/0.51)** | **`+64.05%`** | **`$16,405.28`** | **`-8.77%`** | **`3.33`** | **`9회`** | **`77.9%`** | **`$168.55`** |

### 자산 성장 및 최대 낙폭(Drawdown) 비교
![Backtest Comparison](assets/v2_backtest_comparison.png)

### v2.2 Buffer 전략 매매 시그널
![Trading Signals](assets/v2_trading_signals.png)

* **성과 요약:** 단순 `0.50` 기준(`v2.2 Basic`)에서는 잦은 신호 반전(23회 매매, 수수료 `$404.30`)으로 수익이 깎였으나, 애매한 구간(`0.49~0.51`)에서 포지션을 유지하는 **Deadzone Buffer**를 적용하자 매매가 9회로 줄며 거래비용이 절반 이하로 감소했습니다. 특히 2025년 11월 급락 구간을 현금 보유로 회피하면서 **Buy & Hold 대비 수익률(`+9.65%p`)은 높이고 최대 낙폭(MDD)은 절반 수준(`-16.50% → -8.77%`)으로 방어**했습니다.

---

## 5. 가중치·변수 처리의 한계 및 향후 개선 방향

이번 재구축을 통해 정량적 검증 체계를 마련했으나, 실전 투자 시스템으로 발전시키기 위해 해결해야 할 구조적 한계가 명확히 확인되었습니다.

1. **개체 단위(Target-Level) 뉴스 감성 분석의 한계**
   * *현상:* `Tesla stock` 검색 시 경쟁사 호재 기사(예: *"EV Maker BYD Posts Significant Earnings Growth"*, FinBERT `+0.94`)가 수집되어, 테슬라 입장의 악재가 오히려 강한 긍정 점수로 반영되는 노이즈를 확인했습니다.
   * *개선 방향:* 단순 문장 감성 모델(FinBERT) 앞단에 **LLM 기반 개체 중심 필터링(Target-aware Sentiment Prompting)**을 결합해 *"해당 기사가 대상 종목(TSLA)에 직접적인 호재/악재인가?"*를 판별하도록 고도화할 계획입니다.
2. **가중치 결합 및 시각 특징 추출의 한계**
   * *현상:* 소거 연구에서 동결된 ImageNet 기반 `ResNet18`이 오히려 노이즈를 유발했으며, 현재의 단순 연결(Concatenation)은 시장 상황(횡보장 vs 변동성 장세)에 따라 차트와 뉴스의 중요도를 동적으로 조절하지 못합니다.
   * *개선 방향:* 차트 이미지 대신 시계열 전용 인코더(1D-CNN, PatchTST 등)를 비교 검증하고, **Cross-Attention 또는 Gated Fusion**을 도입해 뉴스 이벤트가 큰 날에는 텍스트 가중치를 자동으로 높이도록 개선합니다.
3. **임계값 민감도 및 표본 기간의 한계**
   * *현상:* 예측 확률(`Prob_Up`)의 표준편차가 `0.0332`로 좁게 분포하여 임계값(`0.50` vs `0.49/0.51`)에 따른 수익률 변동 폭이 큽니다. 또한 테스트 구간이 상승장(104거래일, 9회 매매) 단일 기간에 국한되어 일반화 검증이 더 필요합니다.
   * *개선 방향:* 확률 보정(Platt Scaling / Temperature Scaling)을 적용하고, 하락장·횡보장이 포함된 다년간 데이터로 **Rolling Walk-Forward Validation** 및 다중 종목(`AAPL`, `NVDA`, `005930.KS` 등) 일반화 테스트를 확장할 예정입니다.
4. **거시경제 변수 및 실전 주문 연동 (기획안 향후 과제)**
   * 금리·환율·VIX 같은 거시 지표 및 실적 발표 캘린더 변수를 추가하고, 최종적으로 증권사 Open API(한국투자증권 등)와 연동한 모의투자 자동화 파이프라인으로 확장할 수 있습니다.

---

## 6. 레포지토리 구조 및 실행 방법

```text
multimodal-stock-trader/
├── assets/                                # README 시각화 결과 그래프
│   ├── v2_backtest_comparison.png
│   └── v2_trading_signals.png
├── notebooks/                             # 단계별 Google Colab 실행 노트북
│   ├── 01_data_and_charts.ipynb           # 주가/지표 수집 및 20일 캔들차트 생성
│   ├── 02_news_sentiment.ipynb            # Google News RSS 수집 및 FinBERT 감성분석
│   ├── 03_multimodal_model.ipynb          # v2.0: 시간순 분할 3분류 멀티모달 (과적합 진단)
│   ├── 03_1_multimodal_tuned.ipynb        # v2.1: ResNet 동결 경량화 & 1일 2진 분류
│   ├── 03_2_multimodal_5d_trend.ipynb     # v2.2: 5일 추세 타겟 & Purged Split + Ablation
│   └── 04_backtest_evaluation.ipynb       # 거래비용 반영 실전형 백테스팅 및 시각화
├── .gitignore                             # 대용량 모델(.pth), 원천 데이터, 임시파일 제외
└── README.md
```

* **실행 방법:** 각 노트북 상단의 **`Open in Colab`** 버튼을 클릭한 뒤, `CONFIG["ticker"]`와 `CONFIG["query"]`를 원하는 종목으로 수정하여 `01 → 02 → 03_2 → 04` 순서대로 실행하면 전체 파이프라인을 재현할 수 있습니다. *(Google Drive 없이 테스트하려면 `CONFIG["use_drive"] = False`로 변경)*

---

## Tech Stack
`Python` · `PyTorch` · `Torchvision (ResNet18)` · `HuggingFace Transformers (FinBERT)` · `yfinance` · `mplfinance` · `scikit-learn` · `Google Colab`
