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
