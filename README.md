# 🚁 Autonomous Drone Flight & Obstacle Avoidance AI (UE5 × PyTorch SAC)

> **Unreal Engine 5 기반 물리 시뮬레이션 환경과 Pure-PyTorch 하이브리드 강화학습(Imitation Learning + SAC) 에이전트를 20Hz 비동기 파이프라인으로 결합한 자율비행 드론 제어 프로젝트**

본 저장소는 팀 프로젝트([ASSULT716/drone-ai-simulation](https://github.com/ASSULT716/drone-ai-simulation))에서 포크(Fork)하여 기본 브랜치를 **`feature/ai_model`**로 설정한 개인 포트폴리오 아카이브입니다.  
전체 시스템 중 **AI 에이전트 설계·학습·추론 및 UE5–Python 실시간 통신 모듈(`ai_model/`) 파트를 100% 전담**하여 구현하고, 캡스톤 발표 이후에도 학습 안정성과 제어 성능 고도화를 진행했습니다.

---

## 1. 프로젝트 소개

드론 자율비행 강화학습을 실제 물리 환경과 유사한 3D 시뮬레이터(Unreal Engine 5)에서 학습할 때, 물리 연산과 딥러닝 학습이 강하게 결합되면 프레임 드랍과 통신 병목이 발생합니다. 또한 초기 무작위 탐색 단계에서는 드론의 자세 붕괴와 빈번한 추락으로 인해 유효한 보상 신호를 얻기 어렵습니다.

이를 해결하기 위해 본 프로젝트는 **물리 시뮬레이터(UE5)와 AI 추론·학습 엔진(Python/PyTorch)을 완전히 분리(Decoupled)한 아키텍처**를 설계하고, **오프라인 모방학습(Offline Pre-training)과 온라인 Soft Actor-Critic(SAC) 강화학습을 결합한 2단계 학습 파이프라인**을 구축했습니다.

- **진행 기간:** 2026.03 ~ 2026.06 (캡스톤 디자인) / 이후 단독 파라미터 튜닝 및 아키텍처 고도화
- **개발 환경 및 기술 스택:** `Python`, `PyTorch`, `NumPy`, `python-osc (UDP/OSC)`, `Unreal Engine 5`

---

## 2. 담당 역할 (`ai_model/` 전담)

팀 내에서 시뮬레이션 환경(UE5)을 제외한 **인공지능 제어 및 데이터 통신 파이프라인(`ai_model/`) 전체**를 단독으로 설계·개발했습니다.

- **실시간 비동기 통신 파이프라인 구축:** UE5에서 출력하는 20Hz 바이너리 상태 패킷(`.bin`)을 비동기 Tail-reading 방식으로 파싱하고, UDP/OSC(`Port 7000`)를 통해 8차원 드론 제어 명령을 저지연으로 송신하는 통신 인터페이스 구현
- **하이브리드 학습 에이전트 설계 (IL + SAC):** 프레임워크 블랙박스에 의존하지 않고 **Pure-PyTorch**로 Actor-Critic 네트워크, 리플레이 버퍼, 오프라인 사전학습 및 온라인 SAC 업데이트 루프를 직접 구현
- **보상 설계 및 학습 안정화 트러블슈팅:** 초기 탐색 붕괴(Mode Collapse), 보상 폭주, 정체 상태(Immobile) 반복 등 연속 제어 강화학습의 핵심 병목을 로그(`training_log.csv`) 기반으로 분석하고 해결

---

## 3. `ai_model` 아키텍처 및 핵심 구현

### ① 20Hz Decoupled 실시간 제어 루프
물리 엔진과 딥러닝 연산의 부하를 격리하기 위해 파일 스트림과 경량 소켓 통신을 조합한 비동기 루프를 구성했습니다.

```text
┌─────────────────────────┐   20Hz Binary Stream (59-dim State .bin)   ┌───────────────────────────────┐
│     Unreal Engine 5     │ ─────────────────────────────────────────> │    Python AI Agent (PyTorch)  │
│  (Physics & Obstacles)  │ <───────────────────────────────────────── │  (Offline IL Warm-start + SAC)│
└─────────────────────────┘     UDP/OSC Port 7000 (8-dim Action)       └───────────────────────────────┘
```

- **State Space (59차원):** 드론 위치·선속도·자세(Roll/Pitch/Yaw), 목표 지점 상대 벡터, 주변 장애물 거리/센서 관측값
- **Action Space (8차원):** 드론 비행 및 자세 제어를 위한 연속 제어 벡터 명령

### ② 2단계 하이브리드 강화학습 파이프라인
1. **Offline Imitation Learning Warm-start (`train_offline.py`)**
   - 초기 랜덤 정책으로 인한 즉각적인 추락과 학습 정체를 방지하기 위해, 사전 수집한 전문가 비행 데이터(`.npz`)로 정책 네트워크를 먼저 학습
   - 오프라인 학습 과정에서 분포 외 행동(OOD, Out-of-Distribution)으로 인한 Q-value 과대추정을 억제하기 위해 OOD 페널티(`ood_pen`) 및 Critic 정규화 스케일링 적용
2. **Online Soft Actor-Critic Fine-tuning (`main.py`, `sac_agent.py`)**
   - 사전 학습된 가중치를 초기값으로 불러온 뒤 UE5 실시간 환경에서 온라인 탐색 및 미세 조정(Fine-tuning) 수행
   - 목표 도달에 성공한 궤적의 망각(Catastrophic Forgetting)을 막기 위해 성공 에피소드 전용 리플레이 캐시(`success_buffer.npz`)를 영속화하고, 최고 성능 체크포인트(`sac_best.pt`)를 자동 저장

---

## 4. 주요 트러블슈팅 및 고도화 내역

- **보상 스케일 폭주 및 학습 발산 제어**
  - *문제:* 특정 스텝에서 보상 값이 과도하게 커지거나 Critic 손실이 급등하며 정책이 발산하는 현상 발생
  - *해결:* 스텝당 보상 상한 클리핑(`MAX_STEP_REWARD_CLIP = 60.0`), `updates_per_step = 1` 조절, Critic 정규화 분모 하한(`5.0`) 설정을 통해 그래디언트 변동성을 안정화
- **제자리 정체(Immobile) 및 탐색 붕괴 방지**
  - *문제:* 충돌 페널티를 피하기 위해 드론이 제자리에 멈춰 서거나 특정 행동에 고착(Mode Collapse)되는 현상 확인
  - *해결:* 일정 시간 진전이 없을 경우 에피소드를 강제 초기화하는 정체 감지 로직(`immobile_reset`)과 상태/행동 노이즈 주입, 엔트로피 계수(`alpha`) 튜닝을 적용해 지속적인 목표 탐색 유도
- **실시간 I/O 동기화 안정성 확보**
  - *문제:* UE5와 Python 간 프레임 속도 차이로 패킷 누락 및 지연 누적 발생
  - *해결:* 최신 상태 패킷만 즉시 읽어오는 비동기 Tail-reading 구조와 UDP/OSC 통신 예외 처리를 적용해 20Hz 제어 루프의 실시간성 유지

---

## 5. `ai_model/` 주요 파일 구성

```text
drone-ai-simulation/
├── ai_model/                   # [전담 구현 영역] AI 에이전트 및 UE5 통신 모듈
│   ├── main.py                 # UE5 실시간 연동 온라인 SAC 학습·추론 메인 루프
│   ├── sac_agent.py            # Pure-PyTorch SAC 에이전트, Critic/Actor 업데이트 및 체크포인트 관리
│   ├── networks.py             # Policy(Actor) 및 Twin Q-Network(Critic) 신경망 정의
│   ├── replay_buffer.py        # 경험 리플레이 버퍼 및 성공 에피소드 캐시 관리
│   ├── server_api.py           # UE5 .bin 패킷 비동기 수신 및 UDP/OSC 제어 명령 송신 API
│   ├── train_offline.py        # 오프라인 모방학습(.npz) 사전 학습 스크립트
│   ├── config.py               # 통신 포트, 상태/행동 차원, 하이퍼파라미터 설정
│   └── training_log.csv        # 에피소드별 보상, 손실, 학습 추이 기록 로그
├── ue5_project/                # Unreal Engine 5 드론 물리 및 맵 시뮬레이션 환경
├── data/                       # 시뮬레이션 상태·행동 데이터셋
└── docs/                       # 프로젝트 기획 및 발표 문서
```

---

## 6. 실행 방법 (AI 모듈 기준)

```bash
# 1. 가상환경 활성화 및 패키지 설치
cd ai_model
pip install torch numpy python-osc

# 2. (선택) 오프라인 모방학습 사전 학습 실행
python train_offline.py

# 3. Unreal Engine 5 시뮬레이션 실행 후 온라인 SAC 에이전트 구동
python main.py
```

---

## 7. Attribution & License
- **Original Team Repository:** [ASSULT716/drone-ai-simulation](https://github.com/ASSULT716/drone-ai-simulation)
- **License:** 본 저장소는 [GPL-3.0 License](./LICENSE)를 따릅니다.
