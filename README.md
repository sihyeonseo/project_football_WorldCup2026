# Football Video Analytics (FIFA World Cup 2026)

[![test](https://github.com/sihyeonseo/project_football_WorldCup2026/actions/workflows/test.yml/badge.svg)](https://github.com/sihyeonseo/project_football_WorldCup2026/actions/workflows/test.yml)

축구 중계 영상에서 선수와 공을 추적하고, 어느 팀이 공을 가졌는지 판정합니다.
분데스리가 영상으로 학습한 모델을 처음 보는 월드컵 중계(한국 vs 체코)에 적용하고, **결과가 틀리는 원인을 찾아 고치는 과정**에 집중했습니다.

> [abdullahtarek/football_analysis](https://github.com/abdullahtarek/football_analysis) 튜토리얼에서 출발했습니다.

## 점유 정확도 62.7%는 잘못된 숫자였습니다

예전 README에는 점유 정확도를 62.7%(판정한 구간), 39.2%(전체)로 적었습니다. 다시 검증하니 **채점 코드가 한국과 체코를 뒤바꾼 채 점수를 매기고 있었습니다.** 팀 번호 1, 2가 어느 나라인지 정하지 않고, 두 경우 중 점수가 높은 쪽을 골랐기 때문입니다.

유니폼 색으로 팀을 먼저 고정하고 당시 예측을 다시 채점했습니다.

| YOLO26m, 0~35초 | 예전 채점 | 바로잡은 채점 |
| :--- | :---: | :---: |
| 후처리 전, 전체 1,438프레임 | 37.6% | **25.0%** |
| 후처리 후, 전체 1,438프레임 | 39.2% | **23.7%** |
| 후처리 후, 판정한 899프레임만 | 62.7% | **37.9%** |

후처리 후 값은 재현이 완전히 같지는 않습니다(예전 방식으로 다시 채점하면 39.2%가 아니라 38.8%).

### 틀린 원인 세 가지

![점유 정확도 변화](docs/possession_steps.svg)

| 원인 | 고친 방법 | 전체 정확도 |
| :--- | :--- | :---: |
| 처음 상태 | | 27.1% |
| 화면 끝의 오탐 하나를 기준으로 삼아, 뒤에 나온 진짜 공을 모두 버림 | 연속으로 버려지면 기준을 다시 잡음 | 49.9% |
| 선수가 처음 나온 한 프레임의 색으로 팀을 끝까지 고정 | 여러 프레임의 다수결 | 54.5% |
| 프레임마다 신뢰도 1위 공만 남겨 예비 공이 섞임 | 후보를 모두 남기고, 카메라 이동을 뺀 움직임이 자연스러운 경로 선택 | **61.5%** |

같은 조건을 맞추려고 탐지와 추적을 다시 돌렸기 때문에 처음 상태는 위 표의 25.0%와 조금 다릅니다.

### 아직 풀지 못한 것

- **기존 모델을 넘지 못했습니다.** 같은 구간에서 수정 전 YOLOv5m은 65.2%, 수정 후 64.2%입니다. 공 탐지가 좋아졌다고 점유 판정이 바로 좋아지지는 않았습니다.
- **쉬운 기준선과 차이가 작습니다.** 이 구간에서 계속 "한국"이라고만 답해도 58.3%입니다.
- **0~35초는 오류를 찾는 데 쓴 구간입니다.** 같은 영상의 35초 이후 구간에 정답을 달아 최종 성능을 따로 잴 예정입니다.
- **효과가 없어 채택하지 않은 방법:** 경기장 안팎 구분(변화 없음), 멈춰 있는 공 감점(YOLO26m +0.6%p, YOLOv5m -7.9%p), 세로 거리 보정(YOLO26m -0.9%p, YOLOv5m -2.3%p).

### 직접 확인하기

영상과 GPU 없이, 저장된 예측으로 위 표를 다시 계산합니다.

```bash
pip install numpy pytest
python experiments/eval_possession.py
python -m pytest -q
```

테스트에는 실제로 겪은 오류를 넣었습니다. 첫 오탐이 뒤의 공을 막는 경우, 카메라가 움직이는 경우, 두 팀이 뒤바뀌어도 예전 채점으로는 100점이 나오는 경우입니다.

## 처리 순서

```text
중계 영상
 ├─ 탐지        YOLO26m (1280px): 선수, 골키퍼, 심판, 공
 ├─ 선수 추적   ByteTrack
 ├─ 팀 분류     상반신 색 K-Means → 여러 프레임 다수결
 ├─ 공 경로     공 후보 전체 + 카메라 이동 보정 → 동적 계획법
 ├─ 점유 판정   공에서 70px 안(1280px 폭 기준)의 가장 가까운 선수
 └─ 전술 화면   Homography 2D 투영 (선택)
```

## 다른 실험

### 공 탐지: 모델 × 해상도 (Unseen KOR vs CZE 55장, 811객체, Tesla T4)

학습 데이터([Roboflow `football-players-detection` v1](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc), Train 612 / Valid 38)와 다른 Unseen 경기 영상 55장에서 모델 아키텍처와 추론 해상도 트레이드오프를 측정했습니다. (`experiments/eval_detection_2x2.py`, 노트북 Cell 25)

| 모델 | 학습 해상도 | 추론 해상도 | All `mAP@50` | All `mAP@50:95` | `Ball AP@50` | `Player AP@50` | Model Inf (ms) | Model FPS* | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv5m | 640 | 640 | 0.552 | 0.390 | 0.110 | 0.857 | 12.7 | 78.4 | 0.80 GB |
| YOLOv5m | 640 | 1280 | 0.419 | 0.269 | 0.192 | 0.778 | 45.5 | 22.0 | 2.42 GB |
| YOLO26m | 1280 | 640 | 0.657 | 0.456 | 0.263 | **0.892** | 15.7 | 63.8 | 1.06 GB |
| **YOLO26m (채택)** | **1280** | **1280** | **0.662** | **0.485** | **0.397 (3.6×)** | 0.881 | 66.2 | 15.1 | 3.39 GB |

*\*`Model FPS`는 `model.val()` 기준 GPU 순수 forward 시간의 역수이며, End-to-End 파이프라인 FPS와는 구분됩니다.*

### 공 궤적 이상치 제거 및 결측 복원 비교 (`experiments/eval_ball_restoration.py`)

소형·고속 객체인 공은 IoU 기반 ByteTrack에서 트랙이 쉽게 끊기므로, 공 전용 후처리로 **양방향 선형 보간(오프라인)**과 **단방향 등속도 Kalman Filter(온라인)**를 모두 구현(`trackers/tracker.py`)하고 8프레임 인공 가림(Masked Occlusion) 평가를 구성했습니다.

- **핵심 구분**: 선형 보간은 결측 전·후의 미래 프레임까지 참조하는 **오프라인(Non-causal)** 방식이고, 표준 Kalman Filter는 과거 상태만으로 외삽하는 **온라인(Causal)** 방식입니다.
- `clip_0127_0131.mp4` 기준 사전 측정 참고치: Raw 결측 `14.6%` / 급점프 `26회` → 이상치 필터 + 선형 보간 적용 시 8-frame 가림 `MAE 15.91px` (`RMSE 33.60px`) vs 등속도 Kalman `MAE 54.41px` (`RMSE 67.83px`). *(동일 환경 재현은 `python experiments/eval_ball_restoration.py --stub <path>`로 실행 가능)*

### 원근 왜곡 실증 및 2D 전술 피치 투영 (`tactical_view/homography.py`, 노트북 Cell 28–31)

- `08fd33_4.mp4`(750프레임)에서 정적 6점 FIFA 경기장 Homography 기준 `70px` vs `2.5m` 점유 판정을 비교한 결과 **일치율 `81.5%`(611/750)** — `18.5%`(139프레임)에서 카메라 원근 왜곡으로 인한 판정 차이가 발생함을 확인했습니다.
- Roboflow 32-키포인트 모델(`football-field-detection-f07vi/14`)을 연동한 `ViewTransformer` 프로토타입을 구현했으며, 멀티컷 월드컵 하이라이트에서의 도메인 갭(기본 `conf=0.5` 검출 실패)을 확인해 향후 키포인트 Fine-tuning 과제로 정리했습니다.

---

## 실행

```bash
pip install -r requirements.txt
python main.py --input input_videos/clip.mp4 --output output_videos/out.avi --model models/best.pt --no-stub
```

모델 가중치와 중계 영상은 저장소에 없습니다. Roboflow 키포인트 모듈을 쓰려면 환경 변수 `ROBOFLOW_API_KEY`가 필요합니다.

## 폴더

```text
main.py                     전체 실행
possession/                 공 경로, 팀 다수결, 점유 판정, 채점 (GPU 없이 테스트 가능)
trackers/                   탐지, 추적, 예전 공 복원 방식(선형 보간, Kalman)
team_assigner/              유니폼 색 추출과 K-Means
camera_movement_estimator/  화면 이동량 계산
tactical_view/              Homography
experiments/                평가 스크립트와 정답, 저장된 예측
tests/                      자동 테스트
```

`project_football_WorldCup2026.ipynb`는 당시 실험 기록이라 예전 채점 결과(62.7%, 39.2%)가 그대로 남아 있습니다. 점유 정확도는 이 README의 값을 기준으로 봐 주세요.
