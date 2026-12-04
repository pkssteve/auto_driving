# 가상 현실 세계에서의 자율주행차 구현

프로젝트의 첫 목표는 시뮬레이터에서 주간·건조 노면의 차선 주행, 앞차 정지 대응,
정지선 준수, 보행자 횡단 대응과 장애물 앞 정지를 재현하는 것입니다. 모델의
현행 3D 카메라 정책은 외부 카메라에서 재구성한 의미 격자와 차량 상태를
받아 조향·엑셀·마찰 브레이크를 요청합니다. 시뮬레이터는 엑셀 해제 시의
회생제동을 적용하고 측정 감속량을 상태로 제공합니다.

CARLA의 3D 월드, 차량 물리, 조작 적용과 수동 주행 기록은 환경 저장소가
관리합니다. 모델 저장소는 환경에서 받은 관측을 재구성하고, 정책의 조작을
환경에 돌려주며, 학습 보상과 모방학습을 정의합니다. CARLA 기능은
`uv pip install -e '.[carla]'`로 설치하며 검증에 사용한 환경 버전이 함께 설치됩니다.
[3D 환경 및 차량 시뮬레이션](https://github.com/pkssteve/3d_world_for_driving)

## 폴더와 실행 진입점

| 위치 | 역할 |
| --- | --- |
| `avlab.cpu` | MetaDrive 상태 기반 PPO 학습과 미학습 시드 평가 |
| `avlab.carla_lab` | CARLA 시나리오 주행, 교사 데이터 수집, 카메라 모방학습과 PPO |
| `scripts/gpu-bootstrap.sh` | CARLA 0.9.15와 LEAD v1.5.1 설치, GPU 및 체크포인트 확인 |
| `scripts/run-lead.sh` | Bench2Drive 단일 경로 실행 및 평가 JSON·영상 저장 |
| `scripts/run-camera.sh` | 전용 CARLA 서버 시작, RGB 정책 학습·평가, 서버 정리 |
| `scripts/runpod-pilot.sh` | Runpod 네트워크 볼륨에 전송 확인용 파일과 GPU 파일럿 결과 저장 |
| `scripts/camera-experiment.sh` | 단일 카메라 모방학습과 PPO 적용 전후의 폐루프 비교 |
| `avlab/camera_rig.py` | 환경 패키지에서 가져오는 공용 카메라 설정 |
| `scripts/camera-world-experiment.sh` | RGB에서 3D 점유 격자를 재구성하는 정책 학습 및 평가 |
| `runs/` | 모델, 실행 로그, 에피소드별 JSON 및 영상 |

## 최근 실험

[12° 저태양 횡단과 차선 인코더 검증 결과](docs/experiments/2026-12-03-crossing-and-lane.md)

[새벽 제동·조향 실험 1 결과](docs/experiments/2026-12-03-overnight-crossing-transfer.md)

[새벽 시간 보정·PPO·카메라 누락 실험 2 결과](docs/experiments/2026-12-03-overnight-crossing-gate.md)

## CPU에서 반복 실행

Python 3.11과 uv를 사용합니다. 다음 설치는 Linux CPU 환경을 기준으로 합니다.

```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
uv pip install -e '.[metadrive]'
python -m avlab.cpu train --blocks 1 --traffic 0 --steps 76800 --output runs/easy
python -m avlab.cpu eval --policy ppo --model runs/easy/ppo.zip \
  --blocks 1 --traffic 0 --seed 3000 --episodes 20 --output runs/easy-eval.json
python -m avlab.cpu train --resume runs/easy/ppo.zip --blocks 3 --traffic 0.12 \
  --steps 76800 --output runs/traffic
python -m avlab.cpu eval --policy ppo --model runs/traffic/ppo.zip \
  --seed 2000 --episodes 20 --output runs/traffic-eval.json
```

`--policy idm`과 `--policy random`으로 같은 시드를 평가할 수 있습니다.
PPO 학습에는 1000번대 경로 시드를 사용합니다. 모델 재개 시 기존 체크포인트의
가중치와 옵티마이저를 불러오고 새 에피소드에서 이어갑니다.

## CARLA와 LEAD를 GPU에서 실행

Linux x86_64, CUDA 12.8과 NVIDIA Vulkan을 지원하는 드라이버, 런타임과 실험
데이터를 합쳐 여유 저장 공간 65GB 이상을 시작점으로 잡습니다. 호스트에
`vulkaninfo`, `uv`, `ffmpeg`, `git`, `curl`이 필요합니다. 컨테이너를 쓴다면
그래픽 드라이버 기능을 노출하고 Unreal 서버를 일반 사용자로 실행합니다.

```bash
scripts/gpu-bootstrap.sh
scripts/run-lead.sh
```

기본 경로는 Town12의 `23687.xml`입니다. 결과 폴더의
`evaluation/checkpoint_endpoint.json`과 MP4, `manifest.txt`를 확인합니다.
CARLA가 RPC에 응답하기까지 기다리는 시간은 `AV_CARLA_START_TIMEOUT`으로
초 단위로 설정합니다. `run-lead.sh`는 로컬 포트가 열린 뒤 새 CARLA
클라이언트로 응답을 확인하며, Bench2Drive는 IPv4 루프백을 사용합니다.
시작 오류는 `carla.log`, Unreal이 생성한 경우
`carla-engine.log`에 기록됩니다.
한 경로는 연결·추론 재현용입니다. Bench2Drive 정식 비교는 공식 전체 경로와
집계 절차를 사용합니다.
[LEAD 평가 문서](https://github.com/kesai-labs/lead/blob/main/docs/eval.md)
[Bench2Drive 평가](https://github.com/Thinklab-SJTU/Bench2Drive#eval-tools)

자체 정책만 실험할 때는 CARLA와 카메라 학습 환경만 설치합니다.
`run-camera.sh`가 전용 서버를 띄우고 실험 종료 시 함께 정리합니다.

```bash
AV_GPU_WORKLOAD=camera scripts/gpu-bootstrap.sh
scripts/run-camera.sh runs/camera-full
```

전용 CARLA 서버가 이미 실행 중이면 아래 명령으로 한 경로의 RGB 수집을
확인한 뒤 학습과 평가를 실행할 수 있습니다. 학습 및 평가 중 하나의
클라이언트만 동기 시뮬레이션을 진행합니다.

```bash
.runtime/lab-venv/bin/python -m avlab.carla_lab eval --scenario lane \
  --episodes 1 --video --output runs/carla-rgb-smoke
scripts/camera-experiment.sh
```

카메라 학습은 Town04의 서로 다른 경로 시드에서 수집·검증합니다. 비교는
Town05의 다섯 시나리오에서 정책별 동일 시드로 수행합니다. 주행 성공률, 충돌,
정지선 위반, 이탈, 타임아웃과 추론 시간을 기록합니다. 초기 정지선은 지도에
정의한 목표 위치입니다. 보행자 및 장애물은 시뮬레이터 액터로 생성합니다.
상태 기반 교사가 사용한 객체 위치 정답은 카메라 정책 입력에 들어가지 않습니다.

기존 모델의 Town05 차선 주행만 재평가하려면 체크포인트 경로를 지정합니다.
`AV_CAMERA_CHECKPOINTS`에는 `bc/camera.pt`와 `ppo/ppo.zip`이 있는 실험
디렉터리를 지정합니다. 다음 명령은 같은 시드에서 모방학습, PPO, 교사 정책을
비교하며 카메라 정책의 시드별 MP4를 저장합니다.

```bash
AV_CAMERA_CHECKPOINTS="$PWD/runs/camera-full/experiment" \
  AV_EVAL_SCENARIOS=lane AV_TEST_EPISODES=3 AV_RECORD_EVAL=1 AV_EVAL_TEACHER=1 \
  scripts/run-camera.sh runs/camera-lane-retest
```

## 주변 카메라로 재구성한 3D 공간에서 주행

`model-y-2025`는 앞유리 상단 두 화각, 전면 범퍼, 좌우 펜더, 좌우 B필러,
후방, 실내의 총 9개 카메라를 장착합니다. 2025년형 Model Y 주니퍼의 공개
장착 구역과 방향을 CARLA의 Tesla Model 3 메시 위에 옮겼습니다. 상대 위치와
화각은 시뮬레이션 설정값입니다. 외부 수평 화각은 앞유리 주 카메라 75°와
광각 120°, 범퍼 135°, 좌우 펜더 115°, 좌우 B필러 120°, 후방 130°로
설정했습니다. 실내 영상은 확인용으로 표시합니다.
[2025년형 카메라 배치](https://mimijp.com/tesla-model-y-camera-location-cleaning/) · [Tesla Model Y 설명서](https://www.tesla.com/ownersmanual/modely/en_pr/GUID-682FF4A7-D083-4C95-925A-5EE3752F4865.html)

CARLA가 차량과 도로를 20Hz로 시뮬레이션합니다. 외부 카메라 8개의 같은 틱에서 찍은
RGB로 깊이를 추정한 뒤 각 카메라의 위치와 화각을 사용해 차량 좌표계의
54×36×5m 공간에 투영합니다. 격자는 높이 10개 층을 유지하고, 표면이 관측된
셀, 광선에서 비어 있음을 샘플링한 셀, 미관측 셀을 구분합니다. 정책은 이
높이별 격자와 경로·속도 입력을 받아 조향과 목표 속도를 계산합니다. 그 제어를
CARLA 차량에 적용합니다. 파일럿은 카메라와 정책을 4Hz로 갱신하고, 그 사이에는
직전 명령을 유지합니다. CARLA 깊이 센서는 학습 데이터 수집 때만 외부 RGB
카메라와 같은 위치에서 작동합니다.

```bash
AV_GPU_WORKLOAD=camera scripts/gpu-bootstrap.sh
AV_CAMERA_WORLD=1 scripts/run-camera.sh runs/camera-world
```

수집 및 검증 시드는 Town04에서 분리하고, Town05에서 차선 주행, 앞차 정지,
정지선, 보행자, 장애물 대응을 평가합니다. `AV_CAMERA_BASELINE`에 기존
단일 카메라 체크포인트를 지정하면 기존 정책도 같은 평가 시드에서 실행합니다.
`world/world-policy.pt`에 깊이 모델과 조향·속도 정책을 함께 저장합니다.
학습과 평가에는 대상 지도로 각각 시작하는 별도 CARLA 서버를 사용합니다.
`AV_WORLD_CHECKPOINT`에 이 파일을 지정하면 새 서버에서 평가를 바로 실행합니다.
평가 영상에는 카메라 영상, 3D 격자의 탑뷰, 차량 뒤·위 시점의 3인칭 뷰가
나란히 표시됩니다. 두 뷰는 같은 격자를 서로 다른 각도에서 그립니다.
`eval --mode world --video --world-view overhead` 또는 `--world-view third-person`으로
한 뷰를 고를 수 있습니다. `world.npy`에 첫 프레임의 3D 셀 값을 저장하며,
`world-frame.json`에 좌표계, 복셀 크기, 동기화한 프레임 번호가 기록됩니다.

차선 추종을 따로 검증할 때는 `eval --mode world`에 `--world-steering route`를
추가합니다. 전체 실험 실행 명령에는 `AV_WORLD_STEERING=route`를 추가합니다. 이 모드는
현재 차량 자세와 지도 경로로 물리 틱마다 조향을 갱신합니다. 목표 속도는 계속
RGB에서 재구성한 3D 격자와 경로·속도 입력으로 계산하며 카메라 틱 사이에는
직전 속도 목표를 유지합니다. `learned`는 기존 조향·속도 모델을 사용합니다.

CARLA 서버 없이 수집 기록을 진단하려면 다음을 실행합니다. 정답 깊이와
추정 깊이를 같은 격자에 투영해 비교하고, 동일 정책에서 입력만 바꿨을 때의
조향·목표 속도 오차를 기록합니다. 정답 격자 입력은 기존 정책의 학습 입력과
분포가 달라 이 비교는 기록 재생 진단에 해당합니다.

```bash
.runtime/lab-venv/bin/python -m avlab.carla_lab diagnose-world \
  --dataset runs/camera-world/experiment/dataset/validation \
  --world-model runs/camera-world/experiment/world/world-policy.pt \
  --output runs/camera-world/diagnostics.json
```

기존 체크포인트에서 근거리 깊이와 제동을 미세 조정할 때는 `train-world`에
`--initialize-braking-from`으로 원본 체크포인트를 지정합니다. 깊이 학습에서
15m 미만 표면의 오차에 가중치를 주고, 새 격자의 속도 학습에서 저속 목표를
초과하는 오류에 가중치를 더합니다. 이 체크포인트는 지도에 정의된 정지선에
접근할 때 물리 틱마다 속도 상한도 적용합니다. 기존 체크포인트는 기존 제어를
사용합니다. 재생 진단의 제동 누락은 교사 목표가 1m/s 이하인 프레임에서
정책이 2m/s를 초과하는 경우입니다. 교사 목표가 4.5m/s 이상인 프레임에서
정책이 2m/s 이하이면 불필요한 제동으로 집계합니다.
접근 과속은 교사 목표가 3m/s 이하일 때 정책이 그 목표보다 1m/s 넘게
빠른 속도를 요청한 경우입니다.

전방 위험 감속 모형은 `.runtime/lab-venv/bin/python -m avlab.hazard`로
학습합니다. 앞유리와 범퍼의 전방 RGB 세 장에서 교사 속도 명령을 역산한
정지 완충 구간 위의 여유 거리를 예측합니다. 이 학습 목표는 센서의 실제
물체 거리와 구분되며, 교사 속도 상한 때문에 18m에서 잘립니다. 결과
`hazard.pt`를 `eval --mode world --hazard-model` 또는 전체 실험의
`AV_WORLD_HAZARD_MODEL`에 지정하면, 기존 3D 정책 속도에 감속 상한을 적용합니다.
`hazard-calibrated.pt`는 학습 기록에서 감속 구간의 거리 과대 추정 오차와
4Hz 카메라의 한 틱 지연을 반영해, 거리가 짧게 추정되는 구간의 여유를 더
크게 잡습니다. 두 체크포인트는 각각 선택해 평가할 수 있습니다.

Runpod에서는 `AV_CAMERA_WORLD=1 scripts/runpod-pilot.sh camera /workspace`를
실행합니다. 원본 학습 데이터는 볼륨의 `avlab-datasets/`에, 평가와 모델은
`avlab-runs/`에 저장합니다.

## 엑셀 해제와 회생제동

`--longitudinal-control one-pedal`은 기존 `[조향, 목표 속도]` 정책을 사용합니다.
엑셀 명령이 0이 되면 회생제동이 시작됩니다. 요구 제동량 중 회생제동이 감당할
수 있는 부분을 먼저 쓰고, 초과분을 마찰 브레이크로 채웁니다. 낮은 속도에서는
회생제동이 점차 약해집니다. 회생제동은 차량 질량에 비례하는 진행 반대 방향의
힘으로 적용하고, 마찰 브레이크는 CARLA의 `brake` 채널로 적용합니다. 두 효과가
같은 물리 틱의 실제 감속에 반영됩니다. 회생제동 감속량은 시뮬레이션 설정값이며
배터리 충전량이나 실차의 제동 토크를 계산하지 않습니다.

`collect --longitudinal-control one-pedal`은 기존 `action.npy`의 목표 속도
라벨과 함께 `actuation.npy`를 저장합니다. `report.json`의 `actuation_fields`에
조향, 엑셀, 마찰 브레이크, 회생제동 감속 기여분(m/s²), 주차 브레이크 열 순서가 기록됩니다.
전체 3D 실험에서는 `AV_LONGITUDINAL_CONTROL=one-pedal`을 지정합니다.

`train-ppo --longitudinal-control pedals`는 상태 기반 PPO가 `[조향, 엑셀,
마찰 브레이크]`를 직접 출력하는 모드입니다. 브레이크 요청이 들어오면 엑셀을
해제하고 회생제동을 합칩니다. 엑셀과 브레이크가 모두 0이면 회생제동만 걸립니다.
이 방식으로 학습한 체크포인트는 `eval --mode state --longitudinal-control pedals`로
시험합니다. 초기 실험 재현에는 기본값 `legacy`를 사용합니다.

직접 페달 정책은 `--teacher-episodes`로 교사 주행을 먼저 학습할 수 있습니다.
`--scenario mixed`에서는 시나리오별로 지정한 수만큼 주행을 수집합니다. 교사 학습
직후 `imitation.zip`을 저장하고 PPO 추가 학습이 끝나면 `ppo.zip`을 저장합니다.
두 파일을 같은 평가 시드에서 비교할 수 있습니다. `eval`은 회생제동만 사용한 틱과
마찰 브레이크를 함께 사용한 틱을 구분할 수 있도록 두 제동의 사용 횟수와 병행 횟수를
기록합니다. 직접 페달 모드에서는 두 페달을 동시에 요청한 횟수도 기록합니다.

## 카메라 의미 정보로 재구성한 3D 공간에서 주행

`semantic-world` 모드는 Model Y 배치를 근사한 외부 카메라 8대의 RGB로
픽셀별 깊이와 클래스를 추정합니다. 차량 좌표계의 3D 격자에는 표면·빈 공간·
미관측 영역과 도로, 차선 표시, 반대 방향 차로 사이의 중앙선, 차량, 보행자,
장애물, 기타 표면의 클래스별 추정값이 들어갑니다. 같은 격자에서 탑뷰와
3인칭 뷰를 만들 수 있습니다. 정책 입력은 이 3D 격자들과 차량 속도입니다.
정책은 조향·엑셀·마찰 브레이크를 출력하고, 회생제동은 CARLA 차량 제어에
적용됩니다.

학습용 CARLA 수집은 `collect --depth-supervision --semantic-supervision
--longitudinal-control pedals`를 사용합니다. RGB, 깊이, 분류 카메라의
동일 프레임을 저장하고, OpenDRIVE에서 반대 방향 차로가 붙어 있는 경계를
확인해 중앙선 라벨을 분리합니다. 기존 깊이 녹화에는 별도 SciPy 의존성이
있는 `scripts/label-world-replay.py`로 재생 상태와 녹화가 맞는 프레임의
도로 및 객체 근사 라벨을 만들 수 있습니다. `scripts/collect-centerline-views.py`
는 양방향 도로에서 한 카메라의 라벨을 추가 수집하고 학습과 검증을 도로별로
나눕니다.

```sh
python -m avlab.carla_lab train-semantic-world \
  --train DATA/TRAIN --validation DATA/VALIDATION --depth-model runs/world-braking-retest/world-policy.pt \
  --output runs/semantic-world/model

python -m avlab.carla_lab eval --mode semantic-world --longitudinal-control pedals \
  --semantic-model runs/semantic-world/model/semantic-pedals.pt --scenario obstacle \
  --episodes 1 --camera-every 5 --video --output runs/semantic-world/obstacle
```

보조 인식 데이터는 `--label-train`과 `--label-validation`에 지정할 수
있습니다. 보조 데이터는 분류 학습에만 사용됩니다. 분류·깊이 정답과 지도 및
객체 위치는 학습과 평가 지표 계산에 사용하며, 주행 시 3D 관측을 만드는
센서 입력은 RGB입니다. `--video`는 카메라 영상, 클래스별 탑뷰 및 3인칭
뷰를 저장합니다.

`scripts/refine-semantic-world.py`는 분류기를 고정하고 RGB, 기존 깊이,
클래스 확률로 깊이 보정값을 학습합니다. 새 3D 격자에서 기존 페달 정책을
보정하며, 엑셀과 마찰 브레이크를 서로 배타적으로 출력합니다. 중립 구간에는
두 페달을 떼어 회생제동을 사용합니다. 새 체크포인트도
`eval --mode semantic-world --longitudinal-control pedals`로 실행합니다.

`scripts/benchmark-semantic-braking.py`는 정차 차량이 앞에 있는 장면을
찍은 뒤 같은 8개 카메라 관측으로 정책별 제동 반응을 비교합니다. 물리
시뮬레이션 중 차량 속도가 갱신되며 시각 관측은 첫 장면으로 고정합니다.
같은 시드에서 회생제동과 최대 제동을 대조군으로 사용합니다.

`scripts/benchmark-dynamic-semantic.py`는 달리던 앞차가 감속하거나
보행자가 횡단을 시작하면 외부 카메라 영상을 주기적으로 갱신합니다.
정해진 접근 단계 이후 3D 격자와 차량 속도로 정책을 실행하고, 틱별
객체 이동과 제동 명령을 기록합니다. `--references`는 센서 렌더링 없이
속도 유지·최대 제동의 물리 대조군을 실행합니다.
`--scenario obstacle --obstacle-seed 4400`은 정지 차단물에 접근하는
시험을 실행합니다. 차단물과 차량 사이의 거리 및 정지 유지 시간을 기록합니다.

```sh
PYTHONPATH=. python scripts/benchmark-dynamic-semantic.py --port 2000 --video \
  --model baseline runs/semantic-world-pilot/models/semantic-pedals-augmented.pt \
  --model corridor runs/semantic-braking-followup/models/depth-refined-corridor.pt \
  --output runs/semantic-dynamic-check
```

`scripts/train-pedestrian-motion.py`는 정렬된 RGB·깊이 녹화와 보행자
라벨을 사용해 같은 페달 정책의 시간 관측을 학습합니다. 추론에서는
연속 카메라 관측의 보행자 3D 격자를 비교합니다. 두 영상 사이의 종방향
이동은 차량 속도와 영상 타임스탬프로 근사합니다.
`benchmark-dynamic-semantic.py --pedestrian-conflict`는 보행자가
차로 안에서 잠시 멈추는 상황이고, `--pedestrian-seed`는 반복 지정할
수 있습니다. `--capture-only-rendering`은 노출 틱과 직전 두 틱에서
렌더링하며, 설정 전환에서 진행한 틱도 검사해 제어 틱으로 셉니다.

`scripts/train-pedestrian-hold.py`는 최근 브레이크 요청까지 입력에
포함하는 체크포인트를 만듭니다. 녹화로부터 접근·정지 유지·재출발
단계를 만들고, 정지 속도 및 앞쪽 격자 거리도 변형해 학습합니다.
`--pedestrian-conflict --pedestrian-release-delay 0.8`로 차로 안에서
잠시 멈춘 뒤 횡단을 마치는 보행자를 시험할 수 있습니다.
`--start-stopped`는 접근을 분리해 이미 멈춘 차량의 대기와 재출발을
검사합니다. 최근 제동을 입력으로 받는 정책에는 이 경우 준비 과정에서
실제로 적용한 브레이크를 첫 관측과 함께 전달합니다.

보행자 검증에서 인식과 페달 출력을 분리해 비교하려면 같은 체크포인트에
세 가지 입력을 넣습니다. 평상시 RGB 추론과 전방 주 카메라의 보행자
라벨만 교체한 입력, 해당 픽셀의 깊이도 교체한 입력을 비교합니다.
세 조건에서 차의 속도, 제동 이력, RGB에서 재구성한 기본 지형을 공유합니다.
CARLA 라벨과 깊이는 이 비교에서만 사용합니다.

```sh
PYTHONPATH=. python scripts/capture-pedestrian-diagnostic.py --port 2000 \
  --seeds 37310 37314 --output runs/semantic-pedestrian-perception-diagnostic/capture

PYTHONPATH=. python scripts/analyze-pedestrian-diagnostic.py \
  --checkpoint runs/semantic-pedestrian-hold-pilot/model/hold-pedals.pt \
  --capture runs/semantic-pedestrian-perception-diagnostic/capture \
  --output runs/semantic-pedestrian-perception-diagnostic
```

보행자 인식과 제동 정책을 다시 학습할 때는 `--front-training`으로 별도
경로의 세 가지 센서 데이터를 수집합니다. 추가 인식층은 3D 격자에
투영하기 전 2×2 RGB 픽셀을 함께 보고 보행자 점수와 깊이를 추정합니다.
`train-pedestrian-refit.py`는 이 인식을 사용해 기존 페달 정책의 마지막
층을 접근·차로 점유·이탈·일반 주행 예시로 학습합니다. 추론 입력은
외부 RGB 8대의 재구성, 속도와 최근 제동입니다.
`--first-observation`은 이전 카메라 관측이 없는 경우를 훈련과
체크포인트 선택에 포함합니다. `--train`과 `--validation`에는 각각
RGB, 깊이, 의미 라벨, 속도가 정렬된 별도 녹화 디렉터리를 지정합니다.
`--front-training --distance-training`은 12~16m 접근 자세의 전방
라벨을 추가로 수집합니다. 기존 인식 체크포인트는 `--distance-finetune`으로
이어 학습할 수 있고, `--native-validation-seed`는 반복 지정할 수 있습니다.
정책의 `--distance-curriculum`은 원거리 접근과 정지 후 가속 예시를
강조합니다. `--staged-train`에는 별도로 보관한 8카메라 진단 캡처를
추가할 수 있습니다. 이때 해당 경로는 최종 주행 평가에서 제외합니다.
`--routine-anchor`는 보행자가 없는 녹화에서 이전 체크포인트가 요청한
페달과 조향을 학습 목표로 사용합니다.
`--preserve-routine --routine-anchor <checkpoint>`는 보행자가 없는 전체
녹화를 원래 관측 순서로 재생하면서 최종 페달 출력 두 줄만 다시 학습합니다.
이전 모델에 없던 제동과 이전 모델이 요청한 제동의 누락을 세고, 보행자
접근·정지 유지·이탈 검증을 함께 사용해 체크포인트를 선택합니다.
`--routine-hard-capture`에는 이 학습에서 사용할 빈 차로 오류 기록을
추가할 수 있습니다. `train-pedestrian-appearance.py --focus-corridor`는
같은 기록에서 차량 앞쪽 3D 공간으로 투영된 오인식 픽셀을 우선 학습합니다.
학습된 분류 가중치를 체크포인트에 저장하며, 추론에서는 기존 3D 재구성과
페달 모델을 호출합니다.

`--entry-labels <manifest.json>`에는 진입을 놓친 녹화와 RGB에서 표시한
보행자 픽셀을 지정할 수 있습니다. `capture`는 매니페스트 기준 상대 경로이고,
`annotations`의 각 항목은 `exposure`, `view`, `foreground_xy`를 담습니다.
노출과 외부 카메라 번호는 0부터 세며, 픽셀은 원본 RGB의 `[x, y]` 좌표입니다.
`--entry-residual`은 기존 분류층을 고정한 상태에서 보정층을 학습합니다.
`--empty-capture`를 반복 지정해 빈 차로 오인식도 확인할 수 있습니다.

동일한 카메라 녹화에서 `replay-semantic-pedals.py --camera-stride 2`를
지정하면 두 번의 노출 중 한 번만 모델에 전달합니다. 속도 입력과 제어 틱은
원본을 따릅니다. 주행 중 카메라 주기는 `benchmark-dynamic-semantic.py
--camera-every`에서 0.05초 제어 틱 단위로 지정합니다.

`replay-semantic-pedals.py --brightness -6 --contrast 0.95`는 동일한
RGB 녹화에 8비트 밝기 오프셋과 중간 밝기 기준 대비 배율을 적용합니다.
이때 속도 입력과 관측 시각은 원본을 따릅니다. CARLA에서 조명 변화에
따라 차량이 어떻게 움직이는지 평가하려면 `benchmark-dynamic-semantic.py
--sun-altitude 18`로 태양 고도를 도 단위로 지정합니다.

조향 실험은 전방 메인 카메라와 범퍼 카메라를 차량 좌표계의 3D 노면에
투영합니다. `train-camera-lane-steering.py`는 투영을 옆으로 이동하고
회전시켜 차로 복귀 자세를 생성한 뒤 CARLA 경로의 전방 목표각으로 학습합니다.
양쪽 차선 표시를 추적하는 체크포인트는 노면의 밝은 선과 이전 관측을
이용해 8m 전방의 차로 중앙 방향을 추정합니다. 두 방식은 현재 체크포인트의
카메라 기반 엑셀과 마찰 브레이크 요청을 사용합니다.

`camera-lane-boundaries-v2`는 차량 위치까지 투영했을 때 차량 좌우에
경계가 하나씩 있는 쌍을 사용합니다. 차로 안에서 옆 차로의 표시가 더
선명한 경우에도 현재 차로를 추적하기 위한 조건입니다. 체크포인트의
`lane_steering` 값으로 이 방식을 선택합니다.

`benchmark-dynamic-semantic.py --steering route`는 비교 시험에서만
CARLA 지도 조향으로 차량을 움직입니다. `--save-cameras`의 `nav`에는
속도와 지도 목표각이 저장되므로 같은 RGB에서 조향 계산값을 비교할 수
있습니다. 카메라 조향 체크포인트는 이 지도 각도를 추론에 사용하지 않습니다.

`benchmark-dynamic-semantic.py --scenario lane --lane-start-offset -0.70
--lane-start-heading -4`는 첫 카메라 관측 직전에 차량을 차로 중심에서
왼쪽으로 0.70m, 차로 방향에서 왼쪽으로 4° 벗어나게 배치합니다.
양수는 오른쪽입니다. 자세 변경 뒤 세 틱을 진행하고 첫 조향용 카메라 관측의
장착 위치와 방향을 검증합니다. 보고서에는 카메라 자세 오차, 실제 시작
자세, 최대 횡오차, 복귀 시간이 기록됩니다. 속도 1m/s 이상에서 차로 중앙
좌우 0.30m 안을 0.50초 이상
유지한 첫 구간의 시작 시각을 복귀 시간으로 집계합니다.

### 재구성 3D 입력으로 기본 주행 정책 강화학습

`train-semantic-ppo.py`는 기존 의미·깊이 모델과 3D 인코더를 고정하고,
한 정책이 조향·엑셀·마찰 브레이크를 함께 출력하도록 PPO로 조정합니다.
입력에는 차량 속도와 좌우 앞바퀴의 실제 조향각 평균이 들어갑니다.
CARLA에서 각도를 도 단위로 매 제어 틱에 읽고 정책에서는 45°로 나눕니다.
정책에는 직전 물리 틱에서 시뮬레이터가 실제로 적용한 회생제동력의
질량당 크기가 m/s² 단위로 함께 들어갑니다. 회생제동력은 현재 차량 물리의
최대 감속도 0.8m/s²로 나눠 입력하며, 마찰 브레이크의 감속과 별도로 기록합니다.
지도상의 횡오차와 이동 거리는 학습 보상 및 평가에 사용합니다.
차선 복귀 학습은 각 경로 시드에서 왼쪽과 오른쪽 시작을 차례대로 수행합니다.
`--center-progress-reward`는 중앙에 가까워진 거리에 보상을 추가합니다.
`--slow-penalty`는 1m/s 미만에서 속도에 따라 감점합니다.
`--aligned-center-reward`는 중앙 부근에서 차로와 방향을 맞춰 움직일 때
보상하고, `--center-heading-penalty`는 중앙에 가까울수록 방향 오차에
대한 감점을 높입니다.

이전 실행의 `ppo.pt`를 `--checkpoint`, 같은 실행의 `ppo-optimizer.zip`을
`--resume-optimizer`에 지정하면 정책, 가치 모델과 옵티마이저를 함께
복원합니다. `--steps`는 이번에 추가로 수집할 물리 틱 수입니다.

```bash
PYTHONPATH=. python scripts/train-semantic-ppo.py --port 2000 \
  --checkpoint runs/lane-recovery/model/camera-ego-lane-pedals.pt \
  --route-seed 37510 --steps 1024 --output runs/semantic-ppo-train
PYTHONPATH=. python scripts/benchmark-dynamic-semantic.py --port 2000 \
  --scenario lane --lane-seed 37512 --lane-start-offset .70 --lane-start-heading 4 \
  --camera-every 14 --event-ticks 106 --capture-only-rendering --video --save-cameras \
  --model ppo runs/semantic-ppo-train/ppo.pt --output runs/semantic-ppo-eval
```

`ppo.pt`는 기존 의미 공간 평가 및 동적 벤치마크에서 읽을 수 있습니다.
`--save-cameras`로 저장한 기록에는 각 제어 틱 직전의 실제 앞바퀴 각도와
회생제동량이 포함됩니다. 이 관측을 사용하는 모델의 명령을 재현할 때는
두 값이 포함된 녹화로 `replay-semantic-pedals.py`를 실행합니다.
차로 복귀 벤치마크에는 중앙 0.30m 안에서 1m/s 이상으로 움직인 최장
연속 시간도 기록됩니다.

### 촘촘한 노면 관측으로 차로 복귀 학습

기본 주행 전문가의 3D 복셀과 조향각 입력에 전방 메인·범퍼 카메라에서
투영한 노면 정보를 추가합니다. `capture-road-recovery.py`는 같은 차로의
중앙과 좌우로 치우친 위치에서 RGB를 수집하고, 지도 목표 방향을 학습용
정답으로 기록합니다. 수집 데이터는 도로 단위로 학습과 검증을 나눕니다.
`train-road-recovery.py`는 기존 노면 인코더를 고정하고, 학습 도로로
마지막 조향 가중치를 보정한 뒤 검증 도로의 오차로 후보를 선택합니다.

```bash
PYTHONPATH=. python scripts/capture-road-recovery.py --port 2000 \
  --exclude-road 6 --exclude-road 45 --output runs/road-recovery-poses
PYTHONPATH=. python scripts/train-road-recovery.py \
  --checkpoint runs/semantic-road-expert-steering/training/ppo.pt \
  --camera-init runs/semantic-lanes/model/camera-lane-pedals.pt \
  --poses runs/road-recovery-poses --output runs/road-recovery-model
```

`road-recovery.pt`의 하나의 정책 헤드는 3D 공간, 노면과 앞바퀴 각도에서
조향·엑셀·브레이크를 계산합니다. 이 체크포인트는 동적 벤치마크나
`train-semantic-ppo.py --checkpoint`의 입력으로 사용할 수 있습니다.

### 차선 자세를 입력으로 사용하는 PPO 조향

`train-lane-ppo.py`는 전방 영상에서 얻은 차로 위치·방향, 차량 속도,
앞바퀴 각도, 회생제동을 입력으로 쓰는 조향 정책을 학습합니다. 먼저
여러 차선 곡률, 조향 응답과 카메라 갱신 주기를 가정한 빠른 동역학에서
반복하고, 내보낸 체크포인트를 CARLA에서 폐루프로 평가합니다. 카메라
차선 추적의 결과는 관측에 들어가며 조향 명령은 신경망이 출력합니다.

```bash
PYTHONPATH=. python scripts/train-lane-ppo.py \
  --checkpoint runs/lane-recovery/model/camera-ego-lane-pedals.pt \
  --output runs/lane-hold-train --period 7 --steering-limit .28 \
  --steer-cost .5 --change-cost .4 --reference-cost 12 --initialize-from-reference
```

이 실행은 기준 조향으로 가중치를 초기화한 뒤 PPO를 적용합니다.
`lane-ppo.pt`에는 학습된 조향과 기존 페달 정책이 함께 저장됩니다.
CARLA 벤치마크의 좌우 출발 자세에서는 복귀와 유지 시간을 측정할 수
있습니다.

같은 체크포인트를 Town04의 직선(47번 도로), 곡선 접근(41번 도로),
곡선 안쪽(35번 도로)에서 각 12초씩 평가할 수 있습니다. 중앙 출발 시
횡오차 0.30m 이내를 유지했는지 `report.json`의 최대 횡오차로 확인합니다.
보고서에는 주행 거리, 차로 중앙 범위 내 주행 비율, 도로 방향 변화량도
기록됩니다.

```bash
PYTHONPATH=. python scripts/benchmark-lane-dynamics.py \
  --ppo runs/lane-hold-train/steering-ppo.zip --output runs/lane-dynamics-evaluation.json

PYTHONPATH=. python scripts/benchmark-dynamic-semantic.py \
  --port 2000 --scenario lane --lane-seed 41057 --lane-seed 41025 --lane-seed 41017 \
  --camera-every 7 --event-ticks 240 --capture-only-rendering --steering policy \
  --save-cameras --video --model ppo runs/lane-hold-train/lane-ppo.pt \
  --output runs/lane-endurance-evaluation
```

`scripts/train-lane-pedal-ppo.py`는 녹화에서 재구성한 관측과 빠른 종방향
동역학으로 페달 출력층을 추가 학습합니다. 조향과 카메라 재구성 가중치를
고정합니다. 보존용 위험 상황 녹화에서 기존 출력이 고정되는 가중치
방향만 학습에 사용합니다. 학습한 후보의 제동 명령을 다른 영상에서
재생하고, CARLA 폐루프에서 차선 유지와 속도를 확인합니다.
종방향 학습에서 보상에는 6m/s를 넘는 속도도 그대로 반영합니다.
검증 기록에 최대 속도와 6m/s 초과량을 포함합니다.
`--velocity-pretrain-steps`를 지정하면 같은 3D 관측에서 여러 초기 속도를
샘플링해 짧은 속도 예측 오차로 페달 층을 초기 학습한 뒤 PPO를 이어갑니다.
`--comfort-cost`는 빈 도로 학습에서 제어 틱 사이의 급격한 가속도 변화를
벌점으로 줍니다. 두 옵션 중 하나를 켜면 검증 보상의 평균과 하위 5%를
함께 사용해 후보를 고릅니다. 검증 결과에는 최대 감속도의 95백분위수와
마찰 브레이크가 10%를 넘은 틱의 비율도 기록합니다.

`--learn-overspeed`는 정규화된 주행 속도 입력의 상한인 6m/s를 넘어선
실측 속도도 페달 정책이 구분하도록 학습합니다. 고속에서 시작하는 학습
에피소드를 추가하고, 6m/s 초과량과 가속도 변화로 후보를 평가합니다.
`--freeze-pedal-readout`는 6m/s 이하의 기존 페달 출력층을 고정합니다.
CARLA 벤치마크의 카메라 녹화와 3D 재생 파일은 실측 속도를
`measured_speed_mps`에 보관합니다. 이전 녹화에서는 기존 정규화 속도를
사용합니다.

`--dynamics-profile`로 CARLA 주행에서 추정한 구동력, 마찰 제동력,
저항 및 액추에이터 응답 범위를 JSON으로 전달할 수 있습니다.
`--target-speed`, `--excess-cost`, `--friction-cost`는 빈 도로
학습에서 속도 목표와 과속·마찰 제동의 비용을 조정합니다.
`--overspeed-start-range`는 속도 초과 에피소드의 시작 범위를 조정해
6m/s 부근의 반응을 집중적으로 학습할 수 있게 합니다.

`--hazard-capture`와 `--hazard-validation-capture`를 함께 지정하면
빈 도로 재생에 앞차와 횡단 보행자 장면을 섞어 페달을 학습합니다.
카메라 녹화 NPZ에 노출별 `hazard_gap_m`, `hazard_speed_mps`,
`pedestrian_occupied` 배열을 추가합니다. 전방 위험 물체가 없는 노출의
간격은 `inf`입니다. 보상은 녹화된 물체의 움직임과 시뮬레이션한 자차의
이동으로 간격을 계산합니다. 배포 정책은 카메라에서 재구성한 3D 공간과
차량 상태를 사용합니다. `--preserve-marking-strength 0`은 차선 표시가
없는 곡선에서 기록한 페달 출력을 기준점으로 사용합니다.

`voxel-hazard-pedals-v1` 체크포인트는 정책의 3D 통로 특징, 보행자
움직임, 차량 속도에서 연속적인 페달 출력 보정량을 학습합니다. 보정량은
기존 페달 출력에 합쳐집니다. 앞차, 빈 도로, 곡선 재생에서 기존 동작과
비교할 수 있습니다.

`train-pedal-recovery.py --checkpoint MODEL --dataset DATASET.json --output RUN`은
3D 통로, 보행자 움직임, 제동 이력, 차량 실측 속도와 회생제동을 사용하는
페달 보정을 학습합니다. 차단물 앞 저속 유지, 횡단 중 양보, 빈 도로의
오탐 제동을 함께 다루며, 고정된 3D 녹화에서 페달을 탐색해 정책 경사를
추정합니다. `selection` 녹화에 대해 페달과 조향 차이를 기록합니다.
데이터셋 JSON의 각 항목에 `folder`, `kind`, `split`을 지정합니다.
동적 벤치마크 녹화는 `controller`로 선택하며, 같은 정책의 주행이 여러
개면 `seed`도 지정합니다. 정답 센서 재생 폴더는 `archive: true`로
표시합니다. 시뮬레이터의 객체 위치는 학습과 평가에
사용하고, 체크포인트는 주행 시 재구성한 3D 관측과 차량 상태를 받습니다.

`rebalance-pedal-recovery.py --checkpoint RECOVERY --reference ORIGINAL --dataset DATASET.json --output RUN`은
이전 3D 인식·조향 가중치가 일치하는 두 체크포인트의 페달 응답을
비교해 보정 층을 미세 조정합니다. 빈 도로의 추진력, 보행자 진입 전
감속, 차단물 정지 유지를 함께 학습합니다. 보행자 벤치마크는 차로 진입
시점의 차량 속도와 차로 점유 중 최소 중심 간 거리를 함께 기록합니다.
`--approach-checkpoint`를 지정하면 정지 유지 모델과 진입 전 감속 모델의
가중치를 고정하고, 각 보정과 원래 페달 출력을 반영하는 비율을 학습합니다.
`--blend-checkpoint`로 고정된 두 보정 모델을 그대로 사용해 비율 학습을
이어서 할 수 있습니다.

`calibrate-pedal-blend.py --checkpoint MODEL --dataset DATASET.json --output RUN`은
빈 도로 녹화에서 잘못 발생한 제동을 줄이도록 혼합 비율을 보정합니다.
학습용 장면에 `repair_false_brake: true`를 표시하면 해당 녹화의 정상 속도
구간에서 제동이 있었던 프레임을 보정에 사용합니다. 나머지 녹화로
기존 보행자 대응과 정지 유지 반응을 보존합니다.

`learn-clear-road-repair.py --checkpoint MODEL --dataset DATASET.json --output RUN`은
기존 혼합과 조향 가중치를 고정한 채 빈 도로의 제동 오탐에 대한 추가
보정을 학습합니다. 속도 초과 구간과 정상 속도 구간에 다른 학습 목표를
사용하고, 보행자·장애물 녹화에서 기존 페달 반응의 차이를 평가합니다.

`train-crossing-stop-pedals.py --checkpoint MODEL --dataset DATASET.json --output RUN`은
저속에서 차단물 앞에 멈추는 순간과 보행자가 지나간 뒤 다시 출발하는
구간을 녹화에서 골라 페달 보정을 학습합니다. 데이터셋은 장면별로 `folder`,
`kind`, `controller`, `split`을 지정합니다. 시뮬레이터의 보행자 위치와
차량 속도는 학습 구간 지정과 평가에 쓰입니다. 주행 정책은 카메라에서
재구성한 3D 관측과 차량 상태로 페달 요청을 계산합니다.
`--release-lateral-m`과 `--release-accelerator`는 횡단 종료를 학습할 때
사용하는 여유 거리와 목표 엑셀 요청을 지정합니다.

`train-release-ppo.py --checkpoint MODEL --dataset DATASET.json --output RUN`은
녹화의 3D 관측을 재생하고 페달 요청으로 근사 종방향 속도를 갱신해
재출발 지연을 PPO 보상에 반영합니다. 보행자 위치는 보상과 검증에 쓰입니다.
시점마다 기록된 관측을 사용하므로 별도 CARLA 주행에서 후보를 검증합니다.

`train-crossing-response.py --checkpoint MODEL --dataset DATASET.json --output RUN`은
기존 페달 보정이 있는 모델에 감속과 재출발 양방향의 보정을 학습합니다.
`--augment-weak-exposure`는 차로 점유 중 한 번의 보행자 관측이 약해진
학습 예시를 추가합니다. 시뮬레이터의 보행자 위치는 학습 목표와 지표에
쓰이며, 실행 중 보정은 기존의 3D 관측과 차량 상태를 사용합니다.

`train-crossing-phase.py --checkpoint MODEL --dataset DATASET.json --output RUN`은
기존 양의 페달 보정이 있는 체크포인트에서 횡단 중 감속과 횡단 후
재출발에 필요한 보정의 적용 강도를 각각 학습합니다. 좌우 반전 및 노출을
약화한 횡단 관측과 함께 차단물, 빈 도로 등에서 기존 반응을 유지하는
예제를 사용합니다. 실행 시에는 카메라 기반 3D 관측과 차량 상태로
두 보정을 계산하고 기존 페달 출력에 합칩니다.

`train-crossing-lane.py --checkpoint MODEL --dataset DATASET.json --output RUN`은
차로 및 보행자 복셀을 함께 투영한 격자에서 추가 제동을 학습합니다.
`MODEL`은 `train-crossing-phase.py`에서 생성한 형식의 체크포인트입니다.
학습 데이터셋은 장면마다 `folder`, `kind`, `controller`, `split`을 지정하며
시뮬레이터 보행자 좌표는 학습 목표 계산에 사용합니다. 같은 관측에서
별도 제동 출력을 비교하고, 체크포인트 후보의 재출발과 차단물 제동을
검증한 뒤 CARLA 주행에서 평가합니다.

학습용 장면에 `"preserve": true`를 지정하면 해당 장면의 기존 페달
출력을 학습 목표로 사용합니다. 예를 들어 정지 상태에서 횡단이 끝난 뒤
가속을 재개하는 동작을 별도로 보존할 수 있습니다.
`--temporal-weight`는 같은 녹화의 연속 제동 구간에서 페달 요청이
학습 목표보다 크게 튀는 변화에 추가 손실을 적용합니다.
`--anticipation-s`는 학습 중 횡단 진입을 앞당겨 표시하는 시간 범위를,
`--approach-brake`는 진입 전 제동 학습 목표를 지정합니다.

`train-crossing-gate-ppo.py --checkpoint MODEL --dataset DATASET.json --output RUN`은
이미 학습한 보행자 제동 모델에서 제동 적용 강도를 PPO로 추가 학습합니다.
녹화의 3D 관측은 고정하고, 시뮬레이션된 페달 반응에 따라 종방향 속도와
이동 거리를 갱신합니다. 가중치 변경은 제동 적용 강도를 출력하는 층에
반영하며, CARLA에서 별도로 주행을 검증합니다.

차선 유지 시험의 `--recorded-pedals REPORT.json` 옵션은 이전 주행의
가속·브레이크 요청을 시뮬레이터에서 재생하고 모델의 조향을 적용합니다.
보고서의 `requested`는 모델 출력, `applied_request`는 시뮬레이터에 실제로
전달한 조향·가속·브레이크를 기록합니다. 실측 속도와 차선 오차를 함께
비교해 페달 변화가 경로에 미친 영향을 분리할 수 있습니다.

### 주행 통로의 차량·장애물 재구성 검증

`train-foreground-surfaces.py --independent-obstacle`은 기존 차량 보정과
함께 사용할 장애물 전용 분류·거리 보정을 학습합니다. 도로에서 장애물로
잘못 분류한 픽셀과 실제 장애물을 모두 학습에 넣고, 별도 녹화에서 장애물
복셀 재현율과 거리 오차를 확인합니다. 보정 결과는 3D 공간의 장애물 채널에
투영됩니다.
`--obstacle-capture`를 지정하면 실제 차단물이 주행 통로에 놓인 정답
녹화를 함께 사용해 해당 구간의 분류와 거리 오차에 더 큰 비중을 둡니다.

`train-obstacle-voxel-fusion.py`는 원래 장애물 격자와 보정된 격자,
주변 표면 정보를 받아 각 장애물 복셀의 신뢰도를 학습합니다.
`train-obstacle-scene-gate.py`는 빈 도로와 실제 위험이 포함된 주행 녹화에서
전방 장애물의 공간 분포를 보고 두 격자를 결합하는 비율을 학습합니다.
학습에는 정렬된 CARLA 정답을 사용하며 주행 중에는 기존 카메라 기반 3D
관측을 사용합니다.

`capture-semantic-replay.py`는 기록한 주행 명령을 재생해 차량 자세를
재현하고, 해당 위치에서 8개 카메라의 RGB·깊이·분류 정답을 수집합니다.
동역학 재생에서 자세 오차가 허용치를 넘으면 `--projected-poses`로 기록된
경로 위치·횡방향 오프셋·방향을 기반으로 근사 자세를 촬영할 수 있습니다.
`diagnose-foreground.py`는 분류와 거리를 각각 정답으로 바꿔 3D 공간의
잘못 채워진 칸이 어느 단계에서 생기는지 측정합니다.

`train-obstacle-verification.py`는 이미 투영된 장애물 복셀 중 주변 표면과
장면 전체의 카메라 증거가 약한 칸에 적용할 감소량을 학습합니다. 동기화한
`--training-capture`·`--validation-capture`와 기존 객체 기록을 담은
`--train-recordings`·`--validation-recordings`를 지정합니다. `--holdout-tick`은
지정한 촬영 틱을 검증에 사용합니다. 후보는 통로의 오검출과 정답이 있는
장애물 신뢰도 보존율을 함께 보고 선택합니다.
`--preserve-camera-drive`로 깊이 정답이 없는 어려운 카메라 녹화에서도
기존 장애물 증거를 보존하도록 학습할 수 있습니다. 별도
`--validation-camera-drive` 녹화에서 이 신뢰도 보존율을 검사합니다.
`--clear-camera-drive`는 시뮬레이터에서 장애물이 없음을 확인한 주행 통로의
녹화를 오탐 학습에 추가합니다.

`train-obstacle-context.py`는 보행자와 차량을 포함한 3D 관측으로 기존
장애물 보정의 적용량을 학습합니다. 빈 도로의 녹화와 실제 위험이 담긴
녹화를 분리해 학습하고, 별도 녹화에서 적용량을 평가합니다. 후보마다
저장된 카메라 관측에서 제동·가속 요청을 다시 계산해 회귀를 검사합니다.

`train-foreground-depth.py`는 정답 거리로 기존 거리 모델의 마지막 층을
보정합니다. 가까운 실제 차량과 장애물의 다른 녹화를 별도 검증에
사용합니다. `fit-depth-context.py`는 카메라 특징에서 거리 보정의
적용량을 학습합니다. 두 과정 모두 조향과 페달 정책의 가중치를
그대로 사용합니다.

`train-foreground-surfaces.py`는 재현한 주행 자세와 기존 객체 녹화를
함께 사용해 차량·장애물의 분류 점수와 깊이를 보정합니다.
`--class vehicle --label-weight 0 --depth-weight 1`은 차량 거리를
학습하고, 결과를 차량 채널에 투영합니다. 후보는 주행 통로의 오검출과
기존 녹화의 객체 검출률을 함께 평가해 선택합니다. `--test-ticks`는
학습과 후보 선택에서 제외할 촬영 시점을 지정합니다.

#### 멀티카메라 3D 인식과 주행 정책 분리

인식 단계에서 차량 기준 점유·의미 격자, 보행자 3D 증거, 차선 위치와
방향을 만듭니다. 현재 차선 위치와 방향은 전방 카메라의 노면
투영에서 추정한 기하 정보입니다. 주행 정책은 이 관측과 차량 속도,
앞바퀴 각도, 적용된 회생제동량으로 조향·엑셀·브레이크를 계산합니다.
보행자의 시간 변화와 최근 브레이크 입력은 주행 시점에 갱신합니다.

`replay-reconstructed-scene.py export`로 인식 결과만 저장할 수 있습니다.
`replay`는 별도 프로세스에서 인식 모델을 로드하지 않고 저장된 관측으로
주행 명령을 재계산합니다. 최신 차선 자세 정책을 지원합니다. 이전
카메라 조향·노면 인코더를 사용하는 체크포인트는 별도 입력이 필요합니다.

```bash
PYTHONPATH=. python scripts/replay-reconstructed-scene.py export \
  --checkpoint runs/curve-perception/contextual/candidate.pt \
  --capture runs/curve-perception/evaluation/lane-perception-41025-cameras.npz \
  --output runs/reconstructed-scene/road-41-scene.npz

PYTHONPATH=. python scripts/replay-reconstructed-scene.py replay \
  --checkpoint runs/curve-perception/contextual/candidate.pt \
  --scene runs/reconstructed-scene/road-41-scene.npz \
  --verify-report runs/curve-perception/evaluation/report.json \
  --output runs/reconstructed-scene/road-41-replay.json
```

3D 인식 개선은 별도 실험으로 관리합니다. 같은 관측 형식으로 CARLA
정답과 대조해 거리 오차, 도로 주변의 잘못 채워진 칸, 실제 차량·장애물
검출률, 차선 위치·방향 오차, 재구성 시간을 비교합니다. 차선·중앙선
기하가 3D 장면에서 안정적으로 복원되면 조향도 그 정보로 학습하고,
기존 전방 노면 투영의 차선 추정과 교차 검증합니다.

#### 3D 격자에서 학습한 차선 유지

`semantic-voxel-lane-v1` 체크포인트는 도로 표면, 차선 표시,
중앙선의 3D 의미 격자를 조향 정책 안의 학습된 인코더에 입력합니다.
인코더의 출력은 차선 위치, 방향, 앞쪽 경로를 표현하는 세 값입니다.
조향 신경망은 이 값과 차량 상태를 사용합니다. 같은 장면에서 출발한
이전 체크포인트도 비교 실험에 사용할 수 있습니다.

`collect-voxel-lane-data.py`는 이전 CARLA 녹화에서 3D 관측과 차량
자세 정답을 모읍니다. `--ground-projection`은 학습된 도로 분류를
카메라의 보정값으로 노면 격자에 투영합니다. `train-voxel-lane.py`는
녹화와 합성 관측을 섞어 차선 표현을 학습하고, 이 표현을 사용하는
조향을 PPO로 이어서 학습합니다. 합성 시험에서는 차선 표시를 약하게
만들거나 지우고 도로 표면과 중앙선의 모양·폭을 바꿉니다.

`capture-road-recovery.py --surround-road ROAD LANE`은 지정된 CARLA
차로에서 외부 카메라 8대와 차선 자세 정답을 기록합니다.
`--surround-s`에는 같은 차로에서 촬영할 OpenDRIVE 거리 좌표를 반복해
지정할 수 있습니다. 각 위치에서 차량의 좌우 오프셋과 방향을 바꿉니다.
`--surround-pose OFFSET_M HEADING_DEG`를 반복하면 촬영 자세를 직접
지정할 수 있습니다. `--measure-settling`은 정지 상태의 차로 중앙에서
초기 RGB와 두 프레임 뒤 RGB를 한 번 더 늦게 찍은 영상에 각각 비교해
픽셀 오차를 기록합니다.
`collect-voxel-lane-data.py --surround-capture`로 여기에 저장된 관측을
추가합니다. `train-voxel-lane.py --road-topologies`는 중앙선을
공유하는 양방향 도로와 갓길 폭이 다른 분리형 도로를 포함합니다.

`adapt-voxel-lane.py`는 저장된 3D 주행 관측과 기존 차선 학습 자료로
조향용 차선 인코더를 추가 학습합니다. 지도에서 만든 차선 자세는 학습
목표로 사용합니다. 기존 조향의 행동 출력층과 가속·제동 정책은 고정합니다.
`--validation-drive`로 후보 선택에 사용할 녹화를 지정하고, 최종 후보의
오차는 별도로 지정한 `--test-drive`에서도 기록합니다.
`--balance-routes`는 학습 녹화마다 같은 확률로 관측을 뽑고 후보 선택에
검증 그룹 중 가장 큰 오차를 반영합니다.

`train-observed-steering.py`는 3D 차선 추정치와 지도 기준의 차이를
녹화에서 계산합니다. 이 오차의 시간 변화를 종방향 속도와 조향 반응이
달라지는 동역학 환경에 재생해 조향 정책을 PPO로 이어서 학습합니다.
검증은 학습에 쓰지 않은 녹화의 오차와 이상적인 차선 관측을 사용합니다.
PPO가 갱신하는 가중치는 조향에만 연결됩니다.
`--preserve-departures`를 켜면 각 검증 조건에서 시작 체크포인트보다
차선을 이탈한 횟수가 많은 후보를 선택에서 제외합니다.
`--distance-profiles`를 사용하면 카메라 관측 오차를 구간 내 진행 거리에
맞춰 재생합니다. 주행 기록에 도로 곡률 표본이 있으면 차량 동역학에
사용하고, 이전 기록에서는 차선 자세로부터 추정한 곡률을 사용합니다.
`--pose-conditioned`는 같은 구간과 출발 지점에서 얻은 녹화를 묶어
현재 차량의 횡위치와 가까운 기록에 더 큰 가중치를 줍니다.
`--independent-start-poses OFFSET_M HEADING_DEG`는 시작 횡위치와 방향을
독립적으로 바꾸며 학습하고, 검증에서는 두 축의 위치를 격자로 조합합니다.
`--late-offset-cost`는 주행이 시작되고 3초가 지난 뒤의 횡오차를 더 크게
반영합니다. 검증 보고서에는 이 구간의 평균 횡오차도 기록됩니다.

CARLA에서는 `benchmark-dynamic-semantic.py --lane-marking-strength .12`로
재구성된 일반 차선 표시의 강도를 줄인 상태에서 주행을 평가합니다.
`--match-start-report REPORT.json`은 같은 설정으로 학습 모델을 평가할 때
기록된 시작 위치·속도를 허용 오차 내에서 재현했는지 검사합니다.
`--fixed-camera-exposure`는 주간 장면의 RGB 센서를 고정 노출로 설정하는
재현성 실험 옵션입니다. 기본 노출에서 학습한 모델과 비교할 때는 센서
설정과 조명 조건을 별도로 기록합니다.
`replay-reconstructed-scene.py export`에 같은 옵션을 전달하면 저장된
3D 격자를 별도 프로세스의 정책에 입력해 주행 명령을 검증할 수 있습니다.

#### 원본 해상도에서 복원한 3D 중앙선

`capture-centerline-surfaces.py`는 CARLA가 제공하는 동기화된 RGB, 깊이,
표면 라벨을 촬영합니다. `train-centerline-surfaces.py`는 일반 차선 표시,
공유 중앙선과 다른 표면을 픽셀 단위로 구분합니다. 선택한 카메라의
보정값에 따라 추정 중앙선을 기존 3D 의미 격자에 투영합니다. 지도와
정답 깊이는 학습 자료와 3D 평가 지표를 만드는 데 사용합니다.

```bash
PYTHONPATH=. python scripts/capture-centerline-surfaces.py --port 2000 \
  --lane 5 -1 --lane 8 -1 --lane 25 -1 --lane 29 -1 --lane 17 -1 --lane 38 6 \
  --output runs/centerline-captures
PYTHONPATH=. python scripts/train-centerline-surfaces.py \
  --checkpoint runs/voxel-lane-surfaces/road47-tested.pt \
  --photos runs/centerline-captures/photos.npz --validation-road 29 --test-road 17 38 \
  --output runs/centerline-model
```

`train-voxel-lane.py --road-topologies --sparse-centerlines`는 점선의 간격과
카메라 근거리 가림을 포함한 관측에서 조향을 학습합니다.

```sh
PYTHONPATH=. python scripts/capture-pedestrian-diagnostic.py --port 2000 \
  --front-training --seeds 3302 3303 3304 --output work/pedestrian-native

PYTHONPATH=. python scripts/train-pedestrian-surfaces.py \
  --checkpoint runs/semantic-pedestrian-hold-pilot/model/hold-pedals.pt \
  --train ../work/semantic-world/policy-train --validation ../work/semantic-world/policy-val \
  --native work/pedestrian-native \
  --native-validation-seed 3304 --output runs/semantic-pedestrian-refit/model

PYTHONPATH=. python scripts/train-pedestrian-refit.py \
  --checkpoint runs/semantic-pedestrian-refit/model/pedestrian-surfaces.pt \
  --routine-checkpoint runs/semantic-braking-followup/models/depth-refined-corridor.pt \
  --train ../work/semantic-world/policy-train --validation ../work/semantic-world/policy-val \
  --output runs/semantic-pedestrian-refit/model
```

이전과 후보의 접근 거리를 비교하려면 같은 시드, 동일한 카메라 관측 주기와
`benchmark-dynamic-semantic.py --approach-prepare-progress` 값을 사용합니다.
카메라 동기화 이후 실제 시작 간격은 결과 JSON의 `actor_route_gap_m`으로
확인합니다.
`--scenario lane --lane-seed <seed> --save-cameras`로 빈 차로를 촬영하면
RGB 관측 시점과 매 제어 틱의 모델 입력 속도를 함께 보관합니다.
`scripts/replay-semantic-pedals.py --capture <npz> --model <label> <checkpoint>`는
같은 영상과 속도에 대해 제동 이력을 매 틱 갱신하면서 모델의 명령을 비교합니다.

## 상암 DMC 지도에서 평가

상암 DMC 지도 제작, CARLA 가져오기, 보행자 내비게이션 검증은
[3d_world_for_driving](https://github.com/pkssteve/3d_world_for_driving)에서 관리합니다.
CARLA 서버에 지도를 설치한 다음 `scripts/benchmark-dynamic-semantic.py --town SangamDMC`로
카메라 정책을 평가할 수 있습니다.

## Runpod에서 실행하고 결과 회수

1. 공식 Runpod MCP에서 Pod 상태와 네트워크 볼륨을 조회합니다. Codex 앱에서
   플러그인을 연결할 때는 공식 에이전트 가이드의 Codex 설치와 OAuth 절차를
   따릅니다. 터미널에서 작업할 때는 환경의 `RUNPOD_API_KEY`로 `runpodctl`을
   사용합니다. [Runpod 에이전트 가이드](https://agents.runpod.io/)
2. GPU 재고와 시간당 요금을 확인하고 S3 다운로드를 지원하는 같은 데이터센터의
   네트워크 볼륨을 Secure Cloud Pod에 연결합니다. 승인된 예산에 맞춰 정지
   시한을 설정합니다. 배치 실행이라면 HTTP 포트를 열 필요가 없습니다. SSH가
   필요하면 계정에 공개 키를 등록하고 직접 SSH 접속을 확인합니다. 컨테이너의
   `NVIDIA_DRIVER_CAPABILITIES`에는 `graphics`를
   포함합니다. [Pod 배포 절차](https://github.com/runpod/runpod-plugins-official/tree/main/plugins/runpod/skills/runpod-pod-deploy) · [S3 지원 데이터센터](https://docs.runpod.io/storage/s3-api#datacenter-availability)
3. Pod에서 볼륨의 실제 마운트 경로를 확인하고, 일반 사용자로 다음 명령을
   실행합니다. 프로젝트 소스는 `runpodctl network-volume upload` 또는 직접
   SSH로 옮길 수 있습니다. 먼저 `probe`의 압축 파일과 SHA-256 파일을 내려받아
   검증합니다.
   파일럿의 설치 로그, 평가 로그, 종료 코드, 평가 JSON과 영상은 마운트 아래
   `avlab-runs/`에 저장됩니다. 작업이 중단되면 그때까지 작성된 실행 디렉터리에서
   로그를 읽을 수 있습니다. CARLA와 모델 캐시의 기본 위치는 컨테이너의
   `/tmp/avlab-runtime-<uid>`이며 `AV_RUNTIME_DIR`로 지정할 수 있습니다.

   ```bash
   scripts/runpod-pilot.sh probe /workspace
   ```

   아래 다운로드 명령으로 `probe`를 확인한 뒤 평가를 시작합니다.

   ```bash
   AV_LEAD_TIME_LIMIT=25m scripts/runpod-pilot.sh run /workspace
   ```

   자체 카메라 정책은 `scripts/runpod-pilot.sh camera /workspace`로 실행하며
   결과는 압축 파일의 `camera/experiment/`에 저장됩니다.

4. 결과를 받을 환경에서 `RUNPOD_S3_ACCESS_KEY`와 `RUNPOD_S3_SECRET_KEY`를
   설정합니다. `RUNPOD_NETWORK_VOLUME_ID`에는 연결한 볼륨 ID를,
   `AV_RUNPOD_ARCHIVE`에는 스크립트가 출력한 파일 이름을 지정합니다.
   다운로드 후 체크섬과 압축 파일의 `exit_status`를 확인합니다. 상태가 `0`이면
   `lead/evaluation/`의 경로 평가 JSON과 영상에서 주행 성능을 확인합니다.

   ```bash
   runpodctl network-volume download "$RUNPOD_NETWORK_VOLUME_ID" \
     "avlab-runs/$AV_RUNPOD_ARCHIVE" .
   runpodctl network-volume download "$RUNPOD_NETWORK_VOLUME_ID" \
     "avlab-runs/$AV_RUNPOD_ARCHIVE.sha256" .
   sha256sum -c "$AV_RUNPOD_ARCHIVE.sha256"
   tar -xOzf "$AV_RUNPOD_ARCHIVE" ./exit_status
   ```

5. 실행 중 콘솔 로그는 공식 MCP의 `stream-pod-logs` 또는 `runpodctl pod logs`로
   확인합니다. 로그 조회가 `403`이면 볼륨에서 `bootstrap.log`와 `evaluation.log`를
   회수합니다. 결과 보존을 확인한 후 Pod를 정지합니다. 네트워크 볼륨은 Pod가
   정지된 상태에서도 S3로 읽을 수 있으며, 보존 기간 동안 스토리지 요금이 발생합니다.
   [Runpod 볼륨에서 파일 다운로드](https://docs.runpod.io/storage/s3-api)

## 실제 차량으로 넘어가는 조건

물리 시험에서는 후보 가중치를 고정합니다. 카메라 위치·화각·센서 지연, 차량
질량과 가속·제동 응답을 계측한 뒤 시뮬레이션 설정을 보정합니다. 실제 로그
재생, 사람이 제어하는 섀도 모드, 별도 비상정지 장치를 갖춘 소형 전동차의
폐쇄 코스 순으로 검증합니다. 현장 로그는 다음 시뮬레이션 학습에 반영합니다.
승용차 시험은 차량 인터페이스와 시험장을 확보한 뒤 별도 검증 대상으로
진행합니다.

## 업스트림

CARLA 코드와 에셋, LEAD 코드와 가중치는 각 배포처의 조건을 따릅니다. 공개
벤치마크와 모델 가중치는 런타임에서 원본 배포처로부터 받습니다.
[CARLA](https://github.com/carla-simulator/carla)
[LEAD](https://github.com/kesai-labs/lead)
[가중치 모델 카드](https://huggingface.co/ln2697/transfuser-carla-123d)

[새벽 실험 3 — 선행 감속과 신규 차단물](docs/experiments/2026-12-03-overnight-anticipation.md)

[곡선 차단물 인식 실험](docs/experiments/2026-12-03-overnight-obstacle-perception.md)

[새벽 실험 4 — 카메라 관측 누락](docs/experiments/2026-12-03-overnight-dropout.md)

[새벽 실험 5 — 움직이는 앞차와 간격 유지](docs/experiments/2026-12-03-overnight-following.md)

[희미한 차선과 중앙선의 복원 실험](docs/experiments/2026-12-03-overnight-marking-confidence.md)

[새벽 실험 6 — 앞차 간격 유지 PPO](docs/experiments/2026-12-03-overnight-lead-ppo.md)

[3D 복셀에서 앞차 접근 속도 추정](docs/experiments/2026-12-03-overnight-lead-motion.md)
