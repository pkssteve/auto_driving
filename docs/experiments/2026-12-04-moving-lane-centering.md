# 3D 관측에서 이동 중 차선 중앙 유지

누적 896틱 CARLA PPO에서 이어서 학습했습니다. Town04 Road39·41에서 좌우로 치우쳐
출발하고, 차선 표시를 정상·약화·제거한 3D 관측과 고정·자동 노출을 사용합니다.
차선 중앙에 가까우며 진행 방향을 따르는 전진에 추가 보상을 줍니다. 학습 환경의
차선 중앙 좌표는 보상에 쓰이고, 정책은 카메라 재구성 3D와 차량 상태를 관측합니다.

조향 보정의 스케일은 0.12입니다. 기본 3D 정책에서 계산한 가속과 브레이크 명령은
그대로 적용합니다. 실제 주행의 중앙 유지 틱은 중앙 0.30m 이내이면서 속도 1m/s
이상인 틱으로 집계하고, 주행거리와 정지 틱을 함께 기록합니다.

첫 64틱 추가 학습 체크포인트에서 저장된 3D 관측과 차량 상태를 재생했습니다.
Town04 Road35·47·51, 마포 Road8021, 보행자, 장애물 총 725틱에 차선 표시 강도
1·0.25·0을 적용했습니다. 여섯 기록 모두 동일 입력의 조향 차이가 0.001 미만이고
페달 차이는 0이었습니다. 최대 조향 차이는 Road47의 0.000813입니다. 이 비교는
조향 명령의 변화만 검증했습니다.

독립 CARLA 검증은 학습에 포함하지 않은 Road35·47·51의 좌우 출발 여섯 조건에서
896틱 기준과 새 체크포인트를 비교합니다. 원본 모델과 최종 선택 정책은 검증 기록에
별도로 표기합니다.

```bash
PYTHONPATH=. python scripts/train-semantic-lane-recovery.py \
  --base-checkpoint path/to/accepted.pt --resume path/to/ppo-896.zip \
  --port 2960 --steps 1024 --end-epoch "$(date -d '+90 minutes' +%s)" \
  --output out/center-ppo --recovery-curriculum --continuous-rendering --no-evaluation
```
