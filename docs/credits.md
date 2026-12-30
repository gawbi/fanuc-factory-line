# 받아 온 것과 출처

| 무엇 | 출처와 라이선스 |
|---|---|
| 예전 가공품 모양(`models/milling-benchmark/`, 지금은 쓰지 않는다) | Schmitz 외, *Benchmark Dataset of 10 Multi-Feature Models for Single-Setup 3-Axis Milling*, Zenodo, https://doi.org/10.5281/zenodo.17035762, CC BY 4.0. STEP 원본을 STL로 바꿨다 |
| 그리퍼(`models/robotiq_2f_140/`) | ROS-Industrial `robotiq_2f_140_gripper_visualization`의 메시와 기구학, BSD(같은 폴더의 `LICENSE`). 손가락 링크의 질량만 실물 총중량(1.0 kg)에 맞게 다섯 배로 올렸다 |
| 파지 예측(`~/graspgen/GraspGenX`, 이 폴더 밖에 받는다) | NVlabs GraspGenX, 코드는 Apache-2.0. 체크포인트는 Hugging Face의 `adithyamurali/GraspGenXModel`(NVIDIA Open Model License), 그리퍼 설명 자료는 `adithyamurali/gripper_descriptions`(그 안의 `LICENSE_ASSETS`) |
| 용접 조건, 시편 치수, 단면 측정과 정책의 정의, 정책 가중치(`models/weld-policy/base-v1.npz`) | [seongbean/Welding-Robot](https://github.com/seongbean/Welding-Robot)(`~/refs/Welding-Robot`에 받아 읽었다). 저장소에 라이선스 표기가 없다. 코드는 가져오지 않고 값과 방식만 옮겼고, 가중치는 Release `base-policy-v1`의 `policy.pt`(sha256 `39a8e9c6…`)에서 옮겼다 |
| 컨베이어 모양 | Isaac Sim 에셋 `Isaac/Props/Conveyors/ConveyorBelt_A06.usd`(NVIDIA), CC BY 4.0. 길이와 폭을 줄이고 벨트 위로 솟은 기둥을 눌러서 쓴다 |
| 창고, AMR(iw.hub), Spot | Isaac Sim 에셋(실행할 때 받아 온다) |
| 영상의 효과음 | `video/assets/sfx/CREDITS.md` |

베이스, 리브, 거치대(`models/bracket/`)는 받아 온 것이 아니라 `make.py`로 직접 설계한 것이다.
조작반의 화면, 자판, 명판 그림(`models/cnc/`)은 `models/cnc/draw.py`로 직접 그린 것이다. 실제 제품의 화면이나 상표가 아니다.
