# FANUC 로봇 시뮬레이터용 URDF 에셋

> 이 저장소에는 공장라인이 쓰는 세 모델(`crx10ia_l`, `crx20ia_l`, `m10_12_14d`)만 들어 있습니다. 아래 설명은 71개 모델 묶음 전체의 것입니다.

FANUC 공식 저장소 [FANUC-CORPORATION/fanuc_description](https://github.com/FANUC-CORPORATION/fanuc_description)
(main 브랜치, 커밋 `fb40c98`, 2026-08-05)의 xacro 파일을 ROS 없이 바로 쓸 수 있는 독립 URDF로 변환한 것입니다.
71개 모델, 11개 계열이 들어 있습니다.

## 구성

```
<계열>/<모델>/
├── <모델>.urdf          ← 시뮬레이터에서 이 파일을 불러오세요
└── meshes/
    ├── visual/*.dae     ← 외형 메시 (Collada)
    └── collision/*.stl  ← 충돌 메시
```

- URDF 안의 메시 경로는 `meshes/visual/base.dae`처럼 **URDF 파일 기준 상대경로**입니다. 모델 폴더째로 옮기면 그대로 동작합니다.
- 로봇 베이스는 원점(0, 0, 0)에 있고, `world` 링크에 고정 조인트로 붙어 있습니다.
- 관절: `J1`~`J6` (revolute, 관절 한계·속도·토크 포함), 각 링크에 질량·관성값 포함.
- 툴 장착용 프레임: `flange`, `fanuc_flange`, `ee_link` (질량 없는 고정 프레임).

| 계열 폴더 | 모델 |
|---|---|
| `cr` | cr_50f_16b |
| `crx` | crx3ia, crx5ia, crx10ia, crx10ia_l, crx10ia_lp, crx20ia_l, crx30ia |
| `lrmate` | er4ia, lrmate200id(4s/7c/7l/7lc/7we), lrmate10_11a(fc), lrmate25_19a(fc), lrmate35_14a |
| `m10` | m10_8_20d, m10_10_16d, m10_12_14d, m10_16_11d |
| `m20` | m20_12_23d, m20_25_18d, m20_35_18d |
| `m710` | m710ic_12l/20l/20m/45m/50/50e/50s/70, m710id_50m/70 |
| `m800` | m800_60_20b |
| `m810` | m810_190_20b, m810_270_27b |
| `paint` | p350ia_45_lh, p350ia_45_rh |
| `r1000ia` | r1000ia_80f, r1000ia_100f, r1000ia_130f |
| `r2000` | R-2000iC / iD / 신형 R-2000 계열 26종 |

## 시뮬레이터별 사용법

- **NVIDIA Isaac Sim / Isaac Lab**: File → Import → URDF에서 `<모델>.urdf`를 선택. "Fix Base Link"를 켜고, 툴 프레임을 쓰지 않으면 "Merge Fixed Joints"를 켜두면 됩니다.
- **PyBullet**: `p.loadURDF("crx/crx10ia/crx10ia.urdf", useFixedBase=True)`
- **Gazebo (gz sim)**: `gz sdf -p crx10ia.urdf > crx10ia.sdf`로 변환해 사용하거나, URDF를 직접 spawn. ROS 2 + Gazebo 조합이라면 원본 저장소의 `package://` 경로 방식이 더 편합니다.
- **MuJoCo**: MuJoCo는 `.dae`를 읽지 못합니다. 외형 메시를 `.obj`/`.stl`로 변환하거나 `collision/*.stl`을 외형으로 쓰도록 URDF를 바꿔야 합니다.
- **Unity (URDF Importer)**, **Webots**, **CoppeliaSim**: URDF 가져오기 기능으로 바로 불러올 수 있습니다.

## 검증

71개 URDF 모두 메시 파일 경로가 실제 파일과 일치하는지 확인했고, PyBullet에서 오류 없이 로드되는 것을 확인했습니다.

## 라이선스

원본은 Copyright (C) 2025 FANUC America Corporation and FANUC CORPORATION, Apache-2.0 라이선스입니다.
전문은 `LICENSES/` 폴더에 있습니다. 이 묶음은 원본을 xacro → URDF로 변환하고 메시 경로만 상대경로로 바꾼 것입니다.
