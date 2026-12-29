"""영상 촬영: 정해진 장면을 야간 조명으로 돌리며 숏마다 카메라를 움직여 프레임을 mp4로 받는다.

    ~/isaacsim62_env/bin/python sim.py --headless --film cnc --no-fire   -> film/cnc/<숏>.mp4 (1920x1080, 30fps, 시뮬레이션 실시간)
    ... --film cnc --no-fire --scout       숏마다 처음·가운데·끝 한 장씩만 film/cnc/scout/ 에 PNG로 (구도 확인용, 빠르다)
    ... --film fire                        불이 나오는 장면은 --no-fire 없이

장면(SEQUENCES)마다 시작 상태(seed), 불 낼 시각(fire), 숏 목록이 있다. 숏이 없는 구간은 렌더링을 꺼서 빨리 넘긴다.
자막, 음악, 속도 조절 같은 편집은 여기서 하지 않는다(video/ 의 HyperFrames 프로젝트가 한다).
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

import carb.settings
import numpy as np
import omni.replicator.core as rep
from isaacsim.core.rendering_manager import ViewportManager
from omni.kit.viewport.utility import get_active_viewport
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from layout import BELT1_DROP, BELT1_PICK, BELT_TOP, BELT_Y, BIN_FLOOR, BIN_XY, PART, ROOT, SPRAY_TIME, TOTE_FLOOR, TOTE_SLOTS

SIZE = (1920, 1080)
FPS = 30  # 시뮬레이션 60프레임 중 한 장 걸러 한 장
PREROLL = 20  # 숏 시작 전에 미리 렌더링해 두는 프레임 수. 컷 직후에는 잡음 제거가 덜 풀려 화면이 거칠다
SMOOTH = 0.25  # 움직이는 것을 따라갈 때 카메라가 늦게 따라가는 시간 상수 s. 0이면 떨림까지 그대로 따라간다
CAMERA = "/World/FilmCamera"


@dataclass
class Shot:
    name: str
    t0: float  # 시뮬레이션 시간 s
    t1: float
    eye: tuple  # 카메라 위치(월드). follow가 있으면 그 점에서 떨어진 거리
    look: object  # 보는 점: (x, y, z), 또는 장면을 받아 점을 돌려주는 함수(움직이는 것을 따라간다)
    eye1: tuple = None  # 끝 위치. 주면 t0~t1 동안 일정한 속도로 옮겨 간다
    lens: float = 35.0  # 초점 거리 mm (가로 36mm 필름 기준)
    fstop: float = 0.0  # 조리개. 작을수록 배경이 흐려진다. 0이면 전부 또렷하다
    follow: object = None  # 카메라도 이 점을 따라 움직인다(트래킹 숏)


# ── 따라갈 수 있는 것들 (장면 s를 받아 월드 좌표를 돌려준다) ───────────────────
def tool(cell, arm="arm"):
    return lambda s: (a := getattr(getattr(s, cell), arm)).tool(a.measured()[0])[:3, 3]


def part(i):
    return lambda s: s.parts.xyz[i]


def spot(s):
    return np.array((*s.fire.at, 0.45))


def amr(s):
    return np.array((*s.ship.amr.pose[:2], 0.3))


# ── 시작 상태 ────────────────────────────────────────────────────────────────
def seed_weld(s):
    """가공을 마친 소재 하나가 벨트1 끝에서 로봇 B를 기다린다."""
    s.parts.teleport(5, (BELT1_PICK + 0.05, BELT_Y, BELT_TOP + PART[2] / 2 + 0.002), state="machined")


def seed_ride(s):
    """가공을 마친 소재 하나가 로봇 A가 올려놓는 자리에서 벨트1을 타고 용접 셀로 간다(4초쯤 걸린다. 실측)."""
    s.parts.teleport(5, (BELT1_DROP + 0.05, BELT_Y, BELT_TOP + PART[2] / 2 + 0.002), state="machined")


def seed_ship(s):
    """용접까지 끝난 소재 둘이 상자에, 하나가 빈에 있다. 하나만 더 담으면 AMR이 떠난다."""
    for i, slot in zip((3, 4), TOTE_SLOTS):
        s.parts.teleport(i, (*slot, TOTE_FLOOR + PART[2] / 2 + 0.005), state="welded")
    s.parts.teleport(2, (BIN_XY[0] + 0.03, BIN_XY[1] - 0.02, BIN_FLOOR + PART[2] / 2 + 0.03), state="welded")


def seed_all(s):
    seed_weld(s)
    seed_ship(s)


# ── 장면 ─────────────────────────────────────────────────────────────────────
A, B, C, TORCH = tool("cnc"), tool("weld"), tool("ship"), tool("weld", "welder")
SEQUENCES = {
    "cnc": {
        "seed": None,
        "shots": [
            Shot("door_open", 2.5, 10.5, (1.25, -1.25, 1.30), A, eye1=(0.55, -1.45, 1.22), lens=50, fstop=2.8),
            Shot("pick", 13.7, 18.9, (-1.75, -1.55, 1.12), A, eye1=(-1.60, -1.70, 1.05), lens=70, fstop=2.8),
            Shot("load", 20.0, 28.5, (0.62, 1.05, 1.32), A, eye1=(0.50, 0.95, 1.22), lens=24, fstop=4.0),
            Shot("clamp", 31.7, 41.0, (0.58, 0.82, 1.30), (0.0, 0.25, 0.98), eye1=(0.46, 0.72, 1.20), lens=40, fstop=2.8),
            Shot("door_close", 45.2, 54.7, (1.9, -2.5, 1.55), (0.0, -0.3, 1.1), eye1=(1.6, -2.7, 1.45), lens=35, fstop=4.0),
            Shot("button", 57.7, 62.6, (1.22, -0.95, 1.28), (0.78, -0.36, 1.08), eye1=(1.14, -0.90, 1.24), lens=85, fstop=4.0),
            Shot("cut", 63.0, 74.1, (0.48, 0.98, 1.22), (0.0, 0.44, 0.98), eye1=(0.36, 0.86, 1.12), lens=35, fstop=2.8),
            Shot("unload", 97.8, 107.7, (1.5, -2.3, 1.2), A, eye1=(1.3, -2.4, 1.1), lens=50, fstop=2.8),
            Shot("belt_place", 109.0, 117.5, (1.45, -2.15, 1.15), (0.55, -1.1, 0.9), eye1=(1.3, -2.25, 1.05), lens=50, fstop=2.8),
        ],
    },
    "weld": {
        "seed": seed_ride,
        "shots": [
            # 가공을 마친 소재가 벨트1을 타고 용접 셀로 간다. 소재를 옆에서 따라간다
            Shot("belt_ride", 0.3, 3.7, (-0.9, -0.95, 0.3), part(5), lens=40, fstop=2.8, follow=part(5)),
            Shot("belt_pick", 4.1, 8.6, (2.25, -2.0, 1.2), B, eye1=(2.4, -2.1, 1.12), lens=50, fstop=2.8),
            Shot("jig_place", 9.0, 14.6, (4.6, -0.7, 1.4), (3.55, 0.25, 0.95), eye1=(4.45, -0.85, 1.3), lens=50, fstop=2.8),
            Shot("rib_pick", 18.8, 22.5, (4.85, -0.75, 1.20), B, eye1=(4.75, -0.85, 1.12), lens=60, fstop=2.8),
            Shot("rib_seat", 22.9, 28.4, (4.05, -0.08, 1.06), (3.55, 0.30, 0.93), eye1=(3.98, -0.02, 1.02), lens=70, fstop=2.8),
            # 토치 옆 카메라: 셔터가 열려 이음을 내려다보고, 다시 닫힌다
            Shot("look", 28.9, 31.9, (3.84, 0.08, 1.10), (3.56, 0.30, 1.185), eye1=(3.80, 0.10, 1.08), lens=50, fstop=4.0),
            # 첫 용접선(리브의 +X쪽 밑동)을 용접선이 멀어지는 방향에서 본다. 가접 두 점 -> 뿌리 패스(가접 위에서 토치가 올라간다) -> 위빙 패스
            # 사건 시각(실측. 클램프를 넣은 뒤): 벨트에서 집기 4.3, 지그 9.0, 리브 18.6/22.7, 클램프 26.7, 용접 시작 28.8, 이쪽 가접 36.9, 클램프 풀기 42.5,
            # 뿌리 패스 43.1, 위빙 패스 56.4, 지그에서 집기 102.4
            Shot("tack_macro", 37.0, 42.2, (3.80, 0.00, 0.98), (3.554, 0.30, 0.885), eye1=(3.78, 0.02, 0.97), lens=85, fstop=2.8),
            Shot("weld_macro", 43.4, 51.4, (3.80, 0.00, 0.98), (3.554, 0.30, 0.885), eye1=(3.76, 0.04, 0.96), lens=85, fstop=2.8),
            Shot("weave_macro", 56.7, 68.3, (3.74, 0.05, 0.955), (3.556, 0.30, 0.884), eye1=(3.70, 0.10, 0.94), lens=100, fstop=2.8),
            # 제품 하나를 놓치지 않고 따라간다: 로봇 B의 손 -> 벨트2 -> 빈 -> 로봇 C의 손 -> 상자
            Shot("follow", 102.7, 124.0, (-0.9, -0.95, 0.3), part(5), lens=40, fstop=2.8, follow=part(5)),
        ],
    },
    # 전경은 첫 용접선(리브의 +X쪽)을 찍는다. 둘째 용접선은 이 카메라에서 리브 뒤에 가려 아크가 보이지 않는다
    "weld2": {
        "seed": seed_ride,
        "shots": [Shot("weld_wide", 57.4, 65.9, (5.1, 1.0, 1.4), (3.55, 0.30, 0.98), eye1=(4.9, 1.15, 1.32), lens=35, fstop=4.0)],
    },
    # 점화 실패와 불량: 셋째 점화(이쪽 용접선의 첫 가접)는 한 번 붙지 않아 다시 켜고, 다섯째 점화(이쪽 뿌리 패스)는 세 번 다 붙지 않는다.
    # OPTi3는 용접을 그만두고 물러나 검사하고, 로봇 B가 그 제품을 불량 상자에 넣는다.
    # 사건 시각(실측): 리브 세우기 22.7, 클램프 26.7, 용접 시작 28.8, 이쪽 가접 36.9(점화 실패 38.0), 클램프 풀기 43.4,
    # 뿌리 패스의 점화 실패 44.4/45.2/46.1, 검사 결과 48.5, 지그에서 집기 48.7, 불량 상자 52.9
    "reject": {
        "seed": seed_ride,
        "misfire": (3, 5, 5, 5),
        "shots": [
            Shot("clamp", 23.6, 28.4, (4.05, -0.08, 1.06), (3.55, 0.30, 0.93), eye1=(3.98, -0.02, 1.02), lens=70, fstop=2.8),
            Shot("retry", 37.0, 42.7, (3.80, 0.00, 0.98), (3.554, 0.30, 0.885), eye1=(3.78, 0.02, 0.97), lens=85, fstop=2.8),
            # 조금 물러나서 본다: 클램프가 풀리고, 불꽃이 세 번 튀고, 토치가 곧게 올라가 물러난다
            Shot("misfire", 43.05, 46.7, (4.00, -0.05, 1.08), (3.555, 0.30, 0.91), eye1=(3.96, -0.02, 1.06), lens=40, fstop=2.8),
            Shot("inspect", 47.1, 48.6, (3.84, 0.08, 1.10), (3.56, 0.30, 1.185), eye1=(3.80, 0.10, 1.08), lens=50, fstop=4.0),
            Shot("reject", 49.0, 59.5, (2.1, -0.7, 1.45), (3.05, 0.02, 0.84), eye1=(2.2, -0.78, 1.4), lens=28, fstop=4.0),
        ],
    },
    # 비드 외관 검사: 첫 용접선의 위빙 패스에서 살이 붙지 않는다(송급 불량 시험). 용접기는 모르고 끝까지 간다.
    # 덮였는지만 보는 검사는 100%, 100%로 통과시키고, 정상 비드만 배운 외관 검사(bead.py)가 그 줄을 가려내 로봇 B가 불량 상자에 넣는다.
    "bead": {
        "seed": seed_ride,
        "starve": (1,),
        "shots": [
            Shot("starved", 56.7, 68.3, (3.74, 0.05, 0.955), (3.556, 0.30, 0.884), eye1=(3.70, 0.10, 0.94), lens=100, fstop=2.8),
            # 둘째 용접선(리브의 -X쪽)의 위빙 패스는 제대로 놓인다. 반대편에서 같은 구도로 본다
            Shot("weave_ok", 87.0, 98.5, (3.36, 0.05, 0.955), (3.544, 0.30, 0.884), eye1=(3.40, 0.10, 0.94), lens=100, fstop=2.8),
            # 리브의 끝에서 내려다본다: 왼쪽이 둘째 용접선(굵다), 오른쪽이 첫 용접선(가늘다)
            # 사건 시각(실측): 첫 용접선의 위빙 패스 56.4, 둘째 용접선의 뿌리 패스 73.4, 위빙 패스 86.7, 검사 결과 102.2, 지그에서 집기 102.4, 불량 상자 106.6
            Shot("compare", 100.5, 102.2, (3.55, 0.17, 1.17), (3.55, 0.30, 0.878), eye1=(3.55, 0.19, 1.15), lens=85, fstop=5.6),
            Shot("reject", 102.6, 113.0, (2.1, -0.7, 1.45), (3.05, 0.02, 0.84), eye1=(2.2, -0.78, 1.4), lens=28, fstop=4.0),
        ],
    },
    # 티칭 없는 용접(sim.py --free와 같다): OPTi3 옆의 빈 작업대에 가접된 제품이 아무렇게나 놓여 있다. 카메라로 세 번 찍어 점군을 만들고,
    # 거기서 찾은 용접선(빨간 선으로 잠깐 보인다)을 용접한다. 둘째 제품은 다른 자리에 다른 방향으로 놓인다.
    "free": {
        "seed": None,
        "free": 2,
        "shots": [
            # 사건 시각(실측, seed 0): 첫 제품을 놓는다 1.2(그 전에는 작업대가 비어 있다), 찾은 용접선을 보인다 6.6~8.6, 첫 용접선(리브의 -Y쪽)의 뿌리 패스 11.3,
            # 위빙 패스 24.5, 둘째 용접선의 뿌리 패스 41.5, 위빙 패스 54.6, 검사 결과와 둘째 제품 70.0, 찾은 용접선 75.2~77.2, 뿌리 패스 79.9, 위빙 패스 93.1
            Shot("scan", 1.5, 6.4, (2.25, -0.05, 1.45), (3.25, 0.75, 1.12), eye1=(2.35, -0.12, 1.40), lens=28, fstop=4.0),
            Shot("found", 6.8, 8.5, (2.90, 0.62, 1.10), (3.161, 0.727, 0.885), eye1=(2.93, 0.60, 1.08), lens=85, fstop=4.0),
            # 용접선이 멀어지는 쪽에서, 토치가 누운 쪽으로 45도 비켜서 본다. 토치가 누운 쪽에서 곧장 보면 토치 몸통이 아크를 가린다
            Shot("root", 11.6, 20.0, (2.88, 0.585, 1.00), (3.160, 0.723, 0.882), eye1=(2.91, 0.60, 0.98), lens=85, fstop=2.8),
            Shot("weave", 24.8, 36.0, (2.90, 0.57, 1.00), (3.160, 0.723, 0.882), eye1=(2.93, 0.585, 0.98), lens=85, fstop=2.8),
            Shot("root2", 41.8, 50.0, (3.02, 1.03, 0.98), (3.161, 0.727, 0.885), eye1=(3.05, 1.01, 0.97), lens=85, fstop=2.8),
            Shot("second", 70.4, 77.2, (2.25, -0.05, 1.45), (3.25, 0.75, 1.12), eye1=(2.35, -0.12, 1.40), lens=28, fstop=4.0),
            Shot("weave2", 93.4, 105.0, (2.97, 0.50, 1.00), (3.111, 0.781, 0.885), eye1=(3.00, 0.52, 0.98), lens=85, fstop=2.8),
        ],
    },
    # 용접 시편: OPTi3가 옆의 300mm T이음을 카메라로 훑고(파란 선이 추정 경로, 빨간 선이 잰 이음매), 학습 정책이 보정한 경로로 위빙하며 용접한다
    "coupon": {
        "seed": None,
        "shots": [
            Shot("scan", 1.0, 9.2, (3.72, 1.38, 1.08), (4.12, 0.78, 0.80), eye1=(3.80, 1.30, 1.02), lens=50, fstop=4.0),
            # 이음매를 따라 본다: 두 선이 어긋난 만큼(구석을 가르는 방향으로 1.4mm) 나란히 떨어져 보인다
            Shot("lines", 9.6, 15.0, (4.075, 1.04, 0.805), (4.142, 0.80, 0.762), eye1=(4.085, 1.02, 0.797), lens=70),
            Shot("arc_start", 15.4, 27.0, (3.70, 1.30, 1.00), (4.13, 0.80, 0.78), eye1=(3.78, 1.24, 0.96), lens=50, fstop=2.8),
            Shot("weave", 28.0, 52.0, (-0.17, 0.27, 0.12), TORCH, lens=70, fstop=8.0, follow=TORCH),
            Shot("finish", 60.0, 82.0, (3.75, 0.20, 1.00), (4.13, 0.70, 0.78), eye1=(3.85, 0.28, 0.95), lens=50, fstop=2.8),
        ],
    },
    # 아크 중 추적(sim.py --track과 같다): 시편을 미리 훑지 않는다. 이음매의 끝(y 0.60)에서 시작점(y 0.90)으로 거꾸로 가며, 셔터를 연 채 줄 레이저 센서로 토치 앞을 재서 따라간다.
    # 센서가 본 영상은 logs/track/<시각>.png에 남는다(편집할 때 얹는다). 레이저 줄무늬는 이 화면에는 보이지 않는다
    "track": {
        "seed": None,
        "shots": [
            # 사건 시각(실측): 끝에 내려서서 셔터를 열고 재며 다가선다 ~9.8, 아크 10.1, 첫 가접을 넘는다 15~18, 가운데 가접 39~42, 마지막 가접 63~66, 용접 끝 71, 물러나 마친다 75.1
            Shot("approach", 1.0, 9.5, (3.75, 0.20, 1.00), (4.13, 0.66, 0.78), eye1=(3.82, 0.26, 0.96), lens=50, fstop=2.8),
            Shot("arc_start", 10.0, 21.0, (3.80, 0.30, 0.98), (4.13, 0.66, 0.78), eye1=(3.86, 0.36, 0.95), lens=50, fstop=2.8),
            # 토치의 앞쪽에서 마주 본다(시편 장면의 위빙 숏은 같은 거리에서 뒤를 본다): 아직 용접하지 않은 이음매와 가접이 토치 쪽으로 다가온다
            Shot("weave", 30.0, 46.0, (-0.17, 0.27, 0.12), TORCH, lens=70, fstop=8.0, follow=TORCH),
            Shot("finish", 61.0, 77.0, (3.70, 1.30, 1.00), (4.13, 0.84, 0.78), eye1=(3.78, 1.24, 0.96), lens=50, fstop=2.8),
        ],
    },
    "ship": {
        "seed": seed_ship,
        "shots": [
            Shot("bin_pick", 0.6, 5.4, (6.2, -2.1, 1.25), C, eye1=(6.3, -2.2, 1.18), lens=50, fstop=2.8),
            Shot("tote", 5.8, 9.4, (9.3, -2.2, 1.0), (8.1, -1.2, 0.45), eye1=(9.15, -2.35, 0.9), lens=50, fstop=2.8),
            Shot("amr_go", 9.8, 18.5, (1.3, -1.6, 0.05), amr, lens=35, fstop=4.0, follow=amr),
        ],
    },
    # 화재는 같은 사건을 두 번 돌려 다른 각도로 찍는다(카메라가 하나라서).
    "fire": {
        "seed": seed_all,
        "fire": [(19.5, "A")],
        "lights_on": {"cnc": 1.6, "weld": 2.2, "ship": 2.8, "spot": 3.4},
        "shots": [
            Shot("wide", 1.0, 9.0, (-3.0, -6.6, 1.9), (4.0, -0.8, 1.0), eye1=(-2.2, -5.9, 1.65), lens=24),
            Shot("ignite", 18.8, 24.6, (-1.5, -2.3, 1.15), (0.0, -0.55, 1.05), eye1=(-1.35, -2.15, 1.1), lens=40, fstop=2.8),
            Shot("spray", 25.0, 32.2, (-0.7, -4.2, 0.75), (0.0, -0.9, 0.8), eye1=(-0.6, -4.0, 0.7), lens=35, fstop=4.0),
            Shot("resume", 32.6, 41.0, (1.2, -1.7, 1.5), A, eye1=(1.0, -1.6, 1.42), lens=50, fstop=2.8),
        ],
    },
    "fire2": {
        "seed": seed_all,
        "fire": [(19.5, "A")],
        "shots": [
            Shot("spot_run", 19.3, 25.6, (-1.6, -1.2, -0.15), spot, lens=35, fstop=4.0, follow=spot),
            Shot("held", 26.0, 31.6, (1.15, -1.65, 1.5), A, eye1=(1.05, -1.55, 1.46), lens=70, fstop=2.8),
            Shot("spot_back", 32.0, 37.0, (2.0, -1.6, 0.1), spot, lens=40, fstop=4.0, follow=spot),
        ],
    },
    "fire3": {
        "seed": seed_all,
        "fire": [(19.5, "A")],
        "shots": [Shot("spray_side", 25.0, 32.4, (1.9, -2.9, 2.0), (-0.05, -1.4, 0.8), eye1=(1.75, -2.75, 1.9), lens=35, fstop=4.0)],
    },
    # 불이 난 동안 옆 셀(용접)이 하던 동작만 마치고 멈춰 기다리는 모습
    "fire4": {
        "seed": seed_all,
        "fire": [(19.5, "A")],
        "shots": [Shot("standby", 25.5, 31.2, (5.6, -2.9, 2.1), (3.7, -0.5, 0.9), eye1=(5.4, -3.0, 2.0), lens=30, fstop=4.0)],
    },
    # 토치 옆 카메라 유닛만 빨리 보는 장면: --film eye --scout (시뮬레이션 29초). 영상에는 쓰지 않는다
    "eye": {
        "seed": seed_weld,
        "shots": [
            Shot("front", 25.6, 26.4, (3.84, 0.08, 1.10), (3.56, 0.30, 1.185), lens=85),
            Shot("below", 27.0, 27.8, (3.66, 0.12, 0.96), (3.56, 0.30, 1.185), lens=70),
            Shot("side", 28.2, 28.6, (3.56, -0.10, 1.16), (3.56, 0.30, 1.16), lens=60),
        ],
    },
    # 모델이나 재질을 고친 뒤 빨리 훑어보는 장면: --film look --scout (시뮬레이션 5초). 영상에는 쓰지 않는다
    "look": {
        "seed": seed_all,
        "shots": [
            Shot(name, 0.4 + 0.5 * k, 0.5 + 0.5 * k, eye, look, lens=lens)
            for k, (name, eye, look, lens) in enumerate(
                (
                    ("raw", (-1.30, -1.30, 1.12), (-0.85, -0.80, 0.84), 70),
                    ("machined", (2.62, -1.52, 1.08), (2.95, -1.10, 0.83), 85),
                    ("welded", (8.55, -1.85, 0.85), (8.05, -1.20, 0.30), 70),
                    ("cnc", (2.1, -3.6, 1.8), (0.2, 0.0, 1.3), 28),
                    ("inside", (0.48, 0.98, 1.22), (0.0, 0.44, 0.98), 35),
                    ("panel", (1.45, -1.25, 1.50), (0.78, -0.25, 1.25), 50),
                    ("belt", (1.2, -2.5, 1.35), (1.9, -1.1, 0.72), 28),
                    ("line", (-3.0, -6.6, 1.9), (4.0, -0.8, 1.0), 24),
                )
            )
        ],
    },
}


# ── 조명 ─────────────────────────────────────────────────────────────────────
def spotlight(stage, name, position, aim, intensity, color=(1.0, 1.0, 1.0), cone=50.0, radius=0.12):
    """position에서 aim을 비추는 원뿔 조명. 셀 하나를 어둠 속에서 떠오르게 하는 작업등이다."""
    light = UsdLux.SphereLight.Define(stage, f"/World/FilmLights/{name}")
    light.CreateRadiusAttr(radius)
    light.CreateIntensityAttr(intensity)
    light.CreateColorAttr(Gf.Vec3f(*color))
    shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
    shaping.CreateShapingConeAngleAttr(cone)
    shaping.CreateShapingConeSoftnessAttr(0.6)
    light.AddTransformOp().Set(aimed(position, aim))
    return light, intensity


def aimed(position, target):
    """position에 놓여 -Z축이 target을 향하는 변환(USD의 카메라와 조명이 보는 방향)."""
    position, target = np.array(position, float), np.array(target, float)
    back = position - target
    back /= np.linalg.norm(back)
    right = np.cross((0.0, 0.0, 1.0), back)
    right = right / np.linalg.norm(right) if np.linalg.norm(right) > 1e-6 else np.array((1.0, 0.0, 0.0))  # 바로 위에서 내려다볼 때
    up = np.cross(back, right)
    return Gf.Matrix4d(*right, 0, *up, 0, *back, 0, *position, 1)  # USD는 행벡터 규약이다


WARM, COOL, WHITE = (1.0, 0.78, 0.55), (0.55, 0.75, 1.0), (1.0, 0.96, 0.9)


def night(stage, dim):
    """야간 조명: 원래 있던 조명을 dim배로 줄이고, 셀마다 작업등을 단다."""
    dimmed, locked = 0, 0
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdLux.LightAPI) or str(prim.GetPath()).startswith("/World/Jig"):  # 용접 아크는 그대로 둔다
            continue
        if prim.IsInstanceProxy():  # 인스턴스 안의 조명은 고칠 수 없다
            locked += 1
            continue
        attr = UsdLux.LightAPI(prim).GetIntensityAttr()
        attr.Set((attr.Get() or 0.0) * dim)
        dimmed += 1
    print(f"[FILM] 원래 조명 {dimmed}개를 {dim:.0%}로 낮췄다" + (f" (고칠 수 없는 조명 {locked}개)" if locked else ""), flush=True)
    UsdGeom.Scope.Define(stage, "/World/FilmLights")
    return {  # 이름의 앞머리(cnc, weld, ship, spot)가 같은 것끼리 함께 켜진다
        "cnc_key": spotlight(stage, "cnc_key", (0.9, -2.6, 3.3), (0.0, -0.3, 1.0), 9e5, WHITE),
        "cnc_rim": spotlight(stage, "cnc_rim", (-2.6, -0.9, 2.2), (0.0, -0.5, 1.1), 3e5, COOL, cone=40),
        # 기계 안의 작업등. 주축 머리가 바이스 바로 위에 있어서, 가려지지 않게 양쪽 벽 위에서 비춘다
        "cnc_inside": spotlight(stage, "cnc_inside", (-0.95, 0.35, 1.85), (0.0, 0.44, 0.95), 2e5, WHITE, cone=70, radius=0.05),
        "cnc_inside2": spotlight(stage, "cnc_inside2", (0.95, 1.1, 1.85), (0.0, 0.44, 0.95), 1.5e5, COOL, cone=70, radius=0.05),
        "cnc_fill": spotlight(stage, "cnc_fill", (0.75, 1.0, 1.45), (0.0, 0.3, 1.05), 9e4, WARM, cone=70, radius=0.08),
        "weld_key": spotlight(stage, "weld_key", (4.4, -2.4, 3.2), (3.55, -0.1, 0.9), 1.5e6, WHITE, cone=60),
        "weld_rim": spotlight(stage, "weld_rim", (2.2, 1.6, 2.4), (3.55, 0.2, 1.0), 3e5, COOL, cone=40),
        "weld_coupon": spotlight(stage, "weld_coupon", (3.5, 2.0, 2.5), (4.12, 0.75, 0.80), 5e5, WHITE, cone=40),  # 용접 시편
        "weld_coupon_rim": spotlight(stage, "weld_coupon_rim", (4.9, -0.4, 2.0), (4.15, 0.75, 0.85), 1.5e5, COOL, cone=40),
        "ship_key": spotlight(stage, "ship_key", (7.0, -3.0, 3.2), (7.6, -0.9, 0.6), 1.5e6, WHITE, cone=60),
        "ship_rim": spotlight(stage, "ship_rim", (9.8, 0.8, 2.2), (7.8, -0.9, 0.7), 3e5, WARM, cone=45),
        "ship_station": spotlight(stage, "ship_station", (12.2, -3.0, 3.2), (12.3, -1.2, 0.3), 5e5, WHITE),
        "spot_dock": spotlight(stage, "spot_dock", (3.6, -4.6, 3.0), (3.6, -4.6, 0.0), 2.5e5, WARM, cone=35),
        "spot_aisle": spotlight(stage, "spot_aisle", (1.7, -3.4, 3.0), (1.7, -3.4, 0.0), 2e5, WARM, cone=40),  # Spot이 달려가는 통로
    }


# ── 촬영 ─────────────────────────────────────────────────────────────────────
class Director:
    def __init__(self, stage, name, scout=False, dim=0.03):
        """Play 전에, 스테이지가 다 불러와진 뒤에 부른다."""
        self.sequence, self.scout = SEQUENCES[name], scout
        self.out = ROOT / "film" / name / ("scout" if scout else "")
        self.out.mkdir(parents=True, exist_ok=True)
        self.alarms = list(self.sequence.get("fire", []))
        self.shots = sorted(self.sequence["shots"], key=lambda shot: shot.t0)
        assert all(a.t1 + PREROLL / 60 < b.t0 for a, b in zip(self.shots, self.shots[1:])), "숏이 겹친다. 카메라는 하나다"
        self.lights = night(stage, dim)
        self.beacon = spotlight(stage, "beacon", (0, 0, 3), (0, 0, 0), 0.0, (1.0, 0.05, 0.02), cone=180, radius=0.1)[0]  # 화재 경광등
        self.glow = spotlight(stage, "glow", (0, 0, 1), (0, 0, 0), 0.0, (1.0, 0.45, 0.12), cone=180, radius=0.08)[0]  # 불이 주변을 비추는 빛
        self.level = 1.0  # 작업등 밝기 0~1. 불이 나면 줄었다가 꺼지면 천천히 돌아온다
        self.camera = UsdGeom.Camera.Define(stage, CAMERA)
        # USD 카메라의 초점 거리와 필름 크기는 "씬 단위의 1/10"이다. 이 씬은 미터라서 36mm 필름은 0.36이다.
        # mm 숫자를 그대로 넣으면 화각은 같지만 심도 계산이 100배 긴 렌즈로 돌아 전부 흐려진다.
        self.camera.CreateHorizontalApertureAttr(0.36)
        self.camera.CreateVerticalApertureAttr(0.36 * SIZE[1] / SIZE[0])
        self.camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500.0))
        self.pose = self.camera.AddTransformOp()
        self.viewport = get_active_viewport()
        ViewportManager.set_camera(CAMERA)
        ViewportManager.set_resolution(SIZE)
        settings = carb.settings.get_settings()
        settings.set("/rtx/post/dof/enabled", True)
        settings.set("/rtx/post/histogram/enabled", False)  # 자동 노출은 숏 안에서 밝기가 출렁인다
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach([str(ViewportManager.get_render_product().GetPath())])
        self.scene, self.index, self.rolling, self.aim, self.base, self.writer, self.taken = None, 0, 0, None, None, None, set()

    def start(self, scene):
        """Play 이후, 로봇들이 home에 선 뒤에 부른다."""
        self.scene = scene
        if self.sequence["seed"]:
            self.sequence["seed"](scene)

    def point(self, spec):
        return np.array(spec(self.scene) if callable(spec) else spec, float)

    def frame(self, shot, t):
        """숏 안의 시각 t에서 카메라를 놓는다."""
        u = float(np.clip((t - shot.t0) / (shot.t1 - shot.t0), 0, 1))
        eye = np.array(shot.eye, float) + (np.subtract(shot.eye1, shot.eye) * u if shot.eye1 else 0.0)
        blend = 1.0 if self.aim is None or not SMOOTH else 1 - np.exp(-1 / 60 / SMOOTH)
        if shot.follow:
            base = self.point(shot.follow)
            self.base = base if blend == 1.0 else self.base + (base - self.base) * blend
            eye = eye + self.base
        target = self.point(shot.look)
        self.aim = target if blend == 1.0 else self.aim + (target - self.aim) * blend
        self.pose.Set(aimed(eye, self.aim))
        self.camera.GetFocalLengthAttr().Set(shot.lens / 100)
        self.camera.GetFStopAttr().Set(shot.fstop)
        self.camera.GetFocusDistanceAttr().Set(float(np.linalg.norm(self.aim - eye)))

    def mood(self, t):
        """조명 연출. 장면 처음에 셀마다 차례로 켜지고, 불이 난 동안은 작업등이 줄고 경광등과 불빛이 돈다."""
        fire = self.scene.fire
        burning = fire is not None and fire.phase in ("dispatched", "spraying")
        self.level += ((0.3 if burning else 1.0) - self.level) * 0.06
        for name, (light, base) in self.lights.items():
            on = self.sequence.get("lights_on", {}).get(name.split("_")[0])
            light.GetIntensityAttr().Set(base * self.level * (1.0 if on is None else float(np.clip((t - on) / 0.15, 0, 1))))
        if burning:
            x, y, z = fire.fire_point()
            left = 1.0 - fire.sprayed / SPRAY_TIME  # 분사하는 동안 불이 줄어든다
            for light, height in ((self.beacon, 2.6), (self.glow, 0.55)):
                light.GetPrim().GetAttribute("xformOp:transform").Set(Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y - 0.5, z + height)))
            self.beacon.GetIntensityAttr().Set(4e5 * (0.5 + 0.5 * np.sin(t * 9.0)) ** 2)
            self.glow.GetIntensityAttr().Set(2.5e5 * left * (0.75 + 0.25 * np.sin(t * 37.0) * np.sin(t * 13.3)))
        else:
            self.beacon.GetIntensityAttr().Set(0.0)
            self.glow.GetIntensityAttr().Set(0.0)

    def step(self, t):
        """프레임마다 한 번, app.update() 뒤에. 방금 그려진 화면을 받고 다음 프레임의 카메라를 놓는다. 다 찍었으면 False."""
        if self.index >= len(self.shots):
            return False
        shot = self.shots[self.index]
        rolling = t >= shot.t0 - PREROLL / 60
        self.viewport.updates_enabled = rolling
        if not rolling:
            return True
        if t >= shot.t0:
            self.rolling += 1
            if self.scout:
                for k, when in enumerate((shot.t0, (shot.t0 + shot.t1) / 2, shot.t1 - 1 / 60)):
                    if t >= when and (shot.name, k) not in self.taken:
                        self.taken.add((shot.name, k))
                        self.save(self.out / f"{shot.name}_{k}.png")
            elif self.rolling % (60 // FPS) == 1:
                self.writer = self.writer or encoder(self.out / f"{shot.name}.mp4")
                self.writer.stdin.write(self.image().tobytes())
        if t >= shot.t1:
            self.cut()
            return self.index < len(self.shots)
        self.frame(shot, max(t, shot.t0))
        self.mood(t)
        return True

    def image(self):
        data = self.rgb.get_data()
        assert data.shape == (SIZE[1], SIZE[0], 4), f"렌더 크기가 다르다: {data.shape}"
        return data

    def save(self, path):
        from PIL import Image

        Image.fromarray(self.image()[:, :, :3]).save(path)
        print(f"[FILM] {path.name}", flush=True)

    def cut(self):
        if self.writer:
            self.writer.stdin.close()
            assert self.writer.wait() == 0, "ffmpeg가 실패했다"
            print(f"[FILM] {self.shots[self.index].name}.mp4", flush=True)
        self.index, self.rolling, self.aim, self.writer = self.index + 1, 0, None, None

    def close(self):
        if self.writer:
            self.cut()


def encoder(path):
    """표준 입력으로 RGBA 프레임을 받아 mp4로 쓰는 ffmpeg. 모든 프레임이 키프레임이라 편집에서 아무 데나 바로 찾아간다."""
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-"]
    return subprocess.Popen([*command, "-c:v", "libx264", "-preset", "fast", "-crf", "12", "-g", "1", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
