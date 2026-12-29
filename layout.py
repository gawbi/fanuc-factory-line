"""공장 배치와 공정 값의 단일 출처. build_assets.py, sim.py, 각 셀, test_layout.py가 함께 임포트한다.

길이 m, 질량 kg, 각도 rad, 시간 s(시뮬레이션 시간).
월드 좌표: 원점은 CNC 정면 중앙의 바닥. +X가 공정이 흘러가는 방향, +Y가 CNC 안쪽, +Z가 위.

    y
    ^   [ CNC ]                 [OPTi3]
    |   [문|조작반]              [지그]
    0 ---------------------------------------------------------> x
    |     (A)             [불량 상자] (B) [리브 거치대]   (M-10)
    |  [트레이]  [== 벨트1 ==>]       [== 벨트2 ==>][빈]   [AMR] ---> 출하
"""

from math import pi
from pathlib import Path

import numpy as np

import gripper
from kinematics import frame, pose

ROOT = Path(__file__).parent
ASSETS = ROOT / "assets"  # build_assets.py가 만든다
FANUC_URDF = ROOT / "fanuc_robots_urdf"
OPTI3_URDF = Path.home() / "indy-ros2/indy_description/urdf_files/opti3.urdf"
OPTI3_USD = Path.home() / "opti3_welding_scene/posco_torch.usd"  # /World/indy 에 토치까지 조립돼 있다
WAREHOUSE_OFFSET = (6.0, 0.0, 0.0)  # 창고(내부 x -10~9)를 옮겨 라인(x -1.5~13)이 가운데 오게 한다

# ── 로봇 ──────────────────────────────────────────────────────────────────────
ROBOTS = {
    "crx20ia_l": FANUC_URDF / "crx/crx20ia_l/crx20ia_l.urdf",  # CNC 로딩·언로딩 (영상과 같은 기종)
    "crx10ia_l": FANUC_URDF / "crx/crx10ia_l/crx10ia_l.urdf",  # 용접 스테이션 로딩·언로딩
    "m10_12_14d": FANUC_URDF / "m10/m10_12_14d/m10_12_14d.urdf",  # 빈피킹 (M-10iD/12)
}

# ── 그리퍼: Robotiq 2F-140 (gripper.py. 플랜지 좌표계: +X가 툴이 뻗는 방향, 패드는 ±Y로 벌어진다) ──
GRIP_FORCE = 120.0  # 소재를 쥐는 힘 N (2F-140의 최대는 125 N)
CARRY_SPEED = 0.6  # 무언가를 쥐고 있을 때의 관절 이동 속도 상한(관절 속도 한계에 대한 비율)
# 잡는 점(TCP)에서 패드 끝까지. 위에서 집을 때 TCP는 윗면에서 이만큼 아래에 오고, 패드 끝은 거기서 이만큼 더 내려간다.
# 두께 25mm인 베이스에서는 패드가 위쪽 16mm를 물고, 그 끝은 바닥에서 9mm 위에 온다(지그의 위치 결정 턱 6mm보다 높다).
TIP = 0.008

# ── 제품: 베이스(절삭) + 리브(용접). 모양은 models/bracket/make.py로 설계했다 ──────
# 베이스의 소재 블록. x: 그리퍼가 잡는 폭, y: 바이스가 무는 길이, z: 높이. PART_MODEL의 겉치수와 같아야 한다
PART = (0.08, 0.08, 0.025)
# 가공을 마친 베이스의 모양(mm 단위 STL). 윗면만 깎는다: 리브가 앉는 홈, 볼트 구멍 넷, 둘레의 면취.
# 물리는 PART 상자 하나이고, 그리퍼와 바이스는 깎이지 않은 옆면을 문다. 2026-12-02까지 쓰던 밀링 벤치마크 부품은 models/milling-benchmark/에 있다.
PART_MODEL = ROOT / "models/bracket/base.stl"
PART_MASS = round(PART[0] * PART[1] * PART[2] * 7850, 2)  # 깎기 전의 강철 블록 1.26 kg
BASE_MASS = 1.20  # 깎고 난 베이스(CAD 부피에서)
PART_COUNT = 6  # 트레이 칸 수와 같다. 출하된 제품은 소재가 되어 트레이로 돌아와 다시 흐른다
GRASP_DEPTH = PART[2] - TIP  # 위에서 집어 내려놓을 때 놓이는 면에서 TCP까지
# 리브: 베이스 윗면 위로 올라온 부분의 두께(x), 길이(y), 높이(z). 그 아래 3mm는 베이스의 홈에 들어간다.
# shortcut: 홈은 보이기만 하고 물리의 리브는 평평한 윗면에 선다(위치는 로봇이 맞춘다). 홈이 리브를 붙드는 것까지 보려면 베이스와 리브의 충돌체를 볼록 조각으로 나눈다.
RIB = (0.008, 0.06, 0.037)
RIB_MODEL = ROOT / "models/bracket/rib.stl"  # 원점은 베이스 윗면에 닿는 높이의 가운데
RIB_MASS = 0.14
RIB_GRIP = 0.008  # 리브를 위에서 집을 때 리브 윗변에서 TCP까지. 패드 끝은 베이스 윗면에서 21mm 위에 온다
PRODUCT_MASS = round(BASE_MASS + RIB_MASS, 2)  # 용접을 마친 제품 1.34 kg
# 플랜지에서 잡는 점까지 (+X). 2F-140은 닫힐수록 패드가 앞으로 나오므로, 소재를 쥐었을 때(폭 PART[0])를 기준으로 잡는다.
# 다른 굵기를 쥐는 자세는 held()로 그 차이만큼 물러난다.
TCP = gripper.tip(PART[0]) - TIP

# ── CNC (DNM 5700급 수직 머시닝센터. 외형 치수는 근사값이다) ──────────────────
CNC_SIZE = (2.4, 2.3, 2.6)
DOOR_HALF = 0.45  # 문 개구부는 x -0.45~0.45
DOOR_Z = (0.72, 1.95)
DOOR_TRAVEL = 0.92  # 문은 -X로 밀려 열린다
# 닫혔을 때 손잡이 막대(세로, 위가 트여 있다) 중심. 윗끝(1.06)이 로봇이 소재를 들고 오가는 높이(1.2 이상)보다 낮아야 한다.
# 1.15에 두었을 때는 문이 열린 동안 트레이 먼 열에서 오던 소재가 손잡이 윗끝에 걸려 손 안에서 돌았다.
# 문짝 앞면(y -0.05)에서 0.17 앞으로 나와 있다. 0.11일 때는 손잡이를 잡은 로봇의 손목(J5) 하우징이 문틀을 문질러,
# 닫고 떠나는 길에 문을 14mm 다시 끌고 갔다.
DOOR_HANDLE = (0.40, -0.22, 0.95)
DOOR_HANDLE_LENGTH = 0.22
DOOR_HANDLE_WIDTH = 0.025  # 손잡이 막대의 굵기(그리퍼가 무는 폭)
TABLE_TOP = 0.85
VISE_BED = 0.90  # 소재가 놓이는 면
VISE_XY = (0.0, 0.44)  # 물렸을 때 소재 중심
JAW_GAP = 0.016  # 열렸을 때 두 조 사이의 여유(소재 길이보다 이만큼 넓다). 소재는 그 가운데에 내려놓는다
JAW_FORCE = 600.0  # 클램핑 힘 N
JAW_HEIGHT = 0.02  # 조의 높이. 소재(25mm)가 5mm 올라와 있어야 공구가 윗면을 훑을 때 조를 건드리지 않는다
CLAMP_HANDLE = (0.0, 0.21, 0.99)  # 바이스 앞에 세운 축 위의 T자 레버 중심. 위에서 잡고 돌린다. X 방향이면 풀림, Y 방향이면 조임
CLAMP_HANDLE_WIDTH = 0.02  # 레버 막대의 굵기
CLAMP_TURN = np.radians(88)  # 조일 때 돌리는 각. 멈춤턱(95도)에 닿기 전에 선다
CONSOLE_TOP = 1.03  # 조작반 아래로 나온 수평 콘솔의 윗면
# 사이클 스타트 버튼의 윗면 중심. 콘솔 위에 있어 위에서 누른다. 조작반 면(y -0.12)에서 0.24 떨어져 있어야 한다:
# CRX는 손목이 전완 중심선에서 0.15 옆으로 비켜나 있어, 가까우면 전완이 조작반 본체에 부딪힌다.
BUTTON = (0.78, -0.36, CONSOLE_TOP + 0.02)
BUTTON_TRAVEL = 0.008
BUTTON_PRESS = 0.006  # 로봇이 누르는 깊이. 바닥(0.008)까지 밀지 않는다
CUT_TIME = 12.0  # 가공 시간(실제보다 줄였다)

# ── 로봇 A: CRX-20iA/L (CNC 앞) ───────────────────────────────────────────────
A_BASE, A_YAW = (0.0, -0.62, 0.75), pi / 2
TRAY_XY, TRAY_TOP = (-0.85, -0.80), 0.80
TRAY_SLOTS = [(TRAY_XY[0] + x, TRAY_XY[1] + y) for y in (0.14, 0.0, -0.14) for x in (0.07, -0.07)]  # 로봇에 가까운 칸부터

# ── 벨트 ──────────────────────────────────────────────────────────────────────
BELT_Y, BELT_TOP, BELT_WIDTH, BELT_SPEED = -1.10, 0.80, 0.30, 0.25
BELT1 = (0.30, 3.10)  # x 범위
BELT1_DROP, BELT1_PICK = 0.55, 2.90  # A가 올리는 곳, B가 집는 곳(여기 닿으면 벨트가 선다)
BELT2 = (4.10, 6.50)
BELT2_DROP = 4.35
BELT2_SPEED = 0.40  # 끝에서 소재를 빈 안쪽으로 던져 넣으려고 벨트1보다 빠르다

# ── 용접 스테이션: 로봇 B(CRX-10iA/L) + OPTi3 ────────────────────────────────
B_BASE, B_YAW = (3.55, -0.50, 0.75), 0.0
JIG_XY, JIG_TOP = (3.55, 0.30), 0.85
RACK_XY, RACK_TOP = (4.25, -0.10), 0.85  # 리브 거치대의 윗면 가운데. 로봇 B의 home 옆이다
RACK_MODEL = ROOT / "models/bracket/rack.stl"
RIB_SLOTS = [(RACK_XY[0] + (k - (PART_COUNT - 1) / 2) * 0.05, RACK_XY[1]) for k in range(PART_COUNT)]  # 리브 k는 베이스 k의 짝이다
# 리브 클램프: 지그에 단 공압 패드 한 쌍이 리브의 양 끝(±Y)을 물어, 가접이 리브를 붙들 때까지 세워 둔다(rib_clamp.py).
# 열렸을 때 패드의 무는 면은 지그 한가운데에서 CLAMP_OPEN만큼 떨어져 있다. 그 사이로 베이스(반 길이 40mm)가 내려오고, 로봇 B의 손가락은 ±X에서 문다
CLAMP_OPEN = 0.052
CLAMP_PAD = (0.010, 0.006, 0.014)  # 패드의 폭, 두께, 높이. 리브(두께 8mm)보다 조금 넓다
CLAMP_UP = 0.012  # 베이스 윗면에서 패드 가운데까지. 패드 윗변(19mm)이 리브를 쥔 로봇 B의 패드 끝(21mm)보다 낮다
# 불량 상자: 용접 검사에서 떨어진 제품을 로봇 B가 벨트2 대신 여기에 놓는다. 리브 거치대의 맞은편(로봇 B의 -X쪽)이고, 두 개가 들어간다
NG_XY, NG_TOP = (2.85, -0.10), 0.80
NG_SLOTS = [(NG_XY[0], NG_XY[1] + y) for y in (0.06, -0.06)]
WELDER_BASE, WELDER_YAW = (3.55, 0.75, 0.95), -pi / 2  # 지그에서 0.45m. OPTi3는 팔이 짧아 0.65m면 닿지 않는다
TORCH_AXIS = (0.7071, 0.0, 0.7071)  # 6번 링크 기준 노즐 방향(45도 꺾인 토치 목). 토치 메시에서 잰 값
# 용접 시편: OPTi3 옆(월드 +X로 0.6m)에 고정해 둔 T이음 필릿 판. 치수는 Welding-Robot 저장소의 fillet_t 시편과 같다(seam.py).
# COUPON은 시편 좌표계의 명목 자세다: 원점이 이음매 시작점, x가 이음매 방향(월드 -Y), y가 웹 쪽(월드 +X), 바닥 판 윗면이 z = 0.
# 자리는 이음매 300mm 전체에 관절 여유 0.7rad로 닿는 곳을 골랐다(로봇에서 0.6m, 로봇 밑면보다 0.2m 아래. 0.5m보다 가깝거나 높으면 3번 관절이 한계에 닿는다).
COUPON_SEAM = 0.30
COUPON_BASE, COUPON_WEB = (0.20, 0.010), (0.10, 0.010)  # 바닥 판의 폭과 두께, 웹의 높이와 두께
COUPON = pose((WELDER_BASE[0] + 0.60, WELDER_BASE[1] + COUPON_SEAM / 2, WELDER_BASE[2] - 0.20), np.array(((0, 1, 0), (-1, 0, 0), (0, 0, 1)), float))
TORCH_PUSH = np.radians(10)  # 진행 방향으로 기울이는 각(전진법)
EYE_BACK, EYE_SIDE = 0.12, 0.05  # 토치 옆 뎁스 카메라의 렌즈 자리: 토치 끝에서 노즐 축을 거슬러 12cm, 옆으로 5cm (torch_eye.py)
EYE_SIZE, EYE_FOV = (480, 360), np.radians(50)  # 그 카메라의 영상 크기와 가로 화각. 0.3m 위에서 화소 하나가 0.6mm
# 카메라 좌표계(x: 토치 반대쪽 옆, y: 그 둘에 수직, z: 보는 방향)를 툴 좌표계(x: 노즐 축, y: 옆)에서 본 방향. 카메라의 자세는 툴 자세 @ pose((-EYE_BACK, EYE_SIDE, 0), EYE_AXES)
EYE_AXES = np.array(((0, 0, 1), (1, 0, 0), (0, 1, 0)), float)
TORCH_WORK = np.radians(45)  # 필릿 용접에서 노즐이 눕는 각. 베이스와 리브가 만드는 구석(90도)을 반으로 가른다
SEAM = RIB[1]  # 용접선 길이. 리브 양쪽 밑동을 따라 한 줄씩, 모두 두 줄이다(T이음 필릿)
# 용접 조건(진행 속도, 미는 각, 띄우는 거리, 위빙)은 Welding-Robot 저장소의 규칙 전문가 값이다(sim_errors/config/part_errors.yaml의 expert. 그쪽에서도 가정치다).
WELD_SPEED = 0.005  # 진행 속도 m/s
STANDOFF = 0.002  # 와이어 끝(툴 원점 weld_tip)에서 용접선까지. 노즐(반지름 10.6mm)은 그보다 57mm 뒤에 있어 리브와 베이스에 닿지 않는다(토치 메시에서 잰 값)
WEAVE_HZ = 1.0  # 위빙 패스에서 토치가 1초에 좌우로 오가는 횟수
# 용접선 하나를 두 번 지난다: 뿌리 패스(직선)로 구석을 채우고, 그 위를 위빙 패스로 덮은 뒤, 끝에서 조금 되돌아와 크레이터를 메운다.
ROOT_LEG, CAP_LEG = 0.0035, 0.006  # 뿌리 패스만 놓였을 때와 위빙 패스가 덮은 뒤의 비드 다리 길이
CRATER_BACK, CRATER_TIME = 0.003, 0.4  # 끝에서 되돌아오는 거리 m, 거기서 아크를 켠 채 머무는 시간 s
# 가접: 본용접 전에 리브를 붙들어 두는 짧은 비드. 용접선마다 양 끝에서 8mm 들어온 자리에 하나씩 놓는다(용접선 둘에 모두 네 점).
# (용접선을 따라 간 가운데 자리, 길이, 높이) m. 높이는 구석에서 겉면까지이고, 뿌리 패스는 그 위를 지날 때 높이만큼 토치를 올린다
TACKS = ((0.012, 0.008, 0.003), (SEAM - 0.012, 0.008, 0.003))
# 시편은 가접된 채로 온다(Welding-Robot의 시편과 같다: 2~4개, 길이 10~20mm, 높이 1~3mm). 로봇은 이 값을 모르고 카메라로 잰다
COUPON_TACKS = ((0.030, 0.015, 0.0025), (0.150, 0.015, 0.0025), (0.270, 0.015, 0.0025))
# 자유 작업대(티칭 없는 용접 시험, sim.py --free): OPTi3의 -X 쪽 0.40m에 둔 빈 작업대. 가접된 제품을 FREE_ZONE 안의 아무 자리에 아무 방향으로 놓으면,
# OPTi3가 카메라로 훑어 용접선을 찾고(cloud_seam.py) 그 선에서 토치 자세를 내어 용접한다. 로봇이 아는 것은 작업대의 자리와 FREE_SIDE뿐이다.
FREE_XY, FREE_TOP = (WELDER_BASE[0] - 0.40, WELDER_BASE[1]), 0.85
# 제품을 놓는 범위: 작업대 가운데에서 ±x, ±y(m), 리브의 길이 방향이 로봇 쪽을 볼 때를 0으로 한 ±각도. 이 안에서는 훑는 자세와 두 줄 용접에 모두 닿는다(test_layout.py).
# 더 돌려 놓으면 로봇에서 먼 쪽 밑동에 토치를 댈 수 없다(±30도에서 구석 자리부터, 0.45m 떨어진 작업대에서는 ±20도부터 닿지 않았다. 실측)
FREE_ZONE = (0.04, 0.05, np.radians(20))
FREE_SIDE = (0, -1, 0)  # 이 작업대에서 툴의 옆(y축)을 두는 방향. 지그에서 쓰는 (1, 0, 0)을 로봇 둘레로 작업대 쪽으로 돌린 것이다
SCAN_TILT, SCAN_FAR = np.radians(30), 0.22  # 옆에서 훑을 때 카메라가 수직에서 기운 각, 보는 점까지의 거리. 35도·0.24m는 팔이 닿지 않는 자리가 더 많았다(실측)
# 아크가 붙지 않을 때(용접기가 전류를 알리지 않는다): 와이어를 다시 내보내고 모두 ARC_TRIES번 켜 본다. 끝내 안 붙으면 그 제품의 용접을 그만둔다.
# 용접이 REJECT_STOP번 연달아 잘못되면(불량이거나 그만뒀거나) 용접 프로그램을 세운다: 제품이 아니라 용접기 쪽 문제로 본다
# TODO(human): 둘 다 가정한 값이다. 현장의 방침(몇 번까지 다시 켜 볼지, 불량이 몇 개 이어지면 라인을 세울지)에 맞춘다.
ARC_TRIES, REJECT_STOP = 3, 2

# ── 빈피킹 + AMR ──────────────────────────────────────────────────────────────
BIN_INNER, BIN_FLOOR, BIN_WALL = (0.50, 0.44), 0.42, 0.08  # 벨트2 끝에서 0.38m 아래로 떨어진다
BIN_XY = (BELT2[1] + BIN_INNER[0] / 2, BELT_Y)  # 빈의 안쪽 벽이 벨트 끝에 맞닿는다
M10_BASE, M10_YAW = (7.35, -0.40, 0.30), -pi / 2
AMR_WHEEL_RADIUS, AMR_HALF_TRACK, AMR_AXLE_Z = 0.081, 0.28963, 0.081  # iw.hub 실측
AMR_DECK = (-0.26, 0.231)  # 구동축에서 상판 중심까지 x, 상판 윗면 z
AMR_DOCK, AMR_SHIP = (8.36, -1.20), (12.6, -1.20)  # 구동축 위치. +X를 보고 서고, 돌지 않고 앞뒤로만 다닌다
TOTE_INNER, TOTE_WALL, TOTE_FLOOR = (0.56, 0.46), 0.10, AMR_DECK[1] + 0.015
TOTE_XY = (AMR_DOCK[0] + AMR_DECK[0], AMR_DOCK[1])  # 도킹했을 때 상자 중심
TOTE_SLOTS = [(TOTE_XY[0] + x, TOTE_XY[1] + y) for y in (0.11, -0.11) for x in (-0.17, 0.0, 0.17)]
UNLOAD_TIME = 3.0  # 출하 스테이션에서 상자를 비우는 시간
DEPART_KG = 4.0  # 상자가 이 무게를 넘으면 AMR이 출하 스테이션으로 떠난다 (제품 3개 = 4.02 kg)

# ── 화재와 소방 로봇 Spot ─────────────────────────────────────────────────────
SPOT_DOCK, SPOT_DOCK_YAW = (3.6, -4.6), pi / 2  # 벨트 남쪽의 빈 바닥에서 라인을 바라보고 기다린다
# 불이 날 수 있는 로봇: 이름 -> (불이 타는 자리, Spot이 서서 분사하는 자리).
# Spot은 직선으로만 걷는다. 분사 자리는 전부 벨트 남쪽 통로(y -2.3 이하)라서 설비 사이로 들어가지 않는다.
FIRE_SPOTS = {
    "A": ((A_BASE[0], A_BASE[1], A_BASE[2] - 0.15), (-0.15, -2.3)),  # CNC 앞 로봇. 트레이와 벨트1 사이로 쏜다
    "B": ((B_BASE[0], B_BASE[1], B_BASE[2] - 0.15), (3.55, -2.4)),  # 용접 셀. 두 벨트 사이로 쏜다
    "C": ((M10_BASE[0], M10_BASE[1], M10_BASE[2] + 0.15), (7.2, -2.8)),  # 빈피킹 로봇. 빈과 AMR 사이로 쏜다
}
FIRE_AMR_STAND = (-0.3, -2.0)  # AMR은 움직이므로 그때의 AMR 위치에서 이만큼 떨어져 선다
SPRAY_TIME = 6.0  # 분사 시간. 이 동안 불이 줄어들어 꺼진다


# ── 가르친 점 (월드 기준 툴 자세) ─────────────────────────────────────────────
def down(xyz, pinch=(1, 0, 0)):
    """툴이 아래를 보고, 손가락은 pinch 방향으로 벌어진다."""
    return frame((0, 0, -1), pinch, xyz)


def lift(target, height):
    """target에서 월드 Z로 height만큼 올린 자세."""
    out = target.copy()
    out[2, 3] += height
    return out


def back(target, distance):
    """target에서 툴 축 반대로 distance만큼 물러난 자세."""
    out = target.copy()
    out[:3, 3] -= distance * target[:3, 0]
    return out


def held(target, width):
    """폭이 width인 것을 쥐었을(또는 width까지 닫았을) 때 잡는 점이 target에 오게 하는 자세."""
    return back(target, gripper.tip(width) - gripper.tip(PART[0]))


def on_surface(xy, top, height=PART[2]):
    """top 높이의 면 위 xy에 놓인(놓을) 소재를 위에서 집는 자세. height는 소재의 세로 치수."""
    return down((xy[0], xy[1], top + height - TIP))


def torch(point, travel, lean=None, up=(0, 0, 1), side=(1, 0, 0)):
    """용접선 위 point에 토치를 대는 자세. 노즐은 아래를 보되 진행 방향(travel)으로 TORCH_PUSH만큼 기운다.

    lean(up에 수직인 단위 벡터)을 주면 필릿 자세다: 노즐이 그쪽으로 TORCH_WORK만큼 누워 구석을 겨눈다.
    up은 용접선이 놓인 면의 법선(기본은 수평면), side는 툴의 옆(y축)을 두는 방향이다.
    """
    travel = np.asarray(travel) / np.linalg.norm(travel)
    axis = -np.asarray(up, float) if lean is None else np.sin(TORCH_WORK) * np.asarray(lean) - np.cos(TORCH_WORK) * np.asarray(up)
    axis = np.cos(TORCH_PUSH) * axis + np.sin(TORCH_PUSH) * travel
    return frame(axis, side, np.asarray(point) - STANDOFF * axis)


def view(target, toward, far, side=(1, 0, 0)):
    """토치 옆 카메라가 target을 toward 방향으로 far(m)만큼 떨어져서 보게 하는 툴 자세. side는 툴의 옆(영상의 가로)을 두는 방향."""
    tool = frame(toward, side, (0, 0, 0))
    tool[:3, 3] = np.asarray(target) - (far - EYE_BACK) * tool[:3, 0] - EYE_SIDE * tool[:3, 1]
    return tool


def process(gap):
    """이음의 틈새(m)에 맞춘 용접 조건: (위빙 진폭 m, 진행 속도 m/s). 틈새가 넓을수록 넓게 흔들고 천천히 간다."""
    # TODO(human): Welding-Robot의 규칙 전문가가 쓰는 가정치 그대로다(진폭은 1mm에 틈새를 더하고 3mm까지, 속도는 틈새 1mm마다 15% 줄이고 절반까지).
    # 실제 용접 절차서(WPS)의 값이 있으면 여기에 넣는다.
    return min(0.003, 0.001 + gap), WELD_SPEED * max(0.5, 1 - 150 * gap)


def defective(covered, odd=None):
    """용접 검사 결과로 불량인지 정한다. covered는 용접선마다 비드가 덮은 비율(0~1) 둘이고, 검사하지 못했으면(보호 유리 오염) None이다.

    odd는 용접선마다 비드의 겉모습이 정상 비드와 다른 구간의 비율(0~1) 둘이다(bead.py). 보지 못했으면 None이다.
    """
    # TODO(human): 지금은 한 줄이라도 90%를 못 덮었거나 겉모습이 다른 구간이 10%(6mm)를 넘으면 불량이고, 검사하지 못한 제품은 통과시킨다.
    # 현장의 판정 기준으로 바꾼다(예: 검사하지 못한 것도 불량으로 볼지, 용접선마다 기준을 달리할지, 겉모습이 다른 짧은 구간을 얼마나 봐줄지).
    return covered is not None and min(covered) < 0.9 or odd is not None and max(odd) > 0.1


def weave(length, gap=0.0):
    """위빙 패스에서 토치가 겨누는 점이 가는 길: (용접선을 따라 간 거리, 옆으로 벗어난 거리) 목록(m)과, 그 길을 지나는 데 걸리는 시간(s).

    옆으로 벗어난 거리는 +가 리브 쪽 토(위), -가 베이스 쪽 토(아래)다. 점은 같은 시간 간격으로 찍는다(Arm.trace는 구간마다 같은 시간을 쓴다).
    사인 위빙이다(Welding-Robot의 규칙 전문가와 같다). 숙련 용접사의 운봉을 규칙으로 옮긴 것이고, 시연 데이터로 학습한 것은 아니다.
    """
    amp, speed = process(gap)
    seconds = length / speed
    t = np.linspace(0, seconds, round(seconds * WEAVE_HZ * 16) + 1)  # 한 번 오가는 동안 16점
    return list(zip(speed * t, amp * np.sin(2 * np.pi * WEAVE_HZ * t))), seconds


def door_grasp(opened):
    """문 손잡이를 위에서 내려 잡는 자세. opened는 0(닫힘)~1(열림).

    정면에서 잡으면 문을 미는 동안 손목이 로봇 베이스 축 바로 앞(0.2m)을 가로질러 어깨 특이점에 걸린다.
    """
    x, y, z = DOOR_HANDLE
    return held(down((x - opened * DOOR_TRAVEL, y, z + DOOR_HANDLE_LENGTH / 2 - TIP), pinch=(-1, 0, 0)), DOOR_HANDLE_WIDTH)


def clamp_grasp(turned):
    """클램프 레버를 위에서 잡는 자세. turned는 0(풀림)~1(조임). 조일 때는 위에서 보아 시계 방향으로 돌린다.

    레버가 X 방향으로 누워 있을 때 손가락은 그 양옆(Y)을 문다. 잡은 채 손목(J6)만 돌리면 레버가 따라 돈다.
    """
    angle = turned * CLAMP_TURN
    return held(down(CLAMP_HANDLE, pinch=(np.sin(angle), np.cos(angle), 0)), CLAMP_HANDLE_WIDTH)


# 닫은 손가락 끝으로 버튼을 위에서 누른다. 로봇 A의 자세가 전부 "툴이 아래"라서 일 사이에 손목이 크게 돌 일이 없다.
BUTTON_PUSH = held(down((BUTTON[0], BUTTON[1], BUTTON[2] - BUTTON_PRESS + TIP), pinch=(-1, 0, 0)), 0.0)
# 로봇 A의 자세는 전부 -X 쪽으로 문다(J6가 0 근처인 편한 쪽). 섞어 쓰면 문 앞에서 손목이 반 바퀴 돈다.
A_HOME = down((0.0, -0.30, 1.35), pinch=(-1, 0, 0))
DOOR_FRONT = down((0.0, -0.22, 1.25), pinch=(-1, 0, 0))  # 문 앞 대기점. 여기서 기계 안으로 직선으로 드나든다
VISE_GRASP = down((VISE_XY[0], VISE_XY[1], VISE_BED + GRASP_DEPTH), pinch=(-1, 0, 0))
# 양쪽 조에서 8mm씩 띄워 놓는다. 2mm만 띄웠을 때는 손 안에서 조금 밀린 소재가 조 윗면에 걸려, 내려가는 팔에 눌려 세로로 섰다.
VISE_PLACE = down((VISE_XY[0], VISE_XY[1] - JAW_GAP / 2, VISE_BED + GRASP_DEPTH + 0.001), pinch=(-1, 0, 0))
VISE_ABOVE = lift(VISE_GRASP, 0.18)
BELT1_PLACE = on_surface((BELT1_DROP, BELT_Y), BELT_TOP + 0.002)
B_HOME = down((4.15, -0.50, 1.25))
JIG_PLACE = on_surface(JIG_XY, JIG_TOP + 0.001)
BELT2_PLACE = on_surface((BELT2_DROP, BELT_Y), BELT_TOP + 0.002)
M10_HOME = down((M10_BASE[0], -1.05, 0.95))
WELDER_HOME = torch((JIG_XY[0], JIG_XY[1] + 0.20, JIG_TOP + 0.33), (0, 1, 0))  # 지그 위를 비워 둔다(로봇 B가 드나든다)
# 용접 전에 토치 옆 카메라로 이음을 내려다보는 자세. 노즐이 똑바로 아래를 보고, 카메라가 지그 한가운데의 0.32m 위에 온다.
WELDER_LOOK = frame((0, 0, -1), (1, 0, 0), (JIG_XY[0] - EYE_SIDE, JIG_XY[1], JIG_TOP + PART[2] + 0.20))
