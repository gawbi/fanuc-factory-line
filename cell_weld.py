"""용접 셀: CRX-10iA/L(로봇 B)이 벨트1의 베이스를 지그에 올리고 그 홈에 리브를 세우면, OPTi3가 리브 양쪽을 필릿 용접하고, 로봇 B가 벨트2에 올린다.

두 로봇은 지그 위 공간을 번갈아 쓴다. 로봇 B가 물러난 뒤에야 용접을 시작하고, 토치가 물러난 뒤에야 집으러 간다.
리브는 지그의 클램프가 붙든다(rib_clamp.py): 로봇 B가 홈에 세우고 손가락을 벌리면 양 끝을 물고, 가접 네 점이 다 놓이면 푼다.
첫 가접의 아크가 붙는 순간부터 리브는 베이스와 한 몸이다(parts.fuse).
용접 순서: 양쪽 밑동의 두 끝에 가접(layout.TACKS) -> 용접선마다 뿌리 패스와 위빙 패스. 뿌리 패스는 가접 위를 지날 때 그 높이만큼 토치를 올린다.
아크가 붙지 않으면 ARC_TRIES번까지 다시 켜 보고, 끝내 안 붙으면 그 제품의 용접을 그만둔다(Misfire).
용접을 마친 이음은 카메라로 검사해 불량을 가리고(layout.defective), 불량은 로봇 B가 벨트2 대신 불량 상자에 넣는다.
검사는 둘이다: 비드가 용접선을 끝까지 덮었는가(torch_eye.inspect), 비드의 겉모습이 정상 비드와 같은가(bead.py. 정상 비드만 보고 배운 모델).
용접이 REJECT_STOP번 연달아 잘못되면 용접 프로그램을 세운다.

OPTi3 옆에는 300mm T이음 필릿 시편이 고정돼 있다. 라인의 첫 소재가 오기 전에 OPTi3가 그 이음매를 한 번 용접한다(weld_coupon):
용접 전에 이음매를 카메라로 훑어 단면을 재고, 학습 정책(Welding-Robot의 base-v1)이 낸 보정을 추정 경로에 더해 따라간다(seam.py).
시편은 세 군데가 가접된 채로 온다(layout.COUPON_TACKS). 로봇은 그 자리와 높이를 모르고, 훑을 때 함께 재서 그 위에서는 토치를 올린다.

티칭 없는 용접 시험(sim.py --free, free_weld): OPTi3 옆의 빈 작업대에 가접된 제품을 아무렇게나 놓고, 카메라로 세 번 찍은 점군에서 용접선을 찾아(cloud_seam.py)
그 선과 두 판의 법선에서 토치 자세를 내어 용접한다. 제품이 놓인 자리도, 방향도, 치수도 쓰지 않는다. 작업대는 이 시험에서만 놓는다.

토치 옆에는 뎁스 카메라가 있다(torch_eye.py). 용접 전에 셔터를 열어 이음을 내려다보고, 셔터가 닫힌 것을 잰 각도로 확인한 뒤에만 아크를 켠다.
셔터가 말을 듣지 않으면 용접 프로그램만 선다(나머지 셀은 계속 돈다). 아크가 켜진 동안은 에어 퍼지가 돌고, 보호 유리의 오염이 쌓인다.
"""

from collections import Counter
from itertools import chain

import cv2
import numpy as np
from pxr import Gf, UsdGeom, UsdLux

import bead
import cloud_seam
import seam
import shapes
import stripe
from arm import EMPTY, Arm
from cell import Cell, Fault
from kinematics import frame, pose, rot
from layout import (
    ARC_TRIES,
    B_BASE,
    B_HOME,
    B_YAW,
    BELT2_DROP,
    BELT_TOP,
    BELT_Y,
    COUPON,
    COUPON_BASE,
    COUPON_SEAM,
    COUPON_TACKS,
    COUPON_WEB,
    CRATER_BACK,
    CRATER_TIME,
    EYE_SIDE,
    FREE_SIDE,
    FREE_TOP,
    FREE_XY,
    FREE_ZONE,
    JIG_PLACE,
    JIG_TOP,
    JIG_XY,
    NG_SLOTS,
    NG_TOP,
    NG_XY,
    PART,
    PART_COUNT,
    RACK_MODEL,
    RACK_TOP,
    RACK_XY,
    REJECT_STOP,
    RIB,
    ROOT_LEG,
    SCAN_FAR,
    SCAN_TILT,
    SEAM,
    STANDOFF,
    TACKS,
    TORCH_PUSH,
    TRAY_SLOTS,
    TRAY_TOP,
    WEAVE_HZ,
    WELD_SPEED,
    WELDER_BASE,
    WELDER_HOME,
    WELDER_LOOK,
    WELDER_YAW,
    defective,
    lift,
    down,
    torch,
    view,
    weave,
)
from parts import GLOW, RIPPLE
from rib_clamp import RibClamp
from torch_eye import GLASS_ALERT, TorchEye

OPENING = PART[0] + 0.03
RIB_OPENING = RIB[0] + 0.024  # 리브를 집으러 갈 때 벌리는 폭. 거치대의 옆 리브(50mm 간격)와 손가락 바깥 면 사이에 10mm가 남는다
RIB_FORCE = 40.0  # 0.14kg짜리 얇은 판이라 약하게 쥔다 N
# 시편을 훑을 때 토치를 세우는 자리(이음매를 따라 m). 카메라는 토치보다 EYE_SIDE만큼 지나온 쪽을 보고, 한 장에서 보는 자리 앞뒤 SCAN_HALF를 쓴다
COUPON_SCAN, SCAN_HALF = (0.095, 0.185, 0.275, 0.305), 0.045
SCAN_LIFT = 0.03  # 훑을 때 와이어 끝을 구석에서 이만큼 더 띄운다
COUPON_LEG = 0.006  # 시편에 놓는 비드의 다리 길이
IGNITE = 0.3  # 아크를 켠 뒤 제자리에서 기다리는 시간 s. 용접기가 점화(전류)를 알릴 때까지에 해당한다. 실제 용접기가 없어 정해진 시간으로 대신한다
SPARK, REFEED = 3, 0.6  # 아크가 붙지 않을 때: 와이어가 닿는 순간의 불꽃이 보이는 프레임 수, 와이어를 다시 내보내고 또 켜기까지 s
# 아크가 켜진 동안 토치 끝이 명령한 자리에서 TRACK_LIMIT 넘게 벗어난 채 TRACK_TIME이 지나면 아크를 끄고 용접 프로그램을 세운다.
# 평소에는 0.5mm를 넘지 않는다. 팔이 무언가에 막히면 수 cm가 벌어진다(받침 기둥에 손목이 걸렸을 때 3번 관절이 0.1rad 못 미쳤다)
TRACK_LIMIT, TRACK_TIME = 0.002, 0.3
# 아크 중 추적(track_coupon). RUN_IN: 아크를 켜기 전에 센서로 먼저 지나가며 재는 길이(줄무늬가 토치보다 앞서 있는 만큼과 단면을 재는 폭의 반).
# HOVER: 그때 와이어 끝을 구석에서 띄우는 높이. BLIND: 용접하는 동안 잰 단면이 제자리(토치 앞 30mm)보다 이만큼 넘게 뒤처지면 센서가 이음매를 놓친 것으로 본다
RUN_IN, HOVER, BLIND = stripe.LEAD + 0.006, 0.005, 0.015


def seam_aim(start, end, lean, up=(0, 0, 1), side=(1, 0, 0)):
    """필릿 용접선(start -> end) 위에서 쓰는 것 셋: 토치 자세를 내는 aim, 툴 자세에서 지나온 비율을 내는 progress, 용접선의 길이.

    lean은 구석을 향한 방향(바닥 쪽 판 위에서 용접선에 수직), up은 바닥 쪽 판의 법선(기본은 수평면), side는 툴의 옆을 두는 방향이다(layout.torch).
    """
    travel, up = end - start, np.asarray(up, float)
    long = float(np.linalg.norm(travel))
    unit = travel / long
    out = ROOT_LEG / np.sqrt(2)  # 위빙의 가운데는 구석에서 이만큼 나와 있다(뿌리 패스가 놓은 비드의 겉면)
    toward_rib, outward = (lean + up) / np.sqrt(2), (up - lean) / np.sqrt(2)

    def aim(along, across=None, off=0.0):
        """용접선을 따라 along만큼 간 자리를 겨눈 토치 자세. across를 주면 위빙 패스다: 리브 쪽 토(+)와 베이스 쪽 토(-) 사이. off만큼 구석에서 물러난다(가접 위)."""
        point = start + unit * along + outward * off
        return torch(point if across is None else point + outward * out + toward_rib * across, travel, lean, up, side)

    def progress(tool):
        """노즐이 겨누는 점이 용접선을 지나온 비율."""
        return float(np.clip(np.dot(tool[:3, 3] + STANDOFF * tool[:3, 0] - start, unit) / long, 0, 1))

    return aim, progress, long


def root_path(aim, long=SEAM):
    """뿌리 패스에서 지나는 토치 자세들(1mm마다. Arm.trace가 같은 시간 간격으로 지난다). 가접 위에서는 그 높이만큼 구석에서 물러난다. long은 용접선의 길이."""
    return [aim(at, off=float(seam.tack_height(at, TACKS))) for at in np.arange(1, round(long * 1000) + 1) / 1000]


def tack_time(long, high):
    """가접 하나를 놓는 시간 s. 뿌리 패스보다 작은 비드라 단면적의 비만큼 빨리 지난다(와이어를 보내는 속도는 같다)."""
    return long / WELD_SPEED * (high / ROOT_LEG) ** 2


class Misfire(Fault):
    """아크가 끝내 붙지 않았다. 제품을 용접하던 중이면 weld가 받아 그 제품만 그만두고, 시편에서 나면 용접 프로그램이 선다."""


class WeldCell(Cell):
    name = "용접"
    finished = False  # 혼자 도는 시험(sample, free)을 마쳤다. sim.py가 보고 끝낸다

    def __init__(self, stage, parts, line, glass=0.0, stuck_shutter=False, coupon=True, misfire=(), starve=(), track=False):
        """glass는 보호 유리의 처음 오염도(0~1), stuck_shutter는 셔터 고장 시험(sim.py --glass, --stuck-shutter). coupon을 끄면 시편을 용접하지 않는다.
        track이면 시편을 미리 훑지 않고 용접하면서 줄 레이저 센서로 따라간다(sim.py --track, track_coupon).

        misfire는 점화 실패 시험이다(sim.py --misfire): 아크가 붙지 않을 점화의 번호들(1부터 센다). 같은 번호가 여러 번 나오면 그만큼 연달아 붙지 않는다.
        starve는 송급 불량 시험이다(sim.py --starve): 몇 번째로 용접하는 제품에서(1부터) 첫 용접선의 위빙 패스에 살이 붙지 않게 할지.
        """
        self.stage, self.parts, self.line, self.track = stage, parts, line, track
        self.starved, self.lays = set(starve), 0  # 살이 붙지 않을 제품의 순번, 지금까지 용접을 시작한 제품 수
        self.misfires, self.ignitions = Counter(misfire), 0  # 붙지 않을 점화 번호 -> 횟수, 지금까지 점화한 횟수
        self.rejects, self.streak = 0, 0  # 불량으로 뺀 제품 수, 용접이 연달아 잘못된 횟수
        self.eye, self.eye_options = None, (glass, stuck_shutter)
        self.burning, self.alerted = False, False  # 아크가 켜져 있다, 유리 교체를 이미 알렸다
        self.astray = 0.0  # 토치 끝이 명령한 자리에서 벗어난 채 지난 시간 s
        jx, jy = JIG_XY
        shapes.box(stage, "/World/Jig/stand", (0.5, 0.42, JIG_TOP - 0.015), (jx, jy, (JIG_TOP - 0.015) / 2), "frame")
        shapes.box(stage, "/World/Jig/plate", (0.34, 0.30, 0.015), (jx, jy, JIG_TOP - 0.0075), "steel")
        # 위치 결정 턱. 낮아서(6mm) 손가락 끝(면에서 10mm 위)이 걸리지 않는다. 소재는 턱에서 2mm 띄워 놓는다.
        shapes.box(stage, "/World/Jig/stop_back", (0.05, 0.012, 0.006), (jx, jy + PART[1] / 2 + 0.008, JIG_TOP + 0.003), "yellow")
        shapes.box(stage, "/World/Jig/stop_side", (0.012, 0.05, 0.006), (jx + PART[0] / 2 + 0.008, jy, JIG_TOP + 0.003), "yellow")
        self.jaws = RibClamp(stage)
        # 불량 상자: 낮은 테두리(20mm)를 두른 빨간 받침. 테두리가 손가락 끝(바닥에서 9mm)보다 높아서, 손가락이 내려오는 자리보다 넓게 잡았다
        nx, ny = NG_XY
        shapes.box(stage, "/World/Reject/stand", (0.26, 0.30, NG_TOP - 0.01), (nx, ny, (NG_TOP - 0.01) / 2), "frame", round=0.01)
        shapes.box(stage, "/World/Reject/floor", (0.26, 0.30, 0.01), (nx, ny, NG_TOP - 0.005), "estop")
        for name, size, (dx, dy) in (("east", (0.008, 0.30), (0.126, 0)), ("west", (0.008, 0.30), (-0.126, 0)), ("north", (0.244, 0.008), (0, 0.146)), ("south", (0.244, 0.008), (0, -0.146))):
            shapes.box(stage, f"/World/Reject/{name}", (*size, 0.02), (nx + dx, ny + dy, NG_TOP + 0.01), "estop")
        # 리브 거치대: 홈이 여섯 개 파인 알루미늄 판. 충돌체는 평평한 상자이고, 홈은 보이기만 한다(리브는 판 윗면에 선다).
        rx, ry = RACK_XY
        shapes.box(stage, "/World/Rack/stand", (0.36, 0.14, RACK_TOP - 0.02), (rx, ry, (RACK_TOP - 0.02) / 2), "frame", round=0.01)
        shapes.show(shapes.box(stage, "/World/Rack/plate", (0.32, 0.10, 0.02), (rx, ry, RACK_TOP - 0.01), "aluminum"), False)
        shapes.mesh(stage, "/World/Rack/look", *shapes.stl(RACK_MODEL), "aluminum", pos=(rx, ry, RACK_TOP))
        self.arm = Arm.fanuc(stage, "RobotB", "crx10ia_l", B_BASE, B_YAW)
        self.welder = Arm.opti3(stage, "Welder", WELDER_BASE, WELDER_YAW)
        self.arc = UsdLux.SphereLight.Define(stage, "/World/Jig/arc")
        self.arc.CreateRadiusAttr(0.006)
        self.arc.CreateColorAttr(Gf.Vec3f(0.75, 0.85, 1.0))
        self.arc.CreateIntensityAttr(0.0)
        self.arc_at = self.arc.AddTranslateOp()
        shapes.show(self.arc.GetPrim(), False)
        self.build_coupon(stage)
        self.coupon_left = coupon  # 시편을 아직 용접하지 않았다
        self.policy = seam.Policy() if seam.POLICY.exists() else None  # 없으면 잰 어긋남을 그대로 따라가는 규칙으로 용접한다
        self.looks = bead.Bank() if bead.BANK.exists() else None  # 없으면 비드가 용접선을 덮었는지만 검사한다
        self.request = None  # 지그에 올라가 용접을 기다리는 소재 번호
        self.task, self.welds = "대기", 0

    def finish_stage(self, stage):
        self.arm.finish_stage(stage)
        self.arm.set_home(B_HOME)
        self.welder.finish_stage(stage, tool="link6/tcp/weld_tip", tool_parent="link6")
        self.welder.set_home(WELDER_HOME)
        self.eye = TorchEye(stage, self.welder, *self.eye_options)

    def connect(self, clock):
        self.arm.connect()
        self.welder.connect()
        self.eye.connect()
        self.jaws.connect()
        self.start(clock, (self.arm, self.handle()), (self.welder, self.weld()))

    def step(self, dt):
        self.eye.update()
        self.jaws.update(dt)
        if self.welder.paused:  # 용접 중에 멈추면(화재) 아크도 꺼진다. 다시 움직이면 용접 루프가 도로 켠다
            self.arc.GetIntensityAttr().Set(0.0)
        elif self.burning:
            self.eye.expose(dt, purge=True)  # 아크가 켜진 동안은 에어 퍼지가 돈다
        if self.eye.glass >= GLASS_ALERT and not self.alerted:
            self.alerted = True
            self.say(f"보호 유리를 바꿀 때가 됐다(오염 {self.eye.glass:.0%})")
        self.tick()

    def replace_glass(self):
        """사람이 보호 유리를 새것으로 바꿨다(control.py의 glass 명령)."""
        self.say(f"보호 유리를 새것으로 바꿨다(오염 {self.eye.glass:.0%} -> 0%)")
        self.eye.glass, self.alerted = 0.0, False

    def shutter(self, opened):
        """셔터를 열거나 닫고, 잰 각도로 확인될 때까지 기다린다. 1.5초 안에 안 되면 고장이다."""
        self.eye.shutter(opened)
        for _ in self.welder.wait(1.5):
            if self.eye.opened if opened else self.eye.closed:
                return
            yield
        raise Fault(f"토치 카메라의 셔터가 {'열리지' if opened else '닫히지'} 않는다(잰 각도 {round(self.eye.angle)}도)")

    def clamp(self, arm, on):
        """지그의 클램프로 리브의 양 끝을 물거나(on) 푼다. 잰 패드 사이 거리로 확인될 때까지 arm이 기다리고, 물었는지를 돌려준다. 이미 그 상태면 바로 답한다."""
        jaws = self.jaws
        if jaws.on != on or jaws.moving:
            jaws.grip(on)
            for _ in arm.wait(1.5):
                if jaws.holding or jaws.empty if on else jaws.opened:
                    break
                yield
            if not on and not jaws.opened:
                raise Fault(f"리브 클램프가 열리지 않는다(패드 사이 {jaws.gap * 1000:.0f}mm)")
            if not on or jaws.holding:
                self.say(f"클램프가 리브의 양 끝을 물었다(패드 사이 {jaws.gap * 1000:.1f}mm)" if on else "클램프를 풀었다")
        return jaws.holding

    def do(self, task, routine):
        self.task = task
        self.say(task)
        return routine

    # ── 용접 시편 ────────────────────────────────────────────────────────────
    def build_coupon(self, stage):
        """시편(바닥 판과 웹)과 받침, 비드, 경로를 보이는 선 둘. 모양만 있다(아무것도 닿지 않는다).

        시편은 명목 자리(COUPON)에서 조금 어긋나게 놓는다. 지그에 올릴 때마다 생기는 오차를 흉내 낸 것이고, 용접 프로그램은 이 값을 읽지 않는다
        (끝난 뒤 토치가 실제 이음매를 얼마나 잘 따라갔는지 견줄 때만 쓴다).
        """
        usd = lambda m: Gf.Matrix4d(*np.asarray(m).T.ravel().tolist())  # noqa: E731  (USD는 행벡터 규약이다)
        rng = np.random.default_rng(11)
        # 웹 쪽으로 밀린 거리, 위로 뜬 높이(m), 이음매 시작점을 축으로 돌아간 각, 웹이 기운 각(rad)
        self.coupon_off = (rng.uniform(-0.002, 0.002), rng.uniform(0.0, 0.0015), np.radians(rng.uniform(-0.4, 0.4)), np.radians(rng.uniform(-1.0, 1.0)))
        self.coupon_at = seam.misplaced(COUPON, *self.coupon_off[:3])
        (width, thick), (height, web) = COUPON_BASE, COUPON_WEB
        cx, cy, top = COUPON[:3, 3] + COUPON[:3, :3] @ (COUPON_SEAM / 2, web / 2, -thick - 0.001)
        shapes.box(stage, "/World/Coupon/table", (width + 0.10, COUPON_SEAM + 0.10, top), (cx, cy, top / 2), "frame", round=0.01, collide=False)
        UsdGeom.Xform.Define(stage, "/World/Coupon/part").AddTransformOp().Set(usd(self.coupon_at))
        shapes.box(stage, "/World/Coupon/part/base", (COUPON_SEAM, width, thick), (COUPON_SEAM / 2, web / 2, -thick / 2), "raw", collide=False)
        UsdGeom.Xform.Define(stage, "/World/Coupon/part/web").AddTransformOp().Set(usd(pose((0, 0, 0), rot((1, 0, 0), self.coupon_off[3]))))  # 뿌리를 축으로 기운다
        shapes.box(stage, "/World/Coupon/part/web/plate", (COUPON_SEAM, web, height), (COUPON_SEAM / 2, web / 2, height / 2), "raw", collide=False)
        UsdGeom.Xform.Define(stage, "/World/Coupon/part/bead")
        for k in range(round(COUPON_SEAM / RIPPLE)):
            ripple = UsdGeom.Sphere.Define(stage, f"/World/Coupon/part/bead/ripple_{k:03d}")
            ripple.CreateRadiusAttr(1.0)
            ripple.AddTranslateOp().Set(Gf.Vec3d((k + 0.5) * RIPPLE, 0, 0))
            ripple.AddScaleOp().Set(Gf.Vec3f(0.0024, COUPON_LEG, COUPON_LEG))
            shapes.paint(ripple.GetPrim(), "bead")
            shapes.show(ripple.GetPrim(), False)
        for k, (middle, long, high) in enumerate(COUPON_TACKS):  # 가접: 뿌리선에 놓인 캡슐. 구석으로 나온 4분의 1만 보인다. 비드(다리 6mm)가 지나가면 묻힌다
            tack = UsdGeom.Capsule.Define(stage, f"/World/Coupon/part/tack_{k}")
            tack.CreateAxisAttr("X")
            tack.CreateRadiusAttr(high)
            tack.CreateHeightAttr(long - 2 * high)
            tack.AddTranslateOp().Set(Gf.Vec3d(middle, 0, 0))
            shapes.paint(tack.GetPrim(), "bead")
        self.coupon_shown = (0, False)
        # 파란 선: 추정 경로(CAD를 명목 자리에 놓았을 때의 뿌리선). 빨간 선: 카메라로 잰 실제 뿌리선. 둘 다 훑기를 마친 뒤에 보인다:
        # 사람이 보라고 그린 표시라 실제 카메라에는 없는 것인데, 훑는 동안 떠 있으면 깊이 영상에 찍혀 구석을 메운 살(가접)로 읽힌다(실측)
        # 둘 다 구석에서 4mm 띄워 그린다: 시편이 추정보다 토치 쪽으로 나와 있으면 추정 경로는 판 속에 묻혀 보이지 않는다
        self.coupon_lines = {}
        for name, look in (("estimate", "lamp_blue"), ("measured", "lamp_red")):
            line = UsdGeom.Xform.Define(stage, f"/World/Coupon/{name}")
            self.coupon_lines[name] = (line.GetPrim(), line.AddTransformOp())
            shapes.box(stage, f"/World/Coupon/{name}/line", (COUPON_SEAM, 0.0006, 0.0006), (COUPON_SEAM / 2, 0, 0.004), look, collide=False)
        self.coupon_lines["estimate"][1].Set(usd(pose(COUPON[:3, 3], COUPON[:3, :3] @ seam.R_SEAM)))
        for name in self.coupon_lines:
            shapes.show(self.coupon_lines[name][0], False)
        self.usd = usd

    def coupon_bead(self, fraction, hot=True, back=False):
        """시편의 비드를 이음매 시작점에서(back이면 끝에서 거꾸로) fraction(0..1)만큼 보인다. hot이면 방금 놓은 끝이 달아올라 있다."""
        ripples = self.stage.GetPrimAtPath("/World/Coupon/part/bead").GetChildren()[:: -1 if back else 1]
        shown = round(fraction * len(ripples))
        if (shown, hot) == self.coupon_shown:
            return
        for k in range(max(0, min(shown, self.coupon_shown[0]) - GLOW - 1), shown):
            shapes.show(ripples[k], True)
            shapes.paint(ripples[k], "hot" if hot and shown - k <= GLOW else "bead")
        self.coupon_shown = (shown, hot)

    def weld_coupon(self):
        """OPTi3: 옆에 고정한 300mm 시편의 이음매를 용접한다. 이음매를 훑어 단면을 잰다 -> 보정한 경로를 낸다 -> 위빙하며 용접한다 -> 크레이터를 메운다.

        로봇이 아는 것은 시편의 명목 자리(추정 경로)와 카메라로 잰 단면뿐이다. 실제로 놓인 자리(self.coupon_at)는 끝난 뒤 결과를 견줄 때만 쓴다.
        """
        arm, eye = self.welder, self.eye
        origin, rotation = COUPON[:3, 3], COUPON[:3, :3] @ seam.R_SEAM
        aim = lambda *where, **more: seam.target(origin, rotation, *where, **more)  # noqa: E731
        self.task = "시편을 훑는다"
        self.say("시편: 용접 전에 이음매를 카메라로 훑는다")
        # 시편에서는 손목을 뒤집어 쓴다(5번 관절이 반대로 꺾인다). home에서 곧장 가면 뒤집는 동안 토치가 시편 높이까지 처지므로(test_layout.py),
        # 어깨와 팔꿈치는 그대로 둔 채 첫 관절과 손목부터 돌리고(토치가 위로 넘어간다) 그다음에 내려간다. 돌아올 때는 거꾸로 한다.
        first = arm.solve(aim(COUPON_SCAN[0], lift=0.10))
        side = np.concatenate((arm.home[:3] + (np.pi / 2, 0, 0), first[3:]))
        yield from arm.movej(side)
        yield from arm.movej(first)
        yield from self.shutter(True)
        bins = {}
        for at in COUPON_SCAN:
            yield from arm.movel(aim(at, lift=SCAN_LIFT), speed=0.1)
            looking = at - EYE_SIDE  # 카메라가 보는 자리
            cloud = eye.points((yield from eye.capture()), (origin + rotation[:, 0] * looking)[:2], SCAN_HALF + 0.03)
            for k in range(round((looking - SCAN_HALF) * 1000), round((looking + SCAN_HALF) * 1000) + 1):
                if cloud is not None and 0 <= k <= COUPON_SEAM * 1000 and k not in bins and (found := seam.section(cloud, origin, rotation, k / 1000)) is not None:
                    bins[k] = found
        yield from self.shutter(False)
        if len(bins) < 0.9 * COUPON_SEAM * 1000:
            self.say(f"경고: 시편의 이음매를 다 재지 못해 용접하지 않는다(단면 {len(bins)}곳, 보호 유리 오염 {eye.glass:.0%})")
            yield from arm.movel(aim(COUPON_SCAN[-1], lift=0.10))
            yield from arm.movej(side)
            yield from arm.movej(arm.home)
            return
        spots, seen = np.array(sorted(bins)) / 1000, np.array([bins[k] for k in sorted(bins)])
        lateral, height = np.polyfit(spots, seen[:, 0], 1), np.polyfit(spots, seen[:, 1], 1)  # 잰 뿌리선을 곧은 선으로 본 것(화면에 그리려고)
        ends = [origin + rotation @ (at, np.polyval(lateral, at), np.polyval(height, at)) for at in (0.0, COUPON_SEAM)]
        self.coupon_lines["measured"][1].Set(self.usd(frame(ends[1] - ends[0], rotation[:, 1], ends[0])))
        for name in self.coupon_lines:
            shapes.show(self.coupon_lines[name][0], True)
        tacked = seen[:, 4] > 0
        self.say(
            f"시편: 단면 {len(bins)}곳을 쟀다. 실제 이음매는 추정 경로에서 좌우 {seen[:, 0].min() * 1000:+.1f}~{seen[:, 0].max() * 1000:+.1f}mm, "
            f"높이 {seen[:, 1].min() * 1000:+.1f}~{seen[:, 1].max() * 1000:+.1f}mm, 작업각 {np.degrees(seen[:, 2].mean()):+.1f}도 어긋나 있다. "
            f"가접 {int((tacked[1:] & ~tacked[:-1]).sum() + tacked[0])}곳(가장 높은 데 {seen[:, 4].max() * 1000:.1f}mm)"
        )
        rows, seconds = seam.plan(bins, COUPON_SEAM, self.policy)
        who = "학습 정책(base-v1)" if self.policy else "규칙"
        yield from arm.movel(aim(0.0, fix=rows[0][1], lift=0.04))
        yield from arm.movel(aim(*rows[0]), speed=0.015)
        yield from self.stand_by(arm)
        self.task = "시편을 용접한다"
        self.say(f"시편: {who}이 보정한 경로로 용접한다({seconds:.0f}초, 위빙 진폭 {max(abs(row[2]) for row in rows) * 1000:.1f}mm)")
        for name in self.coupon_lines:
            shapes.show(self.coupon_lines[name][0], False)
        true_origin, true_rotation = self.coupon_at[:3, 3], self.coupon_at[:3, :3] @ seam.R_SEAM  # 검증용
        yield from self.ignite()
        back = arm.movel(aim(COUPON_SEAM - CRATER_BACK, fix=rows[-1][1]), speed=2 * WELD_SPEED)  # 끝에서 조금 되돌아와 머문다(크레이터 처리)
        track = []
        for step, _ in enumerate(chain(arm.trace([aim(*row) for row in rows[1:]], seconds=seconds), back)):
            tool = arm.tool(arm.measured()[0])
            tip = (tool[:3, 3] - true_origin) @ true_rotation  # 실제 이음매에서 본 와이어 끝
            track.append(tip)
            self.coupon_bead(np.clip(tip[0] / COUPON_SEAM, 0, 1))
            self.glow(tool, step)
            yield
        for step, _ in enumerate(arm.wait(CRATER_TIME)):
            self.glow(arm.tool(arm.measured()[0]), step)
            yield
        self.strike(False)
        self.coupon_bead(1.0, hot=False)
        yield from arm.movel(aim(COUPON_SEAM - CRATER_BACK, fix=rows[-1][1], lift=0.10))
        yield from arm.movej(side)
        yield from arm.movej(arm.home)
        self.coupon_report(track)

    def coupon_report(self, track):
        """시편 용접을 마치고: 토치 끝(track. 실제 이음매의 좌표계에서 프레임마다 본 와이어 끝)이 실제 이음매를 얼마나 잘 따라갔는지 알린다."""
        arm, true_origin, true_rotation = self.welder, self.coupon_at[:3, 3], self.coupon_at[:3, :3] @ seam.R_SEAM
        # 좌우는 위빙이 한 번 오가는 동안의 평균(가운데 길)으로 본다
        track, window = np.array(track), max(1, round(1.0 / WEAVE_HZ / arm.dt))
        middle = np.convolve(track[:, 1], np.ones(window) / window, mode="valid") if len(track) > 2 * window else track[:, 1]
        plain = np.array([(seam.target(COUPON[:3, 3], COUPON[:3, :3] @ seam.R_SEAM, at)[:3, 3] - true_origin) @ true_rotation for at in np.linspace(0, COUPON_SEAM, 31)])
        rms = lambda values: float(np.sqrt(np.mean(np.square(values)))) * 1000  # noqa: E731
        # 가접: 가접이 없는 자리(앞뒤 3mm 포함)에서만 높이를 견주고, 가접 위에서는 와이어 끝이 그 겉면에서 얼마나 떠서 지났는지 본다
        over = seam.tack_height(track[:, 0], COUPON_TACKS)
        flat = seam.tack_height(track[:, [0]] + np.linspace(-0.003, 0.003, 13), COUPON_TACKS).max(axis=1) == 0
        self.say(
            f"시편 용접을 마쳤다. 토치 끝이 실제 이음매에서 벗어난 정도는 좌우 {rms(middle):.2f}mm, 높이 {rms(track[flat, 2] - STANDOFF):.2f}mm"
            f"(보정 없이 추정 경로로 갔다면 {rms(plain[:, 1]):.2f}mm, {rms(plain[:, 2] - STANDOFF):.2f}mm). "
            f"가접 위에서는 토치를 {(track[over > 0, 2] - STANDOFF).max() * 1000:.1f}mm까지 올렸고, 와이어 끝은 가접의 겉면에서 {(track[:, 2] - over)[over > 0].min() * 1000:.1f}mm 넘게 떠서 지났다"
        )

    def track_coupon(self):
        """OPTi3: 시편을 미리 훑지 않고, 용접하면서 토치 앞을 줄 레이저 센서로 재어 따라간다(sim.py --track. 아크 중 용접선 추적).

        카메라가 토치 앞을 보도록 이음매의 끝에서 시작점으로 거꾸로 용접한다(seam.target). 센서의 줄무늬는 토치 끝의 stripe.LEAD 앞에 닿는다.
        아크를 켜기 전에 그만큼을 먼저 지나가며 첫 구간을 재고, 켠 뒤로는 아크 잡음이 섞인 영상에서 신경망이 줄무늬를 읽는다(stripe.Reader).
        읽은 점을 쌓아 단면을 재고(seam.section), 정책이 1초에 열 번, 그때까지 잰 것만 보고 보정을 낸다(seam.steer). 저장소(Welding-Robot)가 하는 방식이 이것이다.
        정책은 앞으로 가는 용접으로 배웠다. 거꾸로 가는 용접은 그것을 거울에 비춘 것이라, 잰 값을 거울상으로 넣고(진행각의 부호만 바뀐다) 나온 보정을 도로 뒤집어 쓴다.
        로봇이 아는 것은 시편의 명목 자리와 센서로 잰 단면뿐이다. 실제로 놓인 자리(self.coupon_at)는 결과를 견줄 때만 쓴다.
        """
        arm, eye, rng = self.welder, self.eye, np.random.default_rng(5)
        if not stripe.NET.exists():
            raise Fault(f"줄무늬를 읽는 신경망이 없다({stripe.NET}. stripe.py --train)")
        read = stripe.Reader()
        origin, rotation, long = COUPON[:3, 3], COUPON[:3, :3] @ seam.R_SEAM, COUPON_SEAM
        sweep = stripe.Sweep(origin, rotation, long)
        bins, real = sweep.bins, sweep.real  # {끝에서 잰 거리 mm: 거울상 단면}(못 잰 자리는 앞의 값으로 채워져 있다), 실제로 잰 자리들

        def aim(went, fix=(0.0, 0.0, 0.0, 0.0), sway=0.0, lift=0.0):
            """끝에서 went만큼 거꾸로 간 자리의 토치 자세. fix는 거울상에서 낸 보정이다."""
            return seam.target(origin, rotation, long - went, fix * sweep.MIRROR[:4], sway, lift, push=-TORCH_PUSH)

        shots = bead.HERE.parents[1] / "logs/track"  # 사람이 볼 센서 영상(1초에 열 장. 아크를 켜기 전에 다가서며 재는 동안과 용접하는 동안)
        shots.mkdir(parents=True, exist_ok=True)
        for old in shots.glob("*.png"):
            old.unlink()

        def look(save=None):
            """센서를 한 번 읽는다: 줄무늬를 읽어 그 점들을 쌓는다(쌓인 점에서 단면을 재는 것은 stripe.Sweep). save를 주면 그 이름(시각, 1/100초)으로 사람이 볼 그림을 남긴다."""
            seen = eye.glance()
            if seen is None:
                return
            depth, at = seen
            image = stripe.draw(stripe.trace(depth), rng)
            image = stripe.arc(image, rng) if self.burning else image
            us = read(image)
            if save is not None:
                cv2.imwrite(str(shots / f"{save:06d}.png"), stripe.picture(image, read.mask, us))
            sweep.add(stripe.lift(us) @ at[:3, :3].T + at[:3, 3])

        self.task = "시편의 첫 구간을 잰다"
        self.say("시편: 미리 훑지 않고, 용접하면서 줄 레이저 센서로 토치 앞을 재며 따라간다(아크 중 추적)")
        # 미리 훑는 용접(weld_coupon)과 같은 손목 쪽으로 들어간 뒤에 토치를 진행 방향으로 기울인다.
        # 기울인 자세를 처음부터 풀면 손목이 반대로 꺾인 해가 뽑혀, 가다가 6번 관절이 한계에 닿는다(test_layout.py)
        first = arm.solve(seam.target(origin, rotation, long + RUN_IN, lift=0.10))
        yield from arm.movej(np.concatenate((arm.home[:3] + (np.pi / 2, 0, 0), first[3:])))
        yield from arm.movej(first)
        yield from arm.movel(aim(-RUN_IN, lift=0.10))
        yield from arm.movel(aim(-RUN_IN, lift=HOVER), speed=0.1)
        yield from self.shutter(True)
        eye.watch(True)
        yield from arm.wait(0.3)  # 렌더를 켠 뒤의 첫 영상들은 묵은 것이다
        for step, _ in enumerate(arm.movel(aim(0.0, lift=HOVER), speed=0.02)):
            look(round(self.clock() * 100) if step % 6 == 0 else None)
            yield
        drive = seam.steer(bins, long, self.policy, dt=arm.dt) if len(real) > 20 else ()
        for went, fix, sway in drive:  # 첫 줄: 용접을 시작할 자리
            break
        else:
            self.say(f"경고: 센서로 시편의 첫 구간을 재지 못해 용접하지 않는다(단면 {len(real)}곳, 보호 유리 오염 {eye.glass:.0%})")
            eye.watch(False)
            yield from self.shutter(False)
            yield from arm.movel(aim(0.0, lift=0.10))
            yield from arm.movej(np.concatenate((arm.home[:3] + (np.pi / 2, 0, 0), arm.q[3:])))
            yield from arm.movej(arm.home)
            return
        yield from arm.movel(aim(went, fix, sway), speed=0.015)
        yield from self.stand_by(arm)
        self.task = "시편을 용접한다"
        self.say(f"시편: 첫 {real[-1]}mm를 쟀다(단면 {len(real)}곳). {'학습 정책(base-v1)' if self.policy else '규칙'}이 토치 앞을 재며 낸 보정으로 용접한다(셔터를 연 채 아크를 켠다)")
        true_origin, true_rotation = self.coupon_at[:3, 3], self.coupon_at[:3, :3] @ seam.R_SEAM  # 검증용
        yield from self.ignite()
        track = []
        for step, (went, fix, sway) in enumerate(drive):
            if step % 2 == 0:  # 센서는 1초에 서른 번 읽는다
                look(round(self.clock() * 100) if step % 6 == 0 else None)
            # TODO(human): 센서가 이음매를 놓쳤을 때 어떻게 할지는 현장이 정할 일이다. 지금은 못 잰 자리를 마지막으로 잰 값으로 가다가(look),
            # 잰 데가 제자리(토치 앞 30mm쯤)보다 BLIND(15mm) 넘게 뒤처지면 아크를 끄고 선다. 그때도 토치 앞에는 잰 길이 15mm쯤 남아 있다.
            # 마지막 보정을 쥔 채 끝까지 가는 것, 속도를 늦춰 다시 보이기를 기다리는 것, 더 일찍 서는 것 중에서 고른다.
            # 서면 비드가 끊겨 이어 붙여야 하고, 그냥 가면 엉뚱한 데를 용접할 수 있다. 판단할 값: went(끝에서 간 거리 m), real[-1](잰 데까지 mm), eye.glass
            if min(went * 1000 + 29, long * 1000 - 6) - real[-1] > BLIND * 1000:
                self.strike(False)
                raise Fault(f"센서가 이음매를 놓쳤다(토치는 {went * 1000:.0f}mm, 잰 것은 {real[-1]}mm까지. 보호 유리 오염 {eye.glass:.0%}). 아크를 껐다")
            arm.servo(aim(went, fix, sway))
            tool = arm.tool(arm.measured()[0])
            tip = (tool[:3, 3] - true_origin) @ true_rotation  # 실제 이음매에서 본 와이어 끝
            track.append(tip)
            self.coupon_bead(np.clip(1 - tip[0] / long, 0, 1), back=True)
            self.glow(tool, step)
            yield
        for step, _ in enumerate(chain(arm.movel(aim(long - CRATER_BACK, fix), speed=2 * WELD_SPEED), arm.wait(CRATER_TIME))):  # 끝에서 조금 되돌아와 머문다(크레이터 처리)
            self.glow(arm.tool(arm.measured()[0]), step)
            yield
        self.strike(False)
        self.coupon_bead(1.0, hot=False, back=True)
        eye.watch(False)
        yield from self.shutter(False)
        yield from arm.movel(aim(long - CRATER_BACK, fix, lift=0.10))
        yield from arm.movej(np.concatenate((arm.home[:3] + (np.pi / 2, 0, 0), arm.q[3:])))
        yield from arm.movej(arm.home)
        self.say(f"시편: 용접하는 동안 단면 {len(real)}곳을 쟀다(못 잰 자리 {len(bins) - len(real)}곳은 앞의 값으로 갔다. 보호 유리 오염 {eye.glass:.1%})")
        self.coupon_report(track)

    # ── 비드 표본 ────────────────────────────────────────────────────────────
    def sample(self, count):
        """비드 표본 수집(sim.py --beads N): 이 셀의 다른 프로그램은 내리고, OPTi3가 지그 위의 제품을 찍기만 한다(sample_beads)."""
        self.routines = [(self.welder, self.sample_beads(count))]

    def sample_beads(self, count, seed=0):
        """비드 외관 검사(bead.py)가 배울 표본을 모은다: 정상 비드 count장, 그리고 견줘 볼 잘못된 비드를 종류마다 count // 5장(한쪽 용접선만 잘못됐다).

        제품 하나를 지그 위에 조금씩 다르게 놓고(로봇 B가 놓을 때의 오차), 리브도 홈 자리에서 조금씩 어긋나게 세워 붙인 뒤, 비드를 그려 놓고 검사 때와 같은 자세에서 찍는다.
        보호 유리의 오염도 장마다 바꾼다(깨끗한 0에서 교체를 알리는 GLASS_ALERT까지). 용접선은 검사 때처럼 카메라가 찾은 것을 쓴다.
        """
        arm, parts, eye, i = self.welder, self.parts, self.eye, PART_COUNT - 1
        rng = np.random.default_rng(seed)
        # 종류: (뿌리 패스, 위빙 패스, 가접)이 놓인 만큼
        looks = {"정상": (1.0, 1.0, 2.0), "뿌리만": (1.0, 0.0, 2.0), "가접만": (0.0, 0.0, 2.0), "맨 구석": (0.0, 0.0, 0.0), "위빙 절반": (1.0, 0.5, 2.0), "뿌리 절반": (0.5, 0.0, 2.0)}
        plan = [("정상", "정상")] * count + [pair for kind in list(looks)[1:] for n in range(count // 5) for pair in [(kind, "정상") if n % 2 else ("정상", kind)]]
        yield from arm.reach(WELDER_LOOK)
        yield from self.shutter(True)
        strips, kinds, glass, holes = [], [], [], []
        for pair in plan:
            spin = np.radians(rng.uniform(-1, 1))
            parts.teleport(i, (*(JIG_XY + rng.uniform(-0.001, 0.001, 2)), JIG_TOP + PART[2] / 2), "machined", (np.cos(spin / 2), 0, 0, np.sin(spin / 2)))
            parts._move_rib(i, parts.slot(i) @ pose((*rng.uniform(-0.001, 0.001, 2), 0), rot((0, 0, 1), np.radians(rng.uniform(-1, 1)))))
            parts.fuse(i)
            for line, kind in enumerate(pair):
                parts.bead(i, line, looks[kind][0], hot=False, cap=looks[kind][1], tacks=looks[kind][2])
            eye.glass = rng.uniform(0, GLASS_ALERT)
            yield from arm.wait(0.3)  # 옮겨 놓은 것이 자리를 잡는다
            depth = yield from eye.capture()
            found = eye.find(depth)
            if found is None:
                self.say(f"경고: 용접선을 찾지 못해 이 장은 버린다(보호 유리 오염 {eye.glass:.0%})")
                continue
            # 카메라가 찾은 선을 비드 번호 순서로 놓는다(weld의 sides와 같은 기준)
            maps = eye.strips(depth, sorted(found, key=lambda seam: np.dot(seam[2], parts.rib_rot[i][:, 0]) > 0))
            strips.append([high for high, _ in maps])
            holes.append([empty for _, empty in maps])
            kinds.append(pair)
            glass.append(eye.glass)
        yield from self.shutter(False)
        bead.SAMPLES.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(bead.SAMPLES, strips=np.array(strips), kinds=np.array(kinds), glass=np.array(glass), holes=np.array(holes))
        self.say(f"비드 표본 {len(strips)}장을 모았다(계획 {len(plan)}장): {bead.SAMPLES}")
        self.finished = True
        yield from arm.wait(60.0)  # sim.py가 finished를 보고 끝낸다

    # ── 티칭 없는 용접 ───────────────────────────────────────────────────────
    def build_free(self, stage):
        """자유 작업대와, 찾은 용접선을 보이는 빨간 선 둘. Play 전에 부른다(sim.py가 --free일 때만 부른다. 평소의 라인에는 없다)."""
        x, y = FREE_XY
        shapes.box(stage, "/World/Free/stand", (0.24, 0.26, FREE_TOP - 0.015), (x, y, (FREE_TOP - 0.015) / 2), "frame")
        shapes.box(stage, "/World/Free/plate", (0.30, 0.32, 0.015), (x, y, FREE_TOP - 0.0075), "steel")
        self.free_lines = []  # 사람이 보라고 그린 표시다. 카메라로 찍을 때는 감춘다(깊이 영상에 찍힌다)
        for k in (0, 1):
            line = UsdGeom.Xform.Define(stage, f"/World/Free/seam_{k}")
            self.free_lines.append((line.GetPrim(), line.AddTransformOp()))
            shapes.box(stage, f"/World/Free/seam_{k}/line", (1.0, 0.0008, 0.0008), (0.5, 0, 0), "lamp_red", collide=False)  # 길이는 찾은 용접선에 맞춰 늘인다
            shapes.show(line.GetPrim(), False)

    def free(self, count):
        """티칭 없는 용접 시험(sim.py --free N): 이 셀의 다른 프로그램은 내리고, OPTi3가 자유 작업대의 제품을 훑어 용접한다(free_weld)."""
        self.routines = [(self.welder, self.free_weld(count))]

    def scan(self, table, rest):
        """OPTi3: 작업대(table은 윗면의 가운데) 위에 놓인 것을 카메라로 세 번 찍어 점군을 만든다. 마치면 rest(관절 자세)로 물러난다.

        돌려주는 것: (월드 점들, 점마다 몇 번째 촬영인지, 촬영마다 카메라가 있던 자리). 놓인 것이 안 보이거나 영상을 믿을 수 없으면 None.
        위에서 한 장 찍어 가장 높이 솟은 판을 찾고(cloud_seam.crest), 그 판의 양옆에서 SCAN_TILT만큼 기울여 한 장씩 더 찍는다. 판의 옆면과 밑동은 그때 보인다.
        """
        arm, eye = self.welder, self.eye

        def shoot(around, radius):
            depth = yield from eye.capture()
            depth[depth < 0.15] = np.inf  # 화면 가장자리에 걸린 토치 끝을 뺀다(놓인 것은 늘 0.18m보다 멀다)
            return eye.points(depth, around, radius), eye.seen[:3, 3]

        yield from arm.reach(view(table, (0, 0, -1), 0.345, FREE_SIDE))
        yield from self.shutter(True)
        shots = [(yield from shoot(table[:2], 0.14))]  # (점들, 카메라 자리)
        spot = None if shots[0][0] is None else cloud_seam.crest(shots[0][0])
        if spot is not None:
            middle, across, radius = spot
            across = across if np.dot(across, FREE_SIDE) > 0 else -across  # 고유벡터의 부호는 정해져 있지 않다. 늘 같은 쪽부터 본다
            shots[0] = (shots[0][0][np.linalg.norm(shots[0][0][:, :2] - middle[:2], axis=1) < radius + 0.02], shots[0][1])  # 놓인 것과 그 둘레만 남긴다
            for s in (1, -1):
                yield from arm.movel(view(middle, -s * np.sin(SCAN_TILT) * across - (0, 0, np.cos(SCAN_TILT)), SCAN_FAR, FREE_SIDE))
                shots.append((yield from shoot(middle[:2], radius + 0.02)))
        yield from self.shutter(False)
        yield from arm.movej(rest)
        if spot is None or any(cloud is None for cloud, _ in shots):
            return None
        return np.vstack([cloud for cloud, _ in shots]), np.repeat(np.arange(len(shots)), [len(cloud) for cloud, _ in shots]), np.array([at for _, at in shots])

    def free_weld(self, count, seed=0):
        """OPTi3: 자유 작업대에 가접된 제품을 아무렇게나 놓고(FREE_ZONE), 카메라로 훑어 찾은 용접선을 용접하고 검사한다. count번 되풀이한다.

        로봇이 아는 것은 작업대의 자리와 그 위에서 툴의 옆을 두는 방향(FREE_SIDE), 가접의 자리와 높이(TACKS. 작업 표준)뿐이다.
        제품이 놓인 자리와 방향, 치수는 쓰지 않는다. 시뮬레이터의 값은 찾은 용접선이 실제와 얼마나 다른지 견줄 때와, 비드를 리브의 어느 쪽에 그릴지 정할 때만 쓴다.
        """
        arm, parts, i = self.welder, self.parts, PART_COUNT - 1
        rng = np.random.default_rng(seed)
        table = np.array((*FREE_XY, FREE_TOP))
        perch = arm.home + (-np.pi / 2, 0, 0, 0, 0, 0)  # home에서 첫 관절만 작업대 쪽으로 돌린 자세. 훑기와 용접 사이, 용접선과 용접선 사이에 여기를 거친다
        yield from arm.movej(perch)
        errors = []
        for n in range(1, count + 1):
            dx, dy, yaw = rng.uniform(-1, 1, 3) * FREE_ZONE
            turn = yaw + np.pi / 2  # 베이스를 90도 돌려 놓았을 때 리브의 길이 방향이 로봇 쪽을 본다
            parts.teleport(i, table + (dx, dy, PART[2] / 2), "machined", (np.cos(turn / 2), 0, 0, np.sin(turn / 2)))
            parts._move_rib(i, parts.slot(i))
            parts.fuse(i)
            for line in (0, 1):  # 가접된 채로 온다
                parts.bead(i, line, 0.0, hot=False, tacks=len(TACKS))
            self.say(f"제품 {n}/{count}: 작업대 가운데에서 ({dx * 1000:+.0f}, {dy * 1000:+.0f})mm 벗어난 자리에 {np.degrees(yaw):+.0f}도 돌려 놓았다(로봇은 모른다)")
            yield from arm.wait(0.5)  # 옮겨 놓은 것이 자리를 잡는다
            self.task = "제품을 훑는다"
            scanned = yield from self.scan(table, perch)
            # TODO(human): 지금은 찾은 용접선 가운데 긴 것 둘을 용접한다. 제품과 현장에 따라 정할 일이다:
            # 얼마나 긴 것부터 용접선으로 볼지(cloud_seam.SHORT, 지금 20mm), 몇 줄까지 할지, 어느 줄부터 할지(열변형을 줄이는 순서)
            found = cloud_seam.seams(*scanned)[:2] if scanned else []
            # 여기부터 시뮬레이터의 값을 본다: 찾은 선이 리브의 어느 쪽인지(비드는 실제 리브에 그려진다), 실제 선과 얼마나 다른지
            across, length = parts.rib_rot[i][:, 0], parts.rib_rot[i][:, 1]
            sides = [0 if np.dot(lean, across) < 0 else 1 for _, _, lean, _ in found]
            if sorted(sides) != [0, 1]:
                self.say(f"경고: 점군에서 리브 양쪽의 용접선을 찾지 못해 이 제품은 용접하지 않는다(찾은 것 {len(found)}줄)")
                continue
            truth = parts.seams(i)
            gap = lambda p, q: float(np.linalg.norm(p - q))  # noqa: E731
            off = max(min(max(gap(start, a), gap(end, b)), max(gap(start, b), gap(end, a))) for (start, end, *_), (a, b, _) in zip(found, (truth[side] for side in sides)))
            skew = max(np.degrees(np.arccos(min(1.0, abs(np.dot(end - start, length)) / gap(start, end)))) for start, end, *_ in found)
            errors.append(off)
            cv2.imwrite(str(bead.HERE.parents[1] / f"logs/cloud_{n:02d}.png"), cloud_seam.picture(scanned[0], found))  # 사람이 볼 그림
            for (prim, op), (start, end, lean, up) in zip(self.free_lines, found):
                mark = frame(end - start, lean, start + (up - lean) * 0.003)
                mark[:3, 0] *= gap(start, end)
                op.Set(self.usd(mark))
                shapes.show(prim, True)
            self.say(
                f"점군(점 {len(scanned[0])}개)에서 용접선 둘을 찾았다: 길이 {gap(*found[0][:2]) * 1000:.1f}mm, {gap(*found[1][:2]) * 1000:.1f}mm. "
                f"실제 자리와는 끝점이 {off * 1000:.1f}mm, 방향이 {skew:.1f}도 다르다"
            )
            yield from arm.wait(2.0)  # 찾은 선을 잠깐 보인다
            for prim, _ in self.free_lines:
                shapes.show(prim, False)
            jobs = []  # lay가 받는 것: (비드 번호, 비드의 물결이 진행 방향과 거꾸로 놓였나, 토치 자세, 지나온 비율, 길이)
            for line, (start, end, lean, up) in zip(sides, found):
                if np.dot(end - start, np.subtract(WELDER_BASE, start)) < 0:  # 로봇 쪽으로 당겨 오며 용접한다(weld와 같다)
                    start, end = end, start
                jobs.append((line, np.dot(end - start, length) < 0, *seam_aim(start, end, lean, up, FREE_SIDE)))
            self.task = "찾은 용접선을 용접한다"
            yield from self.lay(i, jobs, tack=False, rest=perch)
            middle = np.mean([(start + end) / 2 for start, end, *_ in found], axis=0)
            covered, odd = yield from self.check([seam[:3] for seam in found], view(middle, (0, 0, -1), 0.32, FREE_SIDE), middle[:2], perch)
            bad = defective(covered, odd)
            self.welds, self.rejects = self.welds + (not bad), self.rejects + bad
            self.say("불량으로 판정했다(검사에서 떨어졌다)" if bad else "용접을 마쳤다")
        self.say(f"티칭 없는 용접: {count}개 중 {len(errors)}개의 용접선을 찾아 용접했다" + (f". 찾은 용접선의 끝점이 실제 자리와 가장 크게 다른 것은 {max(errors) * 1000:.1f}mm" if errors else ""))
        self.finished = True
        yield from arm.wait(60.0)  # sim.py가 finished를 보고 끝낸다

    def in_jig(self):
        return [i for i in self.parts.near(JIG_XY, 0.06) if abs(self.parts.xyz[i][2] - JIG_TOP - PART[2] / 2) < 0.02]

    def seat(self, i):
        """로봇 B: 리브 i를 집어(거치대에서, 또는 어긋나게 선 자리에서) 지그 위 베이스 i의 홈에 세운다."""
        arm, parts = self.arm, self.parts
        yield from self.clamp(arm, False)  # 어긋난 리브를 다시 세우는 길이면 클램프가 물고 있다
        grasp = parts.rib_grasp(i)
        if grasp is None:  # 쓰러진 판은 로봇이 집을 수 없다. 사람이 다시 꽂아 놓은 셈 치고 거치대로 되돌린다
            self.say(f"경고: 리브 {i}가 쓰러졌다. 거치대로 되돌린다")
            parts.restock(i)
            yield from arm.wait(0.5)
            return
        width = yield from self.do("리브를 집는다", arm.pick(grasp, opening=RIB_OPENING, force=RIB_FORCE))
        if width < EMPTY:
            self.say("리브를 잡지 못했다. 다시 시도한다")
            return
        # 리브가 손 안에서 실제로 물린 자리를 보고(비전), 리브가 홈 자리의 1mm 위에 오는 툴 자세를 구한다.
        target = lift(parts.slot(i), 0.001) @ np.linalg.inv(parts.rib_pose(i)) @ arm.tool(arm.measured()[0])
        # 손가락을 벌린 채 곁에 있는 동안 클램프가 리브의 양 끝을 문다. 물린 뒤에 물러난다
        yield from self.do("리브를 홈에 세운다", arm.place(target, opening=RIB_OPENING, then=self.clamp(arm, True)))
        yield from arm.movej(arm.home)

    def reject_slot(self):
        """불량 상자의 빈 칸(xy). 가득 찼으면 사람이 비운 셈 치고 그 소재들을 트레이로 되돌린다(출하된 소재가 돌아오는 것과 같은 방식이다)."""
        parts = self.parts
        held = [parts.near(slot, 0.05) for slot in NG_SLOTS]
        if not all(held):
            return next(slot for slot, there in zip(NG_SLOTS, held) if not there)
        free = [slot for slot in TRAY_SLOTS if not parts.near(slot, 0.05)]
        for there, slot in zip(held, free):
            parts.teleport(there[0], (*slot, TRAY_TOP + PART[2] / 2))
        self.say(f"불량 상자가 가득 차서 비웠다(사람이 가져간 셈 친다. 소재 {len(held)}개가 트레이로 돌아간다)")
        return NG_SLOTS[0]

    def handle(self):
        """로봇 B: 벨트1 -> 지그 -> 리브 세우기 -> (용접) -> 벨트2. 불량은 불량 상자에 넣는다. 넘어진 소재는 용접할 수 없으니 그대로 벨트2로 넘긴다."""
        arm, parts, line = self.arm, self.parts, self.line
        yield from arm.wait(1.0)
        while True:
            yield from self.stand_by(arm)
            waiting = [i for i in self.in_jig() if parts.resting(i)]
            source = waiting[0] if waiting else line.ready
            if source is None:
                self.task = "소재를 기다린다"
                yield from arm.wait(0.2)
                continue
            weldable = parts.state[source] == "machined" and parts.upright(source)
            if waiting and weldable and not parts.seated(source):
                yield from self.seat(source)
                continue
            if waiting and weldable:
                self.request = source  # 로봇 B는 home에 물러나 있다. 용접을 맡긴다
                self.task = "용접을 기다린다"
                yield from arm.wait(0.2)
                continue
            plan = parts.grasp(source)
            if plan is None:
                self.task = "소재가 비스듬히 놓여 집을 수 없다"
                yield from arm.wait(0.5)
                continue
            grasp, below, _ = plan
            if waiting:
                yield from self.clamp(arm, False)  # 클램프가 풀린 것을 확인하고 집는다
            width = yield from self.do("지그에서 집는다" if waiting else "벨트1에서 집는다", arm.pick(grasp, opening=OPENING))
            if width < EMPTY:
                self.say("소재를 잡지 못했다. 다시 시도한다")
                continue
            if weldable:
                yield from self.do("지그에 올린다", arm.place(JIG_PLACE))
            elif parts.state[source] == "rejected":
                yield from self.do("불량 상자에 넣는다", arm.place(down((*self.reject_slot(), NG_TOP + 0.002 + below))))
            else:
                if parts.state[source] != "welded":
                    self.say("소재가 넘어져 있어 용접하지 않고 넘긴다")
                while not line.clear(line.belt2, BELT2_DROP):
                    yield from arm.wait(0.2)
                line.belt2.busy = True
                yield from self.do("벨트2에 올린다", arm.place(down((BELT2_DROP, BELT_Y, BELT_TOP + 0.002 + below))))
                line.belt2.busy = False
            yield from arm.movej(arm.home)

    def on_track(self, tool):
        """아크가 켜진 동안 프레임마다: 토치 끝(tool, 잰 관절각에서 구한 툴 자세)이 명령한 자리를 따라가고 있는지 본다. 벗어난 채 오래 가면 아크를 끄고 선다."""
        off = float(np.linalg.norm(tool[:3, 3] - self.welder.tool()[:3, 3]))
        self.astray = self.astray + self.welder.dt if off > TRACK_LIMIT else 0.0
        if self.astray > TRACK_TIME:
            self.strike(False)
            raise Fault(f"용접하는 중에 토치 끝이 명령한 자리에서 {off * 1000:.1f}mm 벗어났다. 아크를 껐다")

    def ignite(self):
        """아크를 켜고, 용접기가 점화를 알릴 때까지(IGNITE) 그 자리에서 기다린 뒤에 나아간다.

        아크가 붙지 않으면(그 시간 안에 전류가 잡히지 않는다) 와이어를 다시 내보내고 모두 ARC_TRIES번 켜 본다. 끝내 안 붙으면 Misfire.
        실제 용접기가 없어서 붙지 않는 점화는 시험으로만 넣는다(self.misfires).
        """
        self.ignitions += 1
        for attempt in range(1, ARC_TRIES + 1):
            lit = attempt > self.misfires[self.ignitions]
            self.strike(True)
            for frame, _ in enumerate(self.welder.wait(IGNITE)):
                if frame == SPARK and not lit:
                    self.strike(False)  # 와이어가 닿는 순간의 불꽃만 튀고 꺼졌다
                elif self.burning:
                    self.glow(self.welder.tool(self.welder.measured()[0]), frame)
                yield
            if lit:
                return
            self.say(f"아크가 붙지 않았다({attempt}/{ARC_TRIES})")
            if attempt < ARC_TRIES:
                yield from self.welder.wait(REFEED)  # 와이어를 다시 내보낸다
        raise Misfire(f"아크가 {ARC_TRIES}번 다 붙지 않았다")

    def glow(self, tool, frame):
        """아크를 토치가 겨누는 자리에 켠다(깜빡이며 탄다). tool은 지금의 툴 자세(잰 관절각에서). 토치가 길을 벗어났는지도 여기서 본다."""
        self.on_track(tool)
        # 빛은 와이어 끝에서 4mm 물린 자리에 둔다. 끝에 두면 반지름 6mm인 빛의 대부분이 구석의 판 속에 묻혀 멀리서는 아크가 보이지 않는다
        self.arc_at.Set(Gf.Vec3d(*(tool[:3, 3] - 0.004 * tool[:3, 0])))
        self.arc.GetIntensityAttr().Set(float(6e5 * (0.6 + 0.4 * np.sin(frame * 2.1) * np.sin(frame * 0.37))))

    def strike(self, on):
        """아크를 켜거나 끈다. 셔터가 닫혀 있지 않으면 켜지 않는다(인터록). 줄 레이저 센서로 보는 동안(TorchEye.watch)만은 연 채로 켠다."""
        if on and not self.eye.closed and self.eye.trail is None:
            raise Fault(f"셔터가 열린 채로는 아크를 켜지 않는다(잰 각도 {round(self.eye.angle)}도)")
        self.burning, self.astray = on, 0.0
        shapes.show(self.arc.GetPrim(), on)
        if not on:
            self.arc.GetIntensityAttr().Set(0.0)

    def lay(self, i, jobs, tack=True, rest=None):
        """OPTi3: 가접 네 점 -> 클램프를 푼다 -> 용접선마다 뿌리 패스와 위빙 패스. 아크가 끝내 붙지 않으면 Misfire가 난다(weld가 받아 그 제품을 그만둔다).

        jobs는 용접선마다 (비드 번호, 비드의 물결이 진행 방향과 거꾸로 놓였나, 토치 자세, 지나온 비율, 용접선의 길이).
        tack을 끄면 가접은 건너뛴다(가접된 채로 온 제품). rest는 용접선 사이에 거치는 관절 자세다(기본은 home).
        """
        arm, parts = self.welder, self.parts
        rest = arm.home if rest is None else rest
        self.lays += 1
        # 가접: 본용접의 열에 리브가 틀어지지 않게 양쪽 밑동의 두 끝부터 짧게 붙든다. 둘째 용접선에서 시작해 첫 용접선에서 끝내고, 그 자리에서 본용접으로 넘어간다
        for order, (line, reverse, aim, progress, whole) in enumerate(jobs[::-1] if tack else (), 1):
            yield from arm.reach(lift(aim(0.0), 0.10))
            self.say(f"가접 {order}/2: 용접선의 두 끝")
            for spot, (middle, long, high) in enumerate(TACKS):
                yield from arm.movel(lift(aim(middle - long / 2), 0.02))
                yield from arm.movel(aim(middle - long / 2), speed=0.10)
                yield from self.stand_by(arm)  # 경보가 울리면 하던 비드까지만 마치고, 다음 아크는 켜지 않는다(용접 전원 차단)
                yield from self.ignite()
                parts.fuse(i)  # 아크가 붙는 순간부터 리브는 베이스와 한 몸이다
                for frame, _ in enumerate(arm.trace([aim(middle + long / 2)], seconds=tack_time(long, high))):
                    tool = arm.tool(arm.measured()[0])
                    laid = np.clip((progress(tool) * whole - middle) / long + 0.5, 0.01, 0.99)
                    parts.bead(i, line, 0.0, reverse=reverse, tacks=spot + laid)
                    self.glow(tool, frame)
                    yield
                self.strike(False)
                parts.bead(i, line, 0.0, reverse=reverse, hot=False, tacks=spot + 1)
                yield from arm.movel(lift(aim(middle + long / 2), 0.02))
            if order < len(jobs):
                yield from arm.movel(lift(aim(whole), 0.10))
                yield from arm.movej(rest)  # 반대쪽으로 곧장 넘어가면 토치가 8cm 처져 리브 윗변을 친다(test_layout.py). home을 거친다
        yield from self.clamp(arm, False)  # 이제부터는 가접이 리브를 붙든다
        for order, (line, reverse, aim, progress, whole) in enumerate(jobs, 1):
            path, seconds = weave(whole)  # 리브는 베이스에 얹혀 서 있어 틈새가 없다
            if order == 1 and tack:  # 가접을 막 마친 쪽이라 토치가 이 용접선 위에 있다
                yield from arm.movel(lift(aim(0.0), 0.02))
            else:
                yield from arm.reach(lift(aim(0.0), 0.10))
            yield from arm.movel(aim(0.0), speed=0.10)
            yield from self.stand_by(arm)
            self.say(f"용접선 {order}/2: 뿌리 패스")
            yield from self.ignite()
            for frame, _ in enumerate(arm.trace(root_path(aim, whole), seconds=whole / WELD_SPEED)):
                tool = arm.tool(arm.measured()[0])
                parts.bead(i, line, progress(tool), reverse=reverse)
                self.glow(tool, frame)
                yield
            self.strike(False)
            parts.bead(i, line, 1.0, reverse=reverse, hot=False)
            yield from arm.movel(lift(aim(whole), 0.02))
            yield from arm.movel(lift(aim(*path[0]), 0.02))
            yield from arm.movel(aim(*path[0]), speed=0.10)
            yield from self.stand_by(arm)
            self.say(f"용접선 {order}/2: 위빙 패스")
            thin = order == 1 and self.lays in self.starved  # 송급 불량 시험: 아크는 타는데 살이 붙지 않는다. 용접기는 모른다
            if thin:
                self.say("시험(--starve): 이 패스는 살이 붙지 않게 한다")
            yield from self.ignite()
            back = arm.movel(aim(whole - CRATER_BACK, 0.0), speed=2 * WELD_SPEED)  # 끝에서 조금 되돌아와 머문다(크레이터 처리)
            for frame, _ in enumerate(chain(arm.trace([aim(*point) for point in path[1:]], seconds=seconds), back)):
                tool = arm.tool(arm.measured()[0])
                parts.bead(i, line, 1.0, reverse=reverse, hot=not thin, cap=progress(tool) if frame > 0 and not thin else 0.0)
                self.glow(tool, frame)
                yield
            for frame, _ in enumerate(arm.wait(CRATER_TIME)):
                self.glow(arm.tool(arm.measured()[0]), frame)
                yield
            self.strike(False)
            parts.bead(i, line, 1.0, reverse=reverse, hot=False, cap=0.0 if thin else 1.0)
            yield from arm.movel(lift(aim(whole), 0.10))
            yield from arm.movej(rest)  # 반대쪽으로 곧장 넘어가면 토치가 8cm 처져 리브 윗변을 친다(test_layout.py). home을 거친다

    def check(self, found, look, around=JIG_XY, rest=None):
        """OPTi3: 용접을 마친 이음을 look 자세에서 카메라로 내려다보고 검사한다. 돌려주는 것: (용접선마다 비드가 덮은 비율, 겉모습이 정상 비드와 다른 구간의 비율). 보지 못한 것은 None.

        found는 용접선들 [(시작점, 끝점, 구석을 향한 수평 방향)], around는 그 이음이 있는 자리(월드 xy), rest는 마치고 물러날 관절 자세다(기본은 home).
        """
        arm = self.welder
        yield from arm.reach(look)
        yield from self.shutter(True)
        depth = yield from self.eye.capture()
        covered, odd = self.eye.inspect(depth, found, around), None
        yield from self.shutter(False)
        yield from arm.movej(arm.home if rest is None else rest)
        if covered is None:
            self.say(f"경고: 유리가 더러워 용접을 검사하지 못했다(오염 {self.eye.glass:.0%})")
            return None, None
        self.say(f"용접 검사: 비드가 용접선의 {covered[0]:.0%}, {covered[1]:.0%}를 덮었다")
        maps, holes = zip(*self.eye.strips(depth, found, around))
        maps = np.array([high[: min(map(len, maps))] for high in maps])  # 점군에서 찾은 용접선은 길이가 1mm쯤 서로 다르다. 짧은 쪽에 맞춘다
        if self.looks and max(holes) < bead.HOLES:
            flags = self.looks.odd(maps)
            odd = flags.mean(axis=1)
            cv2.imwrite(str(bead.HERE.parents[1] / f"logs/bead_{self.lays:02d}.png"), bead.picture(maps, flags))  # 사람이 볼 그림
            self.say(f"비드 외관 검사: 용접선의 {odd[0]:.0%}, {odd[1]:.0%}가 정상 비드와 다르게 생겼다")
        elif self.looks:
            self.say(f"경고: 유리가 더러워 비드의 겉모습은 보지 못했다(읽지 못한 칸 {max(holes):.0%})")
        return covered, odd

    def weld(self):
        """OPTi3: 지그에 선 리브의 양쪽 밑동을 한 줄씩 필릿 용접한다. 용접선은 리브가 실제로 선 자리에서 구한다.

        클램프가 리브를 문 것을 확인하고, 양쪽 용접선의 두 끝에 가접을 놓는다(모두 네 점). 클램프를 풀고, 용접선마다 두 번 지난다:
        뿌리 패스(직선. 가접 위에서는 토치를 올린다) -> 처음으로 돌아가 위빙 패스 -> 끝에서 조금 되돌아와 크레이터를 메운다(lay).
        끝나면 카메라로 검사해 불량을 가린다. 아크가 끝내 붙지 않으면 거기서 그만두고, 붙은 것이 있으면 불량으로 뺀다(없으면 처음부터 다시 한다).
        """
        arm, parts = self.welder, self.parts
        while True:
            yield from self.stand_by(arm)
            if self.coupon_left and self.request is None:  # 라인의 첫 소재가 오기 전에 시편부터 용접한다
                yield from self.track_coupon() if self.track else self.weld_coupon()
                self.coupon_left = False
                continue
            i = self.request
            if i is None or parts.state[i] != "machined" or not parts.seated(i):
                if i is not None and parts.state[i] == "machined":
                    self.say("리브가 홈 자리에서 벗어났다. 로봇 B가 다시 세운다")
                self.request = None
                yield from arm.wait(0.2)
                continue
            self.say("용접을 시작한다")
            if not (yield from self.clamp(arm, True)):  # 로봇 B가 세울 때 이미 물렸다. 물린 것을 잰 값으로 확인한 뒤에만 가접한다
                self.say(f"경고: 클램프가 리브를 물지 못했다(패드 사이 {self.jaws.gap * 1000:.0f}mm). 풀고 다시 본다")
                yield from self.clamp(arm, False)
                self.request = None
                continue
            # 토치 옆 카메라로 이음을 내려다보고 용접선을 찾는다. 셔터는 보는 동안만 연다.
            yield from arm.reach(WELDER_LOOK)
            yield from self.shutter(True)
            found = self.eye.find((yield from self.eye.capture()))
            yield from self.shutter(False)
            if found is None:
                raise Fault(f"토치 카메라가 용접선을 찾지 못했다(보호 유리 오염 {self.eye.glass:.0%})")
            # 비드는 실제 리브에 그려진다. 카메라가 찾은 선이 리브의 어느 쪽인지, 실제 선과 얼마나 다른지는 시뮬레이터의 값과 견줘 본다.
            across, length = parts.rib_rot[i][:, 0], parts.rib_rot[i][:, 1]
            truth = [(a + b) / 2 for a, b, _ in parts.seams(i)]
            sides = [0 if np.dot(lean, across) < 0 else 1 for _, _, lean in found]
            off = max(np.linalg.norm((a + b) / 2 - truth[side]) for (a, b, _), side in zip(found, sides))
            self.say(f"카메라로 용접선을 찾았다(실제 자리와 {off * 1000:.1f}mm 차이)")
            jobs = []  # 용접선마다: (비드 번호, 비드의 물결이 진행 방향과 거꾸로 놓였나, 토치 자세, 지나온 비율)
            for line, (start, end, lean) in zip(sides, found):
                # 항상 로봇 쪽으로 당겨 오며 용접한다. 반대로 가면 토치가 바깥으로 기울어 먼 끝에서 닿지 않는다.
                if np.dot(end - start, np.subtract(WELDER_BASE, start)) < 0:
                    start, end = end, start
                jobs.append((line, np.dot(end - start, length) < 0, *seam_aim(start, end, lean)))  # 비드의 물결은 리브의 길이 방향 순서로 놓여 있다
            aborted = False
            try:
                yield from self.lay(i, jobs)
            except Misfire as miss:  # 토치를 그 자리에서 곧게 올려 물러난다
                aborted = True
                self.say(f"경고: {miss}. 이 제품의 용접을 그만둔다")
                yield from arm.movel(lift(arm.tool(), 0.10))
                yield from arm.movej(arm.home)
            yield from self.clamp(arm, False)  # 가접하다 그만뒀으면 아직 물려 있다
            # 붙은 것이 있으면 같은 카메라로 다시 내려다보고 비드가 용접선을 끝까지 덮었는지, 겉모습이 정상 비드와 같은지 검사한다
            covered, odd = (yield from self.check(found, WELDER_LOOK)) if parts.fused[i] else (None, None)
            bad = aborted or defective(covered, odd)
            self.streak = self.streak + 1 if bad else 0
            if not bad:
                parts.set_state(i, "welded")
                self.welds += 1
                self.say("용접을 마쳤다")
            elif parts.fused[i]:
                parts.set_state(i, "rejected")
                self.rejects += 1
                self.say(f"불량으로 판정했다({'아크가 붙지 않아 용접을 다 하지 못했다' if aborted else '검사에서 떨어졌다'}). 로봇 B가 불량 상자로 뺀다")
            else:
                self.say("붙은 것이 없어 제품은 멀쩡하다" + (". 처음부터 다시 용접한다" if self.streak < REJECT_STOP else ""))
            self.request = None
            if self.streak >= REJECT_STOP:
                raise Fault(f"용접이 {self.streak}번 연달아 잘못됐다. 용접기를 점검해야 한다")
