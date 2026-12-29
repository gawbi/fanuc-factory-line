"""CNC 셀: 머시닝센터와 그 앞의 CRX-20iA/L(로봇 A).

참고 영상처럼 로봇이 사람 대신 기계를 다룬다. 손잡이를 잡아 문을 밀어 열고, 바이스 핸들을 돌려 조이고,
조작반의 사이클 스타트 버튼을 누른다. 기계는 그 결과(문 위치, 핸들 각, 버튼 깊이)만 보고 움직인다.
로봇과 기계 사이에 신호선은 없다. 실제로 기존 설비에 협동로봇을 붙일 때 쓰는 방식이다.
"""

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics

import shapes
from arm import EMPTY, Arm
from cell import Cell
from parts import CUTTER
from layout import (
    A_BASE,
    A_HOME,
    A_YAW,
    BELT1_DROP,
    BELT1_PLACE,
    BUTTON,
    BUTTON_PUSH,
    BUTTON_TRAVEL,
    CONSOLE_TOP,
    CLAMP_HANDLE,
    CLAMP_TURN,
    CNC_SIZE,
    CUT_TIME,
    DOOR_FRONT,
    DOOR_HALF,
    DOOR_HANDLE,
    DOOR_HANDLE_LENGTH,
    DOOR_TRAVEL,
    DOOR_Z,
    JAW_FORCE,
    JAW_GAP,
    JAW_HEIGHT,
    PART,
    TABLE_TOP,
    TRAY_TOP,
    TRAY_XY,
    VISE_ABOVE,
    VISE_BED,
    VISE_GRASP,
    VISE_PLACE,
    VISE_XY,
    back,
    clamp_grasp,
    door_grasp,
)

W, D, H = CNC_SIZE
T = 0.04  # 외장 두께
DOOR_Y = -0.035  # 문짝 중심. 정면 벽(y 0~0.04) 앞을 지나간다
FIXED_JAW = VISE_XY[1] + PART[1] / 2  # 고정 조의 무는 면
HEAD_REST = 1.75  # 쉬는 동안 공구 끝 높이. 로봇이 드나드는 높이(1.5 이하)보다 위
APPROACH = 1.5  # 가공 시작과 끝에 주축이 오르내리는 시간
OPENING = PART[0] + 0.03  # 소재를 집으러 갈 때 벌리는 폭
LAMPS = {"idle": "lamp_yellow", "cutting": "lamp_green", "done": "lamp_green", "hold": "lamp_red"}


class Cnc:
    """상태: idle(비었거나 소재를 물리는 중) -> cutting -> done(가공품을 꺼내 가길 기다림) -> idle."""

    def __init__(self, stage, parts):
        self.stage, self.parts = stage, parts
        s, p = stage, "/World/Cnc"
        z0, z1 = DOOR_Z
        side = W / 2 - DOOR_HALF
        for name, size, pos in (
            ("left", (T, D, H), (-W / 2 + T / 2, D / 2, H / 2)),
            ("right", (T, D, H), (W / 2 - T / 2, D / 2, H / 2)),
            ("rear", (W, T, H), (0, D - T / 2, H / 2)),
            ("roof", (W, D, T), (0, D / 2, H - T / 2)),
            ("front_left", (side, T, H), (-(W / 2 + DOOR_HALF) / 2, T / 2, H / 2)),
            ("front_right", (side, T, H), ((W / 2 + DOOR_HALF) / 2, T / 2, H / 2)),
            ("sill", (2 * DOOR_HALF, T, z0), (0, T / 2, z0 / 2)),
            ("header", (2 * DOOR_HALF, T, H - z1), (0, T / 2, (H + z1) / 2)),
        ):
            shapes.box(s, f"{p}/shell/{name}", size, pos, "cast")
        shapes.box(s, f"{p}/shell/skirt", (W + 0.01, D + 0.01, 0.30), (0, D / 2, 0.15), "dark", collide=False)
        shapes.box(s, f"{p}/shell/rail", (W - 0.1, 0.03, 0.05), (0, DOOR_Y, z1 + 0.085), "dark", collide=False)
        shapes.box(s, f"{p}/column", (0.6, 0.6, H - 0.2), (0, D - 0.45, (H - 0.2) / 2), "cast", collide=False)
        shapes.box(s, f"{p}/bed", (1.3, 1.4, TABLE_TOP - 0.06), (0, 0.95, (TABLE_TOP - 0.06) / 2), "frame")
        shapes.box(s, f"{p}/table", (1.1, 0.55, 0.06), (0, 0.45, TABLE_TOP - 0.03), "steel")

        # 바이스: 몸통과 고정 조는 테이블에 붙어 있고, 가동 조만 Y로 움직인다.
        bed = VISE_BED - TABLE_TOP
        shapes.box(s, f"{p}/vise/body", (0.16, 0.29, bed), (0, 0.405, TABLE_TOP + bed / 2), "blue")
        shapes.box(s, f"{p}/vise/fixed_jaw", (0.14, 0.04, JAW_HEIGHT), (0, FIXED_JAW + 0.02, VISE_BED + JAW_HEIGHT / 2), "steel")
        jaw_at = (0, FIXED_JAW - PART[1] - JAW_GAP - 0.02, VISE_BED + JAW_HEIGHT / 2 + 0.001)  # 몸통에서 1mm 띄운다(끌리지 않게)
        jaw = shapes.body(s, f"{p}/jaw", jaw_at, 1.5)
        shapes.box(s, f"{p}/jaw/block", (0.14, 0.04, JAW_HEIGHT), (0, 0, 0), "steel")
        self.jaw_drive = shapes.joint(s, f"{p}/jaw_joint", "prismatic", jaw, "Y", jaw_at, (0, JAW_GAP + 0.006), 2e5, 2e3, JAW_FORCE)
        self.jaw_target = 0.0

        # 클램프 레버: 세로축 위의 T자. X 방향이면 풀림, Y 방향이면 조임. 감쇠만 있어서 놓은 자리에 그대로 있다.
        post = CLAMP_HANDLE[2] - 0.01 - TABLE_TOP  # 테이블에서 레버 밑면까지
        shapes.box(s, f"{p}/vise/lever_base", (0.05, 0.05, 0.03), (*CLAMP_HANDLE[:2], TABLE_TOP + 0.015), "blue")
        handle = shapes.body(s, f"{p}/handle", CLAMP_HANDLE, 0.3)
        shapes.box(s, f"{p}/handle/bar", (0.10, 0.02, 0.02), (0, 0, 0), "steel")
        shapes.cylinder(s, f"{p}/handle/shaft", 0.006, post, (0, 0, -0.01 - post / 2), "steel", collide=False)  # 손가락 사이(틈 20mm)를 지난다
        shapes.joint(s, f"{p}/handle_joint", "revolute", handle, "Z", CLAMP_HANDLE, (-95, 5), damping=0.01)

        # 문: -X로 밀려 열린다. 손잡이는 오른쪽 문틀에서 앞으로 나온 세로 막대다.
        door_at = (0, DOOR_Y, (z0 + z1) / 2)
        door = shapes.body(s, f"{p}/door", door_at, 12.0)
        dw, dh = 2 * DOOR_HALF + 0.06, z1 - z0 + 0.06
        shapes.box(s, f"{p}/door/glass", (dw - 0.2, 0.012, dh - 0.12), (0, 0, 0), "glass")
        for name, size, pos in (
            ("top", (dw, 0.03, 0.06), (0, 0, dh / 2 - 0.03)),
            ("bottom", (dw, 0.03, 0.06), (0, 0, -dh / 2 + 0.03)),
            ("left", (0.10, 0.03, dh), (-dw / 2 + 0.05, 0, 0)),
            ("right", (0.10, 0.03, dh), (dw / 2 - 0.05, 0, 0)),
        ):
            shapes.box(s, f"{p}/door/{name}", size, pos, "yellow")
        hx, hy, hz = np.subtract(DOOR_HANDLE, door_at)
        shapes.box(s, f"{p}/door/handle", (0.025, 0.03, DOOR_HANDLE_LENGTH), (hx, hy, hz), "dark")
        for name, dz in (("standoff_a", -0.03), ("standoff_b", -0.10)):  # 위쪽 7cm는 비워 둔다(위에서 내려 잡는 자리)
            shapes.box(s, f"{p}/door/{name}", (0.02, -hy - 0.03, 0.02), (hx, hy / 2, hz + dz), "dark")  # 문짝 앞면에서 막대 뒷면까지
        # 멈춤턱은 로봇이 문을 대는 자리보다 조금 바깥에 둔다. 딱 맞추면 팔이 턱을 누르다가, 놓는 순간 문이 튕겨 나온다.
        shapes.joint(s, f"{p}/door_joint", "prismatic", door, "X", door_at, (-DOOR_TRAVEL - 0.02, 0.01), damping=60.0)

        # 조작반: 화면과, 그 아래로 나온 수평 콘솔. 콘솔 위에 사이클 스타트 버튼(눌린다)과 비상정지(모양만)가 있다.
        px, by = BUTTON[:2]
        shapes.box(s, f"{p}/panel/body", (0.42, 0.12, 0.75), (px, -0.06, 1.43), "dark")
        shapes.box(s, f"{p}/panel/screen", (0.30, 0.004, 0.22), (px, -0.122, 1.60), "screen", collide=False)
        console = shapes.box(s, f"{p}/panel/console", (0.42, 0.32, 0.06), (px, -0.28, CONSOLE_TOP - 0.03), "dark")
        shapes.cylinder(s, f"{p}/panel/estop", 0.025, 0.03, (px + 0.12, by, CONSOLE_TOP + 0.015), "lamp_red", collide=False)
        button_at = (px, by, BUTTON[2] - 0.01)
        button = shapes.body(s, f"{p}/button", button_at, 0.05)
        shapes.cylinder(s, f"{p}/button/cap", 0.022, 0.02, (0, 0, 0), "button")
        UsdPhysics.FilteredPairsAPI.Apply(button).CreateFilteredPairsRel().AddTarget(console.GetPath())  # 눌리면 콘솔 안으로 들어간다
        shapes.joint(s, f"{p}/button_joint", "prismatic", button, "Z", button_at, (-BUTTON_TRAVEL, 0), stiffness=1500.0, damping=20.0)

        # 주축 헤드와 경광등은 모양만 있다(충돌체 없음). 헤드의 원점이 공구 끝이다.
        self.head = UsdGeom.Xform.Define(s, f"{p}/head")
        self.head_at = self.head.AddTranslateOp()
        shapes.box(s, f"{p}/head/casing", (0.34, 0.5, 0.6), (0, 0.22, 0.62), "cast", collide=False)
        shapes.cylinder(s, f"{p}/head/nose", 0.07, 0.2, (0, 0, 0.24), "steel", collide=False)
        spindle = UsdGeom.Xform.Define(s, f"{p}/head/spindle")
        self.spin = spindle.AddRotateZOp()
        shapes.cylinder(s, f"{p}/head/spindle/holder", 0.03, 0.08, (0, 0, 0.11), "dark", collide=False)
        shapes.cylinder(s, f"{p}/head/spindle/tool", CUTTER, 0.07, (0, 0, 0.035), "machined", collide=False)
        shapes.box(s, f"{p}/head/spindle/flute", (0.013, 0.002, 0.03), (0, 0, 0.015), "dark", collide=False)  # 도는 것이 보이게
        self.head_at.Set(Gf.Vec3d(*VISE_XY, HEAD_REST))
        self.lamps = {
            look: shapes.cylinder(s, f"{p}/lamp/{look}", 0.035, 0.07, (W / 2 - 0.25, 0.15, H + 0.045 + 0.075 * i), "lamp_off", collide=False)
            for i, look in enumerate(("lamp_green", "lamp_yellow", "lamp_red"))
        }
        shapes.cylinder(s, f"{p}/lamp/pole", 0.012, 0.02, (W / 2 - 0.25, 0.15, H + 0.005), "dark", collide=False)

        self.paths = [f"{p}/door", f"{p}/handle", f"{p}/button"]
        self.door, self.clamp, self.pressed = 0.0, 0.0, False  # 문이 열린 정도 0~1, 조인 정도 0~1, 버튼
        self.status, self.part, self.t, self.cycles = "idle", None, 0.0, 0
        self.lit = None
        self.alarm = False  # 화재 경보: 가공을 멈춰 둔다(주축과 이송 정지). 풀리면 이어서 깎는다

    def connect(self):
        from isaacsim.core.experimental.prims import RigidPrim  # Kit이 뜬 뒤에만 임포트할 수 있다

        self.view = RigidPrim(self.paths)
        self.rest = self.view.get_world_poses()[0].numpy().copy()

    def step(self, dt):
        positions, quats = self.view.get_world_poses()
        positions, quats = positions.numpy(), quats.numpy()
        self.door = float(np.clip((self.rest[0][0] - positions[0][0]) / DOOR_TRAVEL, 0, 1))
        angle = 2 * np.arctan2(quats[1][3], quats[1][0])  # 레버는 Z축 둘레로만 돈다
        self.clamp = float(np.clip(-angle / CLAMP_TURN, 0, 1))
        self.pressed = self.rest[2][2] - positions[2][2] > BUTTON_TRAVEL / 2

        # 핸들을 돌린 만큼 가동 조가 나아간다(나사). 끝까지 가면 소재를 4mm 지나친 곳이 목표라 JAW_FORCE로 문다.
        target = self.clamp * (JAW_GAP + 0.004)
        if abs(target - self.jaw_target) > 1e-4:
            self.jaw_target = target
            self.jaw_drive.GetTargetPositionAttr().Set(target)

        low = (VISE_XY[0] - 0.05, FIXED_JAW - PART[1] - JAW_GAP - 0.02, VISE_BED)
        held = self.parts.inside(low, (VISE_XY[0] + 0.05, FIXED_JAW, VISE_BED + PART[2]))
        self.part = held[0] if held else None

        status = self.status
        if status == "idle" and self.pressed and self.door < 0.02 and self.clamp > 0.9 and self.part is not None and not self.alarm:
            status, self.t = "cutting", 0.0
        elif status in ("cutting", "hold"):
            status = "hold" if self.door > 0.02 or self.alarm else "cutting"  # 가공 중에 문이 열리거나 경보가 울리면 멈췄다가 이어서 한다
            if status == "cutting":
                self.t += dt
                self.cut(self.t)
                if self.t >= CUT_TIME:
                    status, self.cycles = "done", self.cycles + 1
                    self.parts.set_state(self.part, "machined")
        elif status == "done" and self.part is None:
            status = "idle"
        self.status = status
        lit = LAMPS[status] if status != "done" or int(self.t * 2) % 2 else None  # 완료는 초록 점멸
        self.t += dt if status == "done" else 0.0
        if lit != self.lit:
            self.lit = lit
            for look, prim in self.lamps.items():
                shapes.paint(prim, look if look == lit else "lamp_off")

    def cut(self, t):
        """가공 중 주축의 움직임. 내려와서 윗면을 한 줄씩 훑고 올라간다. 공구가 지나간 자리의 살이 깎여 나간다."""
        progress = float(np.clip((t - APPROACH) / (CUT_TIME - 2 * APPROACH), 0, 1))
        down = min(t, CUT_TIME - t, APPROACH) / APPROACH  # 0(위) ~ 1(가공 깊이)
        x, y, z = (float(v) for v in self.parts.mill(self.part, progress, cutting=down >= 1.0))  # 물리가 주는 값은 float32라 Gf가 받지 않는다
        self.head_at.Set(Gf.Vec3d(x, y, HEAD_REST + (z - HEAD_REST) * down))
        self.spin.Set(float(t * 3000 % 360))


# ── 로봇 A의 동작. 자세만으로 정해지므로 물리 없이도 돌려 볼 수 있다(test_layout.py) ─────
def slide_door(arm, opening):
    """문 손잡이를 위에서 잡고 민다. opening=True면 연다. home에서 시작해 home으로 돌아온다.

    기계 정면 가까이에서는 직선으로만 움직인다. 관절 이동은 툴 끝이 호를 그리며 처져서,
    놓고 돌아가는 길에 손가락이 손잡이를 걸어 문을 다시 끌고 간다.
    """
    start, end = (0, 1) if opening else (1, 0)
    yield from arm.movel(back(door_grasp(start), 0.12))
    yield from arm.release(0.07)
    yield from arm.movel(door_grasp(start), speed=0.2)
    yield from arm.grip(60)
    yield from arm.movel(door_grasp(end))
    yield from arm.release(0.07)
    yield from arm.movel(back(door_grasp(end), 0.12))
    yield from arm.movel(A_HOME)


def turn_clamp(arm, tighten):
    """바이스 앞의 클램프 레버를 위에서 잡고 손목만 돌린다."""
    start, end = (0, 1) if tighten else (1, 0)
    yield from arm.reach(DOOR_FRONT)
    yield from arm.movel(back(clamp_grasp(start), 0.12))
    yield from arm.release(0.06)
    yield from arm.movel(clamp_grasp(start), speed=0.2)
    yield from arm.grip(60)
    yield from arm.movel(clamp_grasp(end))
    yield from arm.release(0.06)
    yield from arm.movel(back(clamp_grasp(end), 0.12))
    yield from arm.movel(DOOR_FRONT)


def press_start(arm):
    """손가락을 닫고 그 끝으로 사이클 스타트 버튼을 누른다. home에서 시작해 home으로 돌아온다.

    버튼까지는 직선으로 오간다. 관절 이동은 툴 끝이 호를 그려서, 손목(J5)이 기계 정면 쪽으로 부풀어 문짝을 민다.
    """
    yield from arm.grip(40)
    yield from arm.movel(back(BUTTON_PUSH, 0.10))
    yield from arm.movel(BUTTON_PUSH, speed=0.08)
    yield from arm.wait(0.3)
    yield from arm.movel(back(BUTTON_PUSH, 0.10))
    yield from arm.movel(A_HOME)


def load_vise(arm):
    """쥐고 있는 소재를 바이스에 내려놓는다."""
    yield from arm.reach(DOOR_FRONT)
    yield from arm.movel(VISE_ABOVE)
    yield from arm.movel(VISE_PLACE, speed=0.12)
    yield from arm.release(OPENING)
    yield from arm.movel(VISE_ABOVE)
    yield from arm.movel(DOOR_FRONT)


def unload_vise(arm):
    """바이스의 가공품을 집어 문 앞으로 나온다. 잡은 폭을 돌려준다."""
    yield from arm.reach(DOOR_FRONT)
    yield from arm.release(OPENING)
    yield from arm.movel(VISE_ABOVE)
    yield from arm.movel(VISE_GRASP, speed=0.15)
    width = yield from arm.grip()
    yield from arm.movel(VISE_ABOVE)
    yield from arm.movel(DOOR_FRONT)
    return width


def via_home(arm, routine):
    """home을 거쳐서 일 하나를 한다. 일과 일 사이의 관절 이동이 지나는 길이 몇 가지로 정해져 설비를 치지 않는다."""
    yield from arm.movej(arm.home)
    return (yield from routine)


class CncCell(Cell):
    name = "CNC"

    def __init__(self, stage, parts, line):
        self.parts, self.line = parts, line
        self.machine = Cnc(stage, parts)
        shapes.box(stage, "/World/Tray/stand", (0.42, 0.52, TRAY_TOP - 0.02), (*TRAY_XY, (TRAY_TOP - 0.02) / 2), "frame")
        shapes.box(stage, "/World/Tray/plate", (0.40, 0.50, 0.02), (*TRAY_XY, TRAY_TOP - 0.01), "steel")
        self.arm = Arm.fanuc(stage, "RobotA", "crx20ia_l", A_BASE, A_YAW)
        self.task = "대기"

    def finish_stage(self, stage):
        self.arm.finish_stage(stage)
        self.arm.set_home(A_HOME)

    def connect(self, clock):
        self.machine.connect()
        self.arm.connect()
        self.start(clock, (self.arm, self.run()))

    def step(self, dt):
        self.machine.step(dt)
        self.tick()

    def raw(self):
        """트레이에 놓인 가공 전 소재들. 로봇에 가까운 것부터."""
        low, high = (TRAY_XY[0] - 0.2, TRAY_XY[1] - 0.25, TRAY_TOP), (TRAY_XY[0] + 0.2, TRAY_XY[1] + 0.25, TRAY_TOP + 0.1)
        found = [i for i in self.parts.inside(low, high) if self.parts.state[i] == "raw" and self.parts.resting(i)]
        return sorted(found, key=lambda i: np.linalg.norm(self.parts.xyz[i][:2] - A_BASE[:2]))

    def do(self, task, routine):
        self.task = task
        self.say(task)
        return via_home(self.arm, routine)

    def run(self):
        """기계의 실제 상태를 보고 다음 할 일을 고른다. 어느 단계에서 다시 시작해도 이어서 돈다."""
        arm, machine = self.arm, self.machine
        yield from arm.wait(1.0)
        while True:
            yield from self.stand_by(arm)
            if machine.status == "done":
                if machine.door < 0.9:
                    yield from self.do("문을 연다", slide_door(arm, opening=True))
                if machine.clamp > 0.1:
                    yield from self.do("클램프를 푼다", turn_clamp(arm, tighten=False))
                width = yield from self.do("가공품을 꺼낸다", unload_vise(arm))
                if width < EMPTY:
                    self.say("가공품을 잡지 못했다. 다시 시도한다")
                    continue
                while not self.line.clear(self.line.belt1, BELT1_DROP):
                    yield from arm.wait(0.2)
                self.line.belt1.busy = True
                yield from self.do("벨트에 올린다", arm.place(BELT1_PLACE))
                self.line.belt1.busy = False
            elif machine.status == "idle" and machine.part is None and self.raw():
                if machine.door < 0.9:
                    yield from self.do("문을 연다", slide_door(arm, opening=True))
                plan = self.parts.grasp(self.raw()[0])
                if plan is None:  # 트레이의 소재가 비스듬히 놓였다. 사람이 바로 놓을 때까지 기다린다
                    yield from arm.wait(0.5)
                    continue
                width = yield from self.do("소재를 집는다", arm.pick(plan[0], opening=OPENING))
                if width < EMPTY:
                    self.say("소재를 잡지 못했다. 다시 시도한다")
                    continue
                yield from self.do("바이스에 넣는다", load_vise(arm))
            elif machine.status == "idle" and machine.part is not None:
                if machine.clamp < 0.9:
                    yield from self.do("클램프를 조인다", turn_clamp(arm, tighten=True))
                if machine.door > 0.02:
                    yield from self.do("문을 닫는다", slide_door(arm, opening=False))
                yield from self.do("사이클 스타트를 누른다", press_start(arm))
                yield from arm.movej(arm.home)
                yield from arm.wait(0.5)
                if machine.status != "cutting":
                    self.say(f"가공이 시작되지 않았다(문 {machine.door:.2f}, 클램프 {machine.clamp:.2f}). 다시 확인한다")
            else:
                self.task = "가공 중" if machine.status == "cutting" else "소재를 기다린다"
                if np.abs(arm.q - arm.home).max() > 0.01:
                    yield from arm.movej(arm.home)
                yield from arm.wait(0.3)
