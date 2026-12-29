"""출하 셀: 벨트2 끝에서 빈으로 떨어진 소재를 M-10iD/12가 빈피킹해 AMR의 상자에 담고, 상자가 차면 AMR이 출하 스테이션으로 간다.

빈 안의 제품은 떨어지면서 제멋대로 놓인다. 빈 위의 뎁스 카메라로 찍어 GraspGenX가 준 파지 후보에서 고른다(vision.py).
보이는 윗면만으로 쓸 후보가 없으면(리브에 기대어 누운 것, 모로 선 것) 같은 영상에 제품의 모양을 맞춰 놓인 자세를 추정하고(pose_fit.py),
그 자세로 놓은 모양 전체를 GraspGenX에 다시 묻는다. 그래도 없거나 파지 서버가 꺼져 있으면 추정한 자세에 규칙을 적용한다(parts.grasp_at).
눈을 끄고 돌릴 때(--no-eye)만 놓인 자세를 시뮬레이터에서 읽는다.
AMR이 자리를 비운 동안에는 소재가 빈에 쌓여 기다린다.
"""

import math

import numpy as np
from pxr import Gf, UsdGeom

import gripper
import shapes
from arm import EMPTY, Arm
from cell import Cell
from kinematics import quat_to_rot
from parts import grasp_at
from pose_fit import apart, locate
from layout import (
    AMR_AXLE_Z,
    AMR_DECK,
    AMR_DOCK,
    AMR_HALF_TRACK,
    AMR_SHIP,
    AMR_WHEEL_RADIUS,
    BELT2,
    BELT_TOP,
    BELT_WIDTH,
    BELT_Y,
    BIN_FLOOR,
    BIN_INNER,
    BIN_WALL,
    BIN_XY,
    DEPART_KG,
    PART_COUNT,
    M10_BASE,
    M10_HOME,
    M10_YAW,
    PART,
    PRODUCT_MASS,
    TOTE_FLOOR,
    TOTE_INNER,
    TOTE_SLOTS,
    TOTE_WALL,
    TOTE_XY,
    TRAY_SLOTS,
    TRAY_TOP,
    UNLOAD_TIME,
    down,
)

MAX_V, MAX_W, ACCEL = 0.8, 0.8, 0.6  # AMR 속도 한계 m/s, rad/s, 가속 m/s²
ARRIVE = 0.02  # 목표까지 이 거리 안이면 도착
WALL = 0.02  # 빈과 상자의 벽 두께


def should_depart(weight, count, idle):
    """AMR이 지금 출하 스테이션으로 떠나야 하는가.

    weight: 상자에 담긴 무게(kg), count: 담긴 소재 수, idle: 마지막 소재가 담긴 뒤(또는 도킹한 뒤) 지난 시간(s).
    로봇이 상자에 손을 넣고 있는 동안에는 호출되지 않는다. AMR이 자리를 비운 동안 소재는 빈에 쌓여 기다린다.
    """
    # TODO(human): 지금은 무게만 본다. 라인 운영 방침에 맞게 정한다(README의 "AMR이 떠나는 규칙" 참고).
    return weight >= DEPART_KG


def drive_command(x, y, yaw, gx, gy):
    """현재 자세에서 목표점으로 가는 (선속도, 각속도). 목표가 뒤에 있으면 돌지 않고 후진한다. 도착했으면 (0, 0)."""
    dx, dy = gx - x, gy - y
    distance = math.hypot(dx, dy)
    if distance < ARRIVE:
        return 0.0, 0.0
    direction = 1.0 if dx * math.cos(yaw) + dy * math.sin(yaw) >= 0 else -1.0
    error = math.atan2(direction * dy, direction * dx) - yaw
    error = math.atan2(math.sin(error), math.cos(error))
    # 멀면 빠르게, 다가가면 천천히. 방향이 틀어져 있으면 먼저 바로잡는다.
    v = direction * min(MAX_V, max(0.04, 1.5 * distance)) * max(0.0, math.cos(error))
    return v, max(-MAX_W, min(MAX_W, 2.0 * error))


class Amr:
    """iw.hub 한 대. 상판에 상자를 싣고 도킹 자리와 출하 스테이션 사이를 직선으로 오간다."""

    def __init__(self, stage, assets):
        import isaacsim.core.experimental.utils.stage as stage_utils  # Kit이 뜬 뒤에만 임포트할 수 있다

        self.stage = stage
        root = UsdGeom.Xform.Define(stage, "/World/Amr")
        root.AddTranslateOp().Set(Gf.Vec3d(*AMR_DOCK, AMR_AXLE_Z))
        stage_utils.add_reference_to_stage(assets + "/Isaac/Robots/Idealworks/iwhub/iw_hub.usd", "/World/Amr/robot")
        for name, (x, y) in (("dock", AMR_DOCK), ("ship", AMR_SHIP)):  # 바닥 표식
            shapes.box(stage, f"/World/Marks/{name}", (1.6, 0.8, 0.004), (x - 0.32, y, 0.002), "yellow" if name == "dock" else "blue", collide=False)
        self.goal, self.speed = None, 0.0
        self.halted = set()  # 그 자리에 세워 두는 이유들("fire", "stop"). 목표는 그대로 두어서, 비워지면 가던 길을 간다
        self.pose = (*AMR_DOCK, 0.0)

    def finish_stage(self, stage):
        """상자를 상판(lift) 강체의 자식으로 만든다. 따로 관절을 달지 않아도 AMR과 한 몸으로 움직인다."""
        lift = stage.GetPrimAtPath("/World/Amr/robot/lift")
        to_lift = np.linalg.inv(np.array(UsdGeom.XformCache().GetLocalToWorldTransform(lift)).T)
        w, d = TOTE_INNER
        cx, cy = TOTE_XY
        for name, size, pos in (
            ("floor", (w + 2 * WALL, d + 2 * WALL, 0.015), (cx, cy, TOTE_FLOOR - 0.0075)),
            ("front", (WALL, d + 2 * WALL, TOTE_WALL), (cx + w / 2 + WALL / 2, cy, TOTE_FLOOR + TOTE_WALL / 2)),
            ("rear", (WALL, d + 2 * WALL, TOTE_WALL), (cx - w / 2 - WALL / 2, cy, TOTE_FLOOR + TOTE_WALL / 2)),
            ("left", (w, WALL, TOTE_WALL), (cx, cy + d / 2 + WALL / 2, TOTE_FLOOR + TOTE_WALL / 2)),
            ("right", (w, WALL, TOTE_WALL), (cx, cy - d / 2 - WALL / 2, TOTE_FLOOR + TOTE_WALL / 2)),
        ):
            shapes.box(stage, f"/World/Amr/robot/lift/tote_{name}", size, (to_lift @ (*pos, 1))[:3], "tote", round=0.006)

    def connect(self):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim

        self.art = Articulation("/World/Amr/robot")
        # 에셋에는 (위치 64, 속도 32)가 들어 있다. PhysX는 작은 섬들을 한 묶음으로 풀어서, 이 값이 멀리 있는
        # 팔의 접촉에도 적용된다. TGS에서 속도 반복이 많으면 마찰 접촉이 물러져, 로봇 A가 쥔 소재가 7mm씩 미끄러졌다.
        self.art.set_solver_iteration_counts([16], [1])
        self.wheels = [self.art.dof_names.index(n) for n in ("left_wheel_joint", "right_wheel_joint")]
        self.anchor = None  # 서 있는 동안 붙들어 두는 자리(차체의 위치와 방향)
        self.chassis = RigidPrim("/World/Amr/robot/chassis")

    def step(self, dt):
        position, quat = self.chassis.get_world_poses()
        (x, y, _), rotation = position.numpy()[0], quat_to_rot(quat.numpy()[0])
        self.pose = (x, y, math.atan2(rotation[1, 0], rotation[0, 0]))
        v, w = drive_command(*self.pose, *self.goal) if self.goal else (0.0, 0.0)
        if self.goal and v == 0.0 and w == 0.0:
            self.goal = None  # 도착
        if self.halted:
            v = w = 0.0
        self.speed += max(-ACCEL * dt, min(ACCEL * dt, v - self.speed))  # 급출발하면 상자 안의 소재가 쏠린다
        if self.speed != 0.0 or v != 0.0 or w != 0.0:
            self.anchor = None
        else:
            # 서 있는 동안에는 선 자리에 붙든다(실물의 주차 브레이크와 도킹 핀이 하는 일).
            # 바퀴는 돌지 않는데도(에셋의 바퀴 감쇠 1e9, 각도 변화 0.001rad) 차체가 초당 0.7mm씩 미끄러졌다(500Hz, 실측).
            # 접촉 솔버의 수치 오차로, 팔의 위치 반복을 128로 올린 뒤 더 빨라졌다. 도킹한 채 2분이면 10cm 밀려나,
            # 로봇 C가 "AMR이 자리에 없다"고 보고 소재를 쥔 채 끝까지 기다렸다.
            self.anchor = self.anchor or [a.numpy().copy() for a in self.art.get_world_poses()]
            self.art.set_world_poses(*self.anchor)
            self.art.set_velocities(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32))
        target = np.zeros(self.art.num_dofs)
        target[self.wheels] = ((self.speed - w * AMR_HALF_TRACK) / AMR_WHEEL_RADIUS, (self.speed + w * AMR_HALF_TRACK) / AMR_WHEEL_RADIUS)
        self.art.set_dof_velocity_targets(target[None])

    def stopped(self):
        return self.goal is None and abs(self.speed) < 0.01

    def at(self, place):
        return self.stopped() and math.dist(self.pose[:2], place) < 0.1

    def tote(self, offset=(0.0, 0.0)):
        """상자 안의 점(상자 중심 기준 offset)의 월드 xy. AMR이 조금 비뚤게 서도 따라간다."""
        x, y, yaw = self.pose
        ox, oy = AMR_DECK[0] + offset[0], offset[1]
        return x + ox * math.cos(yaw) - oy * math.sin(yaw), y + ox * math.sin(yaw) + oy * math.cos(yaw)

    def loaded(self, parts):
        """상자에 담긴 소재 번호들."""
        cx, cy = self.tote()
        half = max(TOTE_INNER) / 2
        return parts.inside((cx - half, cy - half, TOTE_FLOOR - 0.01), (cx + half, cy + half, TOTE_FLOOR + 0.3))


class ShipCell(Cell):
    name = "출하"

    def __init__(self, stage, parts, assets, eye=True):
        self.parts = parts
        self.eye = None
        if eye:
            from vision import BinEye  # 렌더 제품을 하나 더 만든다. 쓰지 않을 때는 임포트도 하지 않는다

            self.eye = BinEye(stage)
        bx, by = BIN_XY
        w, d = BIN_INNER
        shapes.box(stage, "/World/Bin/stand", (w, d, BIN_FLOOR - 0.015), (bx, by, (BIN_FLOOR - 0.015) / 2), "frame", round=0.015)
        shapes.box(stage, "/World/Bin/floor", (w + 2 * WALL, d + 2 * WALL, 0.015), (bx, by, BIN_FLOOR - 0.0075), "steel")
        for name, size, pos in (
            ("east", (WALL, d + 2 * WALL, BIN_WALL), (bx + w / 2 + WALL / 2, by, BIN_FLOOR + BIN_WALL / 2)),
            ("west", (WALL, d + 2 * WALL, BIN_WALL), (bx - w / 2 - WALL / 2, by, BIN_FLOOR + BIN_WALL / 2)),
            ("north", (w, WALL, BIN_WALL), (bx, by + d / 2 + WALL / 2, BIN_FLOOR + BIN_WALL / 2)),
            ("south", (w, WALL, BIN_WALL), (bx, by - d / 2 - WALL / 2, BIN_FLOOR + BIN_WALL / 2)),
        ):
            shapes.box(stage, f"/World/Bin/{name}", size, pos, "yellow", round=0.006)
        self.arm = Arm.fanuc(stage, "RobotC", "m10_12_14d", M10_BASE, M10_YAW, gains=(3e6, 6e4))
        self.amr = Amr(stage, assets)
        self.state = "docked"  # docked -> to_ship -> unloading -> to_dock -> docked
        self.busy = False  # 로봇이 상자에 손을 넣고 있다(AMR이 떠나면 안 된다)
        self.timer, self.idle, self.weight, self.shipped, self.trips = 0.0, 0.0, 0.0, 0, 0
        self.dispatch = False  # 무게와 상관없이, 로봇이 손을 떼는 대로 떠나라는 명령(control.py). 떠나면 지워진다
        self.tally = dict.fromkeys(("시도", "GraspGenX", "모양 전체", "규칙", "빈손", "놓침", "흩뜨림", "못 맞춤"), 0)  # 빈피킹 집계
        self.server = True  # 파지 서버가 답하는가. 한 번 답이 없으면 그 뒤로는 묻지 않는다
        self.fits = []  # 카메라로 추정한 자세가 실제(시뮬레이터)와 달랐던 정도(m). 검증용 기록이고, 집는 데는 쓰지 않는다
        self.drops, self.drill_done = None, False  # 파지 시험(drill)에서 남은 횟수
        self.task = "대기"

    def finish_stage(self, stage):
        self.arm.finish_stage(stage)
        self.arm.set_home(M10_HOME)
        self.amr.finish_stage(stage)

    def connect(self, clock):
        self.arm.connect()
        self.amr.connect()
        self.start(clock, (self.arm, self.run()))

    def in_bin(self):
        low = (BIN_XY[0] - BIN_INNER[0] / 2, BIN_XY[1] - BIN_INNER[1] / 2, BIN_FLOOR)
        return self.parts.inside(low, (BIN_XY[0] + BIN_INNER[0] / 2, BIN_XY[1] + BIN_INNER[1] / 2, BIN_FLOOR + 0.25))

    def step(self, dt):
        parts, amr = self.parts, self.amr
        amr.step(dt)
        loaded = amr.loaded(parts)
        self.weight = len(loaded) * PRODUCT_MASS  # 로드셀이 읽을 값
        self.idle += dt
        self.timer += dt
        leave = not self.alarm and ((self.dispatch and loaded) or should_depart(self.weight, len(loaded), self.idle))  # 경보 중에는 떠나지 않는다
        if self.state == "docked" and not self.busy and amr.at(AMR_DOCK) and leave:
            self.say(f"상자 {self.weight:.1f} kg ({len(loaded)}개). 출하 스테이션으로 출발한다")
            self.state, amr.goal, self.dispatch = "to_ship", AMR_SHIP, False
        elif self.state == "to_ship" and amr.at(AMR_SHIP):
            self.state, self.timer = "unloading", 0.0
        elif self.state == "unloading" and self.timer > UNLOAD_TIME:
            free = [slot for slot in TRAY_SLOTS if not parts.near(slot, 0.05)]
            for i, slot in zip(loaded, free):  # 내린 소재는 새 소재가 되어 트레이로 돌아온다(공급을 대신한다)
                parts.teleport(i, (*slot, TRAY_TOP + PART[2] / 2))
            self.shipped, self.trips = self.shipped + len(loaded), self.trips + 1
            self.say(f"{len(loaded)}개를 내렸다(누적 {self.shipped}개). 돌아간다")
            self.state, amr.goal = "to_dock", AMR_DOCK
        elif self.state == "to_dock" and amr.at(AMR_DOCK):
            self.state, self.idle = "docked", 0.0
        if self.drops is not None:
            self._drill()
        self.tick()

    def drill(self, count, seed=0):
        """파지 시험(도메인 랜덤화): 제품 하나를 빈 위에서 아무 방향으로나 떨어뜨리고, 집어 상자에 담으면 다시 떨어뜨리기를 count번 한다.

        sim.py --drill N 으로 켠다. 끝나면 몇 번 만에 담았는지, 빈손과 놓침이 몇 번이었는지 한 줄로 찍는다.
        """
        self.drops, self.total, self.rng, self.dropped, self.first_try, self.gave_up = count, count, np.random.default_rng(seed), None, 0, 0

    def _drill(self):
        parts, i, t = self.parts, PART_COUNT - 1, self.tally
        if self.dropped is not None:
            at, tried = self.dropped
            if i in self.amr.loaded(parts) and parts.resting(i) and not self.busy:
                self.first_try += t["시도"] - tried == 1
            elif self.clock() - at > 90.0:  # 이번 것은 실패로 치고 다음으로 넘어간다
                self.gave_up += 1
                self.say(f"경고: 떨어뜨린 지 90초가 지나도 담지 못했다. 위치 {np.round(parts.xyz[i], 2)} 윗면 방향 {np.round(parts.rot[i][:, 2], 2)}")
            else:
                return
            self.dropped = None
        if self.drops == 0:
            self.say(
                f"파지 시험 끝: {self.total}번 떨어뜨려 {self.total - self.gave_up}번 담았다(첫 시도에 {self.first_try}번). "
                f"시도 {t['시도']}번 = GraspGenX {t['GraspGenX']}(그중 모양 전체로 물은 것 {t['모양 전체']}) + 규칙 {t['규칙']}, 빈손 {t['빈손']}번, 옮기다 놓침 {t['놓침']}번, 흩뜨리기 {t['흩뜨림']}번"
            )
            if self.fits or t["못 맞춤"]:
                whole, base = np.array(self.fits).reshape(-1, 2).T * 1000
                self.say(
                    f"자세 추정 {len(base)}번: 베이스가 실제와 다른 정도는 평균 {base.mean() if len(base) else 0:.1f}mm, 최대 {base.max() if len(base) else 0:.1f}mm. "
                    f"리브를 다르게 본 것 {int((whole > 2).sum())}번, 맞추지 못한 것 {t['못 맞춤']}번"
                )
            self.drops, self.drill_done = None, True
        elif self.task in ("소재를 기다린다", "잡을 수 있는 소재가 없다") and not self.arm.holding:  # 로봇이 손을 떼고 물러난 뒤에 떨어뜨린다
            quat = self.rng.normal(size=4)
            xyz = (BIN_XY[0] + self.rng.uniform(-0.12, 0.12), BIN_XY[1] + self.rng.uniform(-0.09, 0.09), BIN_FLOOR + 0.22)
            parts.teleport(i, xyz, state="welded", quat=quat / np.linalg.norm(quat))
            self.drops -= 1
            self.dropped = (self.clock(), t["시도"])

    def blocked(self, others):
        """손가락 끝 자리가 빈 벽이나 다른 소재(others: 그 중심들)에 막혔는지 알려 주는 함수."""
        half = np.array(BIN_INNER) / 2 - 0.008
        return lambda point: bool(np.any(np.abs(point[:2] - BIN_XY) > half) or any(np.linalg.norm(point - other) < 0.065 for other in others))

    def known(self, depth):
        """보이는 윗면만으로는 GraspGenX가 쓸 후보를 내지 못한 영상에서: 덩어리마다 제품의 모양을 맞춰 자세를 추정하고,
        그 자세로 놓은 모양 전체를 GraspGenX에 다시 묻는다. 거기서도 없거나 파지 서버가 꺼져 있으면 추정한 자세에 규칙을 적용한다.

        돌려주는 것은 ((툴 자세, TCP에서 소재의 맨 아래까지, 벌릴 폭), 무엇을 골랐는지 적은 글). 집을 수 있는 것이 없으면 (None, None).
        """
        parts, clouds = self.parts, self.eye.clouds(depth)
        for k, cloud in enumerate(clouds):  # 높이 솟은 덩어리부터
            found = locate(cloud)
            if found is None:  # 제품 모양에 맞지 않는다(둘이 붙어 있거나, 제품이 아니다)
                self.tally["못 맞춤"] += 1
                continue
            rotation, center, _ = found
            others = [other for j, other in enumerate(clouds) if j != k]
            seen = self.eye.plan_whole(rotation, center, others, self.arm, 0.15, self.clear_of_belt) if self.server else ()
            if seen:
                plan, how = (seen[0], seen[1], gripper.OPEN), f"GraspGenX(모양 전체) {seen[3]}"
            else:
                plan = grasp_at(rotation, center, True, self.blocked([other.mean(axis=0) for other in others]), self.clear_of_belt)
                how = plan and f"규칙, 기울기 {np.degrees(np.arccos(np.clip(-plan[0][2, 0], -1, 1))):.0f}도"
            if plan is not None:
                i = min(self.in_bin(), key=lambda j: np.linalg.norm(parts.xyz[j] - center))  # 검증용: 실제로는 어디에 어떻게 놓여 있었나
                self.fits.append(apart(rotation, center, parts.rot[i], parts.xyz[i]))
                return plan, f"{how}, 카메라로 추정한 자세가 실제와 {self.fits[-1][1] * 1000:.1f}mm 차이"
        return None, None

    def clear_of_belt(self, tool, clearance=0.15):
        """이 툴 자세로 집으러 다가가도 손목이 벨트2의 끝에 걸리지 않는가.

        벨트2는 빈의 서쪽 벽 바로 위에서 끝난다(윗면이 빈 바닥보다 0.38m 높다). 서쪽에서 기울여 들어가는 자세는 손목이 그 속을 지난다.
        그렇게 다가가다 그리퍼가 벨트에 부딪혀 물리가 발산했다(파지 시험, 실측). 툴 축을 따라 TCP에서 손목까지를 5cm마다 본다.
        """
        for retreat in (0.0, clearance):
            for along in np.arange(0.0, 0.46, 0.05):
                x, y, z = tool[:3, 3] - tool[:3, 0] * (retreat + along)
                if x < BELT2[1] + 0.08 and abs(y - BELT_Y) < BELT_WIDTH / 2 + 0.15 and z < BELT_TOP + 0.08:
                    return False
        return True

    def run(self):
        arm, parts, amr = self.arm, self.parts, self.amr
        yield from arm.wait(1.0)
        stuck = 0.0
        while True:
            yield from self.stand_by(arm)
            waiting = sorted((i for i in self.in_bin() if parts.resting(i)), key=lambda i: -parts.xyz[i][2])  # 위에 있는 것부터
            if self.state != "docked" or not waiting:
                self.task = "AMR을 기다린다" if waiting else "소재를 기다린다"
                yield from arm.wait(0.3)
                continue
            plan, how = None, "규칙"
            if self.eye:
                depth = yield from self.eye.capture()
                seen = self.eye.plan(depth, arm, 0.15, self.clear_of_belt) if self.server else ()
                if seen is None:
                    self.say("파지 서버(grasp_server.py)가 꺼져 있다. 카메라로 추정한 자세에 규칙을 적용해 집는다")
                    self.server = False
                elif seen:
                    tool, above, tilt, note = seen
                    # 똑바로 내려가 집었으면 바닥에서 뜬 높이 그대로 내려놓는다. 기울여 집은 것은 세웠을 때 어디가 아래로 올지 모르니 넉넉히 띄운다.
                    plan, how = (tool, above if tilt < np.radians(15) else 0.09, gripper.OPEN), f"GraspGenX {note}"
                if plan is None:  # 쓸 후보가 없다: 같은 영상에서 자세를 추정해, 모양 전체로 다시 묻거나 규칙으로 집는다
                    plan, how = self.known(depth)
            else:  # 눈을 끄고 돌릴 때: 놓인 자세를 시뮬레이터에서 읽는다
                found = next((f for i in waiting if (f := parts.grasp(i, self.blocked([parts.xyz[j] for j in self.in_bin() if j != i]), self.clear_of_belt))), None)
                plan, how = found, found and f"규칙, 기울기 {np.degrees(np.arccos(np.clip(-found[0][2, 0], -1, 1))):.0f}도"
            if plan is None:
                stuck += 0.5
                self.task = "잡을 수 있는 소재가 없다"
                if stuck >= 3.0:
                    self.tally["흩뜨림"] += 1
                    yield from self.do("소재를 흩뜨린다", self.nudge(waiting[0]))
                    stuck = 0.0
                yield from arm.wait(0.5)
                continue
            stuck = 0.0
            grasp, above, opening = plan  # above: 집을 때 TCP가 놓인 면에서 떠 있던 높이
            self.tally["시도"] += 1
            self.tally["GraspGenX" if how.startswith("GraspGenX") else "규칙"] += 1
            self.tally["모양 전체"] += how.startswith("GraspGenX(모양 전체)")
            before = len(amr.loaded(parts))
            width = yield from self.do(f"빈에서 집는다({how})", arm.pick(grasp, clearance=0.15, opening=opening))
            if self.eye:
                self.eye.show([], None)
            if width < EMPTY:
                self.tally["빈손"] += 1
                self.say("소재를 잡지 못했다. 다시 시도한다")
                continue
            if self.state != "docked" or not amr.at(AMR_DOCK):  # 집는 사이에 AMR이 떠났다
                while self.state != "docked" or not amr.at(AMR_DOCK):
                    self.task = "소재를 쥐고 AMR을 기다린다"
                    yield from arm.wait(0.3)
            self.busy = True
            slot = TOTE_SLOTS[len(amr.loaded(parts)) % len(TOTE_SLOTS)]
            x, y = amr.tote(np.subtract(slot, TOTE_XY))
            layer = len(amr.loaded(parts)) // len(TOTE_SLOTS)
            target = down((x, y, TOTE_FLOOR + layer * max(PART) + above + 0.004))
            # 기울여 집은 것과 눈이 고른 자세로 집은 것은 천천히 옮긴다. 손목을 세우며 빠르게 돌리면 손에서 빠진다(파지 시험, 실측):
            # 규칙으로 기울여 집은 18번 중 3번, 눈으로 집어 빠르게 옮긴 것은 500Hz에서 11번 중 8번을 놓쳤다(눈의 파지는 패드가 면에 몇 도 어긋나 닿는다).
            careful = how.startswith("GraspGenX") or np.arccos(np.clip(-grasp[2, 0], -1, 1)) > np.radians(5)
            yield from self.do("상자에 담는다", arm.place(target, clearance=0.25, speed=0.25 if careful else 0.9))
            self.busy, self.idle = False, 0.0
            yield from arm.movej(arm.home)
            if len(amr.loaded(parts)) <= before:  # 로드셀이 늘지 않았다
                self.tally["놓침"] += 1
                self.say(f"경고: 집은 것을 상자에 담지 못했다(옮기다 놓쳤다). 다시 본다. 집은 방법: {how}")

    def do(self, task, routine):
        self.task = task
        self.say(task)
        return routine

    def nudge(self, i):
        """잡을 수 없게 놓인 것(벽에 기대어 선 것, 구석에 낀 것)을 닫은 손가락으로 밀어 눕힌다.

        물체의 옆(벽 쪽에서 가운데로, 그럴 자리가 없으면 벽을 따라)에 내려가 옆구리를 민다. 내려갈 자리가 어디에도 없으면 하지 않는다.
        """
        arm, parts = self.arm, self.parts
        at = parts.xyz[i][:2]
        inward = np.subtract(BIN_XY, at)
        inward /= np.linalg.norm(inward) + 1e-9
        along = np.array((-inward[1], inward[0]))  # 벽을 따라가는 방향
        room = np.array(BIN_INNER) / 2 - 0.03  # 손가락은 벽에서 3cm 떨어져 내려간다
        for push in (inward, along, -along):
            start = np.clip(at - push * 0.11, np.subtract(BIN_XY, room), np.add(BIN_XY, room))
            if np.linalg.norm(start - at) > 0.085:  # 물체 위가 아니라 옆에 내려갈 수 있다
                break
        else:
            return
        low = BIN_FLOOR + 0.045  # 닫은 손가락 끝이 바닥에서 1cm쯤 뜬다
        yield from arm.grip(40)
        yield from arm.reach(down((*start, low + 0.15)))
        yield from arm.movel(down((*start, low)), speed=0.1)
        yield from arm.movel(down((*(start + push * 0.16), low)), speed=0.08)
        yield from arm.movel(down((*(start + push * 0.16), low + 0.15)))
