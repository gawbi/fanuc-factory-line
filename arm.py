"""6축 팔 한 대(그리퍼는 있을 수도 없을 수도 있다). 움직임은 kinematics.py로 미리 풀어 관절 경로로 만든 뒤 따라간다.

프로그램은 제너레이터로 쓴다. 명령마다 `yield from`으로 끝날 때까지 기다린다:

    yield from arm.movej(arm.home)            # 관절 이동 (J)
    yield from arm.reach(target)              # 툴이 target이 되는 곳으로 관절 이동
    yield from arm.movel(target, speed=0.2)   # 툴을 직선으로 (L). target은 월드 기준 4x4
    held = yield from arm.grip()              # 닫고, 무엇을 잡았는지(벌어진 폭 m) 돌려받는다
    yield from arm.release()

툴 좌표계: +X가 툴이 뻗는 방향(접근 방향), ±Y가 손가락이 벌어지는 방향.
"""

import numpy as np
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

import gripper
import shapes
from kinematics import Chain, frame, pose, rot
from layout import ASSETS, CARRY_SPEED, GRIP_FORCE, OPTI3_URDF, OPTI3_USD, ROBOTS, TCP, TORCH_AXIS, back

OPEN_FORCE = 200.0  # 벌릴 때와 쥔 채 버틸 때의 힘 한계 N. 쥐는 힘은 grip()이 따로 건다
FINGER_SPEED = 0.15  # 패드 사이의 폭이 바뀌는 속도 m/s (2F-140은 0.03~0.25)
HOLD = 0.006  # 쥔 채 붙들 때 목표 폭을 멈춘 폭보다 이만큼 좁게 둔다. 구동 토크가 힘 한계에 걸리기에 충분하고, 놓쳐도 이만큼만 더 닫힌다
EMPTY = 0.004  # 닫았을 때 벌어진 폭이 이보다 작으면 빈손이다
# 이동이 끝났다고 보는 관절 오차 rad. 2F-140으로 쥐고 있으면 손목(J5)에 오차가 남는다: 가운데를 쥐면 4mrad,
# 제품을 가장자리로 쥐면 9mrad까지(M-10, 실측. 손끝에서 2mm). 무언가에 막혔을 때는 60mrad 넘게 벌어진다.
SETTLE = 0.012
HALF_TURN = pose((0, 0, 0), rot((1, 0, 0), np.pi))  # 툴 축 둘레로 반 바퀴

# IK가 머무는 관절 범위. URDF 한계보다 좁혀 두면 팔꿈치가 아래로 꺾이거나 손목이 뒤로 젖혀진 해로 넘어가지 않는다.
# J5 상한 1.6이 중요하다: 풀어 두면 "덜 움직이는 해"로 손목이 뒤집힌 자세(J5 2.3)가 뽑혀 그리퍼가 문틀에 걸렸다.
FANUC_RANGE = ((-3.0, 3.0), (-1.3, 1.5), (-2.6, 1.3), (-2.2, 2.2), (-2.3, 1.6), (-3.9, 3.9))
FANUC_SEEDS = ((0.2, -0.5, 0.0, -0.87, 0.0), (-0.2, -0.9, 0.0, 0.7, 0.0))  # J2~J6: 툴이 아래를 볼 때, 앞을 볼 때
OPTI3_SEEDS = ((0.2, 1.2, 0.0, 1.2, 0.0),)  # 팔꿈치가 위로 접히고 토치가 아래를 보는 자세


class Unreachable(RuntimeError):
    """가려는 자세에 닿지 못한다(작업 영역 밖이거나 직선 경로 중간에 특이점)."""


def smooth(t):
    """0..1 -> 0..1. 시작과 끝에서 속도와 가속도가 0인 5차 곡선."""
    t = min(max(t, 0.0), 1.0)
    return t * t * t * (10 - 15 * t + 6 * t * t)


def fanuc_chain(model):
    chain = Chain(ROBOTS[model], "base_link", "flange", tool=pose((TCP, 0, 0)))
    chain.lower, chain.upper = np.array(FANUC_RANGE).T
    return chain


def opti3_chain():
    chain = Chain(OPTI3_URDF, "link0", "link6")  # 토치 끝 오프셋은 Arm.finish_stage가 USD에서 읽어 넣는다
    chain.lower, chain.upper = chain.lower + 0.1, chain.upper - 0.1
    return chain


class Arm:
    def __init__(self, stage, name, chain, usd, position, yaw, gains, seeds, fingers=True, source=None, pedestal="frame", column=0.14):
        """position은 로봇 베이스 바닥 중심(월드). 그 아래 바닥까지 받침대(반지름 column의 기둥)를 세운다. source는 usd 안의 프림 경로.

        gains는 큰 관절(1~3축)의 (강성 N·m/rad, 감쇠). 손목 세 축은 그 1/10을 쓴다.
        """
        self.name, self.path, self.chain, self.gains = name, f"/World/{name}", chain, gains
        self.joints = chain.names + (gripper.JOINTS if fingers else [])
        self.seeds = seeds
        root = UsdGeom.Xform.Define(stage, self.path)
        root.AddTranslateOp().Set(Gf.Vec3d(*position))
        root.AddRotateZOp().Set(float(np.degrees(yaw)))
        robot = stage.DefinePrim(self.path + "/robot")
        robot.GetReferences().AddReference(str(usd), *((source,) if source else ()))
        if not source:
            robot.GetVariantSet("Physics").SetVariantSelection("physx")
        if pedestal and position[2] > 0.02:
            shapes.cylinder(stage, self.path + "_pedestal", column, position[2], (*position[:2], position[2] / 2), pedestal)
            shapes.box(stage, self.path + "_foot", (0.5, 0.5, 0.02), (*position[:2], 0.01), pedestal, yaw=yaw)
        self.q = np.zeros(6)  # 지금 명령하고 있는 팔 관절각. 첫 자세는 set_home()으로 정한다
        self.velocity = np.zeros(6)
        self.lead = 0.0  # 이 프레임에서 아직 보내지 않은 구간(s). substep()이 줄여 간다
        self.width = gripper.OPEN  # 지금 명령하고 있는 패드 사이의 폭
        self.holding = False  # 무언가를 쥐고 있다(마지막 grip에서 손가락이 다 닫히지 않았다)
        self.holds = set()  # 멈춰 있는 이유들("fire", "stop"). 비어 있어야 움직인다. pause()로 바꾼다
        self.dt = 1 / 60
        self.clock = lambda: 0.0  # 경고에 찍을 시뮬레이션 시간. sim.py가 넣어 준다
        self.art = None

    @classmethod
    def fanuc(cls, stage, name, model, position, yaw, gains=(1e6, 2e4)):
        return cls(stage, name, fanuc_chain(model), ASSETS / model / model / f"{model}.usda", position, yaw, gains, FANUC_SEEDS)

    @classmethod
    def opti3(cls, stage, name, position, yaw):
        # 기둥은 로봇 베이스 굵기로 가늘게 세운다. 시편을 용접할 때 팔을 접어 손목을 베이스 옆까지 내리는데, 반지름 0.14m 기둥에는 손목이 걸려
        # 3번 관절이 0.1rad 못 미쳤다(실측).
        return cls(stage, name, opti3_chain(), OPTI3_USD, position, yaw, (2e5, 4e3), OPTI3_SEEDS, fingers=False, source="/World/indy", column=0.09)

    # ── 씬 준비 ──────────────────────────────────────────────────────────────
    def finish_stage(self, stage, tool=None, tool_parent=None):
        """에셋이 로드된 뒤 한 번. tool은 툴 끝 프림, tool_parent는 그것이 붙은 마지막 링크(둘 다 robot 기준 경로)."""
        cache = UsdGeom.XformCache()
        to_world = lambda prim: np.array(cache.GetLocalToWorldTransform(prim)).T  # noqa: E731  (USD는 행벡터 규약이다)
        robot = stage.GetPrimAtPath(self.path + "/robot")
        for prim in Usd.PrimRange(robot):
            if prim.GetName().endswith("_inner_finger") and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                shapes.grippy(prim)  # 패드가 붙은 링크
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                self.root = str(prim.GetPath())
                PhysxSchema.PhysxArticulationAPI.Apply(prim).CreateEnabledSelfCollisionsAttr(False)
        if len(self.joints) > 6:
            gripper.couple(stage, robot)
        self.base = to_world(robot)
        if tool:  # 툴 끝의 위치는 USD에서 읽고, 방향은 노즐 축이 툴 +X가 되게 잡는다
            offset = np.linalg.inv(to_world(robot.GetPrimAtPath(tool_parent))) @ to_world(robot.GetPrimAtPath(tool))
            self.chain.tail = frame(TORCH_AXIS, (0, 1, 0), offset[:3, 3])

    def set_home(self, target):
        """home 자세를 월드 툴 자세로 정한다. Play 전에 부른다."""
        self.home = self.q = self.solve(target)

    def connect(self):
        """Play 이후 한 번: 물리 뷰를 잡고, 게인을 주고, home 자세로 옮긴다."""
        from isaacsim.core.experimental.prims import Articulation  # Kit이 뜬 뒤에만 임포트할 수 있다
        from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager

        self.art = Articulation(self.root)
        SimulationManager.register_callback(self.substep, SimulationEvent.PHYSICS_PRE_STEP)
        names = self.art.dof_names
        assert sorted(names) == sorted(self.joints), f"{self.name}: 관절이 URDF와 다르다 {names}"
        self.order = [names.index(n) for n in self.joints]
        count = len(self.joints)
        stiffness, damping = np.zeros(count), np.zeros(count)
        stiffness[self.order[:6]] = [self.gains[0]] * 3 + [self.gains[0] / 10] * 3
        damping[self.order[:6]] = [self.gains[1]] * 3 + [self.gains[1] / 10] * 3
        if count > 6:  # 그리퍼는 구동 관절 하나만 서보를 건다. 나머지는 mimic 제약이 끌고 간다
            stiffness[self.order[6]], damping[self.order[6]] = gripper.GAINS
        self.art.set_dof_gains(stiffness[None], damping[None])
        # TGS에서 속도 반복은 1이면 된다. 많으면 쥔 소재가 미끄러진다(cell_ship.Amr 참고).
        # 위치 반복은 그리퍼가 달린 팔에서 128이 필요하다. 32에서는 쥐는 동안 패드가 소재를 2mm씩 파고들고, mimic 관계가 7mrad 어긋나고,
        # 그 오차가 손목(J5)으로 번져 손끝이 2mm 밀렸다. 64에서 4~6mrad, 96에서 1mrad, 128에서 0.3mrad였다(실측).
        self.art.set_solver_iteration_counts([128 if count > 6 else 32], [1])
        # 실제 제어기의 중력 보상에 해당한다. 켜 두면 PD만으로는 팔을 뻗었을 때 끝이 몇 mm 처진다.
        self.art.set_link_enabled_gravities(np.zeros((1, self.art.num_links), dtype=bool))
        self.art.set_dof_positions(self._targets()[None])
        self._send()

    def check(self, link, link_world):
        """URDF로 푼 FK가 시뮬레이터와 맞는지. link는 URDF 링크 이름, link_world는 그 링크의 실제 월드 위치."""
        expected = (self.base @ self.chain.upto(link).fk(self.measured()[0]))[:3, 3]
        error = np.linalg.norm(expected - link_world)
        print(f"[{self.name}] 기구학 확인: {link} 위치 오차 {error * 1000:.2f} mm", flush=True)
        assert error < 2e-3, f"{self.name}: URDF와 USD가 다르다. {link} 위치 오차 {error * 1000:.1f} mm"

    def _targets(self):
        out = np.zeros(len(self.joints))
        out[self.order[:6]] = self.q
        if len(self.joints) > 6:  # 따라 도는 관절의 목표도 늘 관계에 맞춰 둔다(처음 자세를 놓을 때 이 값으로 옮긴다)
            closed = gripper.angle(self.width)
            out[self.order[6:]] = [closed, *(k * closed for k in gripper.MIMIC.values())]
        return out

    def _send(self):
        velocity = np.zeros(len(self.joints))
        velocity[self.order[:6]] = self.velocity  # 속도 목표를 같이 줘야 프레임 사이에서 끊기지 않고 따라온다
        self.art.set_dof_position_targets(self._targets()[None])
        self.art.set_dof_velocity_targets(velocity[None])
        self.lead = self.dt

    def substep(self, dt, _context=None):
        """물리 걸음 직전마다: 위치 목표를 이 프레임의 끝 자세(self.q)까지 일정한 속도로 나눠 보낸다(서보 주기의 보간).

        프레임마다 한 번만 보내면 목표가 계단처럼 뛰어 팔 속도가 60Hz로 출렁이고, 쥔 소재가 그때마다 조금씩 밀린다.
        물리 주기가 짧을수록 계단이 날카롭게 풀려 더 심하다(500Hz에서 9mm 밀려 바이스에 걸렸다. 보간하면 0.02mm, 실측).
        """
        if self.lead > 0.0 and self.velocity.any():
            self.lead = max(0.0, self.lead - dt)
            target = self._targets()
            target[self.order[:6]] -= self.velocity * self.lead
            self.art.set_dof_position_targets(target[None])

    @property
    def paused(self):
        return bool(self.holds)

    def pause(self, on, why="fire"):
        """그 자리에서 멈추거나(on=True) 다시 움직이게 한다. 멈춘 동안 셀은 이 팔의 프로그램을 돌리지 않는다.

        이유(why)마다 따로 걸린다. 불이 꺼져도 정지 명령이 남아 있으면 계속 서 있다.
        """
        (self.holds.add if on else self.holds.discard)(why)
        if on:  # 속도 목표가 남아 있으면 위치 목표에서 그만큼 밀려난 채로 선다
            self.velocity = np.zeros(6)
            self._send()

    def grip_force(self, newtons):
        effort = self.art.get_dof_max_efforts().numpy()[0]
        effort[self.order[6]] = newtons * gripper.lever(self.measured()[1])  # 패드의 힘 -> 구동 관절의 토크
        self.art.set_dof_max_efforts(effort[None])

    # ── 상태 ────────────────────────────────────────────────────────────────
    def measured(self):
        """지금 실제 (팔 관절각 6개, 손가락 벌림 폭)."""
        q = self.art.get_dof_positions().numpy()[0][self.order]
        # NaN은 어떤 비교도 거짓이라 "잡았는가", "도착했는가" 검사를 전부 통과해 버린다. 여기서 멈춘다.
        assert np.isfinite(q).all(), f"{self.name}: 물리가 발산했다(관절값 NaN). 접촉이나 게인을 확인한다"
        return q[:6], (gripper.gap(q[6]) if len(q) > 6 else 0.0)

    def tool(self, q=None):
        """툴 자세(월드). q를 주지 않으면 명령 중인 자세."""
        return self.base @ self.chain.fk(self.q if q is None else q)

    def _solve(self, target):
        local = np.linalg.inv(self.base) @ target
        aim = np.arctan2(local[1, 3], local[0, 3])
        found = [self.chain.ik(local, seed) for seed in (self.q, *((aim, *s) for s in self.seeds))]
        found = [q for q in found if q is not None]
        return min(found, key=lambda q: np.abs(q - self.q).max()) if found else None

    def solve(self, target):
        """월드 자세 target이 되는 관절각. 지금 자세와 기종별 시드에서 풀어, 가장 적게 움직이는 해를 고른다."""
        q = self._solve(target)
        if q is None:
            raise Unreachable(f"{self.name}: {np.round(target[:3, 3], 3)} 에 닿지 못한다")
        return q

    def prefer(self, target, clearance):
        """두 손가락 그리퍼는 툴 축 둘레로 반 바퀴 돌려 잡아도 같다. 둘 중 지금 자세에서 덜 움직이는 쪽을 돌려준다.

        물러난 자세에 닿고, 거기서 target까지 직선으로 들어갈 수 있는 쪽만 친다(pick과 place가 그렇게 움직인다).
        """
        options = []
        for option in (target, target @ HALF_TURN):
            q = self._solve(back(option, clearance))
            if q is not None and self.chain.line(q, np.linalg.inv(self.base) @ option) is not None:
                options.append((q, option))
        if not options:
            raise Unreachable(f"{self.name}: {np.round(target[:3, 3], 3)} 에 닿지 못한다")
        return min(options, key=lambda found: np.abs(found[0] - self.q).max())[1]

    # ── 명령 (제너레이터) ────────────────────────────────────────────────────
    def wait(self, seconds):
        t = 0.0
        while t < seconds:
            t += self.dt
            self._send()
            yield

    def _follow(self, path, duration, steady=False):
        """관절 경로(K x 6)를 duration초에 걸쳐 따라가고, 실제 관절이 따라올 때까지 기다린다. steady면 처음부터 끝까지 한결같은 빠르기로 간다."""
        last = len(path) - 1
        t = 0.0
        while t < duration:
            t += self.dt
            s = (min(t / duration, 1.0) if steady else smooth(t / duration)) * last
            i = min(int(s), last - 1)
            q = path[i] + (path[i + 1] - path[i]) * (s - i)
            self.velocity, self.q = (q - self.q) / self.dt, q
            self._send()
            yield
        self.q, self.velocity = np.array(path[-1]), np.zeros(6)
        for _ in range(int(2.0 / self.dt)):
            self._send()
            if np.abs(self.measured()[0] - self.q).max() < SETTLE:
                return
            yield
        error = np.abs(self.measured()[0] - self.q)
        print(f"[{self.clock():7.1f}s] [{self.name}] 경고: 목표 자세에 못 미쳤다(무언가에 막혔을 수 있다). 관절 오차 {np.round(error, 3)}, 목표 {np.round(self.q, 2)}", flush=True)

    def movej(self, q, speed=0.9):
        """관절 보간 이동. speed는 각 관절 속도 한계에 대한 비율."""
        q = np.array(q, float)
        if self.holding:  # 쥔 것이 손 안에서 밀리거나 돌지 않게 천천히 간다
            speed = min(speed, CARRY_SPEED)
        duration = 1.875 * np.max(np.abs(q - self.q) / (self.chain.speed * speed))  # 5차 곡선의 최고 속도는 평균의 1.875배
        yield from self._follow(np.array((self.q, q)), max(duration, 0.3))

    def movel(self, target, speed=0.4, turn=1.5):
        """툴을 월드 자세 target까지 직선으로. speed m/s, turn rad/s."""
        local = np.linalg.inv(self.base) @ target
        path = self.chain.line(self.q, local)
        if path is None:
            raise Unreachable(f"{self.name}: {np.round(target[:3, 3], 3)} 까지 직선으로 갈 수 없다")
        start = self.chain.fk(self.q)
        distance = np.linalg.norm(local[:3, 3] - start[:3, 3])
        angle = np.arccos(np.clip((np.trace(start[:3, :3].T @ local[:3, :3]) - 1) / 2, -1, 1))
        # 직선 구간에서도 관절 속도 한계는 지킨다(특이점 근처에서는 관절이 빨리 돌아야 해서 저절로 느려진다).
        joints = np.max(np.abs(np.diff(path, axis=0)) / self.chain.speed) * (len(path) - 1)
        yield from self._follow(path, max(1.875 * max(distance / speed, angle / turn, joints), 0.3))

    def trace(self, targets, speed=None, seconds=None):
        """툴을 월드 자세들을 차례로 잇는 꺾은선으로 옮긴다(위빙처럼 잘게 꺾이는 길). speed는 가장 빠른 구간의 빠르기 m/s.

        구간마다 걸리는 시간이 같다. 같은 자세를 거듭 넣으면 그만큼 머문다.
        seconds를 주면 speed 대신 그 시간에 걸쳐 한결같은 빠르기로 지난다(용접은 진행 속도가 일정해야 한다. 가감속 없이 가도 초당 수 mm라 무리가 없다).
        """
        path, at, length = [np.array(self.q)], self.chain.fk(self.q)[:3, 3], 0.0
        for target in targets:
            local = np.linalg.inv(self.base) @ target
            piece = self.chain.line(path[-1], local)
            if piece is None:
                raise Unreachable(f"{self.name}: {np.round(target[:3, 3], 3)} 까지 직선으로 갈 수 없다")
            path.extend(piece[1:])
            length, at = length + np.linalg.norm(local[:3, 3] - at), local[:3, 3]
        if seconds is None:
            yield from self._follow(np.array(path), max(1.875 * length / speed, 0.3))
        else:
            yield from self._follow(np.array(path), seconds, steady=True)

    def servo(self, target):
        """이번 프레임에 툴을 월드 자세 target으로 보낸다. 바로 옆의 자세여야 한다(센서를 보며 프레임마다 길을 고치는 추적용. trace는 길을 미리 다 알아야 한다)."""
        path = self.chain.line(self.q, np.linalg.inv(self.base) @ target)
        if path is None:
            raise Unreachable(f"{self.name}: {np.round(target[:3, 3], 3)} 으로 한 걸음 갈 수 없다")
        self.velocity, self.q = (path[-1] - self.q) / self.dt, path[-1]
        self._send()

    def reach(self, target, speed=0.9):
        """툴이 월드 자세 target이 되는 곳으로 관절 이동."""
        yield from self.movej(self.solve(target), speed)

    def _slew(self, width):
        """명령 폭을 width 쪽으로 한 프레임만큼 옮긴다. 다 왔으면 True.

        목표를 한 번에 바꾸면 구동 관절만 튀어 나가고 따라 도는 관절이 뒤처져, mimic 제약이 그것을 바로잡다가 발산한다
        (문 손잡이를 놓는 순간 관절값이 NaN이 됐다). 실제 그리퍼처럼 정해진 속도로 움직인다.
        """
        step = FINGER_SPEED * self.dt
        self.width += float(np.clip(width - self.width, -step, step))
        return abs(width - self.width) < 1e-9

    def release(self, width=gripper.OPEN):
        """width까지 벌린다(더 좁은 값을 주면 그만큼 닫는다)."""
        self.grip_force(OPEN_FORCE)
        self.holding = False
        for _ in range(int(2.5 / self.dt)):
            arrived = self._slew(width)
            self._send()
            yield
            if arrived and abs(self.measured()[1] - width) < 0.002:
                return

    def grip(self, force=GRIP_FORCE):
        """force(N)로 닫는다. 패드가 멈추면 끝나고, 그때 벌어져 있는 폭(m)을 돌려준다. 빈손이면 0에 가깝다.

        쥔 뒤에는 그 힘 한계에 걸린 채로 붙든다(목표 폭은 멈춘 폭보다 HOLD만큼 좁게 둔다).
        두 패드는 mimic 제약으로 묶여 늘 가운데로 모이므로, 힘 제어로 붙들어도 소재가 무는 방향으로 밀리지 않는다.
        멈춘 자리에서 '힘만큼 더 조인 위치'를 목표로 주는 방식(평행 그리퍼에서 쓰던 것)은 여기서는 쓰면 안 된다:
        뻣뻣한 위치 서보가 접촉을 이겨서 패드가 소재를 3mm씩 파고들고, mimic 관계가 깨지고, 손목(J5)까지 6mrad 밀린다(실측).
        """
        self.grip_force(force)
        previous, still = None, 0
        for _ in range(int(2.5 / self.dt)):
            self._slew(0.0)
            self._send()
            yield
            width = self.measured()[1]
            still = still + 1 if previous is not None and abs(width - previous) < 2e-5 else 0
            previous = width
            if still >= 6:
                break
        self.holding = previous > EMPTY
        if self.holding:
            self.grip_force(force)  # 멈춘 폭에서의 지렛대 길이로 다시 맞춘다
            self.width = max(previous - HOLD, 0.0)
        else:  # 빈손이면 힘 한계를 되돌린다. 약한 힘으로 닫힌 채 무언가에 스치면 손가락이 밀려나며 물리가 발산한다
            self.grip_force(OPEN_FORCE)
            self.width = previous
        self._send()
        return previous

    def pick(self, grasp, clearance=0.12, opening=gripper.OPEN, force=GRIP_FORCE):
        """grasp 자세로 집는다: 툴 축 뒤에서 다가가 → 닫고 → 같은 길로 물러난다. 잡은 폭을 돌려준다."""
        grasp = self.prefer(grasp, clearance)
        yield from self.reach(back(grasp, clearance))
        yield from self.release(opening)
        yield from self.movel(grasp, speed=0.2)
        width = yield from self.grip(force)
        yield from self.movel(back(grasp, clearance))
        return width

    def place(self, target, clearance=0.12, opening=gripper.OPEN, speed=0.9, then=()):
        """잡고 있는 것을 target 자세에서 놓는다. speed는 거기까지 옮겨 가는 관절 속도(한계에 대한 비율).

        then은 손가락을 벌린 뒤 물러나기 전에 돌릴 제너레이터다(놓은 것을 지그의 클램프가 물 때까지 그 곁에서 기다린다).
        """
        target = self.prefer(target, clearance)
        yield from self.reach(back(target, clearance), speed)
        yield from self.movel(target, speed=0.15)
        yield from self.release(opening)
        yield from then
        yield from self.movel(back(target, clearance))
