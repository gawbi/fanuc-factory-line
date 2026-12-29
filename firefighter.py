"""화재 연출: 로봇 하나에 불이 나면 소화기를 멘 Spot이 대기 자리에서 출동해 끄고 돌아온다.

  불 내기:   Isaac Sim 창의 "Fire" 패널 버튼, 또는 실행할 때 --fire B@140 (140초에 용접 셀에 불)
  불난 로봇: 그 자세로 멈췄다가, 불이 꺼지면 하던 동작을 이어서 한다. 나머지 셀은 계속 돈다.
             AMR이 불타면 AMR이 그 자리에 서고, 로봇 C도 멈춘다(불타는 상자에 소재를 담지 않는다).
  단계:      dispatched(출동) -> spraying(분사) -> returning(불 꺼짐, 복귀)

Spot의 걷기 정책은 물리 주기 1/500초를 요구한다. 그래서 이 모듈을 켜면 씬 전체가 그 주기로 돈다(느려진다).
~/로키드안경/firefighter.py 를 이 공장에 맞게 옮긴 것이다.
"""

import math

import numpy as np
import omni.kit.commands
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents
from isaacsim.robot.policy.examples import RobotPolicyRunner, get_spot_spec
from pxr import Gf, Usd

import shapes
from layout import FIRE_AMR_STAND, FIRE_SPOTS, SPOT_DOCK, SPOT_DOCK_YAW, SPRAY_TIME

LABELS = {"A": "Robot A", "B": "Weld cell", "C": "Robot C", "AMR": "AMR"}  # 패널 글자(Kit UI 기본 글꼴은 한글이 없다)
NAMES = {"A": "로봇 A(CNC)", "B": "용접 셀", "C": "로봇 C(빈피킹)", "AMR": "AMR"}
ARRIVE_M = 0.25
FACE_RAD = 0.1
MAX_V = 1.0  # Spot 정책이 학습한 범위 안
MAX_W = 1.0
NOZZLE = 0.42  # Spot 몸 중심에서 노즐 끝까지
NOZZLE_Z = 0.2  # 몸 중심에서 노즐까지의 높이
FIRE_K = 0.03  # Flow 불 프리셋은 cm 단위다. 길이 1(cm)을 0.03m로 환산해 반지름 30cm 불로 쓴다(로키드에서 측정으로 고른 값)
JET = 4.5  # 분사 속도 m/s


def drive(x, y, yaw, gx, gy, face_yaw):
    """Spot 몸 기준 명령 [vx, vy, wz]. 목표점에 닿으면 face_yaw로 돈다. 다 됐으면 None."""
    dist = math.hypot(gx - x, gy - y)
    heading = math.atan2(gy - y, gx - x) if dist >= ARRIVE_M else face_yaw
    err = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
    if dist < ARRIVE_M and abs(err) < FACE_RAD:
        return None
    v = min(MAX_V, dist) * max(0.0, math.cos(err)) if dist >= ARRIVE_M else 0.0
    return v, 0.0, max(-MAX_W, min(MAX_W, 2.0 * err))


def flow(stage, path):
    """Flow의 불 프리셋을 path에 복사해 만들고 길이를 미터로 환산한다. {프림 타입 이름: 프림}을 돌려준다."""
    omni.kit.commands.execute("FlowCreatePresets", preset_name="Fire", paths=[path], create_copy=True)  # 부를 때마다 새 Flow 레이어에 생긴다
    prims = list(Usd.PrimRange(stage.GetPrimAtPath(path)))
    found = {p.GetTypeName(): p for p in prims} | {p.GetName(): p for p in prims}
    found["FlowSimulate"].GetAttribute("densityCellSize").Set(0.5 * FIRE_K)
    found["FlowAdvectionCombustionParams"].GetAttribute("gravity").Set(Gf.Vec3f(0, 0, -100 * FIRE_K))
    for p in prims:  # 빛이 막히는 정도(길이당)도 같은 비율로 환산한다
        attr = p.GetAttribute("attenuation")
        if attr and attr.Get() is not None:
            attr.Set(attr.Get() / FIRE_K)
    found["FlowEmitterSphere"].GetAttribute("enabled").Set(False)
    return found


class Firefighter:
    def __init__(self, stage, cnc, weld, ship, clock, panel=True):
        """Spot, 소화기, 불과 분사(Flow), 버튼 패널을 만든다. Play 전에 부른다."""
        self.stage, self.ship, self.clock = stage, ship, clock
        self.cells, self.machine, self.line = (cnc, weld, ship), cnc.machine, weld.line  # 경보를 받는 것들
        self.hold = {"A": [cnc.arm], "B": [weld.arm, weld.welder], "C": [ship.arm], "AMR": [ship.arm]}  # 불이 난 동안 멈출 팔
        half = SPOT_DOCK_YAW / 2
        self.spot = RobotPolicyRunner(
            get_spot_spec(), prim_path="/World/Spot", position=(*SPOT_DOCK, 0.7), orientation=(math.cos(half), 0.0, 0.0, math.sin(half))
        )
        self.spot.spawn()
        self.physics_dt = self.spot.physics_dt

        # 소화기는 몸통 위에, 노즐은 앞쪽에 붙인다(Spot 몸 좌표: +X 앞, +Z 위). 모양만 있고 충돌체는 없다.
        shapes.cylinder(stage, "/World/Spot/body/extinguisher", 0.09, 0.5, (-0.1, 0.0, NOZZLE_Z), "extinguisher", axis="X", collide=False)
        shapes.cylinder(stage, "/World/Spot/body/nozzle", 0.025, 0.25, (NOZZLE - 0.125, 0.0, NOZZLE_Z), "dark", axis="X", collide=False)

        self.emitter = flow(stage, "/World/Fire")["FlowEmitterSphere"]
        self.fuel = self.emitter.GetAttribute("fuel").Get()
        # 분사: 같은 유체를 태우지 않고 쓴다. 노즐에서 흰 가루가 불 쪽으로 뿜어져 나와 퍼지며 사라진다.
        spray = flow(stage, "/World/Spray")
        self.spray = spray["FlowEmitterSphere"]
        for name, value in (("fuel", 0.0), ("temperature", 0.0), ("smoke", 8.0), ("coupleRateSmoke", 60.0), ("coupleRateVelocity", 30.0),
                            ("radius", 0.08), ("velocityIsWorldSpace", True)):  # fmt: skip
            self.spray.GetAttribute(name).Set(value)
        spray["FlowAdvectionCombustionParams"].GetAttribute("combustionEnabled").Set(False)
        spray["FlowAdvectionCombustionParams"].GetAttribute("gravity").Set(Gf.Vec3f(0, 0, -0.5))
        spray["smoke"].GetAttribute("fade").Set(1.0)  # 1초 안팎이면 흩어져 사라진다
        spray["colormap"].GetAttribute("rgbaPoints").Set([Gf.Vec4f(0.9, 0.92, 0.95, 1.0)] * 6)  # 온도와 상관없이 흰 가루
        spray["colormap"].GetAttribute("colorScale").Set(2.0)
        spray["rayMarch"].GetAttribute("attenuation").Set(spray["rayMarch"].GetAttribute("attenuation").Get() * 3)  # 가는 줄기도 짙게 보이게

        self.target = None  # 불이 난 로봇(FIRE_SPOTS의 이름 또는 "AMR")
        self.phase = None  # dispatched | spraying | returning
        self.sprayed, self.put_out = 0.0, 0
        self.command = np.zeros(3, dtype=np.float32)
        self.at = SPOT_DOCK  # Spot의 지금 위치 (x, y)
        self.ready = False
        self.label = None
        if panel:
            import omni.ui as ui

            self.window = ui.Window("Fire", width=420, height=110)
            with self.window.frame:
                with ui.VStack(spacing=6):
                    self.label = ui.Label("No fire", height=24)
                    with ui.HStack(spacing=6):
                        for name, label in LABELS.items():
                            ui.Button(f"Fire: {label}", clicked_fn=lambda n=name: self.ignite(n))

    def say(self, text):
        print(f"[{self.clock():7.1f}s] [화재] {text}", flush=True)

    def fire_point(self):
        """불의 발생원 위치. 로봇 밑동에서 탄다. AMR은 움직이므로 지금 위치를 따라간다."""
        if self.target == "AMR":
            x, y, _ = self.ship.amr.pose
            return float(x) - 0.3, float(y), 0.1
        return FIRE_SPOTS[self.target][0]

    def stand_point(self):
        if self.target == "AMR":
            x, y, _ = self.ship.amr.pose
            return float(x) + FIRE_AMR_STAND[0], float(y) + FIRE_AMR_STAND[1]
        return FIRE_SPOTS[self.target][1]

    def ignite(self, target):
        """버튼이나 --fire가 부른다. 이미 불이 났으면 무시한다(불은 한 번에 하나)."""
        if target not in LABELS or self.target is not None or not self.ready:
            return
        self.target, self.phase, self.sprayed = target, "dispatched", 0.0
        self.emitter.GetAttribute("position").Set(Gf.Vec3f(*self.fire_point()))
        self.emitter.GetAttribute("radius").Set(10 * FIRE_K if target == "AMR" else 8 * FIRE_K)
        self.emitter.GetAttribute("fuel").Set(self.fuel)
        self.emitter.GetAttribute("enabled").Set(True)
        for arm in self.hold[target]:
            arm.pause(True)
        if target == "AMR":
            self.ship.amr.halted.add("fire")
        self.alarm(True)
        self.say(f"{NAMES[target]}에 불이 났다. 그 로봇을 세우고 Spot이 출동한다")
        self.say("경보: 나머지 로봇은 하던 동작만 마치고 대기한다. 벨트 정지, 가공 일시 정지, 용접 전원 차단")

    def alarm(self, on):
        """화재 경보를 켜거나 끈다. 불난 로봇은 그 자리에 서고(pause), 나머지는 스스로 안전한 상태로 간다:

        로봇은 하던 동작을 마치고 새 일을 시작하지 않는다(Cell.stand_by). 벨트는 선다(소재를 불 쪽으로 보내지 않는다).
        공작기계는 가공을 멈춰 둔다. 용접기는 하던 패스까지만 마치고 아크를 다시 켜지 않는다. AMR은 떠나지 않는다.
        """
        for cell in self.cells:
            cell.alarm = on
        self.machine.alarm = on
        (self.line.halted.add if on else self.line.halted.discard)("fire")

    def on_physics_step(self, dt, _context):
        self.spot.step(dt, self.command)

    def step(self, dt):
        """프레임마다 한 번. dt는 시뮬레이션 시간이다."""
        if not self.ready:  # Play 이후 첫 프레임: 정책을 붙이고 물리 콜백을 건다
            self.spot.initialize()
            self.spot.articulation.reset_to_default_state()
            SimulationManager.register_callback(self.on_physics_step, IsaacEvents.POST_PHYSICS_STEP)
            self.ready = True
            return
        if self.label:
            self.label.text = f"Fire: {LABELS[self.target]} ({self.phase})" if self.target else "No fire"
        position, quat = self.spot.articulation.get_world_poses()
        (x, y, z), (qw, qx, qy, qz) = position.numpy()[0], quat.numpy()[0]
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        self.at = (float(x), float(y))

        if self.phase == "spraying":
            self.command[:] = 0
            self.sprayed += dt
            self.emitter.GetAttribute("fuel").Set(self.fuel * max(0.0, 1.0 - self.sprayed / SPRAY_TIME))
            if self.sprayed >= SPRAY_TIME:
                self.emitter.GetAttribute("enabled").Set(False)  # 남은 불꽃은 Flow가 식히며 사라지게 둔다
                self.spray.GetAttribute("enabled").Set(False)
                for arm in self.hold[self.target]:
                    arm.pause(False)
                self.ship.amr.halted.discard("fire")
                self.alarm(False)
                self.phase, self.put_out = "returning", self.put_out + 1
                self.say(f"{NAMES[self.target]}의 불을 껐다. 로봇이 하던 일을 이어서 하고 Spot은 돌아간다")
            return

        if self.phase == "dispatched":
            fx, fy, _ = self.fire_point()
            if self.target == "AMR":  # 세우기 전에 조금 밀린 만큼 불도 따라간다
                self.emitter.GetAttribute("position").Set(Gf.Vec3f(*self.fire_point()))
            goal = self.stand_point()
            face = math.atan2(fy - goal[1], fx - goal[0])
        elif self.phase == "returning":
            goal, face = SPOT_DOCK, SPOT_DOCK_YAW
        else:
            self.command[:] = 0
            return
        cmd = drive(x, y, yaw, *goal, face)
        self.command[:] = cmd or (0.0, 0.0, 0.0)
        if cmd is None and self.phase == "dispatched":
            nozzle = np.array((x + NOZZLE * math.cos(yaw), y + NOZZLE * math.sin(yaw), z + NOZZLE_Z))
            aim = np.array(self.fire_point()) + (0.0, 0.0, 0.25) - nozzle  # 불의 밑동보다 조금 위를 겨눈다
            self.spray.GetAttribute("position").Set(Gf.Vec3f(*map(float, nozzle)))
            self.spray.GetAttribute("velocity").Set(Gf.Vec3f(*map(float, aim / np.linalg.norm(aim) * JET)))
            self.spray.GetAttribute("enabled").Set(True)
            self.phase = "spraying"
            self.say("Spot이 도착해 분사를 시작한다")
        elif cmd is None and self.phase == "returning":
            self.target = self.phase = None
            self.say("Spot이 대기 자리로 돌아왔다")
