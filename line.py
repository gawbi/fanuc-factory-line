"""벨트 두 줄. 벨트1은 CNC에서 용접 스테이션으로, 벨트2는 용접 스테이션에서 빈으로 소재를 나른다.

벨트는 움직이지 않는 강체에 표면 속도만 준다(PhysxSurfaceVelocityAPI). 그 위의 소재는 마찰로 실려 간다.
"""

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, Vt

import shapes
from layout import BELT1, BELT1_PICK, BELT2, BELT2_SPEED, BELT_SPEED, BELT_TOP, BELT_WIDTH, BELT_Y, PART

THICK = 0.04
# 겉모습으로 쓰는 Isaac Sim 벨트 컨베이어(CC BY 4.0). 원래 크기: 길이 2.0, 벨트 폭 0.9, 벨트 면 높이 1.781.
# 길이와 폭은 줄여서 맞추고, 높이는 다리를 바닥 아래로 내려서 맞춘다.
SKIN, SKIN_LENGTH, SKIN_WIDTH, SKIN_TOP = "/Isaac/Props/Conveyors/ConveyorBelt_A06.usd", 2.0, 0.9, 1.781
RAMP = 0.5  # 벨트 가감속 m/s². 급출발·급정지하면 소재가 넘어진다(폭 60, 높이 50일 때 본 것. 지금은 폭 80)


class Belt:
    def __init__(self, stage, name, span, speed, assets=None, flip=False):
        self.span, self.speed, self.running, self.velocity = span, speed, False, 0.0
        self.stage, self.path = stage, f"/World/{name}"
        self.busy = False  # 로봇이 이 벨트에 소재를 올려놓는 중이다. 그동안은 돌지 않는다(도는 벨트에 놓으면 소재가 넘어진다)
        x, length = (span[0] + span[1]) / 2, span[1] - span[0]
        path = f"/World/{name}"
        belt = shapes.box(stage, f"{path}/belt", (length, BELT_WIDTH, THICK), (x, BELT_Y, BELT_TOP - THICK / 2), "belt")
        UsdPhysics.RigidBodyAPI.Apply(belt).CreateKinematicEnabledAttr(True)
        self.surface = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(belt)
        self.surface.CreateSurfaceVelocityAttr(Gf.Vec3f(0, 0, 0))
        for side in (1, -1):  # 옆 가이드. 벨트 면보다 15mm 높다
            y = BELT_Y + side * (BELT_WIDTH / 2 + 0.012)
            shapes.box(stage, f"{path}/guide_{'l' if side > 0 else 'r'}", (length, 0.02, 0.075), (x, y, BELT_TOP - 0.0225), "frame")
        for i, leg_x in enumerate(np.linspace(span[0] + 0.15, span[1] - 0.15, max(2, round(length / 1.2) + 1))):
            shapes.box(stage, f"{path}/leg_{i}", (0.05, BELT_WIDTH + 0.06, BELT_TOP - THICK), (leg_x, BELT_Y, (BELT_TOP - THICK) / 2), "frame")
        for end, roller_x in (("head", span[1]), ("tail", span[0])):
            shapes.cylinder(stage, f"{path}/{end}", THICK / 2, BELT_WIDTH, (roller_x, BELT_Y, BELT_TOP - THICK / 2), "steel", axis="Y", collide=False)
        if assets:  # 위의 상자들은 충돌체로만 남기고, 보이는 것은 에셋으로 바꾼다. 에셋의 충돌체는 쓰지 않는다
            import isaacsim.core.experimental.utils.stage as stage_utils  # Kit이 뜬 뒤에만 임포트할 수 있다

            for prim in stage.GetPrimAtPath(path).GetChildren():
                shapes.show(prim, False)
            skin = UsdGeom.Xform.Define(stage, f"{path}/skin")
            skin.AddTranslateOp().Set(Gf.Vec3d(span[1] if flip else span[0], BELT_Y, BELT_TOP - SKIN_TOP))
            if flip:  # 에셋은 한쪽 끝에만 다리가 있다. 돌려 놓으면 다리가 벨트 시작 쪽으로 간다
                skin.AddRotateZOp().Set(180.0)
            skin.AddScaleOp().Set(Gf.Vec3f(length / SKIN_LENGTH, (BELT_WIDTH + 0.03) / SKIN_WIDTH, 1.0))
            stage_utils.add_reference_to_stage(assets + SKIN, f"{path}/skin/model")
            stage.OverridePrim(f"{path}/skin/model/Collisions").SetActive(False)
            for prim in ("Belt/SM_ConveyorBelt_A06_Belt_02",):
                stage.OverridePrim(f"{path}/skin/model/{prim}").CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)

    def finish_stage(self):
        """에셋이 다 불러와진 뒤에 부른다. 벨트 면 위로 솟은 기둥을 벨트 바로 위에서 누른다(로봇 팔이 그 위를 지나간다)."""
        mesh = UsdGeom.Mesh(self.stage.GetPrimAtPath(f"{self.path}/skin/model/SM_ConveyorBelt_A06_02"))
        if not mesh:
            return
        to_model = np.array(UsdGeom.Xformable(mesh).GetLocalTransformation())
        points = np.array(mesh.GetPointsAttr().Get(), float)
        points = np.c_[points, np.ones(len(points))] @ to_model
        points[:, 2] = np.minimum(points[:, 2], SKIN_TOP + 0.05)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy((points @ np.linalg.inv(to_model))[:, :3].astype(np.float32)))

    def step(self, dt):
        target = self.speed if self.running else 0.0
        if self.velocity != target:
            self.velocity += max(-RAMP * dt, min(RAMP * dt, target - self.velocity))
            self.surface.GetSurfaceVelocityAttr().Set(Gf.Vec3f(self.velocity, 0, 0))

    def carrying(self, parts):
        """이 벨트 위에 있는 소재 번호들."""
        low = (self.span[0], BELT_Y - BELT_WIDTH / 2, BELT_TOP)
        return parts.inside(low, (self.span[1] + PART[1] / 2, BELT_Y + BELT_WIDTH / 2, BELT_TOP + 0.12))


class Line:
    def __init__(self, stage, parts, assets=None):
        """assets는 Isaac Sim 에셋 루트. 주면 벨트가 실제 컨베이어 모양으로 보인다."""
        self.parts = parts
        self.belt1 = Belt(stage, "Belt1", BELT1, BELT_SPEED, assets)
        self.belt2 = Belt(stage, "Belt2", BELT2, BELT2_SPEED, assets, flip=True)  # 벨트2의 끝은 빈 위다. 다리를 반대쪽에 둔다
        self.ready = None  # 벨트1 끝에 멈춰 서서 로봇 B가 집어 가길 기다리는 소재
        self.halted = set()  # 두 벨트를 세워 두는 이유들: "stop"(정지 명령, control.py), "fire"(화재 경보). 비어 있어야 돈다

    def clear(self, belt, x):
        """벨트의 x 자리가 비었는가(소재를 올려도 되는가)."""
        return all(abs(self.parts.xyz[i][0] - x) > 0.2 for i in belt.carrying(self.parts))

    def step(self, dt):
        parts = self.parts
        on1 = self.belt1.carrying(parts)
        arrived = [i for i in on1 if parts.xyz[i][0] >= BELT1_PICK]  # 광전 센서 자리. 여기서부터 감속해 6cm쯤 더 가서 선다
        self.belt1.running = bool(on1) and not arrived and not self.belt1.busy and not self.halted
        self.ready = arrived[0] if arrived and self.belt1.velocity == 0.0 and parts.resting(arrived[0]) else None
        self.belt2.running = bool(self.belt2.carrying(parts)) and not self.belt2.busy and not self.halted  # 끝에서 빈으로 떨어질 때까지 돈다
        self.belt1.step(dt)
        self.belt2.step(dt)
