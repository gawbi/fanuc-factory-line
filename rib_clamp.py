"""지그의 리브 클램프: 공압 패드 한 쌍이 리브의 양 끝을 물어, 가접이 리브를 붙들 때까지 세워 둔다.

로봇 B가 리브를 홈에 세우고 손가락을 벌리면 문다. OPTi3가 가접 네 점을 다 놓으면 푼다(그 뒤로는 가접이 붙든다).
패드는 지그에 직선 관절로 달린 강체다. 두 패드의 목표가 지그 한가운데를 사이에 두고 대칭이라, 리브가 한쪽으로 치우쳐 서 있으면 가운데로 밀어 맞춘다.
물었는지는 잰 값으로 안다: 두 패드의 무는 면 사이가 리브 길이(SEAM)에서 멈췄으면 물린 것이고, 그보다 좁아졌으면 사이에 아무것도 없는 것이다.

패드의 힘과 빠르기(STIFF, FORCE, SPEED)는 가정한 값이다. 실린더 몸통과 로드는 모양만 있고, 닿는 것은 패드뿐이다.
"""

import numpy as np
from pxr import Gf, UsdPhysics

import shapes
from layout import CLAMP_OPEN, CLAMP_PAD, CLAMP_UP, JIG_TOP, JIG_XY, PART, SEAM

PAST = 0.003  # 닫을 때의 목표는 리브 끝에서 이만큼 더 들어간 자리다. 패드는 리브에 막혀 서고, 못 간 거리만큼의 힘으로 민다
TRAVEL = CLAMP_OPEN - SEAM / 2 + PAST  # 닫을 때 패드 하나가 가는 거리
STIFF, DAMP, FORCE = 5000.0, 60.0, 20.0  # 패드 구동의 강성 N/m, 감쇠 N·s/m, 힘 한계 N. 리브에 막혀 섰을 때 한쪽이 15N으로 민다
SPEED = 0.05  # 패드의 빠르기 m/s. 목표를 이 속도로 옮긴다(한 번에 옮기면 패드가 리브를 친다)
SLACK = 0.0015  # 패드 사이가 리브 길이에서 이만큼 안이면 물린 것으로 본다


class RibClamp:
    def __init__(self, stage):
        jx, jy = JIG_XY
        z = JIG_TOP + PART[2] + CLAMP_UP
        self.paths, self.drives = [], []
        for name, side in (("north", 1), ("south", -1)):
            at = (jx, jy + side * (CLAMP_OPEN + CLAMP_PAD[1] / 2), z)
            pad = shapes.body(stage, f"/World/Jig/clamp_{name}", at, 0.2)
            UsdPhysics.MassAPI(pad).CreateDiagonalInertiaAttr(Gf.Vec3f(1e-4))  # 충돌체가 작아 관성을 직접 준다(관절이 흔들리지 않게)
            shapes.grippy(shapes.box(stage, f"{pad.GetPath()}/pad", CLAMP_PAD, (0, 0, 0), "hardened"))
            shapes.cylinder(stage, f"{pad.GetPath()}/rod", 0.004, 0.07, (0, side * (CLAMP_PAD[1] / 2 + 0.035), 0), "stainless", axis="Y", collide=False)
            top = z + 0.012  # 실린더 몸통의 윗면. 로드가 그 안으로 드나든다
            shapes.box(stage, f"/World/Jig/cylinder_{name}", (0.03, 0.05, top - JIG_TOP), (jx, jy + side * 0.11, (top + JIG_TOP) / 2), "blue", collide=False)
            limits = (-TRAVEL - 0.002, 0.0) if side > 0 else (0.0, TRAVEL + 0.002)
            self.drives.append(shapes.joint(stage, f"/World/Jig/clamp_{name}_joint", "prismatic", pad, "Y", at, limits, STIFF, DAMP, FORCE))
            self.paths.append(str(pad.GetPath()))
        self.on, self.sent = False, 0.0  # 물라고 했는가, 지금 보낸 목표(패드가 들어간 거리 m)
        self.gap = 2 * CLAMP_OPEN  # 잰 값: 두 패드의 무는 면 사이
        self.view = None

    def connect(self):
        from isaacsim.core.experimental.prims import RigidPrim  # Kit이 뜬 뒤에만 임포트할 수 있다

        self.view = RigidPrim(self.paths)

    def grip(self, on):
        """물거나(on) 풀라고 명령한다. 실제로 그렇게 됐는지는 holding, opened로 확인한다."""
        self.on = on

    def update(self, dt):
        """프레임마다 한 번: 패드의 목표를 조금씩 옮기고, 두 패드 사이를 잰다."""
        goal, step = TRAVEL * self.on, SPEED * dt
        if self.sent != goal:
            self.sent = goal if abs(goal - self.sent) <= step else self.sent + np.sign(goal - self.sent) * step
            for drive, side in zip(self.drives, (1, -1)):
                drive.GetTargetPositionAttr().Set(float(-side * self.sent))
        north, south = self.view.get_world_poses()[0].numpy()[:, 1]
        self.gap = float(north - south - CLAMP_PAD[1])

    @property
    def moving(self):
        return self.sent != TRAVEL * self.on

    @property
    def holding(self):
        return self.on and not self.moving and abs(self.gap - SEAM) < SLACK

    @property
    def empty(self):
        """다 닫혔는데 사이에 아무것도 없다."""
        return self.on and not self.moving and self.gap < SEAM - SLACK

    @property
    def opened(self):
        return self.gap > 2 * CLAMP_OPEN - 0.002
