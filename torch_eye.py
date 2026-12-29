"""토치 옆에 단 뎁스 카메라와 그 보호 장치: 셔터, 반사 방지 코팅 보호 유리, 에어 퍼지.

아크 용접의 스패터와 흄은 카메라 앞에 달라붙고, 아크의 빛은 센서를 상하게 한다. 그래서 세 가지를 단다.
  - 셔터:      용접하는 동안 렌즈 앞을 덮는 판. 물리 관절로 돌고, 닫힌 것을 잰 각도로 확인해야 아크를 켠다(인터록).
  - 보호 유리: 렌즈 대신 더러워지는 소모품(반사 방지 코팅). 스패터가 쌓인 정도를 세다가 한계에 가까워지면 교체를 알린다.
  - 에어 퍼지: 아크가 켜진 동안 유리 앞으로 공기를 불어, 셔터 틈으로 들어온 흄이 덜 붙게 한다.

카메라가 하는 일: 용접 전에 셔터를 열고 이음을 내려다본 깊이 영상에서 리브가 선 자리를 찾아, 그 양쪽 밑동을 용접선으로 내준다(find).
용접을 마친 뒤에는 다시 내려다보고, 비드가 용접선을 끝까지 덮었는지 검사한다(inspect).
유리에 흄과 스패터의 막이 끼면 깊이를 읽지 못하는 화소가 늘고 읽은 값도 거칠어진다. 리브의 윗변이 절반 가까이 읽히지 않으면 용접선을 믿지 않고 멈춘다.

오염이 쌓이는 빠르기(GLASS_LIFE, SHUTTER_LEAK, PURGE)와 오염이 영상을 망가뜨리는 정도(DROPOUT, NOISE)는 가정한 값이다.
실제 수명은 용접 조건, 거리, 유리에 따라 크게 다르다.
"""

from collections import deque

import numpy as np
import omni.replicator.core as rep
from pxr import Gf, UsdGeom, UsdPhysics

import bead
import shapes
from kinematics import pose, quat_to_rot
from layout import EYE_AXES as AXES, EYE_BACK, EYE_FOV as FOV, EYE_SIDE, EYE_SIZE as SIZE, JIG_TOP, JIG_XY, PART, RIB, SEAM

FRONT = 0.008  # 렌즈 앞면에서 셔터 판까지
HINGE = (0.026, 0.026)  # 셔터가 도는 축: 창의 모서리 바깥(카메라 좌표)
OPEN_DEG = -95.0  # 셔터를 연 각도. 0이면 창을 덮는다
GLASS_LIFE = 1800.0  # 가정: 아무 보호 없이 아크를 이만큼(s) 쬐면 보호 유리를 바꿔야 한다
SHUTTER_LEAK = 0.03  # 가정: 셔터가 닫혀 있을 때 유리에 닿는 스패터와 흄의 비율
PURGE = 0.4  # 가정: 에어 퍼지를 켰을 때 남는 비율
GLASS_ALERT = 0.8  # 오염이 이만큼 쌓이면 교체를 알린다
SHUTTER = "/World/TorchEye/shutter"
DROPOUT, NOISE = 0.45, 0.001  # 가정: 오염도 1에서 깊이를 읽지 못하는 화소의 비율, 읽은 깊이의 잡음(표준편차 m). 오염도에 비례한다
# 켜 둔 채 볼 때(watch): 받은 영상은 이만큼 앞선 프레임에 찍힌 것이다. 위빙하며 잰 뿌리선이 흩어지는 정도가 2에서 가장 작았다(좌우 0.06mm. 1이면 0.11, 3이면 0.13mm. 실측)
LAG = 2
VISIBLE = 0.55  # 영상 가운데(지그가 보이는 곳)에서 깊이가 읽힌 화소가 이 비율보다 적으면 용접선을 내지 않는다. 위의 가정으로는 오염도 1.0에서 걸린다(교체 알림은 0.8)


def _matrix(m):
    return Gf.Matrix4d(*np.asarray(m).T.ravel().tolist())  # USD는 행벡터 규약이다


class TorchEye:
    def __init__(self, stage, arm, glass=0.0, stuck=False):
        """arm.finish_stage()와 set_home() 뒤, Play 전에 만든다. glass는 보호 유리의 처음 오염도(0~1). stuck이면 셔터가 움직이지 않는다(고장 시험)."""
        link = stage.GetPrimAtPath(arm.path + "/robot/link6")
        assert link, "OPTi3의 마지막 링크를 찾지 못했다"
        self.unit = arm.chain.tail @ pose((-EYE_BACK, EYE_SIDE, 0), AXES)  # 마지막 링크에서 본 카메라의 자세
        self.glass, self.stuck, self.angle, self.view = float(glass), stuck, 0.0, None
        self.trail = None  # 켜 둔 채 볼 때(watch): 지난 프레임들의 카메라 자세

        # 겉모습: 링크의 자식이라 토치와 함께 움직인다(모양만 있다)
        eye = f"{link.GetPath()}/eye"
        UsdGeom.Xform.Define(stage, eye).AddTransformOp().Set(_matrix(self.unit))
        shapes.box(stage, eye + "/housing", (0.038, 0.038, 0.055), (0, 0, -0.0275), "dark", collide=False)
        shapes.box(stage, eye + "/bracket", (EYE_SIDE, 0.014, 0.02), (-EYE_SIDE / 2, 0, -0.03), "aluminum", collide=False)  # 토치에 무는 팔
        shapes.cylinder(stage, eye + "/glass", 0.015, 0.002, (0, 0, 0.002), "coated", collide=False)  # 반사 방지 코팅 보호 유리
        shapes.cylinder(stage, eye + "/glass_ring", 0.018, 0.003, (0, 0, 0.0005), "stainless", collide=False)
        shapes.cylinder(stage, eye + "/purge", 0.004, 0.03, (-0.004, -0.024, 0.006), "stainless", axis="X", collide=False)  # 유리 앞으로 부는 에어 노즐
        # 뎁스 카메라. USD 카메라는 -Z를 보므로 X축으로 반 바퀴 돌려 카메라 좌표계의 +z를 보게 한다. 5cm 안쪽(유리, 셔터)은 찍히지 않는다.
        camera = UsdGeom.Camera.Define(stage, eye + "/camera")
        camera.AddRotateXOp().Set(180.0)
        camera.CreateHorizontalApertureAttr(0.36)
        camera.CreateVerticalApertureAttr(0.36 * SIZE[1] / SIZE[0])
        camera.CreateFocalLengthAttr(0.18 / np.tan(FOV / 2))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 2.0))
        self.focal = SIZE[0] / 2 / np.tan(FOV / 2)  # 화소 단위
        self.product = rep.create.render_product(eye + "/camera", SIZE)
        self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        self.depth.attach([getattr(self.product, "path", self.product)])
        self._render(False)
        self.arm = arm
        self.rng = np.random.default_rng(7)

        # 셔터: 링크에 회전 관절로 매단 판. 팔의 관절 목록(아티큘레이션)에는 넣지 않는다.
        # 팔은 Play 직후 home 자세로 옮겨지므로, 판도 그때 링크가 있을 자리에 만들어 둔다.
        at = arm.base @ arm.chain.upto("link6").fk(arm.home) @ self.unit @ pose((0, 0, FRONT))
        body = UsdGeom.Xform.Define(stage, SHUTTER)
        body.AddTransformOp().Set(_matrix(at))
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
        mass.CreateMassAttr(0.05)
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(2e-5, 2e-5, 4e-5))  # 충돌체가 없어 관성을 직접 준다
        shapes.box(stage, SHUTTER + "/plate", (0.046, 0.046, 0.002), (0, 0, 0), "stainless", collide=False)
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/World/TorchEye/hinge")
        joint.CreateBody0Rel().SetTargets([link.GetPath()])
        joint.CreateBody1Rel().SetTargets([SHUTTER])
        joint.CreateAxisAttr("Z")
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(self.unit @ (*HINGE, FRONT, 1))[:3].tolist()))
        joint.CreateLocalRot0Attr(Gf.Quatf(Gf.Matrix3d(*self.unit[:3, :3].T.ravel().tolist()).ExtractRotation().GetQuat()))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*HINGE, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
        joint.CreateLowerLimitAttr(OPEN_DEG - 5.0)
        joint.CreateUpperLimitAttr(5.0)
        joint.CreateExcludeFromArticulationAttr(True)
        self.drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        self.drive.CreateTypeAttr("force")
        self.drive.CreateStiffnessAttr(0.02)  # N·m/도. 50g짜리 판이라 약하게 건다
        self.drive.CreateDampingAttr(0.0005)
        self.drive.CreateTargetPositionAttr(0.0)
        self.paths = [str(link.GetPath()), SHUTTER]

    def connect(self):
        from isaacsim.core.experimental.prims import RigidPrim  # Kit이 뜬 뒤에만 임포트할 수 있다

        self.view = RigidPrim(self.paths)

    def update(self):
        """프레임마다 한 번: 셔터의 각도(도)를 잰다. 링크와 판의 실제 자세에서 구한다."""
        link, plate = (quat_to_rot(q) for q in self.view.get_world_poses()[1].numpy())
        turn = (link @ self.unit[:3, :3]).T @ plate
        self.angle = float(np.degrees(np.arctan2(turn[1, 0], turn[0, 0])))
        if self.trail is not None:
            self.trail.append(self.arm.tool(self.arm.measured()[0]) @ pose((-EYE_BACK, EYE_SIDE, 0), AXES))

    def shutter(self, opened):
        """셔터를 열거나 닫으라고 명령한다. 실제로 그렇게 됐는지는 opened, closed로 확인한다."""
        if not self.stuck:
            self.drive.GetTargetPositionAttr().Set(OPEN_DEG if opened else 0.0)

    @property
    def closed(self):
        return self.angle > -5.0

    @property
    def opened(self):
        return self.angle < OPEN_DEG + 10.0

    def _render(self, on):
        texture = getattr(self.product, "hydra_texture", None)
        if texture is not None:  # 찍을 때만 렌더한다
            texture.set_updates_enabled(on)

    def capture(self):
        """깊이 영상 한 장(H x W, m)을 찍는다. 제너레이터: 새 프레임이 들어올 때까지 기다린다. 유리가 더러운 만큼 읽지 못한 화소(inf)와 잡음이 섞인다."""
        assert self.opened, "셔터가 닫힌 채로는 찍을 수 없다"
        self._render(True)
        depth = np.zeros(0)
        for frame in range(60):
            yield
            depth = np.array(self.depth.get_data(), np.float32)
            if frame >= 8 and depth.shape == SIZE[::-1] and np.isfinite(depth).any():  # 켠 뒤 여덟 프레임은 묵은 영상이라 버린다(vision.BinEye.capture와 같은 이유)
                break
        self._render(False)
        assert depth.shape == SIZE[::-1], f"토치 카메라가 영상을 주지 않았다(받은 모양 {depth.shape})"
        self.seen = self.arm.tool(self.arm.measured()[0]) @ pose((-EYE_BACK, EYE_SIDE, 0), AXES)  # 찍은 순간의 카메라 자세(팔의 관절각에서). 팔이 움직인 뒤에 points를 불러도 맞는다
        return self._soil(depth)

    def _soil(self, depth):
        """유리가 더러운 만큼 깊이 영상에 잡음과 읽지 못한 화소(inf)를 섞는다."""
        depth += self.rng.normal(scale=NOISE * self.glass + 1e-9, size=depth.shape).astype(np.float32)
        depth[self.rng.random(depth.shape) < DROPOUT * self.glass] = np.inf
        return depth

    def watch(self, on):
        """아크 중 추적: 켜면 렌더를 켜 둔 채 프레임마다 영상을 받을 수 있고(glance), 프레임마다의 카메라 자세를 적어 둔다. 셔터는 따로 연다.

        켜 둔 동안은 셔터를 연 채 아크를 켤 수 있다(cell_weld.strike): 줄 레이저의 파장만 통과시키는 필터로 보는 것으로 친다(stripe.py).
        그 대신 보호 유리는 셔터 없이 스패터를 맞는다(expose).
        """
        self._render(on)
        self.trail = deque(maxlen=LAG + 1) if on else None

    def glance(self):
        """켜 둔 채로(watch) 지금 들어와 있는 깊이 영상과 그것이 찍힌 순간의 카메라 자세. 아직 받은 것이 없으면 None. 켠 뒤 여덟 프레임은 묵은 영상이다(capture)."""
        depth = np.array(self.depth.get_data(), np.float32)
        if depth.shape != SIZE[::-1] or len(self.trail) <= LAG:
            return None
        return self._soil(depth), self.trail[0]

    def points(self, depth, around=JIG_XY, radius=0.10):
        """방금 찍은 깊이 영상을 around(월드 xy. 기본은 지그 한가운데)에서 radius 안의 월드 좌표 점군(N x 3)으로 바꾼다. 유리가 더러워 절반 가까이 읽히지 않았으면 None(그런 영상은 믿지 않는다)."""
        seen = np.isfinite(depth)
        h, w = depth.shape
        if seen[h // 5 : -h // 5, w // 5 : -w // 5].mean() < VISIBLE:
            return None
        eye = self.seen
        u, v = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
        d = np.where(seen, depth, 0.0)
        xyz = np.stack((u * d / self.focal, v * d / self.focal, d), axis=-1)[seen] @ eye[:3, :3].T + eye[:3, 3]
        return xyz[np.linalg.norm(xyz[:, :2] - around, axis=1) < radius]

    def inspect(self, depth, seams, around=JIG_XY):
        """용접을 마친 이음의 깊이 영상에서, 비드가 용접선마다 길이의 몇 할을 덮었는지 잰다(0~1 목록). 영상을 믿을 수 없으면 None. around는 그 이음이 있는 자리(월드 xy).

        용접선을 따라 2mm마다, 구석에서 2.5mm 나온 자리의 높이를 본다. 비드가 놓였으면 베이스 윗면보다 1.2mm 넘게 솟아 있다.
        """
        xyz = self.points(depth, around)
        if xyz is None:
            return None
        covered = []
        for start, end, lean in seams:
            near = xyz[(xyz[:, 2] > start[2] - 0.003) & (xyz[:, 2] < start[2] + 0.012)]  # 베이스 윗면에서 비드 높이까지
            hits = []
            for t in np.linspace(0.05, 0.95, 28):
                spot = start + (end - start) * t - lean * 0.0025
                around = near[np.linalg.norm(near[:, :2] - spot[:2], axis=1) < 0.0015]
                hits.append(len(around) > 0 and np.median(around[:, 2]) - start[2] > 0.0012)
            covered.append(float(np.mean(hits)))
        return covered

    def strips(self, depth, seams, around=JIG_XY):
        """용접선마다 그 선을 따라 편 높이 지도와 메운 칸의 비율(bead.strip). 비드의 겉모습을 볼 때 쓴다. 영상을 믿을 수 없으면 None."""
        xyz = self.points(depth, around)
        return None if xyz is None else [bead.strip(xyz, *seam) for seam in seams]

    def find(self, depth):
        """깊이 영상에서 리브가 선 자리를 찾아 양쪽 밑동의 용접선을 돌려준다: [(시작점, 끝점, 구석을 향한 수평 방향)] 둘(월드). 못 찾으면 None.

        리브의 윗변(베이스 윗면에서 리브 높이만큼 솟은 좁은 띠)을 찾아 그 가운데와 방향을 구하고, 설계 치수(두께, 길이)로 밑동의 선을 낸다.
        """
        xyz = self.points(depth)
        if xyz is None:
            return None
        table = xyz[(xyz[:, 2] > JIG_TOP + PART[2] - 0.004) & (xyz[:, 2] < JIG_TOP + PART[2] + 0.004)]  # 베이스 윗면
        if len(table) < 500:
            return None
        top = float(np.median(table[:, 2]))
        crest = xyz[np.abs(xyz[:, 2] - top - RIB[2]) < 0.003][:, :2]  # 리브의 윗변과 그 양쪽의 둥근 어깨(위에서 3mm)
        if len(crest) < 300:  # 깨끗한 유리로는 1400화소쯤 보인다(실측)
            return None
        center = crest.mean(axis=0)
        spread, axes = np.linalg.eigh(np.cov((crest - center).T))
        along, across = axes[:, 1], axes[:, 0]  # 긴 쪽이 리브의 길이 방향
        across = across if across[0] > 0 else -across  # 고유벡터의 부호는 실행마다 달라질 수 있다. 늘 월드 +X쪽 밑동이 첫 용접선이 되게 맞춘다
        if not 0.012 < np.sqrt(spread[1]) < 0.018 or np.sqrt(spread[0]) > 0.004:  # 깨끗할 때 길이 방향 14.9mm, 폭 방향 2.4mm다(실측). 다른 것을 봤다
            return None
        seams = []
        for side in (1, -1):
            root = np.array((*(center + side * across * RIB[0] / 2), top))
            half = np.array((*(along * SEAM / 2), 0.0))
            seams.append((root - half, root + half, np.array((*(-side * across), 0.0))))
        return seams

    def expose(self, seconds, purge):
        """아크가 seconds초 켜져 있었다. 그만큼 유리에 스패터가 쌓인다."""
        self.glass += seconds / GLASS_LIFE * (SHUTTER_LEAK if self.closed else 1.0) * (PURGE if purge else 1.0)
