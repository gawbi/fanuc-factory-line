"""빈 위의 뎁스 카메라와, 그 깊이 영상에서 집을 자세를 고르는 일(빈피킹의 눈).

    깊이 영상 -> 빈 바닥보다 솟은 화소만 남긴다 -> 이어진 덩어리(물체)로 나눈다
    -> 덩어리 하나의 점군을 파지 서버(grasp_server.py, NVIDIA GraspGenX)에 보낸다
    -> 받은 후보 가운데 손가락이 바닥과 벽에 걸리지 않고 로봇이 닿는 것을 점수 순으로 고른다

보이는 윗면만으로 쓸 후보가 없으면(리브에 기대어 누운 것, 모로 선 것) 한 번 더 묻는다(plan_whole):

    같은 덩어리에 제품의 모양을 맞춰 자세를 추정한다(pose_fit.locate) -> 그 자세로 놓은 제품의 겉면 전체를 파지 서버에 보낸다
    -> 가려진 옆과 밑, 빈의 벽까지 알고 따지므로 50도까지 기울여 들어가는 후보도 쓴다

여기서는 물체의 위치와 방향을 시뮬레이터에서 읽지 않는다. 아는 것은 깊이 영상, 빈이 놓인 자리, 제품의 모양(CAD)뿐이다.
깊이 영상에 잡음은 넣지 않았다(렌더러가 주는 값 그대로다).
"""

from multiprocessing import AuthenticationError

import numpy as np
import omni.replicator.core as rep
from pxr import Gf, UsdGeom, Vt

import gripper
import shapes
from arm import Unreachable
from grasp_server import ask
from kinematics import pose
from layout import BIN_FLOOR, BIN_INNER, BIN_WALL, BIN_XY, TCP
from pose_fit import model

EYE_Z = 1.50  # 카메라 높이. 빈 바닥에서 1.08m 위이고, 로봇 C의 팔이 지나는 높이보다 위다
EYE_SIZE = (640, 480)
EYE_FOV = np.radians(36)  # 가로 화각. 빈 바닥에서 가로 0.70m가 들어오고 화소 하나가 1.1mm다
ABOVE = 0.004  # 바닥에서 이만큼 솟은 화소부터 물체로 본다
SMALLEST = 300  # 이보다 작은 덩어리(화소 수)는 버린다
STALE = 8  # 렌더를 다시 켠 뒤 이만큼의 프레임은 버린다(묵은 영상이 나온다)
# 접근 방향이 수직에서 이보다 기운 후보는 쓰지 않는다. 위에서 한 장 찍은 영상으로는 물체의 옆과 밑(판 밑에 가려진 리브, 바닥에 닿은 변)을
# 알 수 없어서, 기울여 넣는 손가락이 무엇에 걸릴지 따질 수 없다. 50도까지 허용했을 때 48도로 들어간 후보에서 두 번 물리가 발산했다(파지 시험, 실측).
# 이보다 기운 자세(리브에 기대어 누운 제품)는 같은 영상에서 자세를 추정해(pose_fit.locate) 모양 전체로 다시 묻는다(BinEye.plan_whole).
MAX_TILT = np.radians(20)
WHOLE_TILT = np.radians(50)  # 자세를 추정해 모양 전체를 아는 제품에 허용하는 기울기. 옆과 밑을 알고 따지므로 규칙(parts.MAX_TILT)만큼 넓게 준다
# 모양 전체로 물은 후보는 모델이 준 깊이에서 맞지 않으면 이만큼씩 얕게 물려 다시 맞춰 본다. 깊이 넣은 후보는 쥐려는 면 옆의
# 물러난 면(판 옆으로 뻗은 리브)까지 패드 사이에 들어와 더 넓은 물체로 읽힌다
BACKS = (0.0, 0.012, 0.024, 0.036)
MARGIN = 0.003  # 손가락과 바닥·벽 사이에 남겨야 하는 틈
SHOWN = 24  # 화면에 그려 보이는 후보 수(점수 높은 순). 더 많으면 고른 것이 묻힌다
# 한 번에 받는 후보 수. 모델은 물체만 보고 사방에서 잡는 후보를 뽑는다(바닥 아래에서 올려 잡는 것도 섞인다).
# 위에서 내려오고 바닥·벽에 걸리지 않는 것은 그중 5%쯤이라(실측: 800개에 35~45개, 0.3~0.4초) 넉넉히 받는다.
ASKED = 800
MIN_SCORE = 0.6  # 이보다 낮은 점수의 후보는 쓰지 않는다
SLIDE = 0.05  # 손가락 끝이 바닥에 닿을 후보를 접근 축을 따라 뒤로 물리는 한계
BITE = 0.012  # 닫힌 패드 끝이 닿는 면의 윗변보다 적어도 이만큼 깊이 들어가야 한다. 얕게 물면 쥐기는 해도 들어 올리다 놓친다
DEEP = 0.035  # 이보다 깊이 무는 후보는 뒤로 물려 얕게 한다. 깊이 넣을수록 위에서 보이지 않는 것에 손가락이 걸린다(55mm를 넣다가 팔이 막혔다, 실측)
GAP = 0.003  # 벌린 손가락·손바닥과 물체 사이에 남겨야 하는 틈
BODY = 0.075  # 손바닥(그리퍼 몸통)의 폭. 패드(30mm)보다 넓다
SQUARE = np.radians(1.0)  # 후보가 물체의 면에 대해 이보다 틀어져 있으면 돌려 맞춘다(BinEye._fit)
MAX_TURN = np.radians(30)  # 돌려 맞추는 각의 한계. 이보다 많이 돌려야 하면 모델이 준 것과 다른 파지가 되므로 쓰지 않는다
FLAT = 0.002  # 맞춘 뒤 패드 폭(30mm)에 걸쳐 닿는 면이 어긋난 정도의 한계. 3.8도
SHIFT = 0.04  # 물체를 그리퍼 가운데로 맞추느라 옮기는 거리의 한계. 이보다 멀면 모델이 준 것과 다른 파지가 된다
# 패드 사이에 보이는 면이 접근 방향에 대해 이보다 기울어 있으면 쓰지 않는다. 45도로 누운 판을 수직으로 내려가 물면
# 패드가 비스듬한 띠로만 닿아, 쥐기는 해도 옮기다 놓친다(화재 회귀, 실측). 그런 자세는 규칙이 판에 수직으로 다가가 집는다.
SLOPE = np.tan(np.radians(25))
REACH = gripper.tip(gripper.OPEN) - gripper.COUPLING  # 그리퍼 베이스에서 벌린 패드 끝까지
RIM = 0.02  # 빈 벽의 두께(cell_ship.WALL)
# 패드 한가운데가 점군의 중심에서 수평으로 이보다 멀면 쓰지 않는다. 들면 한쪽으로 처져 패드 안에서 돈다.
# 누운 제품의 들린 변(중심에서 44~48mm)을 물어 옮기다 4번 중 1번 놓쳤고, 그 한 번은 빈 밖으로 떨어져 다시 집지 못했다(파지 시험, 실측).
# 26mm까지 벗어난 파지는 놓치지 않았다(9번).
LEVER = 0.035


def _walls(step=0.008):
    """빈의 네 벽을 step 간격으로 채운 점들(월드). 기울여 들어가는 손가락과 손바닥이 지나는 길에 벽이 있는지 볼 때 쓴다.

    벽 윗변보다 한 칸(8mm) 위까지 채운다: 팔이 짐을 들고 처지는 양(손끝에서 2mm)과 자세 추정의 오차를 덮는 여유다.
    """
    half = np.array(BIN_INNER) / 2
    x, y = (np.arange(-h - RIM + step / 2, h + RIM, step) for h in half)
    grid = np.stack(np.meshgrid(x, y, np.arange(step / 2, BIN_WALL + step, step), indexing="ij"), axis=-1).reshape(-1, 3)
    return grid[np.any(np.abs(grid[:, :2]) > half, axis=1)] + (*BIN_XY, BIN_FLOOR)


def preference(score, tilt, offset):
    """걸러 낸 후보 가운데 무엇을 먼저 시도할지 정하는 값. 클수록 먼저 시도한다.

    score:  GraspGenX가 매긴 점수(0~1).
    tilt:   접근 방향이 수직에서 기운 각(rad). 0이면 똑바로 내려간다.
    offset: 패드 한가운데가 보이는 점군의 중심에서 수평으로 벗어난 거리(m). 멀수록 들었을 때 한쪽으로 처진다.
    """
    # TODO(human): 지금은 모델의 점수만 본다. 기울기와 중심에서 벗어난 거리를 얼마나 깎을지 정한다(README의 "빈피킹의 눈" 참고).
    return score


def tool_pose(grasp):
    """파지 서버의 자세(그리퍼 베이스: +Z 접근, +X 닫힘)를 팔의 툴 자세(+X 접근, ±Y 닫힘, 원점은 TCP)로 바꾼다."""
    approach, closing = grasp[:3, 2], grasp[:3, 0]
    return pose(grasp[:3, 3] + approach * (TCP - gripper.COUPLING), np.column_stack((approach, closing, np.cross(approach, closing))))


def _quat(rotation):
    q = Gf.Matrix3d(*rotation.T.ravel().tolist()).ExtractRotation().GetQuat()  # Gf는 행벡터 규약이다
    return Gf.Quath(q.GetReal(), *q.GetImaginary())


class BinEye:
    def __init__(self, stage):
        self.stage = stage
        bx, by = BIN_XY
        # USD 카메라는 -Z를 본다. 돌리지 않고 달면 똑바로 내려다보고, 영상의 오른쪽이 월드 +X, 위쪽이 +Y다.
        camera = UsdGeom.Camera.Define(stage, "/World/BinEye/camera")
        camera.AddTranslateOp().Set(Gf.Vec3d(bx, by, EYE_Z))
        camera.CreateHorizontalApertureAttr(0.36)
        camera.CreateVerticalApertureAttr(0.36 * EYE_SIZE[1] / EYE_SIZE[0])
        camera.CreateFocalLengthAttr(0.18 / np.tan(EYE_FOV / 2))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 5.0))
        self.focal = EYE_SIZE[0] / 2 / np.tan(EYE_FOV / 2)  # 화소 단위
        # 겉모습(모양만 있다): 빈 북서쪽 기둥에서 팔을 뻗어 빈 한가운데 위에 단 카메라. 남쪽에 세우면 촬영 카메라를 가린다
        shapes.box(stage, "/World/BinEye/pole", (0.04, 0.04, EYE_Z + 0.05), (bx - 0.33, by + 0.33, (EYE_Z + 0.05) / 2), "aluminum", collide=False)
        shapes.box(stage, "/World/BinEye/boom", (0.50, 0.03, 0.03), (bx - 0.165, by + 0.165, EYE_Z + 0.045), "aluminum", yaw=-np.pi / 4, collide=False)
        shapes.box(stage, "/World/BinEye/body", (0.09, 0.026, 0.026), (bx, by, EYE_Z + 0.015), "dark", collide=False)
        self.product = rep.create.render_product("/World/BinEye/camera", EYE_SIZE)
        self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        self.depth.attach([getattr(self.product, "path", self.product)])
        self._render(False)

        # 화면에 보이는 것: 서버가 준 후보들(파란 선)과 고른 하나(초록). 그리퍼를 벌린 모양의 선 그림이다.
        self.shown = UsdGeom.PointInstancer.Define(stage, "/World/BinEye/candidates")
        self._wire("/World/BinEye/candidates/wire", "screen", 0.002)
        self.shown.CreatePrototypesRel().SetTargets(["/World/BinEye/candidates/wire"])
        self.chosen = UsdGeom.Xform.Define(stage, "/World/BinEye/chosen")
        self.chosen_at = self.chosen.AddTransformOp()
        self._wire("/World/BinEye/chosen/wire", "lamp_green", 0.005)
        self.show([], None)

    def _wire(self, path, look, thick):
        """그리퍼 베이스 좌표계에서 본 벌린 그리퍼의 선 그림: 자루, 손바닥, 두 손가락."""
        half, palm = gripper.OPEN / 2, REACH - gripper.PAD[1]
        UsdGeom.Xform.Define(self.stage, path)
        shapes.box(self.stage, path + "/stem", (thick, thick, palm - 0.06), (0, 0, (palm + 0.06) / 2), look, collide=False)
        shapes.box(self.stage, path + "/palm", (2 * half, thick, thick), (0, 0, palm), look, collide=False)
        for name, side in (("left", 1), ("right", -1)):
            shapes.box(self.stage, f"{path}/{name}", (thick, thick, gripper.PAD[1]), (side * half, 0, palm + gripper.PAD[1] / 2), look, collide=False)

    def _render(self, on):
        texture = getattr(self.product, "hydra_texture", None)
        if texture is not None:  # 찍을 때만 렌더한다. 늘 켜 두면 프레임마다 한 장씩 더 그린다
            texture.set_updates_enabled(on)

    def show(self, grasps, pick):
        """후보들(그리퍼 베이스 자세 M x 4 x 4)과 고른 하나를 화면에 그린다. 빈 목록과 None이면 지운다."""
        grasps = np.asarray(grasps, float).reshape(-1, 4, 4)[:SHOWN]
        self.shown.CreateProtoIndicesAttr().Set(Vt.IntArray(len(grasps)))
        self.shown.CreatePositionsAttr().Set(Vt.Vec3fArray.FromNumpy(grasps[:, :3, 3].astype(np.float32)))
        self.shown.CreateOrientationsAttr().Set(Vt.QuathArray([_quat(g[:3, :3]) for g in grasps]))
        shapes.show(self.shown.GetPrim(), len(grasps) > 0)
        shapes.show(self.chosen.GetPrim(), pick is not None)
        if pick is not None:
            self.chosen_at.Set(Gf.Matrix4d(*np.asarray(pick).T.ravel().tolist()))  # USD는 행벡터 규약이다

    # ── 보기 ────────────────────────────────────────────────────────────────
    def capture(self):
        """깊이 영상 한 장(H x W, 영상 평면까지의 거리 m)을 찍는다. 제너레이터: 새 프레임이 들어올 때까지 기다린다.

        렌더를 다시 켠 직후에 읽히는 것은 새 영상이 아니다: 앞서 찍은 영상이거나, 렌더를 끈 뒤에 늦게 도착한 프레임이다.
        그것을 쓰면 이미 집어 간(또는 그새 밀려난) 물체의 자리로 손이 간다. 파지 시험에서는 제품에서 17cm 떨어진 곳을 헛집었고,
        화재 회귀에서는 같은 제품을 다섯 번 연달아 놓쳤다. 그래서 켠 뒤 STALE 프레임은 무조건 버린다.
        """
        self._render(True)
        depth = np.zeros(0)
        for frame in range(60):
            yield
            depth = np.array(self.depth.get_data(), np.float32)
            if frame >= STALE and depth.shape == EYE_SIZE[::-1] and np.isfinite(depth).any():
                break
        self._render(False)
        assert depth.shape == EYE_SIZE[::-1], f"뎁스 카메라가 영상을 주지 않았다(받은 모양 {depth.shape})"
        return depth

    def clouds(self, depth):
        """깊이 영상을 빈 안의 물체 덩어리로 나눠, 덩어리마다 월드 좌표 점군(N x 3)을 돌려준다. 높이 솟은 것부터."""
        from scipy.ndimage import label  # Isaac Sim 파이썬 환경에 들어 있다

        h, w = depth.shape
        seen = np.isfinite(depth)
        d = np.where(seen, depth, 0.0)
        u, v = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
        xyz = np.stack((BIN_XY[0] + u * d / self.focal, BIN_XY[1] - v * d / self.focal, EYE_Z - d), axis=-1)
        inside = np.all(np.abs(xyz[..., :2] - BIN_XY) < np.array(BIN_INNER) / 2 - 0.004, axis=-1)
        solid = seen & inside & (xyz[..., 2] > BIN_FLOOR + ABOVE) & (xyz[..., 2] < BIN_FLOOR + 0.30)
        labels, count = label(solid, structure=np.ones((3, 3)))
        found = [xyz[labels == k] for k in range(1, count + 1)]
        return sorted((cloud for cloud in found if len(cloud) >= SMALLEST), key=lambda cloud: -cloud[:, 2].max())

    def _fit(self, grasp, cloud, normals=None, solid=None, max_tilt=MAX_TILT):
        """모델이 준 파지를 점군에 맞춰 바로잡고, 그렇게 다가가 닫아도 되는지 따진다. 돌려주는 것은 (자세, 닫히는 폭, 무는 깊이). 쓸 수 없으면 None.

        모델은 바닥을 모르고, 준 자세는 물체에 대해 몇 도 틀어지고 몇 mm 치우쳐 있다. 그대로 집으면 한쪽 패드가 먼저 닿아 물체를 밀거나
        패드가 면에 선으로만 닿아서, 쥐기는 해도 옮기다 놓친다(500Hz 파지 시험에서 11번 중 7~8번. 같은 실행 방식에 규칙의 자세를 넣으면 놓치지 않았다).
        그리퍼 베이스 좌표계(x 닫힘, y 패드의 폭, z 접근)에서 점군을 보고, 다음을 차례로 맞춘 뒤 다시 잰다.
          - 접근 방향을 패드 사이에 보이는 면에 수직으로(패드가 옆면에 면으로 닿는다). 그 면이 SLOPE보다 기울어 있으면 쓰지 않는다
          - 닿는 면이 패드와 나란하도록 접근 축 둘레로 돌린다(모서리를 물지 않는다). MAX_TURN보다 많이 돌려야 하면 쓰지 않는다
          - 물체가 두 패드의 한가운데에, 패드 폭의 가운데에 오도록 옮긴다. SHIFT보다 많이 옮겨야 하면 쓰지 않는다
          - 닫힌 패드 끝이 바닥이나 물체의 다른 면을 누르거나 DEEP보다 깊이 들어가면 접근 축을 따라 SLIDE까지 뒤로 물린다
        다 맞춘 뒤에 확인하는 것: 벌린 손가락과 손바닥이 물체에 걸리지 않는다, 닿는 면이 패드 폭 전체에 걸쳐 평평하다, BITE보다 깊이 문다,
        접근 방향이 수직에서 max_tilt 안쪽이다, 손가락 끝이 빈의 벽에 걸리지 않는다.

        모양 전체를 알 때(plan_whole)는 cloud가 물체의 겉면 전체이고 normals가 점마다의 바깥 법선이다. 그때는 손바닥이 마주 보는 면만 골라
        위와 같이 맞추고(카메라가 접근 방향에서 찍은 것과 같은 꼴이 된다), 벌린 손가락과 손바닥이 걸리는지는 solid(물체 전체, 옆의 것들, 빈의 벽)로 따진다.
        그 검사는 손가락과 손바닥을 접근 축을 따라 뒤로 끝없이 늘인 기둥으로 보므로, 다가가는 길에 걸리는 것도 함께 걸러진다.
        벽을 넘어 46도로 들어가던 후보에서 물리가 발산한 적이 있다(파지 시험, 실측).
        """
        grasp, palm, pad = grasp.copy(), REACH - gripper.PAD[1], gripper.PAD[0] / 2
        turned = moved = slid = 0.0
        squared = 0  # 세우고 돌린 횟수. 서너 번이면 맞는다. 그 뒤에는 문턱 언저리에서 오가는 것이라 그만 고친다
        for _ in range(16):  # 하나를 맞출 때마다 다시 잰다
            origin, approach = grasp[:3, 3], grasp[:3, 2]
            facing = slice(None) if normals is None else normals @ approach < -0.5
            x, y, z = ((cloud[facing] - origin) @ grasp[:3, :3]).T
            held = (np.abs(x) < gripper.OPEN / 2) & (np.abs(y) < pad) & (z > palm) & (z < REACH + 0.01)  # 패드 사이에 든 점들
            if held.sum() < 20:
                return None
            # 패드 사이에 보이는 면에 맞춘 평면 z = ax + by + c. 접근 방향을 그 면에 수직으로 세운다(손가락 끝의 가운데는 제자리에 둔다)
            if normals is None:
                a, b, _ = np.linalg.lstsq(np.column_stack((x[held], y[held], np.ones(held.sum()))), z[held], rcond=None)[0]
            else:  # 법선을 알면 기울기를 거기서 바로 읽는다. 높이가 다른 두 면(판의 옆면과 그 옆으로 뻗은 리브)이 함께 잡혀도 기운 면으로 읽지 않는다
                outward = (normals[facing][held] @ grasp[:3, :3]).mean(axis=0)
                a, b = -outward[:2] / outward[2]
            if np.hypot(a, b) > SLOPE:
                return None
            if np.hypot(a, b) > np.tan(SQUARE) and squared < 6:
                squared += 1
                tip = origin + approach * REACH
                normal = grasp[:3, :3] @ (np.array((-a, -b, 1.0)) / np.sqrt(1 + a * a + b * b))
                closing = grasp[:3, 0] - np.dot(grasp[:3, 0], normal) * normal
                closing /= np.linalg.norm(closing)
                grasp[:3, :3] = np.column_stack((closing, np.cross(normal, closing), normal))
                grasp[:3, 3] = tip - normal * REACH
                continue
            # 양쪽의 닿는 면(패드 폭을 셋으로 나눠 본 가장 바깥 점)이 패드에 대해 틀어진 각
            rims = [[side * x[held & (y >= lo) & (y < lo + 2 * pad / 3)] for lo in (-pad, -pad / 3, pad / 3)] for side in (1, -1)]
            if any(len(part) < 3 for rim in rims for part in rim):
                return None
            outer = [[part.max() for part in rim] for rim in rims]
            skew = np.arctan(((outer[0][2] - outer[0][0]) - (outer[1][2] - outer[1][0])) / 2 / (4 * pad / 3))
            if abs(skew) > SQUARE and squared < 6:
                squared += 1
                turned += skew
                if abs(turned) > MAX_TURN:
                    return None
                grasp[:3, :3] = grasp[:3, :3] @ np.array(((np.cos(skew), np.sin(skew), 0), (-np.sin(skew), np.cos(skew), 0), (0, 0, 1)))  # 접근 축 둘레로 -skew
                continue
            # 물체를 두 패드의 한가운데로, 패드 폭의 가운데로
            low, high = x[held].min(), x[held].max()
            along = y[(np.abs(x) < gripper.OPEN / 2) & (np.abs(y) < 0.06) & (z > palm) & (z < REACH + 0.01)]
            shift = np.array(((low + high) / 2, (along.min() + along.max()) / 2))
            if np.abs(shift).max() > 0.0015:
                moved += np.linalg.norm(shift)
                if moved > SHIFT:
                    return None
                grasp[:3, 3] += grasp[:3, 0] * shift[0] + grasp[:3, 1] * shift[1]
                continue
            if max(np.ptp(edge) for edge in outer) > FLAT:
                return None
            width = float(high - low)  # 이 폭만큼 닫힌다. 닫힐수록 패드가 앞으로 나간다
            deep = gripper.tip(width) - gripper.COUPLING
            bite = float(min(deep - z[held & (np.abs(x - edge) < 0.005)].min() for edge in (high, low)))
            closing, lateral = grasp[:3, 0], grasp[:3, 1]
            ends = [origin + approach * REACH + s * closing * (gripper.OPEN / 2 + gripper.BACK) + t * lateral * pad for s in (1, -1) for t in (1, -1)]
            ends += [origin + approach * deep + s * closing * width / 2 + t * lateral * pad for s in (1, -1) for t in (1, -1)]
            short = (BIN_FLOOR + MARGIN - min(end[2] for end in ends)) / -approach[2]  # 바닥까지 모자란 틈을 접근 축으로 잰 것
            pressed = (np.abs(x) < width / 2 + gripper.BACK) & (np.abs(y) < pad + GAP) & (z >= REACH + 0.01) & (z < deep + GAP)  # 닫힌 패드 끝이 누를 점들
            if pressed.any():
                short = max(short, deep + GAP - z[pressed].min())
            if bite > DEEP + 0.005:
                short = max(short, bite - DEEP)
            if short > 0:
                slid += short + 0.001
                if slid > SLIDE:
                    return None
                grasp[:3, 3] -= approach * (short + 0.001)
                continue
            break
        else:
            return None
        if solid is not None:
            x, y, z = ((solid - grasp[:3, 3]) @ grasp[:3, :3]).T
        fingers = (np.abs(x) > gripper.OPEN / 2 - GAP) & (np.abs(x) < gripper.OPEN / 2 + gripper.BACK + GAP) & (np.abs(y) < pad + GAP) & (z < REACH + GAP)
        body = (np.abs(x) < gripper.OPEN / 2 + gripper.BACK + GAP) & (np.abs(y) < BODY / 2 + GAP) & (z < palm + GAP)
        if fingers.any() or body.any() or bite < BITE or np.arccos(np.clip(-approach[2], -1, 1)) > max_tilt:
            return None
        half = np.array(BIN_INNER) / 2 - MARGIN
        if any(end[2] < BIN_FLOOR + BIN_WALL and np.any(np.abs(end[:2] - BIN_XY) > half) for end in ends):
            return None
        return grasp, width, bite

    def _pick(self, cloud, fit, arm, clearance, allowed):
        """점군 하나를 파지 서버에 물어, fit(후보)가 바로잡아 준 것 가운데 로봇이 닿는 하나를 preference 순으로 고른다.

        돌려주는 것: (툴 자세, 수직에서 기운 각, 무엇을 골랐는지 적은 글). 쓸 만한 후보가 없으면 (). 파지 서버가 답하지 않으면 None.
        """
        sample = cloud[np.random.default_rng(0).choice(len(cloud), min(len(cloud), 3000), replace=False)]
        try:
            grasps, scores = ask(sample, count=ASKED, top=ASKED)
        except (OSError, EOFError, TimeoutError, AuthenticationError):
            return None
        usable = []  # (먼저 시도할 순서를 정하는 값, 맞춘 자세, 기운 각, 고른 것을 적은 글)
        for found, score in zip(grasps, scores):
            if score >= MIN_SCORE and (fitted := fit(found)) is not None:
                grasp, width, bite = fitted
                tilt = float(np.arccos(np.clip(-grasp[2, 2], -1, 1)))
                hold = grasp[:3, 3] + grasp[:3, 2] * (REACH - gripper.PAD[1] / 2)  # 패드 한가운데
                offset = float(np.linalg.norm((hold - cloud.mean(axis=0))[:2]))
                if offset > LEVER:
                    continue
                note = f"점수 {score:.2f}, 기울기 {np.degrees(tilt):.0f}도, 폭 {width * 1000:.0f}mm, 물림 {bite * 1000:.0f}mm, 치우침 {offset * 1000:.0f}mm"
                usable.append((preference(float(score), tilt, offset), grasp, tilt, note))
        usable.sort(key=lambda item: -item[0])
        for _, grasp, tilt, note in usable:
            tool = tool_pose(grasp)
            if not allowed(tool):
                continue
            try:
                arm.prefer(tool, clearance)
            except Unreachable:
                continue
            self.show([item[1] for item in usable], grasp)
            return tool, tilt, f"후보 {len(usable)}개 중 {note}"
        return ()

    def plan(self, depth, arm, clearance, allowed=lambda tool: True):
        """깊이 영상에서 집을 자세를 고른다. allowed(tool)은 그 자세로 다가가도 되는지(주변 설비) 알려 주는 함수.

        돌려주는 것: (툴 자세, 그때 TCP가 빈 바닥에서 떠 있는 높이, 수직에서 기운 각, 무엇을 골랐는지 적은 글). 쓸 만한 후보가 없으면 ().
        파지 서버가 꺼져 있으면 None(부른 쪽이 다른 방법으로 집는다).
        """
        self.show([], None)
        for cloud in self.clouds(depth):  # 높이 솟은 덩어리부터
            picked = self._pick(cloud, lambda grasp: self._fit(grasp, cloud), arm, clearance, allowed)
            if picked is None:
                return None
            if picked:
                tool, tilt, note = picked
                return tool, float(tool[2, 3] - BIN_FLOOR), tilt, note
        return ()

    def plan_whole(self, rotation, center, others, arm, clearance, allowed=lambda tool: True):
        """자세를 추정한 제품(pose_fit.locate가 준 회전과 중심)을 집을 자세를 고른다. others는 빈 안의 다른 덩어리들의 점군이다.

        보이는 윗면 대신, 그 자세로 놓은 제품의 겉면 전체를 파지 서버에 묻는다. 가려진 옆과 밑까지 알고 따지므로 WHOLE_TILT까지 기울여 들어가는 후보도 쓴다.
        돌려주는 것: (툴 자세, 툴을 세웠을 때 TCP에서 제품의 맨 아래까지, 수직에서 기운 각, 무엇을 골랐는지 적은 글). 없으면 (), 서버가 꺼져 있으면 None.
        """
        points, normals, _ = model()
        whole, outward = points @ rotation.T + center, normals @ rotation.T
        solid = np.vstack((whole, *others, _walls()))

        def fit(grasp):
            if grasp[2, 2] > -np.cos(WHOLE_TILT + np.arctan(SLOPE)):  # 바로 세워도 WHOLE_TILT 안에 들지 못한다
                return None
            for back in BACKS:
                moved = grasp.copy()
                moved[:3, 3] -= moved[:3, 2] * back
                if (fitted := self._fit(moved, whole, outward, solid, WHOLE_TILT)) is not None:
                    return fitted

        picked = self._pick(whole, fit, arm, clearance, allowed)
        if not picked:
            return picked
        tool, tilt, note = picked
        return tool, float(((whole - tool[:3, 3]) @ tool[:3, 0]).max()), tilt, note
