"""소재(베이스)와 리브. 물리로 움직이는 강체이고, 공정 단계에 따라 모습이 바뀐다.

    raw(톱으로 자른 흑피 블록) -> machined(윗면을 깎은 베이스) -> welded(리브를 세우고 양쪽 밑동을 필릿 용접한 제품)
    용접 검사에서 떨어진 것은 welded 대신 rejected가 된다(비드가 놓이다 만 모습 그대로 불량 상자로 간다).

베이스의 물리는 PART 크기의 상자 하나다. 깎은 모양(layout.PART_MODEL)은 보이기만 한다. 깎는 것은 윗면뿐이라
그리퍼와 바이스가 무는 옆면은 상자 그대로이고, 보이는 모양과 충돌체가 무는 자리에서 어긋나지 않는다.
강체의 질량은 깎기 전 블록(PART_MASS) 그대로 둔다. 깎은 뒤(1.20kg)와 5% 다르다.

리브는 따로 움직이는 강체다: 거치대 -> 로봇 B의 손 -> 베이스 위. 아크가 붙는 순간 베이스에 붙는다(fuse):
두 강체 사이의 고정 관절이 켜지고, 그 뒤로는 한 덩어리로 움직인다. 제품이 출하되어 베이스가 소재로 돌아올 때 관절이 풀리고 리브는 거치대로 돌아간다.
위치와 방향은 시뮬레이터에서 읽는다. 실제 라인이라면 비전이 줄 값이다.
"""

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, Vt

import gripper
import shapes
from kinematics import frame, pose, quat_to_rot, rot
from layout import CAP_LEG, PART, PART_COUNT, PART_MASS, PART_MODEL, RACK_TOP, RIB, RIB_GRIP, RIB_MASS, RIB_MODEL, RIB_SLOTS, ROOT_LEG, SEAM, TACKS, TIP, TRAY_SLOTS, TRAY_TOP, held

# 이보다 기울어 누운 것은 집지 않는다. 제품은 빈에서 리브에 기대어 45도로 눕기도 해서(밑면이 비스듬히 위를 본다) 거기까지는 집는다.
# test_layout.py가 50도까지 확인한다.
MAX_TILT = np.radians(50)
STEEP = 0.5  # 무는 방향이 이보다 서 있으면(월드 Z 성분) 물지 않는다. 아래쪽 패드가 바닥에 닿는다
ALLOWANCE = 0.001  # 가공 전 블록 윗면의 가공 여유. 블록은 가공품보다 이만큼 높아 보인다(충돌체는 PART 그대로)
CUTTER = 0.006  # 엔드밀 반지름
STEPOVER = 0.010  # 공구가 한 줄을 훑고 옆으로 옮기는 거리. CUTTER의 두 배보다 작아야 남는 자리가 없다
GRID = 0.0005  # 높이 지도의 격자
CHIP = 0.002  # 깎여 나가는 살을 나누는 기둥 하나의 폭. GRID의 정수배
RIPPLE = 0.002  # 용접 비드의 물결 간격
GLOW = 6  # 방금 놓은 물결 몇 개가 달아올라 보이는가
SEATED = (0.002, np.cos(np.radians(2)))  # 리브가 홈 자리에 섰다고 보는 한계: 위치 2mm, 기울기와 틀어짐 2도


def load_model():
    """가공품 메시를 소재 좌표계(중심이 원점, m)로 읽는다. 돌려주는 것은 (메시, 깎이지 않는 면인지를 면마다 표시한 배열)."""
    import trimesh  # Isaac Sim 파이썬 환경에 들어 있다
    from trimesh.graph import smooth_shade

    mesh = trimesh.load(PART_MODEL)
    mesh.merge_vertices()
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(0.001)
    assert np.allclose(mesh.extents, PART, atol=1e-4), f"{PART_MODEL.name}의 크기 {mesh.extents}가 PART {PART}와 다르다(충돌체는 PART 상자다)"
    skin = np.zeros(len(mesh.faces), bool)
    for axis, side in ((0, 1), (0, -1), (1, 1), (1, -1), (2, -1)):  # 옆면 넷과 밑면은 흑피 그대로 남는다
        skin |= np.all(np.abs(mesh.triangles[:, :, axis] - side * PART[axis] / 2) < 1e-5, axis=1)
    shaded = [smooth_shade(mesh.submesh([np.flatnonzero(pick)], append=True), angle=np.radians(30)) for pick in (skin, ~skin)]
    return mesh, [(m.vertices, m.faces, m.vertex_normals) for m in shaded]


def heightmap(triangles):
    """가공품을 위에서 본 높이 지도(소재 좌표계 z, 격자 GRID). 위를 보는 삼각형을 하나씩 칠한다."""
    xs, ys = (((np.arange(round(PART[a] / GRID)) + 0.5) * GRID - PART[a] / 2) for a in (0, 1))
    top = np.full((len(xs), len(ys)), -PART[2] / 2)
    for a, b, c in triangles:
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if area < 1e-12:
            continue
        low, high = np.min((a, b, c), axis=0), np.max((a, b, c), axis=0)
        ix, iy = np.flatnonzero((xs > low[0] - GRID) & (xs < high[0] + GRID)), np.flatnonzero((ys > low[1] - GRID) & (ys < high[1] + GRID))
        if not len(ix) or not len(iy):
            continue
        x, y = np.meshgrid(xs[ix], ys[iy], indexing="ij")
        wa = ((b[0] - x) * (c[1] - y) - (c[0] - x) * (b[1] - y)) / area  # 무게중심 좌표
        wb = ((c[0] - x) * (a[1] - y) - (a[0] - x) * (c[1] - y)) / area
        inside = (wa > -1e-3) & (wb > -1e-3) & (wa + wb < 1.001)
        z = wa * a[2] + wb * b[2] + (1 - wa - wb) * c[2]
        window = top[np.ix_(ix, iy)]
        top[np.ix_(ix, iy)] = np.where(inside, np.maximum(window, z), window)
    return top


def _tune(prim):
    body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    body.CreateSolverPositionIterationCountAttr(32)
    body.CreateMaxDepenetrationVelocityAttr(1.0)  # 겹쳤을 때 튕겨 나가지 않고 천천히 밀려 나온다
    body.CreateSleepThresholdAttr(0.0)  # 잠들지 않게 한다. 잠든 소재는 벨트가 돌기 시작해도(표면 속도가 바뀌어도) 깨어나지 않는다


def grasp_at(rotation, center, fused, blocked=lambda point: False, allowed=lambda tool: True):
    """이렇게 놓인 소재(회전 3 x 3, 베이스의 중심, 리브가 붙었는지)를 집는 툴 자세(월드). 어떻게 놓여 있든 그 자세에 맞춰 잡는다. 집을 수 없으면 None.

    위를 향한 면으로 그 면에 수직하게 내려가고, 나머지 두 방향 중 손가락이 들어갈 자리가 있는 쪽을 문다.
    blocked(point)는 손가락 끝이 올 자리가 막혔는지(빈 벽, 옆 소재), allowed(tool)은 그 자세로 다가가도 되는지(주변 설비) 알려 주는 함수.
    돌려주는 것은 (툴 자세, 쥐었을 때 TCP에서 소재의 맨 아래까지의 거리, 다가갈 때 벌릴 폭).
    자세는 어디서 왔든 상관없다: 시뮬레이터에서 읽은 것(Parts.grasp)이든, 카메라 영상에 모양을 맞춰 추정한 것(pose_fit.locate)이든.
    """
    tilts = np.arccos(np.clip(np.abs(rotation[2]), 0, 1))  # 축마다, 그 축이 수직에서 기운 각
    # 가장 위를 향한 면부터 본다. 다만 넓은 면(두께 방향)으로 내려갈 수 있으면 그쪽이 먼저다: 패드가 무게중심을 사이에 둔다.
    # 리브에 기대어 45도로 누운 제품은 들린 가장자리로도, 넓은 면으로도 집을 수 있다. 가장자리로 집어 옮기다 36번에 2번 놓쳤다(파지 시험, 실측).
    for up in sorted(range(3), key=lambda a: (a != 2, tilts[a])):
        if tilts[up] > MAX_TILT:
            continue
        approach = -np.sign(rotation[2, up]) * rotation[:, up]
        # 손가락 끝을 윗면에서 얼마나 깊이 넣는가. 눕혀 놓인 판(두께 25mm)은 16mm, 모로 선 것(80mm)은 48mm.
        bite = 2 * TIP if up == 2 else min(0.6 * PART[up], gripper.PAD[1])
        tcp = center - approach * (PART[up] / 2 - bite + TIP)  # 손가락 끝은 여기서 TIP만큼 더 들어간다
        # 리브가 아래를 향한 채 잡히면 내려놓을 때 리브만큼 더 높이 놓아야 한다
        below = PART[up] - bite + TIP + (RIB[2] if fused and up == 2 and rotation[2, 2] < 0 else 0.0)
        # 두 패드가 같은 높이에 오는(수평에 가까운) 쪽을 먼저, 그다음 좁은 쪽을 본다
        for axis in sorted((a for a in range(3) if a != up), key=lambda a: (abs(rotation[2, a]) > 0.2, PART[a])):
            if abs(rotation[2, axis]) > STEEP or (axis == 2 and fused):
                continue  # 너무 서 있는 방향이거나, 리브가 서 있는 윗면이라 패드를 댈 수 없다
            opening = min(PART[axis] + 0.024, gripper.OPEN)
            if opening < PART[axis] + 0.01:
                continue  # 그리퍼가 벌어지는 것보다 넓다
            pinch = rotation[:, axis]
            outer = opening / 2 + gripper.BACK  # 벌린 손가락의 바깥 면까지
            tool = held(frame(approach, pinch, tcp), PART[axis])
            if not any(blocked(tcp + approach * TIP + side * pinch * outer) for side in (1, -1)) and allowed(tool):
                return tool, below, opening
    return None


class Parts:
    def __init__(self, stage):
        from scipy.ndimage import maximum_filter, uniform_filter

        self.stage = stage
        self.paths = [f"/World/Parts/part_{i}" for i in range(PART_COUNT)]
        self.rib_paths = [f"/World/Parts/rib_{i}" for i in range(PART_COUNT)]
        self.weld_paths = [f"/World/Parts/weld_{i}" for i in range(PART_COUNT)]
        mesh, (skin, cut) = load_model()
        rib = shapes.stl(RIB_MODEL)
        raw_top = PART[2] / 2 + ALLOWANCE
        ripples = round(SEAM / RIPPLE)
        for path, (x, y) in zip(self.paths, TRAY_SLOTS):
            prim = shapes.body(stage, path, (x, y, TRAY_TOP + PART[2] / 2), PART_MASS)
            block = shapes.box(stage, path + "/block", PART, (0, 0, 0), "raw")  # 충돌체. 보이지 않는다
            shapes.grippy(block)
            shapes.show(block, False)
            # 아래는 전부 모양만 있다(충돌체 없음).
            shapes.box(stage, path + "/stock", (PART[0], PART[1], PART[2] + ALLOWANCE), (0, 0, ALLOWANCE / 2), "raw", collide=False)
            shapes.mesh(stage, path + "/skin", *skin, "raw")
            shapes.mesh(stage, path + "/cut", *cut, "machined")
            _tune(prim)
        # 리브 k는 거치대의 k번 홈에서 베이스 k를 기다린다. 원점은 베이스 윗면에 닿는 높이의 가운데다.
        for path, base, weld, (x, y) in zip(self.rib_paths, self.paths, self.weld_paths, RIB_SLOTS):
            _tune(shapes.body(stage, path, (x, y, RACK_TOP), RIB_MASS))
            block = shapes.box(stage, path + "/block", RIB, (0, 0, RIB[2] / 2), "steel")  # 충돌체. 보이지 않는다
            shapes.grippy(block)
            shapes.show(block, False)
            shapes.mesh(stage, path + "/look", *rib, "steel")
            for seam, side in enumerate((1, -1)):  # 필릿 비드는 구석에 묻힌 공을 겹쳐 놓은 물결이다. 밖으로 보이는 것은 그 4분의 1이다
                UsdGeom.Xform.Define(stage, f"{path}/bead_{seam}")
                for k in range(ripples):
                    ripple = UsdGeom.Sphere.Define(stage, f"{path}/bead_{seam}/ripple_{k:02d}")
                    ripple.CreateRadiusAttr(1.0)
                    ripple.AddTranslateOp().Set(Gf.Vec3d(side * RIB[0] / 2, (k + 0.5) * RIPPLE - SEAM / 2, 0))
                    ripple.AddScaleOp().Set(Gf.Vec3f(ROOT_LEG, 0.0024, ROOT_LEG))
                    shapes.paint(ripple.GetPrim(), "bead")
            # 용접: 베이스와 리브를 잇는 고정 관절. 꺼 두었다가 fuse()가 켠다.
            joint = UsdPhysics.FixedJoint.Define(stage, weld)
            joint.CreateBody0Rel().SetTargets([base])
            joint.CreateBody1Rel().SetTargets([path])
            joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, PART[2] / 2))
            joint.CreateLocalRot0Attr(Gf.Quatf(1.0))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
            joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
            joint.CreateJointEnabledAttr(False)

        # 가공: 블록과 가공품의 차이(깎여 나갈 살)를 작은 기둥들로 나눠 두고, 공구가 지나간 자리의 기둥을 치운다.
        floor = heightmap(mesh.triangles)
        radius = int(round((CUTTER + 0.002) / GRID))  # 공구가 가공면을 파고들지 않도록 발자국 안의 최댓값을 쓰고, 2mm에 걸쳐 고르게 편다
        disk = np.hypot(*np.mgrid[-radius : radius + 1, -radius : radius + 1]) <= radius
        self.ride = uniform_filter(maximum_filter(floor, footprint=disk, mode="nearest"), size=5, mode="nearest")  # 공구 끝이 지나가는 높이
        k = round(CHIP / GRID)
        bottom = floor.reshape(floor.shape[0] // k, k, floor.shape[1] // k, k).min(axis=(1, 3))
        x, y = np.meshgrid(*(((np.arange(n) + 0.5) * CHIP - PART[a] / 2) for n, a in zip(bottom.shape, (0, 1))), indexing="ij")
        self.chip_xyz = np.stack((x, y, (bottom + raw_top) / 2), axis=-1).reshape(-1, 3).astype(np.float32)
        self.chips = UsdGeom.PointInstancer.Define(stage, "/World/Parts/chips")
        chip = shapes.box(stage, "/World/Parts/chips/chip", (1, 1, 1), (0, 0, 0), "raw", collide=False)
        self.chips.CreatePrototypesRel().SetTargets([chip.GetPath()])
        self.chips.CreateProtoIndicesAttr(Vt.IntArray(len(self.chip_xyz)))
        self.chips.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(self.chip_xyz))
        scales = np.stack((np.full(bottom.size, CHIP), np.full(bottom.size, CHIP), (raw_top - bottom).ravel()), axis=-1)
        self.chips.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(scales.astype(np.float32)))
        self.chips_at = self.chips.AddTransformOp()
        shapes.show(self.chips.GetPrim(), False)
        # 공구가 가는 길(소재 좌표계 x, y): 폭을 오가며 한 줄씩 훑는다
        rows = np.arange(-PART[1] / 2, PART[1] / 2 + 1e-9, STEPOVER)
        self.path = np.array([(side * PART[0] / 2, row) for n, row in enumerate(rows) for side in ((-1, 1) if n % 2 == 0 else (1, -1))])
        self.path_at = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(self.path, axis=0), axis=1))))
        self.milling, self.left = None, None  # 지금 깎고 있는 소재 번호, 아직 남아 있는 기둥

        self.state = ["raw"] * PART_COUNT
        self.beads = [[None, None] for _ in range(PART_COUNT)]
        self.tacked = [[0.0, 0.0] for _ in range(PART_COUNT)]  # 용접선마다 가접이 놓인 만큼(bead의 tacks)
        self.fused = [False] * PART_COUNT  # 리브가 베이스에 용접되어 붙었는가
        self.view = None
        for i in range(PART_COUNT):
            self.set_state(i, "raw")
        self.standing = np.ones(PART_COUNT, bool)

    def connect(self):
        from isaacsim.core.experimental.prims import RigidPrim  # Kit이 뜬 뒤에만 임포트할 수 있다

        self.view, self.ribs = RigidPrim(self.paths), RigidPrim(self.rib_paths)
        self.update()

    def update(self):
        """프레임마다 한 번: 모든 소재의 위치(N x 3), 방향(N x 3 x 3), 속력(N)을 읽는다."""
        positions, quats = self.view.get_world_poses()
        self.xyz = positions.numpy().copy()
        self.rot = np.array([quat_to_rot(q) for q in quats.numpy()])
        self.speed = np.linalg.norm(self.view.get_velocities()[0].numpy(), axis=1)
        positions, quats = self.ribs.get_world_poses()
        self.rib_xyz = positions.numpy().copy()
        self.rib_rot = np.array([quat_to_rot(q) for q in quats.numpy()])
        standing = self.rot[:, 2, 2] > 0.97
        self.fell = [int(i) for i in np.flatnonzero(self.standing & ~standing)]  # 이번 프레임에 넘어진 소재
        self.standing = standing

    # ── 모습 ────────────────────────────────────────────────────────────────
    def set_state(self, i, state):
        self.state[i] = state
        if state == "rejected":  # 불량(용접 검사에서 떨어졌다): 붙은 리브와 놓인 비드는 그대로 둔다
            return
        body = self.stage.GetPrimAtPath(self.paths[i])
        shapes.show(body.GetChild("stock"), state == "raw")
        for name in ("skin", "cut"):
            shapes.show(body.GetChild(name), state != "raw")
        self.fuse(i, state == "welded")
        for seam in (0, 1):
            self.bead(i, seam, float(state == "welded"), hot=False, cap=float(state == "welded"), tacks=len(TACKS) * float(state == "welded"))
        if self.milling == i:
            self.milling = None
            shapes.show(self.chips.GetPrim(), False)

    def mill(self, i, progress, cutting=True):
        """소재 i의 윗면을 공구가 progress(0..1)만큼 훑은 모습으로 만들고, 그때 공구 끝이 있을 자리(월드)를 돌려준다.

        cutting이 False면 공구가 아직 내려오는 중이다(자리만 돌려주고 깎지 않는다).
        """
        if self.milling != i:  # 가공 시작: 블록을 '가공품 + 아직 깎이지 않은 살'로 바꿔 보인다. 겉모습은 그대로다
            self.milling, self.left = i, np.ones(len(self.chip_xyz), bool)
            body = self.stage.GetPrimAtPath(self.paths[i])
            shapes.show(body.GetChild("stock"), False)
            for name in ("skin", "cut"):
                shapes.show(body.GetChild(name), True)
            pose = np.eye(4)
            pose[:3, :3], pose[3, :3] = self.rot[i].T, self.xyz[i]  # USD는 행벡터 규약이다
            self.chips_at.Set(Gf.Matrix4d(*pose.ravel().tolist()))
            self.chips.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(self.chip_xyz))
            shapes.show(self.chips.GetPrim(), True)
        x, y = (float(np.interp(progress * self.path_at[-1], self.path_at, self.path[:, a])) for a in (0, 1))
        if cutting:
            gone = self.left & (np.hypot(self.chip_xyz[:, 0] - x, self.chip_xyz[:, 1] - y) < CUTTER)
            if gone.any():
                self.left &= ~gone
                positions = self.chip_xyz.copy()
                positions[~self.left, 2] = -5.0  # 깎인 살은 바닥 아래로 치운다
                self.chips.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(positions))
        ix, iy = (int(np.clip((v + PART[a] / 2) / GRID, 0, self.ride.shape[a] - 1)) for v, a in ((x, 0), (y, 1)))
        return self.xyz[i] + self.rot[i] @ (x, y, self.ride[ix, iy])

    def bead(self, i, seam, fraction, reverse=False, hot=True, cap=0.0, tacks=None):
        """seam번 용접선(0, 1)의 비드를 시작점에서 fraction(0..1)만큼 보인다. reverse면 끝점에서부터.

        cap(0..1)만큼은 위빙 패스가 덮어 굵어진 모습이다. hot이면 방금 놓은 끝(뿌리든 위빙이든)이 달아올라 있다.
        tacks는 가접(layout.TACKS, 진행 방향 순서)이 놓인 만큼이다: 1.5면 첫 가접은 다 놓였고 둘째는 절반까지 왔다. 주지 않으면 앞서 놓인 그대로 둔다.
        가접은 뿌리 패스보다 작은 물결이고, 뿌리 패스가 지나가면 그 비드에 묻힌다.
        """
        ripples = self.stage.GetPrimAtPath(f"{self.rib_paths[i]}/bead_{seam}").GetChildren()
        shown, capped = round(fraction * len(ripples)), round(cap * len(ripples))
        tacks = self.tacked[i][seam] if tacks is None else tacks
        if self.beads[i][seam] == (shown, reverse, hot, capped, tacks):
            return
        self.beads[i][seam], self.tacked[i][seam] = (shown, reverse, hot, capped, tacks), tacks
        front = capped if 0 < capped < len(ripples) else shown  # 지금 아크가 있는 자리
        for k, prim in enumerate(ripples[::-1] if reverse else ripples):
            at = (k + 0.5) * RIPPLE  # 진행 방향으로 간 거리
            spot = next((n for n, (middle, length, _) in enumerate(TACKS) if abs(at - middle) < length / 2), None)
            laid = spot is not None and at < TACKS[spot][0] + (min(tacks - spot, 1.0) - 0.5) * TACKS[spot][1]  # 이 물결 자리에 가접이 놓였다
            shapes.show(prim, k < shown or laid)
            burning = 0 <= front - k <= GLOW if k < shown else laid and spot < tacks < spot + 1  # 가접은 놓는 동안 통째로 달아올라 있다
            shapes.paint(prim, "hot" if hot and burning else "bead")
            leg = CAP_LEG if k < capped else ROOT_LEG if k < shown else TACKS[spot][2] if laid else ROOT_LEG
            UsdGeom.Xformable(prim).GetOrderedXformOps()[1].Set(Gf.Vec3f(leg, 0.003 if k < capped else 0.0024, leg))

    # ── 위치 ────────────────────────────────────────────────────────────────
    def inside(self, low, high):
        """중심이 축 정렬 상자 [low, high] 안에 있는 소재 번호들."""
        return [int(i) for i in np.flatnonzero(np.all((self.xyz >= low) & (self.xyz <= high), axis=1))]

    def near(self, xy, radius=0.05):
        """수평으로 xy에서 radius 안에 있는 소재 번호들."""
        return [int(i) for i in np.flatnonzero(np.linalg.norm(self.xyz[:, :2] - xy, axis=1) < radius)]

    def resting(self, i):
        return self.speed[i] < 0.02

    def upright(self, i):
        """가공한 윗면이 위를 보고 서 있는가."""
        return self.rot[i][2, 2] > 0.97

    def teleport(self, i, xyz, state="raw", quat=(1, 0, 0, 0)):
        """소재를 xyz로 옮긴다(출하된 소재를 트레이로 되돌릴 때, 촬영과 시험의 시작 상태를 만들 때). quat(w, x, y, z)를 주지 않으면 똑바로 세운다."""
        moved = pose(xyz, quat_to_rot(quat))
        if self.fused[i] and state == "welded":  # 용접된 채로 옮긴다: 붙어 있는 리브도 같은 자리로 따라간다
            self._move_rib(i, moved @ np.linalg.inv(pose(self.xyz[i], self.rot[i])) @ self.rib_pose(i))
        self.view.set_world_poses(positions=np.array([xyz], np.float32), orientations=np.array([quat], np.float32), indices=[i])
        self.view.set_velocities(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32), indices=[i])
        self.xyz[i], self.rot[i] = moved[:3, 3], moved[:3, :3]  # 아래에서 리브를 이 자리에 맞춰 붙일 수 있게 바로 반영한다
        self.set_state(i, state)

    # ── 리브 ────────────────────────────────────────────────────────────────
    def slot(self, i):
        """베이스 i의 홈 자리: 리브 i의 원점이 와야 할 월드 자세. 리브는 반 바퀴 돌려 세워도 같아서, 지금 리브의 방향에 가까운 쪽을 준다."""
        turn = np.pi if np.dot(self.rot[i][:, 0], self.rib_rot[i][:, 0]) < 0 else 0.0
        return pose(self.xyz[i] + self.rot[i][:, 2] * PART[2] / 2, self.rot[i] @ rot((0, 0, 1), turn))

    def rib_pose(self, i):
        return pose(self.rib_xyz[i], self.rib_rot[i])

    def seated(self, i):
        """리브 i가 베이스 i의 홈 자리에 똑바로 서 있는가(이미 붙었으면 참)."""
        if self.fused[i]:
            return True
        off = np.linalg.inv(self.slot(i)) @ self.rib_pose(i)
        return bool(np.abs(off[:3, 3]).max() < SEATED[0] and off[2, 2] > SEATED[1] and off[0, 0] > SEATED[1])

    def rib_grasp(self, i):
        """서 있는 리브 i를 위에서 집는 툴 자세(월드). 두께(8mm)를 문다. 쓰러져 있으면 None(바닥에 누운 판은 집을 수 없다)."""
        rotation = self.rib_rot[i]
        if rotation[2, 2] < 0.97:
            return None
        return held(frame(-rotation[:, 2], rotation[:, 0], self.rib_xyz[i] + rotation[:, 2] * (RIB[2] - RIB_GRIP)), RIB[0])

    def seams(self, i):
        """리브 i 양쪽 밑동의 용접선 둘(월드): (시작점, 끝점, 구석을 향한 수평 방향). 리브가 실제로 선 자리에서 구한다."""
        origin, across, half = self.rib_xyz[i], self.rib_rot[i][:, 0], self.rib_rot[i][:, 1] * SEAM / 2
        return [(origin + side * across * RIB[0] / 2 - half, origin + side * across * RIB[0] / 2 + half, -side * across) for side in (1, -1)]

    def _move_rib(self, i, to):
        rotation = Gf.Matrix3d(*to[:3, :3].T.ravel().tolist()).ExtractRotation().GetQuat()  # Gf는 행벡터 규약이다
        quat = (rotation.GetReal(), *rotation.GetImaginary())
        self.ribs.set_world_poses(positions=np.array([to[:3, 3]], np.float32), orientations=np.array([quat], np.float32), indices=[i])
        self.ribs.set_velocities(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32), indices=[i])
        self.rib_xyz[i], self.rib_rot[i] = to[:3, 3], to[:3, :3]

    def restock(self, i):
        """리브 i를 거치대의 제자리에 세워 놓는다."""
        self._move_rib(i, pose((*RIB_SLOTS[i], RACK_TOP)))

    def fuse(self, i, on=True):
        """리브 i를 베이스 i에 용접해 붙이거나(on) 뗀다. 붙이는 것은 두 강체 사이의 고정 관절이다.

        붙일 때: 리브가 홈 자리에 서 있으면 서 있는 그 자리에서 굳힌다. 아니면(촬영 준비로 용접된 제품을 바로 만들 때) 설계 위치로 옮겨 붙인다.
        뗄 때: 리브는 거치대로 돌아간다. Play 뒤에만 부른다.
        리브를 베이스의 충돌체로 켜고 끄는 방식은 쓸 수 없다: 실행 중에 collisionEnabled를 바꾸면 PhysX가 그 도형을 다시 만들면서
        팔과 소재의 텐서 뷰가 전부 무효가 된다(실측).
        """
        if self.fused[i] == on:
            return
        joint = UsdPhysics.FixedJoint(self.stage.GetPrimAtPath(self.weld_paths[i]))
        if on:
            base = pose(self.xyz[i], self.rot[i])
            placed = pose((0, 0, PART[2] / 2))
            if self.seated(i):
                placed = np.linalg.inv(base) @ self.rib_pose(i)
            else:
                self._move_rib(i, base @ placed)
            turn = Gf.Matrix3d(*placed[:3, :3].T.ravel().tolist()).ExtractRotation().GetQuat()
            joint.GetLocalPos0Attr().Set(Gf.Vec3f(*placed[:3, 3].tolist()))
            joint.GetLocalRot0Attr().Set(Gf.Quatf(turn))
        else:
            self.restock(i)
        self.fused[i] = on
        joint.GetJointEnabledAttr().Set(on)

    def grasp(self, i, blocked=lambda point: False, allowed=lambda tool: True):
        """소재 i를 집는 툴 자세(월드). 놓인 자세를 시뮬레이터에서 읽어 grasp_at에 넘긴다."""
        return grasp_at(self.rot[i], self.xyz[i], self.fused[i], blocked, allowed)
