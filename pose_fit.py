"""빈에 놓인 제품의 자세를 점군에서 추정한다(CAD 정합). Isaac Sim 없이 돈다.

위에서 한 장 찍은 점군에는 제품의 윗면만 있다. 그래도 제품의 모양(models/bracket의 베이스 + 리브)은 알고 있으니,
그 모양을 이리저리 놓아 보고 위에서 내려다본 모습이 찍힌 것과 가장 잘 맞는 자세를 고르면 가려진 쪽이 어디에 있는지도 알 수 있다.

  1. 점군에서 가장 넓은 평면을 찾는다. 그 면은 제품의 평평한 면 11개 중 하나다.
     면 11개 x 그 면 둘레로 15도씩 24가지 = 264가지 자세에서 출발한다
  2. 출발 자세마다 ICP를 몇 번 돌린다(점군의 점마다 모델 표면에서 가장 가까운 점을 찾아, 점이 그 자리의 면에 붙도록 모델을 옮긴다)
  3. 자세마다 모델을 위에서 내려다본 높이 지도를 만들어 찍힌 것과 견준다. 가장 잘 맞는 몇 개만 끝까지 다듬어 하나를 고른다.
     모델이 빈 바닥 밑으로 들어가거나 바닥에서 떠 있는 자세는 그만큼 나쁘게 친다

끝까지 알 수 없는 것: 제품이 뒤집혀 리브가 밑에 깔리면 위에서는 베이스의 밑면(80 x 80 정사각형)만 보인다. 리브가 어느 쪽으로 누웠는지는
바닥에 닿는 모양으로만 가릴 수 있고, 그것으로도 가려지지 않으면 90도 돌아간 자세를 답으로 낼 수 있다(베이스의 자리는 맞다).

자체 시험:  ~/isaacsim62_env/bin/python pose_fit.py   (아무 자세로나 놓은 제품을 위에서 찍은 것처럼 만들어 맞춰 본다, 20초)
"""

from functools import cache

import numpy as np
from scipy.spatial import cKDTree

from kinematics import rot
from layout import BIN_FLOOR, BIN_INNER, BIN_XY, PART, PART_MODEL, RIB, RIB_MODEL

CELL = 0.003  # 높이 지도의 칸
CAP = 0.010  # 한 칸에서 어긋난 높이는 여기까지만 센다(한두 칸이 크게 틀려도 전체를 뒤집지 않게)
LOW = 0.008  # 모델에서 바닥 위로 이만큼도 솟지 않은 칸은 찍히지 않아도 따지지 않는다(눈은 바닥에서 4mm 넘게 솟은 화소만 본다)
# 어긋남(_mismatch)이 이보다 크면 맞추지 못한 것으로 친다. 자체 시험에서 바로 맞춘 자세는 1.8mm 아래, 틀린 자세는 5.5mm 위였다
TRUST = 0.003
_CORNER = np.array(BIN_XY) - np.array(BIN_INNER) / 2 - 0.05  # 높이 지도의 한쪽 구석: 빈 안쪽보다 5cm 넓게 잡는다
_SHAPE = tuple(np.ceil((np.array(BIN_INNER) + 0.10) / CELL).astype(int))
_RIB_MID = PART[2] / 2 + RIB[2] / 2
# 제품의 평평한 면: (바깥을 향한 축, 부호, 면의 가운데). 베이스 좌표계(원점이 베이스의 중심, +Z가 리브 쪽)
FACES = [(a, s, s * np.eye(3)[a] * PART[a] / 2) for a in range(3) for s in (1, -1)]
FACES += [(a, s, s * np.eye(3)[a] * RIB[a] / 2 + (0, 0, _RIB_MID)) for a in range(2) for s in (1, -1)]
FACES += [(2, 1, np.array((0, 0, PART[2] / 2 + RIB[2])))]


@cache
def _meshes():
    import trimesh  # Isaac Sim 파이썬 환경에 들어 있다

    base, rib = trimesh.load(PART_MODEL), trimesh.load(RIB_MODEL)
    base.apply_translation(-base.bounds.mean(axis=0))
    rib.apply_translation((0, 0, base.extents[2] / 2))  # 리브 파일의 원점은 베이스 윗면에 닿는 높이다
    return base, rib


def _surface(count, seed):
    """제품 표면에 고르게 뿌린 점 count개(베이스 좌표계, m)와 그 자리의 바깥 법선. 베이스와 리브의 넓이가 3:1쯤이라 그 비율로 나눈다."""
    import trimesh

    drawn = [(mesh, *trimesh.sample.sample_surface(mesh, n, seed=seed)) for mesh, n in zip(_meshes(), (3 * count // 4, count // 4))]
    return np.vstack([points for _, points, _ in drawn]) * 0.001, np.vstack([mesh.face_normals[faces] for mesh, _, faces in drawn])


@cache
def model():
    """제품 표면의 점들(베이스 좌표계, m), 그 자리의 바깥 법선, 가장 가까운 점을 찾는 나무."""
    points, normals = _surface(24000, 0)
    return points, normals, cKDTree(points)


def _heights(points):
    """점들을 위에서 내려다본 높이 지도: 칸마다 가장 높은 z. 점이 없는 칸은 -inf."""
    index = np.floor((points[:, :2] - _CORNER) / CELL).astype(int)
    inside = np.all((index >= 0) & (index < _SHAPE), axis=1)
    grid = np.full(_SHAPE, -np.inf)
    np.maximum.at(grid, tuple(index[inside].T), points[inside, 2])
    return grid


def _mismatch(seen, rotation, center):
    """모델을 이 자세로 놓고 위에서 본 높이가 찍힌 높이 지도(seen)와 어긋난 정도(m, 찍힌 칸 하나당 평균)와, 바닥에서 떠 있는 높이(m)."""
    placed = model()[0] @ rotation.T + center
    there = _heights(placed)
    lit = np.isfinite(seen)
    off = np.minimum(np.abs(np.where(np.isfinite(there), there, BIN_FLOOR) - seen)[lit], CAP).sum()
    unseen = (~lit & (there > BIN_FLOOR + LOW)).sum() * CAP / 2  # 모델은 있다는데 찍히지 않은 칸
    sunk = np.clip(BIN_FLOOR - 0.002 - placed[:, 2], 0, None).mean() * 20  # 바닥 밑으로 들어간 만큼
    # 놓인 제품은 바닥에 닿아 있다. 리브가 밑에 깔려 보이지 않을 때는 리브를 90도 돌려 놓은 자세도 보이는 면에 똑같이 맞으므로, 바닥에 닿는 쪽을 고른다.
    # 다른 제품 위에 얹힌 것일 수도 있어서 3mm까지만 세고, 맞췄는지 판정할 때(TRUST)는 넣지 않는다.
    afloat = min(max(placed[:, 2].min() - BIN_FLOOR - 0.002, 0.0), 0.003)
    return (off + unseen) / lit.sum() + sunk, afloat


def _turn(a, b):
    """단위 벡터 a를 b로 보내는 회전 하나."""
    axis = np.cross(a, b)
    if np.linalg.norm(axis) < 1e-9:  # 나란하다: 그대로 두거나, 수직인 축으로 반 바퀴
        axis = np.cross(a, (1, 0, 0) if abs(a[0]) < 0.9 else (0, 1, 0))
    return rot(axis / np.linalg.norm(axis), np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))


def _starts(cloud, rng):
    """출발 자세들 (회전, 베이스 중심): 점군에서 가장 넓은 평면을 제품의 평평한 면마다 대어 보고, 그 면 둘레로 돌려 본다."""
    most = np.zeros(len(cloud), bool)
    for _ in range(80):  # 세 점을 뽑아 평면을 만들고, 그 평면에 1.5mm 안으로 붙은 점이 가장 많은 것을 고른다
        a, b, c = cloud[rng.choice(len(cloud), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) > 1e-8:
            on = np.abs((cloud - a) @ (normal / np.linalg.norm(normal))) < 0.0015
            most = on if on.sum() > most.sum() else most
    middle = cloud[most].mean(axis=0)
    normal = np.linalg.svd(cloud[most] - middle)[2][2]
    normal = normal if normal[2] > 0 else -normal  # 위에서 찍었으니 보이는 면은 위를 향한다
    for axis, side, face in FACES:
        upright = _turn(side * np.eye(3)[axis], normal)
        for angle in np.arange(24) * np.pi / 12:
            rotation = rot(normal, angle) @ upright
            yield rotation, middle - rotation @ face


def _icp(points, start, steps):
    """start 자세에서, 점마다 모델 표면의 가장 가까운 점을 찾아 점이 그 자리의 면에 붙도록 모델을 옮기기를 steps번 한다(point-to-plane ICP).

    짝끼리 겹치게 하는 방식(point-to-point)은 넓은 면 위에서 미끄러지며 맞춰 가는 것이 느리다. 15도 틀어진 출발 자세를 20번에도 다 맞추지 못해서
    틀린 자세보다 순위가 밀렸다(자체 시험: 40가지 중 2가지를 찾지 못했다).
    """
    surface, normals, tree = model()
    rotation, center = start
    for _ in range(steps):
        local = (points - center) @ rotation  # 모델 좌표계에서 본 점들
        near = tree.query(local)[1]
        n = normals[near]
        # 점들을 조금 돌리고(w) 옮겨(v) 짝이 놓인 면에 붙인다: (local + w x local + v - 짝) . n = 0 을 최소제곱으로 푼다
        w, v = np.split(np.linalg.lstsq(np.hstack((np.cross(local, n), n)), ((surface[near] - local) * n).sum(axis=1), rcond=None)[0], 2)
        angle = np.linalg.norm(w)
        rotation = rotation @ (rot(w / angle, angle).T if angle > 1e-12 else np.eye(3))
        center = center - rotation @ v
    return rotation, center


def locate(cloud):
    """점군(N x 3, 월드, 위에서 본 제품 하나)에 제품의 모양을 맞춘다. 돌려주는 것은 (회전 3 x 3, 베이스의 중심, 어긋남 m). 맞는 자세가 없으면 None.

    제품은 리브를 축으로 반 바퀴 돌려도 같은 모양이라, 돌려주는 회전은 그 둘 중 하나다.
    """
    rng = np.random.default_rng(0)
    few = cloud[rng.choice(len(cloud), min(len(cloud), 600), replace=False)]
    more = cloud[rng.choice(len(cloud), min(len(cloud), 3000), replace=False)]
    seen = _heights(cloud)
    rank = lambda guess: sum(_mismatch(seen, *guess))
    tried = sorted((_icp(few, start, 5) for start in _starts(few, rng)), key=rank)
    rotation, center = min((_icp(more, guess, 30) for guess in tried[:5]), key=rank)
    error = _mismatch(seen, rotation, center)[0]
    return (rotation, center, error) if error < TRUST else None


def apart(rotation, center, true_rotation, true_center):
    """추정한 자세와 실제 자세의 차이(m) 둘: 제품 전체로 본 것과 베이스만 본 것.

    추정한 자리에 놓은 모델의 점마다 실제 자리에 놓인 모델 표면까지의 거리를 재서 평균한다(ADD-S). 리브만 90도 돌아간 추정은 앞의 값만 크다.
    """
    surface, _, tree = model()
    off = tree.query((surface @ rotation.T + center - true_center) @ true_rotation)[0]
    return float(off.mean()), float(off[: 3 * len(off) // 4].mean())  # 앞의 4분의 3이 베이스의 점이다(_surface)


def depth_image(rotation, center, eye_z, focal, size, rng):
    """시험용: 이 자세로 놓인 제품을 빈 한가운데 위 eye_z에서 내려다본 깊이 영상(H x W, 영상 평면까지의 거리). 제품이 없는 화소는 빈 바닥이다."""
    x, y, z = (_surface(200000, int(rng.integers(1 << 30)))[0] @ rotation.T + center).T
    d = eye_z - z
    col = np.floor((x - BIN_XY[0]) * focal / d + size[0] / 2).astype(int)
    row = np.floor(-(y - BIN_XY[1]) * focal / d + size[1] / 2).astype(int)
    inside = (col >= 0) & (col < size[0]) & (row >= 0) & (row < size[1])
    image = np.full(size[::-1], eye_z - BIN_FLOOR, np.float32)
    np.minimum.at(image, (row[inside], col[inside]), d[inside])
    return image


if __name__ == "__main__":
    EYE_Z, SIZE, FOV = 1.50, (640, 480), np.radians(36)  # vision.py의 카메라와 같은 값
    focal = SIZE[0] / 2 / np.tan(FOV / 2)
    rng = np.random.default_rng(1)

    def cloud_of(image):
        u, v = np.meshgrid(np.arange(SIZE[0]) + 0.5 - SIZE[0] / 2, np.arange(SIZE[1]) + 0.5 - SIZE[1] / 2)
        xyz = np.stack((BIN_XY[0] + u * image / focal, BIN_XY[1] - v * image / focal, EYE_Z - image), axis=-1)
        return xyz[xyz[..., 2] > BIN_FLOOR + 0.004]

    def resting(rotation, xy):
        """이 방향으로, 가장 낮은 점이 빈 바닥에 닿게 놓은 자세."""
        return rotation, np.array((*xy, BIN_FLOOR - (model()[0] @ rotation.T)[:, 2].min()))

    lean = lambda axis, angle: rot(axis, np.radians(angle))
    named = {
        "똑바로": np.eye(3), "뒤집혀": lean((1, 0, 0), 180), "옆으로": lean((0, 1, 0), 90), "모로": lean((1, 0, 0), 90),
        "리브에 기대어(긴 쪽)": lean((0, 1, 0), 120), "리브에 기대어(끝)": lean((1, 0, 0), 102), "비스듬히 돌아서": lean((0, 0, 1), 33) @ lean((0, 1, 0), 120),
    }
    cases = [(name, resting(rotation, np.add(BIN_XY, (0.05, -0.03)))) for name, rotation in named.items()]
    for k in range(40):
        q = rng.normal(size=4)
        w, x, y, z = q / np.linalg.norm(q)
        turn = np.array(((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))))
        cases.append((f"아무렇게나 {k}", resting(turn, np.add(BIN_XY, (rng.uniform(-0.12, 0.12), rng.uniform(-0.09, 0.09))))))
    worst, missed, turned = 0.0, [], []
    for name, (rotation, center) in cases:
        found = locate(cloud_of(depth_image(rotation, center, EYE_Z, focal, SIZE, rng)))
        if found is None:
            missed.append(name)
            continue
        whole, base = apart(found[0], found[1], rotation, center)
        worst = max(worst, base)
        assert base < 0.0015, f"{name}: 맞췄다고 했지만 베이스가 실제와 {base * 1000:.1f}mm 다르다(어긋남 {found[2] * 1000:.2f}mm)"
        if whole > 0.002:  # 리브가 돌아갔다. 리브가 밑에 깔려 보이지 않을 때만 봐준다
            assert rotation[2, 2] < -0.5, f"{name}: 리브가 보이는데도 리브를 {whole * 1000:.1f}mm 틀리게 맞췄다"
            turned.append(name)
    assert len(missed) <= 2 and not any(name in named for name in missed), f"맞추지 못한 자세: {missed}"
    box = rng.uniform(-0.5, 0.5, size=(4000, 3)) * (0.10, 0.06, 0.0) + (*BIN_XY, BIN_FLOOR + 0.03)  # 제품이 아닌 것: 100 x 60 판의 윗면
    assert locate(box) is None, "제품이 아닌 것에 자세를 맞췄다"
    print(f"자세 추정: 통과 ({len(cases)}가지 자세 중 {len(cases) - len(missed)}가지를 맞췄다. 베이스가 실제와 다른 정도는 가장 큰 것이 {worst * 1000:.2f}mm, 깔린 리브를 돌려 맞춘 것 {turned}, 맞추지 못한 것 {missed})")
