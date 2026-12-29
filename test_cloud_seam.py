"""점군에서 용접선 찾기(cloud_seam.py) 확인: 식으로 만든 점군(작업대 위의 베이스와 리브)에서 양쪽 밑동의 선을 찾는지, 놓인 자리와 기울기를 따라가는지.

실행: ~/isaacsim62_env/bin/python test_cloud_seam.py        (몇 초. Isaac Sim은 띄우지 않는다)
"""

import numpy as np

import cloud_seam
from kinematics import pose, rot

BASE, RIB = (0.08, 0.08, 0.025), (0.008, 0.06, 0.037)


def box(size, at, pitch=0.0007):
    """상자의 겉면을 pitch 간격으로 덮은 점과 그 바깥 법선(월드)."""
    points, normals = [], []
    for axis in range(3):
        u, v = (a for a in range(3) if a != axis)
        gu, gv = (grid.ravel() for grid in np.meshgrid(*(np.arange(-size[a] / 2 + pitch / 2, size[a] / 2, pitch) for a in (u, v))))
        for sign in (1, -1):
            local = np.zeros((len(gu), 3))
            local[:, u], local[:, v], local[:, axis] = gu, gv, sign * size[axis] / 2
            points.append(local @ at[:3, :3].T + at[:3, 3])
            normals.append(np.tile(sign * at[:3, axis], (len(gu), 1)))
    return np.vstack(points), np.vstack(normals)


def scene(part, rib=True, noise=0.0, seed=0):
    """작업대(윗면 z = 0)와 그 위의 베이스, 리브를 세 자리(위, 리브의 양옆 비스듬히)에서 본 점군: (점, 촬영 번호, 카메라 자리들). 가려짐은 다른 상자 속에 든 점만 뺀다."""
    solids = [((0.30, 0.24, 0.02), pose((0, 0, -0.01))), (BASE, part)] + ([(RIB, part @ pose((0, 0, BASE[2] / 2 + RIB[2] / 2)))] if rib else [])
    center = part[:3, 3]
    eyes = np.array([center + (0, 0, 0.32)] + [center + 0.25 * (side * np.sin(0.7) * part[:3, 0] + np.cos(0.7) * np.array((0, 0, 1.0))) for side in (1, -1)])
    points, views = [], []
    for k, (size, at) in enumerate(solids):
        found, normals = box(size, at)
        for n, (other, where) in enumerate(solids):
            if n != k:
                found, normals = (kept[np.any(np.abs((found - where[:3, 3]) @ where[:3, :3]) > np.array(other) / 2 + 1e-6, axis=1)] for kept in (found, normals))
        facing = np.einsum("enk,nk->ne", eyes[:, None] - found[None], normals) > 0.03  # 점 x 카메라
        points.append(found[facing.any(axis=1)])
        views.append(facing.argmax(axis=1)[facing.any(axis=1)])
    points = np.vstack(points)
    return points + np.random.default_rng(seed).normal(scale=noise, size=points.shape), np.concatenate(views), eyes


def truth(part):
    top = part @ pose((0, 0, BASE[2] / 2))
    return [(top[:3, 3] + side * top[:3, 0] * RIB[0] / 2 - top[:3, 1] * RIB[1] / 2, top[:3, 3] + side * top[:3, 0] * RIB[0] / 2 + top[:3, 1] * RIB[1] / 2, -side * top[:3, 0], top[:3, 2]) for side in (1, -1)]


cases = {
    "똑바로": pose((0.0, 0.0, BASE[2] / 2)),
    "옮기고 25도 돌려": pose((0.03, -0.02, BASE[2] / 2), rot((0, 0, 1), np.radians(25))),
    "12도 기울여": pose((-0.02, 0.01, 0.045), rot((1, 0, 0), np.radians(12)) @ rot((0, 0, 1), np.radians(-20))),
}
for name, part in cases.items():
    for noise in (0.0, 0.0003):
        found = cloud_seam.seams(*scene(part, noise=noise))
        assert len(found) == 2, f"{name}: 용접선 {len(found)}줄을 찾았다(둘이어야 한다)"
        worst = 0.0
        for start, end, lean, up in truth(part):
            near = min(found, key=lambda seam: -(seam[2] @ lean))
            ends = min(max(np.linalg.norm(near[0] - a), np.linalg.norm(near[1] - b)) for a, b in ((start, end), (end, start)))
            turn = np.degrees(np.arccos(np.clip([near[2] @ lean, near[3] @ up], -1, 1))).max()
            assert ends < 0.002 and turn < 1.5, f"{name}(잡음 {noise * 1000}mm): 끝점이 {ends * 1000:.1f}mm, 방향이 {turn:.1f}도 다르다"
            worst = max(worst, ends)
        print(f"[CLOUD] {name}(잡음 {noise * 1000:.1f}mm): 용접선 둘, 끝점 오차 {worst * 1000:.1f}mm 이하")
assert cloud_seam.seams(*scene(cases["똑바로"], rib=False)) == [], "리브가 없는데 용접선을 냈다"
# 훑을 자리(crest): 위에서 본 점군만으로 리브 윗변의 가운데와 두께 방향, 제품이 뻗은 반지름을 낸다. 사람이 볼 그림(picture)도 그려진다
part = cases["옮기고 25도 돌려"]
points, views, _ = scene(part)
middle, across, radius = cloud_seam.crest(points[views == 0])
assert np.linalg.norm(middle - (*part[:2, 3], (BASE[2] + RIB[2]) / 2)) < 0.001 and abs(across @ part[:3, 0]) > 0.999 and 0.05 < radius < 0.065, f"훑을 자리가 틀렸다: {middle}, {across}, {radius}"
assert cloud_seam.crest(np.random.default_rng(0).uniform(-0.1, 0.1, (5000, 3)) * (1, 1, 0.001)) is None, "빈 작업대에서 훑을 자리를 냈다"
assert cloud_seam.picture(points, cloud_seam.seams(points, views, _)).shape == (520, 760, 3)
print("[CLOUD] 전부 통과")
