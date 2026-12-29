"""점군에서 필릿 용접선을 찾는다. 티칭도, 부품이 놓인 자리도, 부품의 치수도 쓰지 않는다.

    여러 자리에서 찍은 깊이 영상의 점군(월드) -> 겹친 곳을 솎는다(thin) -> 평면들로 가른다(planes, RANSAC)
    -> 가장 큰 평면은 작업대다. 그것과 그 아래에 있는 것은 뺀다
    -> 남은 평면의 쌍 가운데 안쪽 구석을 이루는 것을 고른다: 두 평면이 60~120도로 만나고, 서로가 상대의 앞쪽(카메라가 본 쪽)에 놓여 있다
    -> 두 평면이 교선을 따라 함께 있는 구간이 용접선이다(seams). 토치 자세는 두 평면의 법선에서 나온다(layout.torch의 lean과 up)

바깥 모서리(판의 가장자리)는 한 평면이 상대의 뒤쪽에 있어 걸러진다. 짧은 구석(리브의 끝면 8mm)은 길이로 걸러진다.
참고한 흐름: arXiv 2011.11951(홍콩이공대. 점군 -> 배경 제거 -> 용접선 추출 -> 자세가 붙은 경로). 용접선은 그 논문의 모서리 검출 대신 평면의 교선으로 찾는다:
필릿 이음은 두 판이 만나는 선이라 교선이 곧 뿌리선이고, 평면을 수천 점으로 맞추므로 점 하나하나의 잡음보다 훨씬 곱게 나온다.
"""

import numpy as np

GRID = 0.0015  # 솎는 격자 m
SLACK = 0.001  # 평면에서 이만큼 안의 점을 그 평면의 점으로 본다
LEAST = 150  # 점이 이보다 적은 평면은 버린다(GRID로 솎은 뒤 3cm²쯤)
REACH = 0.006  # 교선에서 이만큼 안의 점으로 두 평면이 맞닿았는지 본다
STEP = 0.002  # 교선을 따라 이 간격으로 맞닿은 구간을 찾는다
SHORT = 0.02  # 이보다 짧은 구석은 용접선으로 치지 않는다


def crest(points):
    """위에서 내려다본 점군에서, 작업대 위에 놓인 것의 가장 높이 솟은 곳(세워진 판의 윗변)을 찾는다. 놓인 것이 없으면 None.

    돌려주는 것: (윗변의 가운데 xy에 높이는 작업대와 윗변의 중간인 점, 판의 두께 방향(수평 단위 벡터), 놓인 것 전체가 그 점에서 수평으로 뻗은 반지름 m).
    세워진 판의 옆면과 밑동은 위에서는 보이지 않는다. 이 점을 판의 양옆에서 비스듬히 내려다보면 보인다(cell_weld.scan).
    """
    floor, high = np.median(points[:, 2]), np.percentile(points[:, 2], 99.9)  # 점의 대부분은 작업대다
    if high - floor < 0.01:
        return None
    top = points[points[:, 2] > high - 0.003][:, :2]
    middle = top.mean(axis=0)
    across = np.linalg.eigh(np.cov((top - middle).T))[1][:, 0]  # 덜 퍼진 쪽이 두께 방향
    raised = points[points[:, 2] > floor + 0.005][:, :2]
    return np.array((*middle, (floor + high) / 2)), np.array((*across, 0.0)), float(np.percentile(np.linalg.norm(raised - middle, axis=1), 99))


def thin(points, views):
    """격자 한 칸에 점 하나만 남긴다. 여러 번 찍힌 곳의 점이 많다고 평면 찾기가 그쪽으로 쏠리지 않게 한다. views는 점마다 그 점을 찍은 촬영의 번호."""
    _, keep = np.unique(np.floor(points / GRID).astype(np.int64), axis=0, return_index=True)
    return points[keep], views[keep]


def planes(points, rng, tries=300, most=16):
    """점군을 평면들로 가른다. 점이 많은 것부터 [(단위 법선, 평면 위의 한 점, 그 평면에 속한 점의 번호들)].

    RANSAC: 가까이 있는 세 점으로 평면을 세워 보고, 그 평면에 든 점이 가장 많은 것을 고른 뒤 그 점들로 다시 맞춘다. 고른 점을 빼고 되풀이한다.
    세 점을 멀리서 뽑으면 작은 평면(리브의 옆면)은 좀처럼 뽑히지 않는다. 그래서 한 점과 그 이웃에서 뽑는다.
    """
    from scipy.spatial import cKDTree

    left, found = np.arange(len(points)), []
    while len(left) >= LEAST and len(found) < most:
        cloud = points[left]
        near = cKDTree(cloud).query(cloud[rng.integers(len(cloud), size=tries)], k=min(60, len(cloud)))[1]
        a, b, c = (cloud[near[np.arange(tries), pick]] for pick in (0, *rng.integers(1, near.shape[1], size=(2, tries))))
        normals = np.cross(b - a, c - a)
        size = np.linalg.norm(normals, axis=1)
        normals, a = normals[size > 1e-12] / size[size > 1e-12, None], a[size > 1e-12]
        votes = (np.abs(cloud @ normals.T - np.sum(a * normals, axis=1)) < SLACK).sum(axis=0)
        normal, at = normals[votes.argmax()], a[votes.argmax()]
        for _ in range(2):  # 든 점들로 다시 맞춘다(가장 덜 퍼진 방향이 법선)
            inside = np.abs((cloud - at) @ normal) < SLACK
            at = cloud[inside].mean(axis=0)
            normal = np.linalg.svd(cloud[inside] - at, full_matrices=False)[2][2]
        inside = np.abs((cloud - at) @ normal) < SLACK
        if inside.sum() < LEAST:
            break
        found.append((normal, at, left[inside]))
        left = left[~inside]
    return sorted(found, key=lambda plane: -len(plane[2]))


def seams(points, views, eyes, seed=0):
    """점군에서 필릿 용접선들을 찾는다: [(시작점, 끝점, 구석을 향한 방향, 바닥 쪽 평면의 법선)]. 긴 것부터.

    points는 월드 점(N x 3), views는 점마다 그 점을 찍은 촬영의 번호, eyes는 촬영마다 카메라가 있던 자리다(법선이 어느 쪽을 보는지 정하는 데 쓴다).
    구석을 향한 방향(lean)은 바닥 쪽 평면 위에서 용접선에 수직이고 세워진 판 쪽을 본다. 바닥 쪽은 두 평면 가운데 법선이 더 위를 보는 쪽이다.
    """
    points, views = thin(np.asarray(points, float), np.asarray(views))
    found = planes(points, np.random.default_rng(seed))
    if len(found) < 3:
        return []
    faces = []  # (카메라 쪽을 보는 법선, 평면 위의 한 점, 그 평면의 점들)
    for normal, at, member in found:
        normal = normal if np.mean((np.asarray(eyes)[views[member]] - points[member]) @ normal) > 0 else -normal
        faces.append((normal, at, points[member]))
    up, floor, _ = faces[0]  # 가장 큰 평면: 작업대
    faces = [face for face in faces[1:] if (face[2].mean(axis=0) - floor) @ up > 0.002]
    out = []
    for i, (n1, p1, own1) in enumerate(faces):
        for n2, p2, own2 in faces[i + 1 :]:
            along = np.cross(n1, n2)
            if np.linalg.norm(along) < np.sin(np.radians(60)):
                continue
            along /= np.linalg.norm(along)
            root = np.linalg.solve(np.array((n1, n2, along)), (n1 @ p1, n2 @ p2, along @ (p1 + p2) / 2))  # 교선 위의 한 점
            # 한 평면의 점 가운데 상대 평면의 앞쪽으로 REACH 안에 있는 것들이 교선을 따라 어디에 있는가
            sides = []
            for own, other in ((own1, n2), (own2, n1)):
                ahead = (own - root) @ other
                sides.append(((own - root) @ along)[(ahead > 0.0005) & (ahead < REACH)])
            both = np.intersect1d(*(np.unique(np.round(side / STEP).astype(int)) for side in sides))
            if not len(both):
                continue
            for run in np.split(both, np.flatnonzero(np.diff(both) > 2) + 1):  # 두 칸까지의 빈틈은 잇는다(가접, 읽히지 않은 화소)
                inside = [side[(side > (run[0] - 0.5) * STEP) & (side < (run[-1] + 0.5) * STEP)] for side in sides]
                start, end = max(side.min() for side in inside), min(side.max() for side in inside)  # 두 평면이 다 있는 데까지
                if end - start >= SHORT:
                    base, wall = (n1, n2) if abs(n1[2]) >= abs(n2[2]) else (n2, n1)
                    lean = -(wall - (wall @ base) * base)
                    out.append((root + along * start, root + along * end, lean / np.linalg.norm(lean), base))
    return sorted(out, key=lambda seam: -np.linalg.norm(seam[1] - seam[0]))


def picture(points, found, size=(760, 520)):
    """사람이 볼 그림(BGR): 점군을 첫 용접선이 뻗은 쪽에서 옆으로 조금 돌아 비스듬히 내려다본 모습(높이를 색으로)에, 찾은 용접선들(found. seams가 낸 것)을 빨갛게 긋는다."""
    import cv2

    ahead = found[0][1] - found[0][0]
    ahead = np.array((*ahead[:2], 0.0)) / np.linalg.norm(ahead[:2])
    ahead = np.cos(np.radians(35)) * ahead + np.sin(np.radians(35)) * np.cross((0, 0, 1.0), ahead)  # 옆으로 조금 돌아서 봐야 세워진 판의 옆면이 보인다
    look = np.cos(np.radians(40)) * ahead - (0, 0, np.sin(np.radians(40)))  # 보는 방향
    right = np.cross(look, (0, 0, 1.0))
    right /= np.linalg.norm(right)
    axes = np.array((right, -np.cross(right, look)))  # 화면의 오른쪽과 아래쪽
    points = points[:: max(1, len(points) // 80000)]
    points = points[np.argsort(-points @ look)]  # 먼 것부터 찍어 가까운 것이 덮게 한다
    flat = points @ axes.T
    low, scale = flat.min(axis=0), 0.94 * min(np.divide(size, np.ptp(flat, axis=0)))
    place = lambda spots: np.int32((spots - low) * scale + (np.array(size) - np.ptp(flat, axis=0) * scale) / 2)  # noqa: E731
    high = points[:, 2] - points[:, 2].min()
    out = np.full((size[1], size[0], 3), 18, np.uint8)
    for (x, y), color in zip(place(flat), cv2.applyColorMap(np.uint8(high / high.max() * 255)[:, None], cv2.COLORMAP_VIRIDIS)[:, 0]):
        cv2.circle(out, (int(x), int(y)), 1, color.tolist(), -1)
    for start, end, *_ in found:
        (x0, y0), (x1, y1) = place(np.array((start, end)) @ axes.T)
        cv2.line(out, (int(x0), int(y0)), (int(x1), int(y1)), (40, 40, 230), 3, cv2.LINE_AA)
    return out
