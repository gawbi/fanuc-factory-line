"""줄 레이저 센서: 아크가 켜진 동안 토치 앞의 이음매를 재는 눈(아크 중 용접선 추적). Isaac Sim 없이 돈다.

토치 카메라 옆에 줄 레이저 투광기를 단 것으로 친다. 레이저가 이음매를 가로질러 그은 줄무늬를 카메라가 비스듬히 보면, 영상에서 줄무늬가 휜 모양이 곧 표면의 높낮이다(광 삼각법).
아크가 켜지면 깊이 카메라는 쓸 수 없지만(셔터를 닫는 이유다), 레이저 파장만 통과시키는 필터를 끼우면 줄무늬는 보인다. 그래도 아크 빛, 스패터, 흄, 줄무늬의 반사가 섞여 들어온다.

  trace   깊이 영상에서 줄무늬가 지나는 자리를 구한다(시뮬레이터가 주는 것은 깊이뿐이라, 줄무늬는 깊이와 레이저 평면의 기하로 그린다)
  draw    그 자리에 줄무늬를 그린 센서 영상(밝기 0~1)
  arc     아크가 켜진 동안의 잡음을 더한다: 아크 빛, 스패터, 흄, 반사, 센서 잡음. 전부 가정한 합성이다(실제 아크를 찍어 맞춘 것이 아니다)
  Reader  잡음 섞인 영상에서 줄무늬만 가려내는 작은 신경망(U-Net). 합성한 영상으로 배운다(--train)
  peaks   신경망 없이 읽는 방법(견줄 기준): 줄마다 가장 밝은 곳
  lift    읽은 줄무늬를 카메라 좌표의 점들로 되돌린다(화소를 지나는 직선과 레이저 평면이 만나는 점)

점들을 월드 좌표로 옮겨 쌓으면 토치 앞 이음매의 점군이 되고, 단면은 seam.section이 잰다(용접 전에 훑을 때와 같은 함수).

배우기:  ~/isaacsim62_env/bin/python stripe.py --train     (GPU로 5분쯤. models/stripe/net-v1.pt)
시험:    ~/isaacsim62_env/bin/python test_stripe.py
"""

import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import seam
from kinematics import rot
from layout import EYE_BACK, EYE_FOV, EYE_SIDE, EYE_SIZE, STANDOFF, TORCH_PUSH

NET = Path(__file__).parent / "models/stripe/net-v1.pt"
LEAD = 0.035  # 줄무늬가 이음매에 닿는 자리: 토치 끝보다 이만큼 앞. seam.section이 앞뒤 5mm의 점을 쓰므로 토치 앞 30mm(정책이 보는 가장 먼 곳)까지의 단면이 나온다
BASELINE = 0.045  # 투광기의 자리: 카메라에서 토치 반대쪽으로 이만큼. 길수록 높이를 곱게 잰다(이 값으로 높이 1mm에 1.4화소, 좌우는 1mm에 3.9화소)
FOCAL = EYE_SIZE[0] / 2 / np.tan(EYE_FOV / 2)  # 화소 단위
# 레이저 평면(카메라 좌표계. x: 토치에서 카메라 쪽 = 추적할 때의 진행 방향, y: 이음매를 가로지르는 방향, z: 보는 방향): NORMAL · p = OFFSET.
# 투광기(x = BASELINE)에서 나와, 토치가 제 높이로 떠 있을 때 뿌리선의 LEAD 앞(HIT)을 지난다. y축과 나란해서 줄무늬는 영상에서 세로로 선다
HIT = np.array((LEAD * np.cos(TORCH_PUSH) - STANDOFF * np.sin(TORCH_PUSH) - EYE_SIDE, 0.0, LEAD * np.sin(TORCH_PUSH) + STANDOFF * np.cos(TORCH_PUSH) + EYE_BACK))
NORMAL = np.array((HIT[2], 0.0, BASELINE - HIT[0])) / np.hypot(HIT[2], BASELINE - HIT[0])
OFFSET = NORMAL[0] * BASELINE
# 줄무늬를 찾는 창: 줄 192 x 열 128. 줄무늬가 제자리에 있으면 창의 한가운데 열에 온다. 아크는 창의 왼쪽 밖(ARC열)에 있다
ROWS = slice(EYE_SIZE[1] // 2 - 96, EYE_SIZE[1] // 2 + 96)
LEFT = round(EYE_SIZE[0] / 2 + FOCAL * HIT[0] / HIT[2]) - 64
COLS = slice(LEFT, LEFT + 128)
ARC = EYE_SIZE[0] / 2 - FOCAL * EYE_SIDE / EYE_BACK - LEFT
U, V = np.arange(COLS.start, COLS.stop) + 0.5 - EYE_SIZE[0] / 2, np.arange(ROWS.start, ROWS.stop) + 0.5 - EYE_SIZE[1] / 2  # 창의 열과 줄: 영상 한가운데에서 잰 화소
# 추적할 때의 카메라 좌표계에서 본 이음매 좌표계(seam.py: x는 이음매 방향, y는 웹 쪽, z는 구석을 반으로 가른 방향). 열이 축이다
SEAM_AXES = np.column_stack(((-np.cos(TORCH_PUSH), 0, -np.sin(TORCH_PUSH)), (0, 1, 0), (np.sin(TORCH_PUSH), 0, -np.cos(TORCH_PUSH))))


def trace(depth):
    """깊이 영상(H x W, m)에서 줄 레이저가 표면에 그은 줄무늬: 창의 줄마다 줄무늬가 지나는 열(창 기준, 소수). 줄무늬가 없는 줄은 nan.

    화소마다 그 표면의 점이 레이저 평면의 어느 쪽에 있는지 보고, 옆 화소와 부호가 바뀌는 곳을 줄무늬로 친다. 깊이가 뚝 끊기는 곳(물체의 가장자리)은 표면이 아니라서 뺀다.
    한 줄에 그런 곳이 여럿이면 가장 가까운 면의 것(맨 오른쪽)을 낸다: 판의 끝에서는 그 너머의 받침에도 줄무늬가 지는데, 가까운 쪽이 밝다.
    """
    d = depth[ROWS, COLS].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        side = d * (NORMAL[0] * U / FOCAL + NORMAL[2]) - OFFSET
        cross = (np.sign(side[:, :-1]) != np.sign(side[:, 1:])) & np.isfinite(side[:, :-1]) & np.isfinite(side[:, 1:]) & (np.abs(np.diff(d, axis=1)) < 0.003)
        col, rows = cross.shape[1] - 1 - cross[:, ::-1].argmax(axis=1), np.arange(len(d))
        a, b = side[rows, col], side[rows, col + 1]
        return np.where(cross.any(axis=1), col + a / (a - b), np.nan)


def lift(us):
    """줄마다 읽은 줄무늬의 열(trace와 같은 꼴) -> 카메라 좌표의 점들(N x 3, nan인 줄은 뺀다). 화소를 지나는 직선이 레이저 평면과 만나는 점이다."""
    seen = np.isfinite(us)
    u, v = LEFT + us[seen] + 0.5 - EYE_SIZE[0] / 2, V[seen]
    d = OFFSET / (NORMAL[0] * u / FOCAL + NORMAL[2])
    return np.column_stack((u * d / FOCAL, v * d / FOCAL, d))


def draw(us, rng):
    """줄무늬가 us를 지나는 센서 영상(192 x 128, 밝기 0~1). 굵기는 장마다, 밝기는 줄을 따라 조금씩 다르다(표면의 반사가 고르지 않다)."""
    bright = np.interp(np.arange(len(us)), np.linspace(0, len(us), 7), rng.uniform(0.55, 1.0, 7))
    image = bright[:, None] * np.exp(-((np.arange(len(U)) - np.nan_to_num(us, nan=-99.0)[:, None]) ** 2) / (2 * rng.uniform(1.0, 1.8) ** 2))
    return (image + rng.normal(0, 0.01, image.shape)).clip(0, 1).astype(np.float32)


def arc(image, rng, level=1.0):
    """아크가 켜진 동안의 센서 영상으로 바꾼다. level은 잡음의 세기다(1이 기본).

    가정한 합성이다. 논문들이 적은 네 가지(아크 빛, 스패터가 그은 줄, 흄의 얼룩, 줄무늬의 반사)를 모양만 흉내 냈고, 세기와 빈도는 실제 아크를 찍어 맞춘 값이 아니다.
    """
    h, w = image.shape
    rows, cols = np.mgrid[:h, :w].astype(np.float32)
    spot = np.array((h / 2, ARC)) + rng.normal(0, 4, 2)  # 아크의 자리(줄, 열)
    # 흄: 천천히 일렁이는 얼룩. 줄무늬를 가리고 아크 빛을 퍼뜨린다
    fume = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 16)
    fume = (fume - fume.min()) / (np.ptp(fume) + 1e-9) * rng.uniform(0.0, 0.6) * level
    out = image * (1 - fume) + 0.5 * fume
    # 아크 빛: 아크에서 멀어질수록 약해지는 번짐. 가까운 쪽은 하얗게 날아간다
    out += level * rng.uniform(0.5, 2.5) / (1 + (np.hypot(rows - spot[0], cols - spot[1]) / rng.uniform(30, 70)) ** 2)
    # 스패터: 아크에서 튀는 불똥이 노출 시간 동안 그은 짧은 줄
    sparks = np.zeros((h, w), np.float32)
    for _ in range(rng.poisson(6 * level)):
        angle, far, long = rng.uniform(-1.3, 1.3), rng.uniform(40, 220), rng.uniform(4, 45)
        a = spot + far * np.array((np.sin(angle), np.cos(angle)))
        b = a + long * np.array((np.sin(angle + rng.normal(0, 0.3)), np.cos(angle + rng.normal(0, 0.3))))
        cv2.line(sparks, (round(a[1]), round(a[0])), (round(b[1]), round(b[0])), float(rng.uniform(0.4, 1.2)), int(rng.integers(1, 3)))
    out += cv2.GaussianBlur(sparks, (0, 0), 0.7)
    # 반사: 줄무늬가 맞은편 판에 비쳐 옆에 하나 더 보인다(매끈한 판의 구석에서 흔하다)
    if rng.random() < 0.5 * level:
        top = rng.integers(0, h - 40)
        band = slice(top, top + rng.integers(30, 90))
        out[band] += rng.uniform(0.2, 0.6) * np.roll(image[band], rng.choice((-1, 1)) * rng.integers(5, 22), axis=1)
    return (out + rng.normal(0, 0.03, out.shape)).clip(0, 1).astype(np.float32)


def centers(weight, floor):
    """줄마다, 가장 센 화소 둘레(±4열)에서 floor를 넘는 무게의 중심 열. 넘는 것이 거의 없는 줄은 nan."""
    cols = np.arange(weight.shape[1])
    weight = np.where((weight > floor) & (np.abs(cols - weight.argmax(axis=1)[:, None]) <= 4), weight, 0.0)
    total = weight.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 3 * floor, (weight * cols).sum(axis=1) / total, np.nan)


def peaks(image):
    """신경망 없이 읽는 방법(견줄 기준): 줄마다 배경(그 줄의 중앙값)을 빼고 가장 밝은 곳의 밝기 중심."""
    return centers(cv2.GaussianBlur(image, (0, 0), 1.0) - np.median(image, axis=1, keepdims=True), 0.2)


def _net(torch, wide=12):
    """작은 U-Net: 세 번 줄였다가 되키우며 건너 잇는다. 영상(1 x 192 x 128) -> 화소마다 줄무늬일 로짓. 가중치 27만 개."""
    nn, pool = torch.nn, torch.nn.functional.max_pool2d
    block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())  # noqa: E731

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = nn.ModuleList(block(i, o) for i, o in ((1, wide), (wide, 2 * wide), (2 * wide, 4 * wide), (4 * wide, 8 * wide)))
            self.up = nn.ModuleList(block(i, o) for i, o in ((12 * wide, 4 * wide), (6 * wide, 2 * wide), (3 * wide, wide)))
            self.out = nn.Conv2d(wide, 1, 1)

        def forward(self, x):
            kept = []
            for k, layer in enumerate(self.down):
                x = layer(x if k == 0 else pool(x, 2))
                kept.append(x)
            for layer, skip in zip(self.up, kept[-2::-1]):
                x = layer(torch.cat((nn.functional.interpolate(x, scale_factor=2), skip), dim=1))
            return self.out(x)

    return Net()


class Reader:
    """잡음 섞인 센서 영상에서 줄무늬를 읽는 신경망. 영상 -> 줄마다 줄무늬가 지나는 열(창 기준, 소수. 못 본 줄은 nan). 마지막으로 낸 화소별 확률은 mask에 남는다."""

    def __init__(self, path=NET):
        import torch  # Isaac Sim 파이썬 환경에 들어 있다. 추적할 때만 불러온다

        self.torch, self.net = torch, _net(torch)
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval()

    def __call__(self, image):
        with self.torch.no_grad():
            self.mask = self.torch.sigmoid(self.net(self.torch.from_numpy(image)[None, None]))[0, 0].numpy()
        return centers(self.mask, 0.5)


class Sweep:
    """용접하며 재기: 줄무늬의 점들(월드)을 쌓아 가며, 줄무늬가 다 지나간 자리의 단면을 1mm마다 잰다(seam.section).

    이음매(origin, rotation: 추정 경로의 시작점과 이음매 좌표계. 길이 long)의 끝에서 시작점으로 거꾸로 가며 잰다. 카메라가 토치 앞을 보는 방향이다(cell_weld.track_coupon).
    bins에는 끝에서 잰 거리(mm)마다 거울상 단면이 쌓인다: 거꾸로 가는 용접은 앞으로 가는 용접을 거울에 비춘 것이라,
    진행각의 부호만 바꾸면(MIRROR) 앞으로 가는 용접으로 배운 정책에 그대로 넣을 수 있다.
    가접 높이(다섯째 값)는 SPAN만큼 더 가서야 정해진다(그때까지 0). 못 잰 자리는 바로 앞에서 잰 값으로 채운다. 정책은 토치가 있는 자리의 값이 비면 엉뚱한 답을 낸다(보정이 한계까지 튄다. 실측). 실제로 잰 자리는 real에 남는다.
    """

    MIRROR = np.array((1, 1, 1, -1, 1))
    SPAN = 5  # 가접 높이는 앞뒤 이만큼(mm)의 단면까지 본 중앙값으로 정한다. 이보다 짧게 뜬 것은 가접이 아니다(가접은 15mm다)

    def __init__(self, origin, rotation, long):
        self.origin, self.rotation, self.total = origin, rotation, round(long * 1000)
        self.cloud, self.bins, self.real, self.due = deque(), {}, [], self.total  # (줄무늬가 닿은 자리, 그 점들), 단면들, 잰 자리들, 다음에 잴 자리(시작점에서 mm)
        self.lump, self.sure = {}, 0  # 단면마다 잰 그대로의 가접 높이, 가접 높이를 다음에 정할 자리

    def add(self, points):
        """줄무늬 하나의 점들(N x 3, 월드)을 더하고, 이제 잴 수 있게 된 자리의 단면을 잰다."""
        if not len(points):
            return
        # 줄무늬는 비스듬히 닿아, 뿌리에 닿은 점이 가장 뒤에 온다. 그 점이 단면을 재는 폭(seam.ALONG)을 다 지나간 자리부터 잰다
        front = float(np.percentile((points - self.origin) @ self.rotation[:, 0], 95))
        self.cloud.append((front, points))
        while self.due >= 0 and self.due / 1000 - seam.ALONG / 2 > front + 0.001:
            while self.cloud[0][0] > self.due / 1000 + 0.012:  # 이 단면에 쓸 일이 없는 지나간 점들
                self.cloud.popleft()
            found, key = seam.section(np.vstack([points for _, points in self.cloud]), self.origin, self.rotation, self.due / 1000), self.total - self.due
            if found is not None:
                self.real.append(key)
                for gap in range(key + 1) if len(self.real) == 1 else (key,):  # 맨 처음에 못 잰 자리는 처음 잰 값으로 채운다
                    self.bins[gap], self.lump[gap] = np.append(found[:4] * self.MIRROR[:4], 0.0), found[4]
            elif self.real:
                self.bins[key], self.lump[key] = np.append(self.bins[key - 1][:4], 0.0), self.lump[key - 1]
            # 가접 높이: 잘못 읽은 줄무늬 한두 장의 점이 구석에 뜨면 2~3mm 길이의 없는 가접으로 읽힌다(잡음 2.5배부터 흔하다. 실측). 그래서 이웃 단면들의 중앙값으로 정한다.
            # 그리고 들머리는 1mm 일찍 알린다: 정책은 0.1초(0.5mm)마다 답해서, 잰 그대로 넣으면 둥근 끝에 늦게 올라선다(와이어 끝의 여유가 0.9mm까지 줄었다. 실측)
            while self.sure + self.SPAN in self.lump:
                high = float(np.median([self.lump[k] for k in range(max(self.sure - self.SPAN, 0), self.sure + self.SPAN + 1)]))
                for k in (self.sure, max(self.sure - 1, 0)):
                    self.bins[k][4] = max(self.bins[k][4], high)
                self.sure += 1
            self.due -= 1


def picture(image, mask, us):
    """사람이 볼 그림(BGR, 세 배로 키운다): 왼쪽은 센서가 본 영상, 오른쪽은 신경망이 가려낸 줄무늬(초록)와 읽은 줄무늬의 꼭짓점(빨간 점. 구석의 뿌리가 여기 있다)."""
    right = np.zeros((*image.shape, 3), np.float32)
    right[..., 1] = mask
    out = cv2.resize(np.hstack((np.repeat(image[..., None], 3, axis=2), right)), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    if np.isfinite(us).any():
        row = int(np.nanargmin(us))
        cv2.circle(out, (round(3 * (image.shape[1] + us[row] + 0.5)), 3 * row + 1), 5, (0, 0, 1), -1)
    return (out * 255).astype(np.uint8)


def view(planes):
    """카메라 좌표계의 면들 [(면 위의 점, 바깥 법선)]이 이루는 오목한 구석을 본 깊이 영상(H x W, m). 창 안만 채운다. 시험과 학습용."""
    rays = np.stack((*np.meshgrid(U / FOCAL, V / FOCAL), np.ones((len(V), len(U)))), axis=-1)
    depth = np.full(EYE_SIZE[::-1], np.inf, np.float32)
    with np.errstate(divide="ignore"):
        hits = [np.dot(point, normal) / (rays @ normal) for point, normal in planes]
    depth[ROWS, COLS] = np.min([np.where(hit > 0, hit, np.inf) for hit in hits], axis=0)  # 화소마다 가장 먼저 닿는 면
    return depth


def corner(rng):
    """배울 구석 하나(카메라 좌표계의 면들): 바닥 판, 웹, 그리고 열에 셋은 구석을 메운 살(가접). 놓인 자리와 기울기를 흩는다."""
    axis = rng.normal(size=3)
    axes = rot(axis / np.linalg.norm(axis), rng.normal(0, np.radians(2.5))) @ SEAM_AXES
    root = HIT + axes @ (0, *rng.uniform(-0.004, 0.004, 2))
    lean = np.pi / 4 + rng.normal(0, np.radians(2))  # 웹이 기운 만큼 구석이 벌어지거나 좁아진다
    planes = [(root, axes @ (0, 1, 1) / np.sqrt(2)), (root, axes @ (0, -np.sin(lean), np.cos(lean)))]
    if rng.random() < 0.3:
        planes.append((root + axes[:, 2] * rng.uniform(0.001, 0.004), axes[:, 2]))
    return planes


def sample(rng, level=None):
    """배울 한 쌍과 정답: (아크 잡음이 섞인 센서 영상, 줄무늬인 화소의 표시, 줄무늬의 참 자리). level을 주지 않으면 잡음의 세기를 0~3.2에서 고른다."""
    us = trace(view(corner(rng)))
    if rng.random() < 0.3:  # 줄무늬가 끊긴 데(판의 끝, 읽지 못한 화소)
        top = rng.integers(0, len(us))
        us[top : top + rng.integers(5, 60)] = np.nan
    image = arc(draw(us, rng), rng, max(0.0, rng.uniform(-0.3, 3.2)) if level is None else level)
    return image, (np.abs(np.arange(len(U)) - np.nan_to_num(us, nan=-99.0)[:, None]) < 1.5).astype(np.float32), us


def train(steps=6000, batch=16, seed=0):
    """Reader의 신경망을 합성한 영상으로 가르쳐 NET에 저장한다."""
    import torch

    rng, device = np.random.default_rng(seed), "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    net = _net(torch).to(device)
    optimizer = torch.optim.Adam(net.parameters(), 2e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, total_steps=steps)
    weight = torch.tensor(4.0, device=device)  # 줄무늬 화소는 영상의 2%뿐이다
    for step in range(steps):
        pairs = [sample(rng)[:2] for _ in range(batch)]
        image, mark = (torch.from_numpy(np.stack(part))[:, None].to(device) for part in zip(*pairs))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(image), mark, pos_weight=weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 500 == 0 or step == steps - 1:
            print(f"[STRIPE] {step + 1}/{steps} 손실 {loss.item():.4f}", flush=True)
    NET.parent.mkdir(parents=True, exist_ok=True)
    torch.save({name: value.cpu() for name, value in net.state_dict().items()}, NET)
    print(f"[STRIPE] 저장했다: {NET} ({sum(p.numel() for p in net.parameters())}개, {device})")


if __name__ == "__main__":
    if "--train" in sys.argv:
        train()
    else:
        print(__doc__)
