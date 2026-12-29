"""비드 외관 검사(bead.py) 확인: 점군에서 높이 지도를 제대로 펴는지, 정상 비드만 배운 모델이 다르게 생긴 비드를 가려내는지.

실행: ~/isaacsim62_env/bin/python test_bead.py        (1초. Isaac Sim은 띄우지 않는다)

앞의 둘은 식으로 만든 점군으로 본다(모델도 그 자리에서 새로 만든다). 마지막은 시뮬레이션에서 모아 둔 표본과 실제 모델(BANK)이 있을 때만 돈다.
"""

import tempfile
from pathlib import Path

import numpy as np

import bead

START, END, LEAN = np.zeros(3), np.array((0, 0.06, 0)), np.array((-1.0, 0, 0))  # 용접선은 y축, 구석은 x = 0, 베이스는 +x 쪽


def fillet(rng, leg, until=1.0, pitch=0.0006):
    """위에서 내려다본 필릿 이음의 점군: 베이스 윗면(z = 0)과, 구석에서 다리 길이 leg로 놓인 비드(4분의 1 원). 비드는 용접선의 until까지만 놓였다."""
    x, y = (grid.ravel() + rng.uniform(0, pitch) for grid in np.meshgrid(np.arange(0.0004, 0.02, pitch), np.arange(-0.005, 0.065, pitch)))
    x = x + rng.uniform(-0.001, 0.001)  # 카메라가 찾은 용접선이 실제 구석에서 어긋난 만큼
    return np.column_stack((x, y, np.where((y > 0) & (y < 0.06 * until), np.sqrt(np.clip(leg**2 - x**2, 0, None)), 0.0)))


rng = np.random.default_rng(0)
high, holes = bead.strip(fillet(np.random.default_rng(1), 0.006, pitch=0.0003) + (0.001, 0, 0), START + (0.001, 0, 0), END + (0.001, 0, 0), LEAN)
assert high.shape == (60, 12) and holes < 0.02, (high.shape, holes)
assert abs(high[30, 2] - np.sqrt(0.006**2 - 0.0025**2)) < 0.0008 and high[30, 9] == 0, high[30]  # 구석에서 2.5mm 나온 자리의 비드 높이, 비드 밖의 베이스
assert bead.strip(np.zeros((0, 3)), START, END, LEAN)[1] == 1.0  # 점이 하나도 없다

take = lambda leg, until=1.0: bead.strip(fillet(rng, leg, until), START, END, LEAN)[0]  # noqa: E731
with tempfile.TemporaryDirectory() as folder:
    bead.fit(np.array([[take(0.006), take(0.006)] for _ in range(16)]), out=Path(folder) / "bank.npz")
    looks = bead.Bank(Path(folder) / "bank.npz")
good, thin, half = (looks.odd(np.array([take(*how) for _ in range(4)])).mean(axis=1) for how in ((0.006,), (0.0035,), (0.006, 0.5)))
assert bead.picture([take(0.006)], looks.odd(np.array([take(0.0035)]))).shape == (12 * 16 + 24, 60 * 16, 3)
print(f"[BEAD] 식으로 만든 비드에서 정상과 다른 구간: 정상 {good.max():.0%} 이하, 다리 3.5mm {thin.min():.0%} 이상, 절반만 놓인 것 {half.min():.0%}~{half.max():.0%}")
assert good.max() < 0.1 and thin.min() > 0.9 and 0.4 < half.min() and half.max() < 0.6

if bead.BANK.exists() and bead.SAMPLES.exists():
    data, looks = np.load(bead.SAMPLES), bead.Bank()
    for kind, low, high in (("정상", 0.0, 0.1), ("뿌리만", 0.9, 1.0), ("가접만", 0.9, 1.0), ("위빙 절반", 0.4, 0.6)):  # 정상에는 학습에 쓴 것도 섞여 있다
        odd = looks.odd(data["strips"]).mean(axis=2)[data["kinds"] == kind]
        print(f"[BEAD] 모아 둔 표본의 {kind}: 정상과 다른 구간 {odd.min():.0%}~{odd.max():.0%}")
        assert low <= odd.min() and odd.max() <= high, (kind, odd)
print("[BEAD] 전부 통과")
