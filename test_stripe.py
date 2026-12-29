"""줄 레이저 센서(stripe.py) 확인: 줄무늬의 기하, 아크 잡음 속에서 줄무늬를 읽는 정확도(신경망과 고전 방법), 용접하며 잰 단면이 실제와 맞는지.

실행: ~/isaacsim62_env/bin/python test_stripe.py        (1분쯤. Isaac Sim은 띄우지 않는다. 신경망 파일이 없으면 기하와 쌓기만 본다)
"""

import numpy as np

import seam
import stripe
from kinematics import pose, rot
from layout import COUPON, COUPON_SEAM, COUPON_TACKS, EYE_AXES, EYE_BACK, EYE_SIDE, TORCH_PUSH

origin, rotation = COUPON[:3, 3], COUPON[:3, :3] @ seam.R_SEAM
LEVELS, SEEDS = (1.0, 3.0), 3  # 견줄 잡음의 세기(1이 기본. 신경망은 0~3.2로 배웠다)와 되풀이 횟수


def shot(went, placed, tilt, sway=0.0):
    """끝에서 went만큼 거꾸로 간 토치의 카메라 자세와, 거기서 본 시편(placed에 놓이고 웹이 tilt만큼 기울었다)의 깊이 영상."""
    eye = seam.target(origin, rotation, COUPON_SEAM - went, sway=sway, push=-TORCH_PUSH) @ pose((-EYE_BACK, EYE_SIDE, 0), EYE_AXES)
    root = (placed[:3, 3] - eye[:3, 3]) @ eye[:3, :3]
    return eye, stripe.view([(root, placed[:3, 2] @ eye[:3, :3]), (root, placed[:3, :3] @ rot((1, 0, 0), tilt) @ (0, -1, 0) @ eye[:3, :3])])


# 기하: 제자리에 놓인 시편을 제 높이의 토치에서 보면 줄무늬의 꼭짓점(뿌리)이 창 한가운데에 오고, 되돌린 점들은 두 판 위에 있으며, 뿌리는 토치 끝의 LEAD 앞이다
eye, depth = shot(0.15, COUPON, 0.0)
assert np.allclose(eye[:3, :3].T @ rotation, stripe.SEAM_AXES, atol=1e-9), "카메라에서 본 이음매의 방향이 stripe.SEAM_AXES와 다르다"
us = stripe.trace(depth)
apex = int(np.nanargmin(us))
assert np.isfinite(us).all() and abs(apex - 95.5) <= 1 and abs(us[apex] - 64) < 0.5, f"줄무늬의 꼭짓점이 창 한가운데가 아니다(줄 {apex}, 열 {us[apex]:.1f})"
local = (stripe.lift(us) @ eye[:3, :3].T + eye[:3, 3] - origin) @ rotation
assert abs(COUPON_SEAM - 0.15 - local[apex, 0] - stripe.LEAD) < 2e-4, f"뿌리에 닿은 줄무늬가 토치 끝의 {(COUPON_SEAM - 0.15 - local[apex, 0]) * 1000:.1f}mm 앞이다"
assert np.abs(np.minimum(local[:, 1] + local[:, 2], local[:, 2] - local[:, 1])).max() < 1e-6, "되돌린 점이 판 위에 있지 않다"  # 바닥 판은 y + z = 0, 웹은 z - y = 0
# 높이를 재는 곱기: 표면이 1mm 가까워지면 줄무늬가 몇 화소 옮겨 가나
shift = (np.nanmin(stripe.trace(shot(0.15, seam.misplaced(COUPON, up=0.001), 0.0)[1])) - us[apex]) * np.sqrt(2)  # 위로 1mm는 보는 방향으로 0.71mm
report = [f"줄무늬 {np.isfinite(us).sum()}줄, 높이 1mm에 {shift:.2f}화소"]

# 쌓기(stripe.Sweep): 가접이 있는 시편의 점들을 끝에서부터 0.5mm씩 넣는다(영상은 거치지 않는다). 단면은 끝에서 잰 거리(mm)마다 거울상으로 쌓이고,
# 가접의 높이는 이웃 단면들의 중앙값이고, 1mm 앞선 자리의 것까지 본 값이다(들머리를 일찍 알린다)
off, tilt, total = (0.0015, 0.0008, np.radians(0.3)), np.radians(1.0), round(COUPON_SEAM * 1000)
placed = seam.misplaced(COUPON, *off)
cloud = seam.faces(placed, tilt, tacks=COUPON_TACKS)
along, sweep = (cloud - origin) @ rotation[:, 0], stripe.Sweep(origin, rotation, COUPON_SEAM)
for front in np.arange(COUPON_SEAM + 0.005, COUPON_SEAM - 0.06, -0.0005):
    sweep.add(cloud[(along <= front) & (along > front - 0.0005)])
direct = {k: seam.section(cloud, origin, rotation, (total - k) / 1000) * sweep.MIRROR for k in sweep.real}
assert sweep.real == list(range(len(sweep.real))) and len(sweep.real) > 45, f"점을 다 넣었는데 단면을 {len(sweep.real)}곳만 쟀다"
assert all(np.allclose(sweep.bins[k][:4], direct[k][:4], atol=1e-6) for k in sweep.real), "쌓아서 잰 단면이 점군에서 바로 잰 것과 다르다"
smooth = [np.median([direct[j][4] for j in range(max(k - sweep.SPAN, 0), k + sweep.SPAN + 1)]) for k in range(sweep.sure)]  # 가접 높이는 이웃 단면들의 중앙값
assert sweep.sure > 40 and all(abs(sweep.bins[k][4] - max(smooth[k], smooth[k + 1])) < 1e-6 for k in range(sweep.sure - 1)), "가접 높이가 이웃의 중앙값이 아니거나, 들머리를 1mm 일찍 알리지 않는다"
told, spots = np.array([sweep.bins[k][4] for k in range(sweep.sure - 1)]), (total - np.arange(sweep.sure - 1)) / 1000
tack, near = told - seam.tack_height(spots, COUPON_TACKS), seam.tack_height(spots[:, None] + np.linspace(-0.002, 0.002, 9), COUPON_TACKS).max(axis=1) > 0
assert tack.min() > -0.0001 and not told[~near].any(), f"알린 가접 높이가 실제보다 {-tack.min() * 1000:.2f}mm 낮거나, 가접에서 2mm 넘게 떨어진 데서 가접을 알렸다"
report.append(f"쌓기: 단면 {len(sweep.real)}곳이 점군에서 바로 잰 값과 같다. 알린 가접 높이는 실제보다 낮은 데가 없고, 둥근 끝에서는 {tack.max() * 1000:.1f}mm까지 높다(2mm 앞에서부터 알린다)")

truth, true = seam.faces(placed, tilt), {}


def swept(read, level, rng, blank=()):
    """어긋나게 놓인 시편(가접 없음)을 끝에서부터 위빙하며 80mm 가는 동안(30Hz) 읽은 줄무늬를 쌓는다. blank: 센서가 아무것도 못 본 구간들(간 거리 m)."""
    sweep = stripe.Sweep(origin, rotation, COUPON_SEAM)
    for went in np.arange(-stripe.LEAD - 0.006, 0.08, 0.005 / 30):
        if not any(a <= went < b for a, b in blank):
            eye, depth = shot(went, placed, tilt, sway=0.0025 * np.sin(2 * np.pi * went / 0.005))
            sweep.add(stripe.lift(read(stripe.arc(stripe.draw(stripe.trace(depth), rng), rng, level))) @ eye[:3, :3].T + eye[:3, 3])
    return sweep


def errors(sweep):
    """잰 단면마다 잡음 없는 점군에서 잰 값(용접 전에 훑는 방식)과의 차이: 좌우 mm, 높이 mm, 작업각 도."""
    for k in sweep.real:
        if k not in true:
            true[k] = seam.section(truth, origin, rotation, (total - k) / 1000) * sweep.MIRROR
    return np.array([sweep.bins[k][:3] - true[k][:3] for k in sweep.real]) * (1000, 1000, np.degrees(1))


if stripe.NET.exists():
    reader, rng = stripe.Reader(), np.random.default_rng(1)
    # 읽기: 새로 만든 영상에서 줄마다 읽은 자리를 정답과 견준다. 놓친 줄, 2화소 넘게 틀린 줄(없는 줄무늬를 읽은 것 포함), 나머지의 오차
    for level in LEVELS:
        marks = {"신경망": [], "고전": []}
        for _ in range(200):
            image, _, real = stripe.sample(rng, level)
            for name, read in (("신경망", reader(image)), ("고전", stripe.peaks(image))):
                there, got = np.isfinite(real), np.isfinite(read)
                miss = np.abs(read - real)[there & got]
                marks[name].append(((there & ~got).sum(), (miss > 2).sum() + (got & ~there).sum(), there.sum(), got.sum(), (miss[miss <= 2] ** 2).sum(), (miss <= 2).sum()))
        for name, rows in marks.items():
            missed, wrong, there, got, square, good = np.sum(rows, axis=0)
            report.append(f"잡음 {level}, 줄마다: {name}이 놓친 줄 {missed / there:.1%}, 틀리게 읽은 줄 {wrong / got:.1%}, 나머지의 오차 {np.sqrt(square / good):.2f}화소")
            if name == "신경망":
                assert missed / there < 0.02 * level**2 and wrong / got < 0.01 * level**2 and np.sqrt(square / good) < 0.5, report[-1]
    # 용접하며 재기: 씨앗 SEEDS개로 되풀이한다(한 번만 보면 운에 따라 결론이 뒤집힌다. 실측).
    # 잘못 읽은 줄은 seam.section의 평면 맞춤이 대부분 버린다. 그래서 줄마다 보면 신경망이 훨씬 낫지만 단면으로 보면 기본 세기에서는 고전 방법과 같다
    for level, (name, read) in ((level, pair) for level in LEVELS for pair in (("신경망", reader), ("고전", stripe.peaks))):
        sweeps = [swept(read, level, np.random.default_rng(seed)) for seed in range(SEEDS)]
        error, asked = np.vstack([errors(sweep) for sweep in sweeps]), sum(len(sweep.bins) for sweep in sweeps)
        bad, tacks = (np.abs(error[:, :2]).max(axis=1) > 0.2).mean(), sum(b[4] > 0 for sweep in sweeps for b in sweep.bins.values())
        report.append(
            f"잡음 {level}, 용접하며 잰 단면({name}): {asked}곳 중 못 잰 곳 {asked - len(error)}, 0.2mm 넘게 틀린 곳 {bad:.1%}, "
            f"가장 큰 오차 좌우 {np.abs(error[:, 0]).max():.2f}mm 높이 {np.abs(error[:, 1]).max():.2f}mm 작업각 {np.abs(error[:, 2]).max():.2f}도, 없는 가접을 알린 곳 {tacks}"
        )
        if name == "신경망":  # 고전 방법은 견줄 기준이라 적기만 한다(세 배에서는 수 mm씩 틀린 단면이 섞인다)
            assert len(error) > 0.95 * asked and np.abs(error[:, :2]).max() < 0.25 and np.abs(error[:, 2]).max() < 0.8 and tacks <= (level > 1) * 15, report[-1]
    # 못 잰 자리: 처음 20mm와 가운데 20mm에서 센서가 아무것도 못 봤다. 맨 앞은 처음 잰 값으로, 가운데는 바로 앞의 값으로 채워져 빈 자리가 없어야 한다(정책은 빈 자리에서 엉뚱한 답을 낸다)
    sweep = swept(reader, 1.0, rng, blank=((-1, -0.020), (0.030, 0.050)))
    lost, bins = sorted(set(sweep.bins) - set(sweep.real)), sweep.bins
    assert sorted(bins) == list(range(len(bins))) and sweep.real[0] >= 9 and {72, 75, 78} <= set(lost), f"못 잰 자리가 기대와 다르다: {lost}"
    assert all(np.array_equal(bins[k][:4], bins[sweep.real[0] if k < sweep.real[0] else k - 1][:4]) for k in lost), "못 잰 자리가 이웃한 값으로 채워지지 않았다"
    report.append(f"센서가 못 본 구간: 단면 {len(lost)}곳을 못 쟀고(맨 앞 {sweep.real[0]}곳 포함), 이웃한 값으로 채워졌다")
else:
    report.append(f"신경망 파일이 없어 읽기는 시험하지 않았다({stripe.NET}. stripe.py --train)")
print("[STRIPE] 통과\n  " + "\n  ".join(report))
