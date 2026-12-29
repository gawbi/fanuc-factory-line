"""용접 시편의 이음매: 추정 경로, 깊이 점군에서 재는 단면, 학습 정책이 내는 보정. Isaac Sim 없이 돈다.

용접 셀 옆의 시편은 Welding-Robot 저장소(github.com/seongbean/Welding-Robot)의 T이음 필릿 시편과 치수가 같다
(바닥 판 200 x 300 x 10, 웹 100 x 300 x 10, 이음매 300mm). 좌표계, 단면 측정, 정책의 관측과 행동도 그 저장소의 정의를 따른다
(sim_errors/part_errors.py, learning/features.py, learning/policy_driver.py). 코드는 가져오지 않고 다시 썼다.

  시편 좌표계    원점은 이음매 시작점, x는 이음매 방향, 바닥 판 윗면이 z = 0, 웹의 용접하는 면이 y = 0 (토치는 -y 쪽에서 온다)
  이음매 좌표계  x는 진행 방향, z는 두 면의 법선을 반으로 가른 방향(구석에서 토치 쪽), y는 좌우(+가 웹 쪽)
  단면 측정      이음매의 한 자리에서 바닥 판과 웹의 면에 평면을 하나씩 맞춘다. 두 평면이 만나는 선이 실제 뿌리선이다.
                 추정 경로(CAD를 놓았다고 믿는 자리)에서 본 그 선의 좌우와 높이, 두 면이 돌아간 작업각과 진행각을 낸다
  정책           단면 측정을 이음매를 따라 1mm 칸에 쌓아 두고, 토치 뒤 10mm부터 앞 30mm까지 5mm 간격 9곳의 값을 꺼내 넣는다.
                 나오는 것은 추정 경로에 더할 보정(좌우, 높이, 작업각, 진행각)과 진행 속도, 위빙의 진폭과 주파수다

저장소와 다른 점: 그쪽은 용접하면서 토치 앞 30mm를 재지만, 여기서는 아크가 켜진 동안 카메라의 셔터를 닫으므로 용접 전에 이음매 전체를 훑어 칸을 다 채워 둔다.
정책의 입력은 추정 경로를 기준으로 한 단면값뿐이라(토치 자세는 넣지 않는다) 미리 채워 둔 칸으로도 같은 답이 나온다. 그래서 보정한 경로를 용접 전에 통째로 계산한다.
틈새는 재지 않고 0으로 넣는다(웹이 바닥 판에 얹혀 있다).
가접: 시편은 가접된 채로 온다. 단면을 잴 때 구석을 메운 살의 높이도 함께 재서(section의 다섯째 값) 잰 높이에 더해 넣는다.
저장소의 단면 센서가 내는 높이도 가접을 더한 값이고, 규칙 전문가와 정책은 그만큼 토치를 올려 가접 위를 넘는다(tack_follow 1.0).

정책의 가중치:  ~/isaacsim62_env/bin/python seam.py --convert <policy.pt>   (저장소의 Release base-policy-v1. 가중치만 읽어 npz로 옮긴다)
자체 시험:      ~/isaacsim62_env/bin/python seam.py
"""

import hashlib
import sys
from pathlib import Path

import numpy as np

from kinematics import frame, rot, rotvec
from layout import STANDOFF, TORCH_PUSH, WEAVE_HZ, WELD_SPEED, process

R_SEAM = np.column_stack(((1, 0, 0), np.array((0, 1, 1)) / np.sqrt(2), np.array((0, -1, 1)) / np.sqrt(2)))  # 시편 좌표계에서 본 이음매 좌표계
ALONG = 0.010  # 단면 하나를 잴 때 쓰는 점들: 이음매 방향으로 이 길이
INNER, ACROSS = 0.005, 0.015  # 면마다, 추정한 뿌리에서 이만큼 떨어진 데서부터 이만큼까지. 뿌리 가까이는 어느 면의 점인지 가릴 수 없어 뺀다
SLACK = 0.006  # 추정한 면에서 이만큼 안의 점을 그 면의 점으로 본다(시편이 어긋나 놓이는 양보다 넉넉히)
# 가접을 잴 때: 이음매 방향으로 TACK_ALONG 안에서, 뿌리에서 구석을 반으로 가르는 쪽(±15도)에 있는 점을 구석을 메운 살로 본다.
# 뿌리에서 INNER 안쪽만 보고, TACK_MIN보다 낮으면 없는 것으로 친다(더러운 유리의 잡음으로 튄 점들은 이보다 낮게 모인다)
TACK_ALONG, TACK_MIN = 0.002, 0.001
OFFSETS = np.arange(-10, 31, 5)  # 정책이 보는 곳: 토치 위치에서 이음매를 따라 mm
NAMES = [f"sec_{c}_{o:+d}" for o in OFFSETS for c in ("lat", "h", "gap")] + [f"sec_valid_{o:+d}" for o in OFFSETS]
NAMES += [f"sec_{c}_{o:+d}" for o in OFFSETS for c in ("work", "travel")] + ["s", "mode_weave", "mode_straight"]
LIMIT = np.array((5.0, 5.0, 5.0, 5.0))  # 정책이 낸 보정은 여기까지만 쓴다: 좌우 mm, 높이 mm, 작업각 도, 진행각 도. 학습한 범위(수 mm, 몇 도)를 넘는 답은 잘라 낸다
POLICY = Path(__file__).parent / "models/weld-policy/base-v1.npz"


def section(points, origin, rotation, at):
    """점군(월드, N x 3)에서 이음매를 따라 at(m)만큼 간 자리의 단면을 잰다: (좌우 m, 높이 m, 작업각 rad, 진행각 rad, 가접 높이 m). 잴 수 없으면 None.

    origin과 rotation은 추정 경로의 시작점과 이음매 좌표계(월드). 앞의 넷은 그 좌표계에서 본 실제 뿌리선의 어긋남이다.
    가접 높이는 뿌리선에서 구석을 메운 살의 겉면까지의 거리다(가접이 없으면 0).
    """
    local = (points - origin) @ rotation
    x, y, z = local.T
    side, up = (z - y) / np.sqrt(2), (y + z) / np.sqrt(2)  # 바닥 판을 따라 토치 쪽으로 나온 거리, 웹을 따라 올라간 거리
    near = np.abs(x - at) < ALONG / 2
    planes = []
    for flat, far, outward in ((up, side, (0, 1, 1)), (side, up, (0, -1, 1))):  # 바닥 판의 윗면, 웹의 용접하는 면
        patch = local[near & (np.abs(flat) < SLACK) & (far > INNER) & (far < ACROSS)]
        for _ in range(2):  # 한 번 맞추고, 면에서 1mm 넘게 벗어난 점을 버린 뒤 다시 맞춘다
            if len(patch) < 30:
                return None
            middle = patch.mean(axis=0)
            normal = np.linalg.svd(patch - middle, full_matrices=False)[2][-1]
            patch = patch[np.abs((patch - middle) @ normal) < 0.001]
        planes.append((middle, normal * np.sign(normal @ outward)))
    (base_at, base), (web_at, web) = planes
    along = np.cross(base, web)
    along /= np.linalg.norm(along)
    # 두 평면이 만나는 선 위에서, 추정 경로의 그 자리를 지나고 선에 수직인 평면에 있는 점
    root = np.linalg.solve(np.array((base, web, along)), (base @ base_at, web @ web_at, along[0] * at))
    out = base + web - (base + web) @ along * along
    out /= np.linalg.norm(out)
    turn = rotvec(np.column_stack((along, np.cross(out, along), out)))
    # 가접: 맨 구석에서는 뿌리에서 두 면 사이로 나간 쪽에 아무것도 없다(면의 점은 두 면에 붙어 있다). 거기에 점이 있으면 구석을 메운 살의 겉면이다.
    # 재는 폭 안에서 높은 쪽(75%)을 낸다: 가접의 둥근 끝에서는 실제보다 조금 높게, 곧 토치를 조금 일찍 올리는 쪽으로 잰다
    lump = local[np.abs(x - at) < TACK_ALONG / 2] - root
    high, clear = lump @ base, lump @ web
    far = np.hypot(high, clear)
    flesh = far[(far < INNER) & (np.minimum(high, clear) > 0.5 * far)]
    tack = float(np.percentile(flesh, 75)) if len(flesh) >= 8 else 0.0
    return np.array((root[1], root[2], turn[0], turn[1], tack if tack > TACK_MIN else 0.0))


def tack_height(at, tacks):
    """이음매를 따라 at(m, 배열도 된다)만큼 간 자리의 가접 높이 m. 가접은 뿌리선에 놓인 캡슐이다: (가운데 자리, 길이, 높이) m."""
    at = np.asarray(at, float)
    high = np.zeros_like(at)
    for middle, length, height in tacks:
        past = np.maximum(np.abs(at - middle) - (length / 2 - height), 0.0)  # 둥근 끝으로 들어간 거리
        high = np.maximum(high, np.sqrt(np.maximum(height**2 - past**2, 0.0)))
    return high


class Policy:
    """Welding-Robot의 고정 기본 정책(base-v1): 은닉층 둘짜리 MLP. convert()로 옮겨 둔 npz에서 가중치를 읽어 numpy로 계산한다."""

    def __init__(self, path=POLICY):
        saved = np.load(path, allow_pickle=False)
        assert list(saved["obs_names"]) == NAMES, "정책이 받는 관측의 순서가 여기서 만드는 것과 다르다"
        self.layers = [(saved[f"w{k}"], saved[f"b{k}"]) for k in range(3)]
        self.scale = [saved[name] for name in ("mu_o", "sd_o", "mu_a", "sd_a")]
        self.source = str(saved["sha256"])

    def __call__(self, obs):
        """관측(57개) -> 행동(좌우 mm, 높이 mm, 작업각 도, 진행각 도, 진행 속도 mm/s, 위빙 진폭 mm, 위빙 주파수 Hz)."""
        mu_o, sd_o, mu_a, sd_a = self.scale
        x = (obs - mu_o) / sd_o
        for weight, bias in self.layers[:-1]:
            x = np.maximum(weight @ x + bias, 0)
        weight, bias = self.layers[-1]
        return (weight @ x + bias) * sd_a + mu_a


def convert(source):
    """Welding-Robot의 policy.pt를 POLICY(npz)로 옮긴다. 가중치와 numpy 배열만 읽는다(파일에 든 다른 코드는 실행되지 않는다)."""
    import torch  # Isaac Sim 파이썬 환경에 들어 있다

    with torch.serialization.safe_globals([np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float32)), type(np.dtype(np.float64))]):
        saved = torch.load(source, map_location="cpu", weights_only=True)
    cfg, state = saved["cfg"], saved["state"]
    assert cfg["model"] == "mlp" and cfg["layers"] == 2 and list(cfg["obs_names"]) == NAMES, f"여기서 돌릴 수 없는 정책이다: {cfg['model']}, 층 {cfg['layers']}"
    arrays = {f"{kind}{k}": state[f"net.{2 * k}.{name}"].numpy() for k in range(3) for kind, name in (("w", "weight"), ("b", "bias"))}
    arrays |= {name: np.asarray(saved[name], float) for name in ("mu_o", "sd_o", "mu_a", "sd_a")}
    POLICY.parent.mkdir(parents=True, exist_ok=True)
    np.savez(POLICY, obs_names=np.array(NAMES), sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(), **arrays)
    print(f"정책을 옮겼다: {POLICY} (원본 sha256 {Policy().source[:12]}…, 입력 {cfg['n_in']}개 -> 출력 {cfg['n_out']}개)")


def observe(bins, at, length, weaving):
    """정책에 넣을 관측. bins는 {이음매를 따라 간 거리(mm, 정수): section()이 잰 값}, at은 토치가 간 거리(m)."""
    values, valid = np.zeros((len(OFFSETS), 5)), np.zeros(len(OFFSETS))
    for k, offset in enumerate(OFFSETS):
        spot = round(at * 1000 + offset)
        found = next((bins[spot + d] for d in (0, -1, 1, -2, 2) if spot + d in bins), None)  # 2mm 안의 가장 가까운 칸
        if found is not None:
            values[k], valid[k] = (found[0] * 1000, (found[1] + found[4]) * 1000, 0.0, *np.degrees(found[2:4])), 1.0  # 높이는 가접을 더한 값
    return np.concatenate((values[:, :3].ravel(), valid, values[:, 3:].ravel(), (at / length,), (1.0, 0.0) if weaving else (0.0, 1.0)))


def steer(bins, length, policy=None, weaving=True, dt=0.05):
    """이음매의 처음부터 끝까지 용접을 굴린다(제너레이터). policy가 없으면 잰 어긋남을 그대로 따라가는 규칙으로 한다.

    dt마다 한 줄을 낸다: (간 거리 m, 보정 (좌우 m, 높이 m, 작업각 rad, 진행각 rad), 위빙으로 벗어난 거리 m).
    bins는 도는 동안 채워져도 된다(아크 중 추적: 토치 앞을 재며 간다). 답할 때마다 그때 들어 있는 것만 본다.
    """
    nominal, at, phase, k = WELD_SPEED * 1000, 0.0, 0.0, 0
    while at < length and k * dt < 3 * length / WELD_SPEED:
        if k % round(0.1 / dt) == 0:  # 정책은 1초에 열 번 답한다
            if policy is None:
                spot = min(bins, key=lambda b: abs(b - at * 1000))
                amp, speed = process(0.0)
                seen = bins[spot]
                fix, speed, amp, hz = (seen[0] * 1000, (seen[1] + seen[4]) * 1000, *np.degrees(seen[2:4])), speed * 1000, amp * 1000, WEAVE_HZ * weaving
            else:
                action = policy(observe(bins, at, length, weaving))
                fix = np.clip(action[:4], -LIMIT, LIMIT)
                speed, amp, hz = np.clip(action[4], 0.3 * nominal, 2 * nominal), np.clip(action[5], 0.0, 6.0), np.clip(action[6], 0.0, 3.0)
        yield at, (fix[0] / 1000, fix[1] / 1000, *np.radians(fix[2:])), amp / 1000 * np.sin(phase)
        at, phase, k = at + speed / 1000 * dt, phase + 2 * np.pi * hz * dt, k + 1


def plan(bins, length, policy=None, weaving=True, dt=0.05):
    """용접을 미리 굴려 본다(용접 전에 이음매를 다 재 둔 경우). 돌려주는 것: steer가 낸 줄들, 걸리는 시간 s."""
    rows = list(steer(bins, length, policy, weaving, dt))
    return rows, len(rows) * dt


def target(origin, rotation, at, fix=(0.0, 0.0, 0.0, 0.0), sway=0.0, lift=0.0, push=TORCH_PUSH):
    """추정 경로에서 at만큼 간 자리에 보정(fix)과 위빙(sway)을 더한 툴 자세(월드). lift만큼 구석에서 물러난다.

    와이어 끝은 뿌리에서 STANDOFF만큼 뜨고, 토치는 구석을 반으로 가르며 진행 방향으로 push만큼 기운다.
    툴 Y는 이음매의 시작 쪽을 향한다: 앞으로(+x) 용접하면 토치 옆의 카메라가 지나온 뒤를 본다(앞을 보게 잡으면 손목이 관절 한계에 걸린다).
    거꾸로(끝에서 시작점으로) 용접하면 같은 손목 자세로 카메라가 앞을 본다. 그때는 push에 -TORCH_PUSH를 준다(아크 중 추적).
    """
    angle = np.hypot(fix[2], fix[3])
    turned = rotation @ rot((fix[2] / angle, fix[3] / angle, 0), angle) if angle > 1e-9 else rotation
    axis = -turned[:, 2] * np.cos(push) + turned[:, 0] * np.sin(push)
    return frame(axis, -rotation[:, 0], origin + rotation @ (at, fix[0] + sway, STANDOFF + fix[1] + lift))


def misplaced(nominal, sideways=0.0, up=0.0, yaw=0.0):
    """명목 자세(4 x 4)에서 조금 어긋나게 놓인 시편의 자세: 웹 쪽으로 sideways, 위로 up(m), 이음매 시작점을 축으로 yaw(rad)만큼 돌아갔다."""
    out = nominal.copy()
    out[:3, :3] = nominal[:3, :3] @ rot((0, 0, 1), yaw)
    out[:3, 3] += nominal[:3, :3] @ (0, sideways, up)
    return out


def faces(placed, tilt=0.0, length=0.30, step=0.0003, tacks=()):
    """놓인 시편의 구석 둘레 20mm를 step 간격으로 찍은 점들(월드): 바닥 판 윗면과, 뿌리를 축으로 tilt만큼 기운 웹의 면. 시험용.

    tacks를 주면 가접의 겉면도 찍고, 가접에 가려진 면의 점은 뺀다(카메라에는 보이지 않는다).
    """
    x, r = np.meshgrid(np.arange(-0.005, length + 0.005, step), np.arange(step, 0.02, step))
    x, r = x.ravel(), r.ravel()
    x, r = x[r > tack_height(x, tacks)], r[r > tack_height(x, tacks)]
    base = np.column_stack((x, -r, np.zeros(x.size)))
    web = np.column_stack((x, -r * np.sin(tilt), r * np.cos(tilt)))  # 저장소의 웹 법선 (0, -cos, -sin)과 같은 방향으로 기운다
    along, angle = (grid.ravel() for grid in np.meshgrid(np.arange(-0.005, length + 0.005, step), np.linspace(0.05, np.pi / 2 - 0.05, 16)))
    high = tack_height(along, tacks)
    lump = np.column_stack((along, -high * np.cos(angle), high * np.sin(angle)))[high > 0]
    return np.vstack((base, web, lump)) @ placed[:3, :3].T + placed[:3, 3]


if __name__ == "__main__":
    if "--convert" in sys.argv:
        convert(sys.argv[sys.argv.index("--convert") + 1])
        raise SystemExit
    from layout import COUPON, COUPON_SEAM

    origin, rotation = COUPON[:3, 3], COUPON[:3, :3] @ R_SEAM
    # 어긋남을 하나씩만 넣어 부호와 크기를 본다: 웹 쪽으로 2mm면 좌우 +1.41, 높이 -1.41. 위로 1mm면 좌우 +0.71, 높이 +0.71
    for (sideways, up, yaw, tilt), expected in (((0.002, 0, 0, 0), (1.414, -1.414, 0, 0)), ((0, 0.001, 0, 0), (0.707, 0.707, 0, 0)), ((0, 0, 0, np.radians(1)), (0, 0, 0.5, 0))):
        found = section(faces(misplaced(COUPON, sideways, up, yaw), tilt), origin, rotation, 0.15)
        got = (*found[:2] * 1000, *np.degrees(found[2:4]))
        assert np.allclose(got, expected, atol=0.02) and found[4] == 0, f"어긋남 {(sideways, up, yaw, tilt)}을 {np.round(got, 3)}, 가접 {found[4] * 1000:.2f}mm로 쟀다(기대 {expected}, 0)"
    found = [section(faces(misplaced(COUPON, yaw=np.radians(0.4))), origin, rotation, at)[0] for at in (0.05, 0.25)]
    assert abs((found[1] - found[0]) / 0.2 - np.tan(np.radians(0.4)) / np.sqrt(2)) < 2e-4, "돌아가 놓인 시편의 좌우 어긋남이 이음매를 따라 늘지 않는다"
    assert section(faces(COUPON)[:20], origin, rotation, 0.15) is None, "점이 모자란 단면을 재려 했다"
    # 가접: 높이를 재고(가운데, 둥근 끝, 가접이 없는 자리), 가접이 있어도 뿌리선은 그대로 재는가
    from layout import COUPON_TACKS

    placed, tilt = misplaced(COUPON, 0.0015, 0.0008, np.radians(0.3)), np.radians(1.0)
    bare, cloud = faces(placed, tilt), faces(placed, tilt, tacks=COUPON_TACKS)
    for at in (0.150, 0.1565, 0.156, 0.170, 0.030, 0.2765):
        clean, found = section(bare, origin, rotation, at), section(cloud, origin, rotation, at)
        low, top = float(tack_height(at, COUPON_TACKS)), float(tack_height(at + np.linspace(-1, 1, 21) * TACK_ALONG / 2, COUPON_TACKS).max())
        assert low - 0.0004 < found[4] < top + 0.0004 and clean[4] == 0, f"{at * 1000:.1f}mm 자리의 가접(실제 {low * 1000:.2f}~{top * 1000:.2f}mm)을 {found[4] * 1000:.2f}mm로 쟀다"
        assert np.allclose(found[:2], clean[:2], atol=5e-5), f"가접이 있는 {at * 1000:.1f}mm 자리에서 뿌리선을 {(found[:2] - clean[:2]) * 1000}mm 다르게 쟀다"
    # 어긋나게 놓인 시편 전체를 재고 경로를 낸다: 보정한 토치 끝이 실제 뿌리선에서(가접 위에서는 가접의 겉면에서) STANDOFF만큼 떠서 따라가는가
    bins = {k: found for k in range(0, 301) if (found := section(cloud, origin, rotation, k / 1000)) is not None}
    assert len(bins) > 290, f"단면을 {len(bins)}곳밖에 재지 못했다"
    true_origin, true_rotation = placed[:3, 3], placed[:3, :3] @ R_SEAM
    report = []
    for name, policy in (("규칙", None), ("정책(base-v1)", Policy() if POLICY.exists() else None)):
        if name != "규칙" and policy is None:
            report.append("정책 파일이 없어 정책은 시험하지 않았다(seam.py --convert)")
            continue
        rows, seconds = plan(bins, COUPON_SEAM, policy)
        tips = np.array([target(origin, rotation, at, fix)[:3, 3] for at, fix, _ in rows])  # 위빙을 뺀 가운데 길
        off = (tips - true_origin) @ true_rotation
        over = tack_height([at for at, _, _ in rows], COUPON_TACKS)  # 그 자리의 실제 가접 높이
        lateral, height = off[:, 1] * 1000, (off[:, 2] - STANDOFF - over) * 1000
        top = max(range(len(rows)), key=lambda k: over[k])
        raised = (off[top, 2] - STANDOFF) * 1000  # 가접 한가운데에서 뿌리선 위로 올린 높이
        bare = (np.array([target(origin, rotation, at)[:3, 3] for at, _, _ in rows]) - true_origin) @ true_rotation
        sway = np.abs([row[2] for row in rows]).max() * 1000
        assert np.abs(lateral).max() < 0.8, f"{name}: 보정한 경로가 실제 이음매에서 좌우 {np.abs(lateral).max():.2f}mm 벗어난다"
        assert (off[:, 2] - over).min() > 0.0005, f"{name}: 와이어 끝이 가접의 겉면에 {(off[:, 2] - over).min() * 1000:.2f}mm까지 다가간다"
        report.append(
            f"{name}: {seconds:.0f}초, 위빙 진폭 {sway:.1f}mm, 실제 이음매에서 좌우 {np.sqrt((lateral**2).mean()):.2f}mm, 높이 {np.sqrt((height**2).mean()):.2f}mm"
            f"(가장 큰 높이 오차 {np.abs(height).max():.2f}mm), {over[top] * 1000:.1f}mm 가접 위에서 {raised:.2f}mm 올림"
            f"(보정 없이 가면 {np.sqrt((bare[:, 1] ** 2).mean()) * 1000:.2f}mm, {np.sqrt(((bare[:, 2] - STANDOFF) ** 2).mean()) * 1000:.2f}mm)"
        )
    print(f"이음매: 통과 (단면 {len(bins)}곳. " + ". ".join(report) + ")")
