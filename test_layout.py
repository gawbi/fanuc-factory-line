"""배치 검증: 각 로봇이 자기 프로그램의 모든 자세에 닿고, 직선 구간을 직선으로 갈 수 있는지 미리 돌려 본다.

실행: ~/isaacsim62_env/bin/python test_layout.py        (약 20초. layout.py의 좌표를 바꾸면 돌린다)

물리는 돌리지 않는다. 팔은 실제 클래스 그대로이고 "명령한 자세가 곧 실제 자세"가 되게만 바꾼다.
셀의 동작 함수(cell_cnc.slide_door 등)를 그대로 불러서, 프로그램이 바뀌면 이 검증도 같이 바뀐다.
"""

import os

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.utils.stage import is_stage_loading  # noqa: E402
from pxr import UsdGeom  # noqa: E402

import cell_cnc  # noqa: E402
import layout as L  # noqa: E402
from arm import Arm  # noqa: E402
from kinematics import frame  # noqa: E402


class Dry(Arm):
    """물리 없이: 명령이 곧 실제다. 걸린 시간(프레임 수)만 센다."""

    def _send(self):
        pass

    def measured(self):
        return self.q, self.width

    def grip_force(self, newtons):
        pass

    def movej(self, q, speed=0.9):
        """관절 이동은 툴 끝이 호를 그린다. 두 끝점보다 5cm 넘게 처지면 그 아래 놓인 것을 친다."""
        q = np.array(q, float)
        heights = [self.tool(self.q + (q - self.q) * t)[2, 3] for t in np.linspace(0, 1, 21)]
        dip = min(heights[0], heights[-1]) - min(heights)
        assert dip < 0.05, f"{self.name}: 관절 이동이 {dip * 100:.0f}cm 처진다 ({np.round(self.tool()[:3, 3], 2)} -> {np.round(self.tool(q)[:3, 3], 2)})"
        yield from super().movej(q, speed)


def run(routine):
    """제너레이터를 끝까지 돌리고 걸린 시뮬레이션 시간(s)을 돌려준다."""
    frames = sum(1 for _ in routine)
    return frames / 60


def main():
    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World")
    a = Dry.fanuc(stage, "A", "crx20ia_l", L.A_BASE, L.A_YAW)
    b = Dry.fanuc(stage, "B", "crx10ia_l", L.B_BASE, L.B_YAW)
    c = Dry.fanuc(stage, "C", "m10_12_14d", L.M10_BASE, L.M10_YAW)
    w = Dry.opti3(stage, "W", L.WELDER_BASE, L.WELDER_YAW)
    app.update()
    while is_stage_loading():
        app.update()
    for arm, home in ((a, L.A_HOME), (b, L.B_HOME), (c, L.M10_HOME)):
        arm.finish_stage(stage)
        arm.set_home(home)
    w.finish_stage(stage, tool="link6/tcp/weld_tip", tool_parent="link6")
    w.set_home(L.WELDER_HOME)
    np.set_printoptions(precision=2, suppress=True)
    print("[LAYOUT] home 관절각  A", a.home, "\n                    B", b.home, "\n                    C", c.home, "\n                    W", w.home)

    # ── 로봇 A: 한 사이클 전체를 프로그램과 같은 순서로 ──────────────────────────
    OPEN = L.PART[0] + 0.03
    do = lambda routine: run(cell_cnc.via_home(a, routine))  # noqa: E731  프로그램처럼 일마다 home을 거친다
    total = do(cell_cnc.slide_door(a, opening=True))
    for slot in L.TRAY_SLOTS:  # 트레이의 모든 칸에서 집어 바이스에 넣었다 꺼낸다
        total += do(a.pick(L.on_surface(slot, L.TRAY_TOP), opening=OPEN))
        total += do(cell_cnc.load_vise(a))
        total += do(cell_cnc.turn_clamp(a, tighten=True))
        total += do(cell_cnc.slide_door(a, opening=False))
        total += do(cell_cnc.press_start(a))
        total += run(a.movej(a.home))
        total += do(cell_cnc.slide_door(a, opening=True))
        total += do(cell_cnc.turn_clamp(a, tighten=False))
        total += do(cell_cnc.unload_vise(a))
        total += do(a.place(L.BELT1_PLACE))
    cycle = total / len(L.TRAY_SLOTS)
    print(f"[LAYOUT] 로봇 A: 6칸 모두 통과. 한 사이클의 로봇 동작 약 {cycle:.0f}s + 가공 {L.CUT_TIME:.0f}s")

    # ── 로봇 B: 벨트1에서 소재가 조금 어긋나게 서도 집는다 ───────────────────────
    for dx, dy in ((0.0, 0.0), (0.06, 0.04), (0.0, -0.04), (0.08, 0.0)):
        t = run(b.pick(L.on_surface((L.BELT1_PICK + dx, L.BELT_Y + dy), L.BELT_TOP), opening=OPEN))
        t += run(b.place(L.JIG_PLACE)) + run(b.movej(b.home))
        t += run(b.pick(L.on_surface(L.JIG_XY, L.JIG_TOP), opening=OPEN))
        t += run(b.place(L.BELT2_PLACE)) + run(b.movej(b.home))
    print(f"[LAYOUT] 로봇 B: 통과. 한 번 옮기는 데 약 {t:.0f}s")
    for slot in L.NG_SLOTS:  # 불량: 지그에서 집어 불량 상자의 두 칸에 놓는다
        t = run(b.pick(L.on_surface(L.JIG_XY, L.JIG_TOP), opening=OPEN)) + run(b.place(L.on_surface(slot, L.NG_TOP + 0.002))) + run(b.movej(b.home))
    print(f"[LAYOUT] 로봇 B: 불량 상자 두 칸 통과. 지그에서 옮기는 데 약 {t:.0f}s")
    # 리브 클램프: 열린 패드 사이로 베이스가 내려오고(양쪽 8mm 넘게 남는다), 패드 윗변은 리브를 쥔 로봇 B의 패드 끝보다 낮다
    assert L.CLAMP_OPEN - L.PART[1] / 2 > 0.008 and L.CLAMP_UP + L.CLAMP_PAD[2] / 2 < L.RIB[2] - L.RIB_GRIP - L.TIP, "리브 클램프가 베이스나 로봇 B의 손가락과 겹친다"
    # 거치대의 모든 칸에서 리브를 집어, 지그에 조금 어긋나게 놓인 베이스 위에 세운다
    for slot, (dx, dy) in zip(L.RIB_SLOTS, ((0.0, 0.0), (0.004, -0.004), (-0.004, 0.004)) * 2):
        rib = lambda x, y, top: L.held(L.down((x, y, top + L.RIB[2] - L.RIB_GRIP)), L.RIB[0])  # noqa: E731
        t = run(b.pick(rib(*slot, L.RACK_TOP), opening=L.RIB[0] + 0.024))
        t += run(b.place(rib(L.JIG_XY[0] + dx, L.JIG_XY[1] + dy, L.JIG_TOP + L.PART[2] + 0.001), opening=L.RIB[0] + 0.024)) + run(b.movej(b.home))
    print(f"[LAYOUT] 로봇 B: 리브 여섯 칸 통과. 하나 세우는 데 약 {t:.0f}s")

    # ── OPTi3: 카메라로 이음을 내려다보는 자세에 닿고, 리브가 조금 틀어져 서도 양쪽 밑동에 가접을 놓고 필릿 용접선을 따라간다 ──
    import cell_weld
    import seam

    run(w.reach(L.WELDER_LOOK))
    run(w.movej(w.home))
    for dx, dy, yaw in ((0.0, 0.0, 0.0), (0.004, -0.004, np.radians(4)), (-0.004, 0.004, np.radians(-4))):
        across = np.array((np.cos(yaw), np.sin(yaw), 0.0))
        along = np.array((-np.sin(yaw), np.cos(yaw), 0.0)) * L.SEAM / 2
        aims = []
        for side in (1, -1):
            middle = np.array((L.JIG_XY[0] + dx, L.JIG_XY[1] + dy, L.JIG_TOP + L.PART[2])) + side * across * L.RIB[0] / 2
            aims.append(cell_weld.seam_aim(middle - along, middle + along, -side * across)[0])
        for spot in aims:  # 아크가 끝내 붙지 않아 그만둘 때: 점화하는 자리마다 그 자리에서 곧게 올라 home으로 간다
            for at in (0.0, *(middle - long / 2 for middle, long, _ in L.TACKS)):
                run(w.reach(spot(at))), run(w.movel(L.lift(spot(at), 0.10))), run(w.movej(w.home))
        t = 0.0
        # cell_weld.weld와 같은 순서: 둘째 용접선의 가접 -> home -> 첫 용접선의 가접 -> 그 자리에서 본용접 -> home -> 둘째 용접선의 본용접
        for order, spot in enumerate(aims[::-1]):
            t += run(w.reach(L.lift(spot(0.0), 0.10)))
            for at, long, high in L.TACKS:
                t += run(w.movel(L.lift(spot(at - long / 2), 0.02))) + run(w.movel(spot(at - long / 2), speed=0.1))
                t += run(w.trace([spot(at + long / 2)], seconds=cell_weld.tack_time(long, high))) + run(w.movel(L.lift(spot(at + long / 2), 0.02)))
            if order == 0:
                t += run(w.movel(L.lift(spot(L.SEAM), 0.10))) + run(w.movej(w.home))
        for order, spot in enumerate(aims):
            t += run(w.movel(L.lift(spot(0.0), 0.02))) if order == 0 else run(w.reach(L.lift(spot(0.0), 0.10)))
            t += run(w.movel(spot(0.0), speed=0.1))
            root = cell_weld.root_path(spot)
            # 뿌리 패스는 가접 위에서 그 높이만큼 구석에서 물러났다가 돌아온다
            lifted = [np.linalg.norm(root[k][:3, 3] - spot((k + 1) / 1000)[:3, 3]) for k in (0, 11, 29, 47, 59)]
            assert np.allclose(lifted, (0, L.TACKS[0][2], 0, L.TACKS[1][2], 0), atol=1e-6), f"뿌리 패스가 가접 위에서 {np.round(np.array(lifted) * 1000, 2)}mm 물러난다"
            t += run(w.trace(root, seconds=L.SEAM / L.WELD_SPEED))
            # 위빙 패스: 처음으로 돌아가, 구석에서 조금 나온 자리를 리브 쪽 토와 베이스 쪽 토 사이로 오간다
            path, seconds = L.weave(L.SEAM)
            t += run(w.movel(L.lift(spot(L.SEAM), 0.02))) + run(w.movel(L.lift(spot(*path[0]), 0.02))) + run(w.movel(spot(*path[0]), speed=0.1))
            t += run(w.trace([spot(*point) for point in path[1:]], seconds=seconds))
            t += run(w.movel(L.lift(spot(L.SEAM), 0.10))) + run(w.movej(w.home))
    print(f"[LAYOUT] OPTi3: 통과. 가접 네 점과 두 줄 용접에 약 {t:.0f}s")

    # ── OPTi3: 자유 작업대(티칭 없는 용접). 제품을 놓는 범위(FREE_ZONE)의 가운데와 끝마다 cell_weld.free_weld와 같은 순서로:
    #    훑는 자세 셋 -> 가접 없이 두 줄 용접(용접선 사이에는 perch를 거친다) -> 검사 자세 ──
    assert np.allclose(L.view((*L.JIG_XY, L.JIG_TOP + L.PART[2]), (0, 0, -1), 0.32), L.WELDER_LOOK), "view가 낸 자세가 지그를 내려다보는 자세(WELDER_LOOK)와 다르다"
    table, up = np.array((*L.FREE_XY, L.FREE_TOP)), np.array((0, 0, 1.0))
    perch = w.home + (-np.pi / 2, 0, 0, 0, 0, 0)
    for dx, dy, turn in ((x, y, k) for x in (-1, 0, 1) for y in (-1, 0, 1) for k in (-1, 0, 1)):
        yaw = turn * L.FREE_ZONE[2]
        along, across = np.array((-np.cos(yaw), -np.sin(yaw), 0.0)), np.array((np.sin(yaw), -np.cos(yaw), 0.0))  # 리브의 길이 방향(0도면 로봇 쪽), 두께 방향
        top = table + (dx * L.FREE_ZONE[0], dy * L.FREE_ZONE[1], L.PART[2])  # 베이스 윗면의 가운데
        t = run(w.movej(perch)) + run(w.reach(L.view(table, (0, 0, -1), 0.345, L.FREE_SIDE)))
        for s in (1, -1):  # 비스듬히 보는 점은 cloud_seam.crest가 내는 것과 같다: 리브 윗변의 가운데 아래, 작업대와 윗변의 중간 높이
            t += run(w.movel(L.view(top + (0, 0, (L.RIB[2] - L.PART[2]) / 2), -s * np.sin(L.SCAN_TILT) * across - np.cos(L.SCAN_TILT) * up, L.SCAN_FAR, L.FREE_SIDE)))
        t += run(w.movej(perch))
        for s in (1, -1):
            start, end = (top + s * across * L.RIB[0] / 2 + k * along * L.SEAM / 2 for k in (-1, 1))
            if np.dot(end - start, np.subtract(L.WELDER_BASE, start)) < 0:
                start, end = end, start
            spot = cell_weld.seam_aim(start, end, -s * across, up, L.FREE_SIDE)[0]
            t += run(w.reach(L.lift(spot(0.0), 0.10))) + run(w.movel(spot(0.0), speed=0.1))
            t += run(w.trace(cell_weld.root_path(spot), seconds=L.SEAM / L.WELD_SPEED))
            path, seconds = L.weave(L.SEAM)
            t += run(w.movel(L.lift(spot(L.SEAM), 0.02))) + run(w.movel(L.lift(spot(*path[0]), 0.02))) + run(w.movel(spot(*path[0]), speed=0.1))
            t += run(w.trace([spot(*point) for point in path[1:]], seconds=seconds))
            t += run(w.movel(L.lift(spot(L.SEAM), 0.10))) + run(w.movej(perch))
        t += run(w.reach(L.view(top, (0, 0, -1), 0.32, L.FREE_SIDE))) + run(w.movej(perch))
    run(w.movej(w.home))
    print(f"[LAYOUT] OPTi3: 자유 작업대 27곳 통과(±{L.FREE_ZONE[0] * 100:.0f}cm, ±{L.FREE_ZONE[1] * 100:.0f}cm, ±{np.degrees(L.FREE_ZONE[2]):.0f}도). 훑고 두 줄 용접하고 검사하는 데 약 {t:.0f}s")

    # ── OPTi3: 옆의 300mm 시편. 훑는 자리 넷에 닿고, 시편이 크게 어긋나 놓였을 때의 보정과 위빙을 더한 용접 길 전체를 따라간다 ──
    origin, rotation = L.COUPON[:3, 3], L.COUPON[:3, :3] @ seam.R_SEAM
    spot = lambda at, **more: seam.target(origin, rotation, at, **more)  # noqa: E731
    first = w.solve(spot(cell_weld.COUPON_SCAN[0], lift=0.10))
    side = np.concatenate((w.home[:3] + (np.pi / 2, 0, 0), first[3:]))  # cell_weld.weld_coupon과 같은 순서: 첫 관절과 손목부터 돌린 뒤 내려간다
    t = run(w.movej(side)) + run(w.movej(first))
    for at in cell_weld.COUPON_SCAN:
        t += run(w.movel(spot(at, lift=cell_weld.SCAN_LIFT), speed=0.1))
    for fix in ((0.003, 0.003, np.radians(2), 0.0), (-0.003, -0.002, np.radians(-2), 0.0)):
        t += run(w.movel(spot(0.0, fix=fix, lift=0.04))) + run(w.movel(spot(0.0, fix=fix), speed=0.015))
        path = [spot(at, fix=fix, sway=0.003 * np.sin(2 * np.pi * at / 0.005)) for at in np.linspace(0, L.COUPON_SEAM, 961)[1:]]
        t += run(w.trace(path, seconds=L.COUPON_SEAM / L.WELD_SPEED)) + run(w.movel(spot(L.COUPON_SEAM, fix=fix, lift=0.10)))
    t += run(w.movej(side)) + run(w.movej(w.home))
    print(f"[LAYOUT] OPTi3: 시편 통과. 훑고 두 번 용접하는 데 약 {t:.0f}s")
    # 아크 중 추적(cell_weld.track_coupon): 카메라가 앞을 보도록 끝에서 시작점으로 거꾸로 용접한다. 같은 순서로 들어가 센서로 먼저 지나가고,
    # 보정과 위빙을 더한 길을 프레임마다 한 걸음씩 간다(Arm.servo). 미리 훑는 용접과 같은 손목 쪽으로 들어가면 관절이 한계에서 0.7rad 넘게 떨어져 있다.
    # (토치를 기울인 자세를 처음부터 풀면 손목이 반대로 꺾인 해가 뽑혀 6번 관절이 한계에 닿는다. 그래서 앞으로 가는 자세로 먼저 푼다)
    back = lambda went, fix=(0.0, 0.0, 0.0, 0.0), sway=0.0, lift=0.0: seam.target(origin, rotation, L.COUPON_SEAM - went, fix, sway, lift, push=-L.TORCH_PUSH)  # noqa: E731
    t, margin = 0.0, np.inf
    for fix in ((0.003, 0.003, np.radians(2), np.radians(2)), (-0.003, -0.002, np.radians(-2), np.radians(-2))):
        first = w.solve(spot(L.COUPON_SEAM + cell_weld.RUN_IN, lift=0.10))
        t += run(w.movej(np.concatenate((w.home[:3] + (np.pi / 2, 0, 0), first[3:])))) + run(w.movej(first))
        t += run(w.movel(back(-cell_weld.RUN_IN, lift=0.10))) + run(w.movel(back(-cell_weld.RUN_IN, lift=cell_weld.HOVER), speed=0.1))
        t += run(w.movel(back(0.0, lift=cell_weld.HOVER), speed=0.02)) + run(w.movel(back(0.0, fix), speed=0.015))
        for went in np.arange(0, L.COUPON_SEAM, L.WELD_SPEED / 60):
            w.servo(back(went, fix, 0.003 * np.sin(2 * np.pi * went / 0.005)))
            margin = min(margin, np.minimum(w.q - w.chain.lower, w.chain.upper - w.q).min())
        t += L.COUPON_SEAM / L.WELD_SPEED + run(w.movel(back(L.COUPON_SEAM, fix, lift=0.10)))
        t += run(w.movej(np.concatenate((w.home[:3] + (np.pi / 2, 0, 0), w.q[3:])))) + run(w.movej(w.home))
    assert margin > 0.7, f"W: 시편을 거꾸로 용접하는 길에서 관절이 한계에 {margin:.2f}rad까지 다가간다"
    print(f"[LAYOUT] OPTi3: 시편 거꾸로 용접(아크 중 추적) 통과. 관절 여유 {margin:.2f}rad, 두 번 용접하는 데 약 {t:.0f}s")
    # 추종 감시: 토치 끝이 명령한 자리에서 3mm 벗어나도 0.2초 안에 돌아오면 그대로 가고, 0.3초 넘게 벗어나 있으면 아크를 끄고 선다
    from cell import Fault

    cell, struck = cell_weld.WeldCell.__new__(cell_weld.WeldCell), []
    cell.welder, cell.astray, cell.strike = w, 0.0, struck.append
    for tool in [w.tool()] * 30 + [L.lift(w.tool(), 0.003)] * 12 + [w.tool()] * 5:
        cell.on_track(tool)
    try:
        for _ in range(30):
            cell.on_track(L.lift(w.tool(), 0.003))
        raise AssertionError("토치가 길을 벗어났는데 용접을 세우지 않았다")
    except Fault:
        assert struck == [False], f"세우면서 아크를 끄지 않았다: {struck}"

    # 점화: 한 번 붙지 않으면 다시 켜서 잇고, 세 번 다 붙지 않으면 아크를 끈 채 Misfire로 그만둔다
    from collections import Counter

    cell, struck, said = cell_weld.WeldCell.__new__(cell_weld.WeldCell), [], []
    cell.welder, cell.misfires, cell.ignitions, cell.burning, cell.say, cell.glow = w, Counter((2, 3, 3, 3)), 0, False, said.append, lambda tool, frame: None
    cell.strike = lambda on: (struck.append(on), setattr(cell, "burning", on))
    run(cell.ignite()), run(cell.ignite())
    assert struck == [True, True, False, True] and len(said) == 1, f"한 번 붙지 않은 점화를 다시 켜지 않았다: {struck}, {said}"
    try:
        run(cell.ignite())
        raise AssertionError("아크가 세 번 다 붙지 않았는데 그만두지 않았다")
    except cell_weld.Misfire:
        assert struck[4:] == [True, False] * L.ARC_TRIES and cell.ignitions == 3, f"그만둘 때 아크가 꺼져 있지 않다: {struck}"
    assert L.defective((1.0, 0.5)) and not L.defective((0.95, 1.0)) and not L.defective(None), "불량 판정이 README와 다르다(한 줄이라도 90% 미만이면 불량, 검사 못 한 것은 통과)"
    assert L.defective((1.0, 1.0), (0.0, 1.0)) and not L.defective((1.0, 1.0), (0.0, 0.05)), "불량 판정이 README와 다르다(겉모습이 정상과 다른 구간이 10%를 넘으면 불량)"

    # 불량 상자: 빈 칸부터 채우고, 둘 다 찼으면 그 소재들을 트레이의 빈 자리로 돌려보낸 뒤 첫 칸을 내준다
    class Shelf:  # parts 대역: 소재가 놓인 자리(xy)만 안다
        at, moved = {0: L.NG_SLOTS[0]}, []
        near = lambda self, xy, radius: [i for i, at in self.at.items() if np.hypot(*np.subtract(at, xy)) < radius]  # noqa: E731
        teleport = lambda self, i, xyz: (self.at.update({i: tuple(xyz[:2])}), self.moved.append(i))  # noqa: E731

    cell.parts = shelf = Shelf()
    assert cell.reject_slot() == L.NG_SLOTS[1], "불량 상자의 빈 칸을 내주지 않았다"
    shelf.at[1] = L.NG_SLOTS[1]
    assert cell.reject_slot() == L.NG_SLOTS[0] and shelf.moved == [0, 1] and not any(shelf.near(slot, 0.05) for slot in L.NG_SLOTS), f"가득 찬 불량 상자를 비우지 않았다: {shelf.at}"

    # ── M-10iD/12: 빈 바닥의 구석구석, 기울어 누운 것(리브에 기댄 제품은 45도), 상자의 모든 칸 ──
    bx, by = L.BIN_XY
    hx, hy = L.BIN_INNER[0] / 2 - 0.07, L.BIN_INNER[1] / 2 - 0.07
    # (바닥에서 TCP까지, 내려놓을 때의 세로 치수, 기운 각, 무는 방향). 기운 쪽과 수직인 수평 방향을 문다.
    # 눕혀 놓인 것은 TCP가 바닥에서 17mm, 모로 선 것(깊이 48mm를 문다)은 40mm 위에 온다(parts.grasp).
    lying, standing = L.PART[2] - L.TIP, L.PART[1] - 0.6 * L.PART[1] + L.TIP
    cases = [(above, above, 0.0, pinch) for above in (lying, standing) for pinch in ((1, 0, 0), (0, 1, 0))]
    cases += [(above, above, np.radians(t), pinch) for above in (lying, standing) for t, pinch in ((30, (0, 1, 0)), (-30, (1, 0, 0)))]  # 옆 것에 기댄 것
    cases += [(0.037, standing, np.radians(t), pinch) for t in (50, -50) for pinch in ((0, 1, 0), (1, 0, 0))]  # 리브에 기대어 45도로 누운 제품: 들린 가장자리로 깊이 문다
    failed = []
    for x, y in ((bx, by), (bx - hx, by - hy), (bx - hx, by + hy), (bx + hx, by - hy), (bx + hx, by + hy)):
        for above, below, tilt, pinch in cases:
            axis = (np.sin(tilt), 0, -np.cos(tilt)) if pinch[1] else (0, np.sin(tilt), -np.cos(tilt))
            try:
                run(c.pick(frame(axis, pinch, (x, y, L.BIN_FLOOR + above)), clearance=0.15))
                for slot in L.TOTE_SLOTS:
                    run(c.place(L.down((*slot, L.TOTE_FLOOR + below + 0.004)), clearance=0.25))
            except Exception as error:
                failed.append(f"({x:.2f}, {y:.2f}) 기울기 {np.degrees(tilt):+.0f}도 무는 방향 {pinch}: {error}")
            run(c.movej(c.home))
    assert not failed, "로봇 C가 닿지 못하는 자세:\n  " + "\n  ".join(failed)
    print(f"[LAYOUT] 로봇 C: 통과 (빈 5곳 x 놓인 자세 {len(cases)}가지 x 상자 6칸)")


def eye():
    """빈 위의 눈(vision.py): 깊이 영상이 월드 좌표의 점군으로, 파지 서버의 자세가 툴 자세로 제대로 바뀌는가."""
    import gripper
    import vision

    seeing = vision.BinEye(omni.usd.get_context().get_stage())
    w, h = vision.EYE_SIZE
    u, v = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
    top = vision.EYE_Z - (L.BIN_FLOOR + L.PART[2])  # 빈 바닥에 놓인 베이스의 윗면까지
    block = (L.BIN_XY[0] + 0.05, L.BIN_XY[1] - 0.03)
    on_block = (np.abs(L.BIN_XY[0] + u * top / seeing.focal - block[0]) < L.PART[0] / 2) & (np.abs(L.BIN_XY[1] - v * top / seeing.focal - block[1]) < L.PART[1] / 2)
    clouds = seeing.clouds(np.where(on_block, top, vision.EYE_Z - L.BIN_FLOOR).astype(np.float32))
    assert len(clouds) == 1, f"덩어리가 {len(clouds)}개로 나뉘었다"
    assert np.allclose(clouds[0].mean(axis=0), (*block, L.BIN_FLOOR + L.PART[2]), atol=1e-3), clouds[0].mean(axis=0)
    assert np.allclose(np.ptp(clouds[0][:, :2], axis=0), L.PART[:2], atol=3e-3), np.ptp(clouds[0], axis=0)
    grasp = frame((1, 0, 0), (0, 1, 0), (1.0, 2.0, 3.0))  # 그리퍼 베이스: X(닫힘)가 월드 X, Z(접근)가 아래
    grasp[:3, 1:3] *= -1
    tool = vision.tool_pose(grasp)
    assert np.allclose(tool[:3, 0], (0, 0, -1)) and np.allclose(tool[:3, 1], (1, 0, 0)), tool
    assert np.allclose(tool[:3, 3], (1.0, 2.0, 3.0 - L.TCP + gripper.COUPLING)) and np.isclose(np.linalg.det(tool[:3, :3]), 1.0), tool

    def above_block(yaw=0.0, shift=0.0):
        """블록 윗면보다 16mm 깊이 손가락 끝을 넣는, 위에서 내려오는 파지(그리퍼 베이스 자세). 닫히는 방향이 yaw만큼 돌고 shift만큼 치우친다."""
        g = np.eye(4)
        g[:3, 0], g[:3, 2] = (np.cos(yaw), np.sin(yaw), 0), (0, 0, -1)
        g[:3, 1] = np.cross(g[:3, 2], g[:3, 0])
        g[:3, 3] = (block[0] + shift * np.cos(yaw), block[1] + shift * np.sin(yaw), L.BIN_FLOOR + L.PART[2] - 0.016 + vision.REACH)
        return g

    fit = seeing._fit(above_block(), clouds[0])
    assert fit is not None and abs(fit[1] - L.PART[0]) < 0.004 and fit[2] >= vision.BITE, f"나란히 내려오는 파지를 버렸다: {fit}"
    assert fit[0][2, 3] - (gripper.tip(fit[1]) - gripper.COUPLING) > L.BIN_FLOOR, "닫힌 패드 끝이 바닥 아래다(뒤로 물리지 않았다)"
    # 틀어지고, 치우치고, 기운 후보는 블록에 맞춰 바로잡는다: 면과 나란하게, 한가운데로, 윗면에 수직으로
    tilted = above_block(yaw=np.radians(6), shift=0.01)
    tilted[:3, :3] = tilted[:3, :3] @ np.array(((np.cos(0.08), 0, np.sin(0.08)), (0, 1, 0), (-np.sin(0.08), 0, np.cos(0.08))))  # 닫히는 방향으로 4.6도 기울인다(손가락 끝이 17mm 더 치우친다)
    fixed = seeing._fit(tilted, clouds[0])
    assert fixed is not None, "바로잡을 수 있는 파지를 버렸다"
    assert abs(fixed[0][1, 0]) < np.sin(np.radians(1.5)) and fixed[0][2, 2] < -np.cos(np.radians(1.5)), f"방향을 바로잡지 못했다: {fixed[0][:3, :3]}"
    tip = fixed[0][:3, 3] + fixed[0][:3, 2] * vision.REACH
    assert np.abs(tip[:2] - block).max() < 0.003 and abs(fixed[1] - L.PART[0]) < 0.003, f"가운데로 옮기지 못했다: {tip}, 폭 {fixed[1]}"
    assert seeing._fit(above_block(yaw=np.radians(40)), clouds[0]) is None, "모서리를 무는 파지를 걸러 내지 못했다"
    assert seeing._fit(above_block(shift=0.06), clouds[0]) is None, "블록에서 멀리 벗어난 파지를 걸러 내지 못했다"
    leaning = clouds[0].copy()  # 같은 블록이 x 방향으로 45도 기울어 누운 것처럼 높이를 바꾼다
    leaning[:, 2] += leaning[:, 0] - block[0] + L.PART[0] / 2
    assert seeing._fit(above_block(yaw=np.pi / 2), leaning) is None, "기울어 누운 판을 수직으로 무는 파지를 걸러 내지 못했다"
    # 리브에 기대어 누운 제품(밑면이 60도 기울어 위를 본다): 깊이 영상 -> 점군 -> 모양을 맞춰 추정한 자세 -> 규칙이 정한 파지가 실제 자세로 정한 것과 같은가
    import parts
    import pose_fit
    from kinematics import rot

    lying = rot((0, 0, 1), np.radians(33)) @ rot((0, 1, 0), np.radians(120))
    center = np.array((*block, L.BIN_FLOOR - (pose_fit.model()[0] @ lying.T)[:, 2].min()))
    clouds = seeing.clouds(pose_fit.depth_image(lying, center, vision.EYE_Z, seeing.focal, vision.EYE_SIZE, np.random.default_rng(0)))
    assert len(clouds) == 1, f"누운 제품이 덩어리 {len(clouds)}개로 나뉘었다"
    found = pose_fit.locate(clouds[0])
    assert found is not None, "누운 제품의 자세를 맞추지 못했다"
    whole, base = pose_fit.apart(found[0], found[1], lying, center)
    assert whole < 0.002, f"추정한 자세가 실제와 {whole * 1000:.1f}mm 다르다"
    mine, theirs = parts.grasp_at(found[0], found[1], True), parts.grasp_at(lying, center, True)
    assert mine is not None and theirs is not None, "누운 제품을 집는 자세를 정하지 못했다"
    assert np.linalg.norm(mine[0][:3, 3] - theirs[0][:3, 3]) < 0.003 and mine[0][:3, 0] @ theirs[0][:3, 0] > np.cos(np.radians(2)), "추정한 자세로 정한 파지가 실제 자세로 정한 것과 다르다"
    # 모양 전체를 알 때(vision.plan_whole): 들린 변을 30도 기울여 무는 후보가 4도 틀어지고 6mm 치우쳐 와도 면에 맞춰지는가, 다가가는 길을 막는 것이 있으면 버리는가
    points, normals, _ = pose_fit.model()
    whole, outward = points @ found[0].T + found[1], normals @ found[0].T
    along = -np.sign(found[0][2, 0]) * found[0][:, 0]  # 들린 변에서 판을 따라 내려가는 방향
    edge = np.eye(4)
    edge[:3, 0], edge[:3, 2] = found[0][:, 2], along
    edge[:3, 1] = np.cross(edge[:3, 2], edge[:3, 0])
    edge[:3, :3] = edge[:3, :3] @ rot((0, 1, 0), np.radians(4))
    edge[:3, 3] = found[1] - along * (L.PART[0] / 2 - 0.015 + vision.REACH) + found[0][:, 2] * 0.006
    fit = seeing._fit(edge, whole, outward, whole, vision.WHOLE_TILT)
    assert fit is not None and abs(fit[1] - L.PART[2]) < 0.002 and fit[2] >= vision.BITE, f"들린 변을 무는 파지를 버렸거나 두께를 잘못 쟀다: {fit}"
    assert abs(fit[0][:3, 0] @ found[0][:, 2]) > np.cos(np.radians(3)), "닫는 방향을 판의 면에 맞추지 못했다"
    assert seeing._fit(edge, whole, outward, whole) is None and seeing._fit(edge, clouds[0]) is None, "20도보다 기운 후보는 모양 전체를 알 때만 쓴다"
    behind = fit[0][:3, 3] + fit[0][:3, 0] * (gripper.OPEN / 2 + gripper.BACK / 2) - fit[0][:3, 2] * 0.10  # 손가락이 지나올 길 위의 점
    assert seeing._fit(edge, whole, outward, np.vstack((whole, behind)), vision.WHOLE_TILT) is None, "다가가는 길을 막는 것을 보지 못했다"
    walls = vision._walls()
    inside = np.all(np.abs(walls[:, :2] - L.BIN_XY) < np.array(L.BIN_INNER) / 2, axis=1)
    assert len(walls) > 1000 and not inside.any() and walls[:, 2].min() > L.BIN_FLOOR and walls[:, 2].max() < L.BIN_FLOOR + L.BIN_WALL + 0.01, "빈 벽의 점들이 벽 밖에 있다"
    print(f"[LAYOUT] 눈: 통과 (깊이 영상 -> 점군, 파지 자세 -> 툴 자세, 후보 거르기, 누운 제품의 자세 추정 {base * 1000:.1f}mm, 모양 전체로 맞춘 파지의 폭 {fit[1] * 1000:.0f}mm)")


try:
    main()
    eye()
    print("[LAYOUT] 전부 통과", flush=True)
    code = 0
except Exception as error:  # Kit은 예외를 로그로만 남기고 0으로 끝난다. 실패를 종료 코드로 알린다
    print(f"[LAYOUT] 실패: {type(error).__name__}: {error}", flush=True)
    code = 1
app.close(wait_for_replicator=False) if code == 0 else os._exit(code)
