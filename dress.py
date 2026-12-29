"""설비의 겉모습. 전부 모양만 있고 물리에는 관여하지 않는다(충돌체는 각 셀이 만든 상자와 원기둥 그대로다).

sim.py가 셀을 다 만든 뒤에 dress(stage)를 한 번 부른다. 부르지 않으면 충돌체가 그대로 보인다(test_layout.py는 그렇게 돈다).
그림(models/cnc/*.png)은 models/cnc/draw.py가 그린 것이다.
"""

from math import radians

import numpy as np
from pxr import UsdGeom

import shapes
from cell_cnc import DOOR_Y, FIXED_JAW
from layout import BUTTON, CNC_SIZE, CONSOLE_TOP, DOOR_HANDLE, DOOR_HANDLE_LENGTH, DOOR_HALF, DOOR_Z, JAW_HEIGHT, JIG_TOP, JIG_XY, ROOT, TABLE_TOP, TRAY_SLOTS, TRAY_TOP, TRAY_XY, VISE_BED
from shapes import picture, rounded, turned

IMAGES = ROOT / "models/cnc"
BOLT = [(0, 0), (0.006, 0), (0.006, 0.004), (0.0045, 0.005), (0, 0.005)]  # 육각 구멍붙이 볼트 머리
FOOT = [(0, 0), (0.03, 0), (0.03, 0.01), (0.012, 0.02), (0, 0.02)]  # 높이 조절 발


def rod(radius, half, chamfer=0.002):
    """양 끝을 딴 둥근 막대의 단면(가운데가 원점)."""
    return [(0, -half), (radius - chamfer, -half), (radius, -half + chamfer), (radius, half - chamfer), (radius - chamfer, half), (0, half)]


def ball(radius, steps=8):
    return [(radius * np.sin(t), -radius * np.cos(t)) for t in np.linspace(0, np.pi, steps + 1)]


def hide(stage, *paths):
    for path in paths:
        shapes.show(stage.GetPrimAtPath(path), False)


def reskin(stage, path, look, radius=0.008):
    """shapes.box로 만든 상자를 감추고, 같은 자리에 모서리를 굴린 모양(path_skin)을 세운다."""
    prim = stage.GetPrimAtPath(path)
    ops = {op.GetOpName(): op.Get() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
    shapes.show(prim, False)
    return rounded(stage, path + "_skin", tuple(ops["xformOp:scale"]), tuple(ops["xformOp:translate"]), look, radius, radians(ops.get("xformOp:rotateZ", 0.0)))


def table(stage, path, size, center, top, leg=0.045, frame="aluminum"):
    """다리 넷과 가로대, 높이 조절 발이 달린 작업대. top은 상판 윗면 높이, size는 (가로, 세로, 상판 두께)."""
    w, d, t = size
    x, y = center
    rounded(stage, f"{path}/top", (w, d, t), (x, y, top - t / 2), frame, 0.004)
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        lx, ly = x + sx * (w / 2 - leg / 2 - 0.01), y + sy * (d / 2 - leg / 2 - 0.01)
        rounded(stage, f"{path}/leg_{i}", (leg, leg, top - t - 0.02), (lx, ly, (top - t + 0.02) / 2), frame, 0.004)
        turned(stage, f"{path}/foot_{i}", FOOT, (lx, ly, 0), "oxide")
    for j, z in enumerate((top - t - leg / 2, 0.18)):  # 상판 아래와 바닥 가까이의 가로대
        for tag, side in (("a", 1), ("b", -1)):
            rounded(stage, f"{path}/rail_x{j}{tag}", (w - 2 * leg - 0.02, leg, leg), (x, y + side * (d / 2 - leg / 2 - 0.01), z), frame, 0.004)
            rounded(stage, f"{path}/rail_y{j}{tag}", (leg, d - 2 * leg - 0.02, leg), (x + side * (w / 2 - leg / 2 - 0.01), y, z), frame, 0.004)


def cnc(stage):
    s, p, k = stage, "/World/Cnc", "/World/Cnc/look"
    W, D, H = CNC_SIZE
    z0, z1 = DOOR_Z
    UsdGeom.Scope.Define(s, k)

    # ── 외장: 판마다 모서리를 굴려 이음매가 보이게 하고, 아래 띠와 색 띠, 지붕 테두리를 두른다
    for name in ("left", "right", "rear", "roof", "front_left", "front_right", "sill", "header"):
        reskin(s, f"{p}/shell/{name}", "cast", 0.012)
    hide(s, f"{p}/shell/skirt", f"{p}/shell/rail")
    rounded(s, f"{k}/base", (W + 0.03, D + 0.03, 0.42), (0, D / 2, 0.21), "dark", 0.02)
    rounded(s, f"{k}/stripe", (W + 0.034, D + 0.034, 0.035), (0, D / 2, 0.45), "accent", 0.008)
    rounded(s, f"{k}/cornice", (W + 0.03, D + 0.03, 0.06), (0, D / 2, H - 0.03), "dark", 0.02)
    rounded(s, f"{k}/head_cover", (0.62, 0.78, 0.56), (0, D - 0.5, H + 0.28), "cast", 0.05)  # 지붕 위로 솟은 Z축 덮개
    rounded(s, f"{k}/head_vent", (0.4, 0.012, 0.22), (0, D - 0.5 - 0.39, H + 0.3), "dark", 0.004)
    rounded(s, f"{k}/magazine", (0.42, 1.2, 1.1), (-W / 2 - 0.2, 1.2, 1.78), "cast", 0.06)  # 왼쪽의 공구 매거진
    rounded(s, f"{k}/magazine_window", (0.012, 0.5, 0.36), (-W / 2 - 0.41, 1.2, 1.9), "smoked", 0.004)
    rounded(s, f"{k}/cabinet", (1.1, 0.5, 2.1), (0.45, D + 0.25, 1.05), "cast", 0.02)  # 뒤쪽 전장함
    for i in range(2):
        rounded(s, f"{k}/cabinet_vent_{i}", (0.012, 0.3, 0.16), (1.0 + 0.004, D + 0.25, 0.5 + 1.2 * i), "dark", 0.004)
    rounded(s, f"{k}/rail_top", (W - 0.1, 0.05, 0.07), (0, DOOR_Y, z1 + 0.085), "dark", 0.008)
    rounded(s, f"{k}/rail_bottom", (W - 0.1, 0.02, 0.012), (0, DOOR_Y, z0 - 0.045), "stainless", 0.003)
    # 문이 열리면 덮는 자리(왼쪽 벽)에는 튀어나온 것을 두지 않는다. 점검 덮개의 이음매만 긋는다
    for name, size, pos in (("top", (0.56, 0.003, 0.005), (-0.82, 1.8)), ("bottom", (0.56, 0.003, 0.005), (-0.82, 0.8)), ("left", (0.005, 0.003, 1.0), (-1.1, 1.3)), ("right", (0.005, 0.003, 1.0), (-0.54, 1.3))):
        shapes.box(s, f"{k}/seam_{name}", size, (pos[0], -0.0015, pos[1]), "dark", collide=False)
    picture(s, f"{k}/plate", IMAGES / "plate.png", (0.6, 0.15), (-0.8, -0.003, 2.28))
    picture(s, f"{k}/warn", IMAGES / "warn.png", (0.1, 0.1), (1.09, -0.003, 1.3))

    # ── 문: 몸통 색의 문틀에 고무 가스켓을 두른 창, 스테인리스 손잡이
    dw, dh = 2 * DOOR_HALF + 0.06, z1 - z0 + 0.06
    for name in ("top", "bottom", "left", "right"):
        reskin(s, f"{p}/door/{name}", "cast", 0.008)
    gw, gh = dw - 0.2, dh - 0.12  # 유리 크기
    for name, size, pos in (("top", (gw + 0.03, 0.034, 0.015), (0, gh / 2)), ("bottom", (gw + 0.03, 0.034, 0.015), (0, -gh / 2)), ("left", (0.015, 0.034, gh), (-gw / 2, 0)), ("right", (0.015, 0.034, gh), (gw / 2, 0))):
        rounded(s, f"{p}/door/gasket_{name}", size, (pos[0], 0, pos[1]), "rubber", 0.004)
    hx, hy, hz = np.subtract(DOOR_HANDLE, (0, DOOR_Y, (z0 + z1) / 2))
    hide(s, f"{p}/door/handle")
    turned(s, f"{p}/door/handle_bar", rod(0.0125, DOOR_HANDLE_LENGTH / 2), (hx, hy, hz), "stainless")
    for name in ("standoff_a", "standoff_b"):
        reskin(s, f"{p}/door/{name}", "stainless", 0.004)

    # ── 조작반: 회색 하우징, 검은 전면, 화면과 자판, 콘솔 위의 버튼들
    px, by = BUTTON[:2]
    hide(s, f"{p}/panel/body", f"{p}/panel/screen", f"{p}/panel/console", f"{p}/panel/estop")
    rounded(s, f"{k}/pendant", (0.44, 0.13, 0.78), (px, -0.065, 1.43), "pendant", 0.025)
    rounded(s, f"{k}/fascia", (0.40, 0.008, 0.72), (px, -0.131, 1.43), "rubber", 0.003)
    picture(s, f"{k}/screen", IMAGES / "screen.png", (0.30, 0.225), (px, -0.1356, 1.63), glow=True)
    picture(s, f"{k}/keys", IMAGES / "keys.png", (0.36, 0.26), (px, -0.1356, 1.30))
    rounded(s, f"{k}/console", (0.44, 0.33, 0.06), (px, -0.28, CONSOLE_TOP - 0.0302), "pendant", 0.012)
    picture(s, f"{k}/legend", IMAGES / "legend.png", (0.40, 0.28), (px, -0.28, CONSOLE_TOP + 0.0004), facing=(0, 0, 1), up=(0, 1, 0))
    hide(s, f"{p}/button/cap")  # 원기둥 프림은 가까이서 각져 보인다. 같은 크기의 회전체를 버튼 강체 아래에 단다
    turned(s, f"{p}/button/look", [(0, -0.01), (0.022, -0.01), (0.022, 0.007), (0.019, 0.01), (0, 0.01)], (0, 0, 0), "button")
    turned(s, f"{k}/start_bezel", [(0.0235, 0), (0.031, 0), (0.031, 0.004), (0.0235, 0.006)], (px, by, CONSOLE_TOP), "stainless")
    turned(s, f"{k}/estop_base", [(0, 0), (0.034, 0), (0.034, 0.006), (0, 0.006)], (px + 0.12, by, CONSOLE_TOP), "yellow")
    turned(s, f"{k}/estop_stem", [(0, 0.006), (0.014, 0.006), (0.014, 0.022), (0, 0.022)], (px + 0.12, by, CONSOLE_TOP), "oxide")
    turned(s, f"{k}/estop_cap", [(0, 0.02), (0.016, 0.02), (0.026, 0.025), (0.026, 0.034), (0.018, 0.04), (0, 0.041)], (px + 0.12, by, CONSOLE_TOP), "estop")
    turned(s, f"{k}/handwheel", [(0, 0), (0.03, 0), (0.03, 0.014), (0.026, 0.018), (0, 0.018)], (px - 0.12, by, CONSOLE_TOP), "oxide")
    turned(s, f"{k}/handwheel_knob", [(0, 0.018), (0.006, 0.018), (0.006, 0.032), (0, 0.032)], (px - 0.12 + 0.018, by, CONSOLE_TOP), "stainless")
    for i, dx in enumerate((-0.12, 0.0, 0.12)):  # 모드, 이송, 주축 노브
        turned(s, f"{k}/knob_{i}", [(0, 0), (0.02, 0), (0.02, 0.012), (0.015, 0.024), (0, 0.024)], (px + dx, -0.22, CONSOLE_TOP), "oxide")

    # ── 기내: 베드와 텔레스코픽 커버, T홈 테이블, 바이스, 주축
    reskin(s, f"{p}/bed", "frame", 0.02)
    reskin(s, f"{p}/column", "cast", 0.03)
    for i in range(3):  # 테이블 뒤에서 컬럼 쪽으로 층층이 겹친 커버
        h = 0.04 + 0.02 * i
        rounded(s, f"{k}/way_cover_{i}", (1.0 - 0.08 * i, 0.3, h), (0, 0.9 + 0.27 * i, TABLE_TOP - 0.06 + h / 2), "stainless", 0.006)
    reskin(s, f"{p}/table", "hardened", 0.004)
    for i, y in enumerate((0.21, 0.6, 0.69)):
        shapes.box(s, f"{k}/t_slot_{i}", (1.1, 0.016, 0.004), (0, y, TABLE_TOP - 0.0018), "oxide", collide=False)
    reskin(s, f"{p}/vise/body", "blue", 0.006)
    shapes.box(s, f"{k}/vise_ways", (0.09, 0.27, 0.004), (0, 0.405, VISE_BED - 0.0018), "hardened", collide=False)  # 소재가 얹히는 연마면
    hide(s, f"{p}/vise/fixed_jaw", f"{p}/jaw/block")
    for path, y in ((f"{k}/fixed", FIXED_JAW + 0.02), (f"{p}/jaw/look", 0.0)):  # 고정 조는 월드에, 가동 조는 그 강체 아래에
        z = VISE_BED + JAW_HEIGHT / 2 if path.startswith(k) else 0.0
        side = 1 if path.startswith(k) else -1  # 조 플레이트는 소재를 무는 쪽에 붙는다
        rounded(s, f"{path}_block", (0.14, 0.032, JAW_HEIGHT), (0, y + side * 0.004, z), "blue", 0.004)
        rounded(s, f"{path}_plate", (0.14, 0.008, JAW_HEIGHT), (0, y - side * 0.016, z), "hardened", 0.0015)
        for i, x in enumerate((-0.045, 0.045)):
            turned(s, f"{path}_bolt_{i}", BOLT, (x, y + side * 0.004, z + JAW_HEIGHT / 2), "oxide")
    reskin(s, f"{p}/vise/lever_base", "blue", 0.005)
    hide(s, f"{p}/handle/bar")
    turned(s, f"{p}/handle/grip", rod(0.010, 0.05), (0, 0, 0), "stainless", axis="X")
    for i, x in enumerate((-0.05, 0.05)):
        turned(s, f"{p}/handle/knob_{i}", ball(0.013), (x, 0, 0), "oxide")
    reskin(s, f"{p}/head/casing", "cast", 0.03)
    hide(s, f"{p}/head/nose", f"{p}/head/spindle/holder")
    turned(s, f"{p}/head/nose_look", [(0, 0.14), (0.046, 0.14), (0.05, 0.145), (0.05, 0.17), (0.072, 0.19), (0.072, 0.34), (0, 0.34)], (0, 0, 0), "stainless")
    holder = [(0, 0.068), (0.011, 0.068), (0.015, 0.074), (0.015, 0.092), (0.021, 0.096), (0.021, 0.112), (0.03, 0.116), (0.03, 0.128), (0.024, 0.132), (0.024, 0.142), (0, 0.142)]
    turned(s, f"{p}/head/spindle/holder_look", holder, (0, 0, 0), "hardened")
    rounded(s, f"{k}/worklight", (0.5, 0.03, 0.015), (0, 0.075, z1 + 0.2), "led", 0.004)


def tray(stage):
    """소재 트레이: 알루미늄 프로파일 작업대 위의 고정판. 소재 자리 사이에 위치 결정 턱이 있다."""
    hide(stage, "/World/Tray/stand", "/World/Tray/plate")
    x, y = TRAY_XY
    table(stage, "/World/Tray/look", (0.46, 0.56, 0.03), TRAY_XY, TRAY_TOP - 0.012)
    rounded(stage, "/World/Tray/look/plate", (0.40, 0.50, 0.012), (x, y, TRAY_TOP - 0.006), "hardened", 0.002)
    xs, ys = sorted({sx for sx, _ in TRAY_SLOTS}), sorted({sy for _, sy in TRAY_SLOTS})
    for i, (a, b) in enumerate(zip(ys, ys[1:])):  # 손가락 끝(판에서 10mm 위)보다 낮다
        rounded(stage, f"/World/Tray/look/stop_y{i}", (0.36, 0.008, 0.006), (x, (a + b) / 2, TRAY_TOP + 0.003), "oxide", 0.001)
    for i, (a, b) in enumerate(zip(xs, xs[1:])):
        rounded(stage, f"/World/Tray/look/stop_x{i}", (0.008, 0.46, 0.006), ((a + b) / 2, y, TRAY_TOP + 0.003), "oxide", 0.001)


def jig(stage):
    """용접 지그: 강철 작업대 위의 정반과 위치 결정 턱."""
    hide(stage, "/World/Jig/stand")
    table(stage, "/World/Jig/look", (0.5, 0.42, 0.03), JIG_XY, JIG_TOP - 0.015, leg=0.05, frame="frame")
    reskin(stage, "/World/Jig/plate", "hardened", 0.002)
    for name in ("stop_back", "stop_side"):
        reskin(stage, f"/World/Jig/{name}", "oxide", 0.001)


def dress(stage):
    cnc(stage)
    tray(stage)
    jig(stage)
