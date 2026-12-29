"""FANUC 공장 공정 씬 (Isaac Sim 6.2).

    트레이 -> [로봇 A: CRX-20iA/L] -> CNC 가공 -> 벨트1 -> [로봇 B: CRX-10iA/L] -> 지그 -> [OPTi3 용접]
           -> 벨트2 -> 빈 -> [로봇 C: M-10iD/12 빈피킹] -> AMR 상자 -> (무게가 차면) 출하 스테이션

화재(firefighter.py): 로봇에 불이 나면 소화기를 멘 Spot이 출동해 끈다. --no-fire로 끄면 물리 주기가 1/120초로 돌아가 훨씬 빠르다.

실행: ~/isaacsim62_env/bin/python sim.py            (assets/ 가 없으면 먼저 build_assets.py)
      ... sim.py --view cnc                        카메라를 CNC 셀 가까이로 (weld, ship, all)
      ... sim.py --fire B@140 AMR@400              140초에 용접 셀에, 400초에 AMR에 불을 낸다 (A, B, C, AMR)
      ... sim.py --headless --seconds 300 --capture logs/shots   창 없이 300초 돌리며 10초마다 화면 저장
      ... sim.py --headless --film cnc --no-fire   영상용 장면을 찍는다(film.py)
"""

import argparse
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from isaacsim import SimulationApp

VIEWS = {  # 이름: (카메라 위치, 보는 점)
    "all": ((5.6, -12.2, 5.0), (5.6, 0.0, 0.8)),
    "cnc": ((-2.3, -2.7, 2.3), (0.1, -0.1, 1.0)),
    "weld": ((5.4, -2.7, 2.3), (3.6, -0.2, 0.9)),
    "ship": ((9.6, -3.6, 2.5), (7.4, -0.9, 0.5)),
}
parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--view", choices=VIEWS, default="all")
parser.add_argument("--seconds", type=float, help="시뮬레이션 시간으로 이만큼 돌고 끝낸다(시험용)")
parser.add_argument("--capture", type=Path, help="10초마다 뷰포트를 이 폴더에 PNG로 저장한다(확인용)")
parser.add_argument("--no-warehouse", action="store_true", help="창고 배경 없이 바닥만 깐다(빨리 뜬다)")
parser.add_argument("--no-fire", action="store_true", help="화재와 Spot을 뺀다(물리 1/120초, 훨씬 빠르다)")
parser.add_argument("--fire", nargs="*", default=[], metavar="로봇@초", help="정해진 시각에 불을 낸다. 예: --fire B@140 AMR@400")
parser.add_argument("--glass", type=float, default=0.0, metavar="오염도", help="토치 카메라 보호 유리의 처음 오염도(0~1). 0.8을 넘으면 교체를 알린다")
parser.add_argument("--stuck-shutter", action="store_true", help="고장 시험: 토치 카메라의 셔터가 움직이지 않는다. 용접 프로그램이 서야 한다")
parser.add_argument("--misfire", type=int, nargs="*", default=[], metavar="번호", help="점화 실패 시험: 아크가 붙지 않을 점화의 번호들(1부터). 같은 번호를 세 번 쓰면 세 번 다 붙지 않아 그 제품의 용접을 그만둔다. 예: --misfire 3 5 5 5")
parser.add_argument("--starve", type=int, nargs="*", default=[], metavar="번호", help="송급 불량 시험: 이 번째로 용접하는 제품(1부터)은 첫 용접선의 위빙 패스에서 아크만 타고 살이 붙지 않는다. 용접기는 모르고, 검사만이 가려낼 수 있다")
parser.add_argument("--beads", type=int, metavar="장수", help="비드 표본 수집: 지그 위의 제품에 정상 비드와 잘못된 비드를 그려 놓고 토치 카메라로 찍어 models/bead-check/strips.npz에 모은 뒤 끝낸다(bead.py가 배울 표본)")
parser.add_argument("--free", type=int, metavar="개수", help="티칭 없는 용접 시험: OPTi3 옆의 빈 작업대에 가접된 제품을 아무 자리에 아무 방향으로 놓고, 카메라로 훑어 찾은 용접선을 용접하기를 이만큼 되풀이한 뒤 끝낸다")
parser.add_argument("--drill", type=int, metavar="횟수", help="파지 시험: 제품을 빈 위에서 아무 방향으로나 떨어뜨리고 집어 담기를 이만큼 되풀이한 뒤 끝낸다(다른 셀은 세워 둔다)")
parser.add_argument("--no-coupon", action="store_true", help="OPTi3가 옆의 300mm 용접 시편을 용접하지 않는다")
parser.add_argument("--track", action="store_true", help="아크 중 추적: 시편을 미리 훑지 않고, 용접하면서 줄 레이저 센서로 토치 앞을 재며 따라간다(stripe.py)")
parser.add_argument("--no-eye", action="store_true", help="빈 위의 뎁스 카메라와 GraspGenX 없이, 놓인 자세에서 계산하는 규칙으로만 집는다")
parser.add_argument("--control", type=int, default=8770, metavar="포트", help="server.py가 상태를 읽고 명령을 넣는 창구(control.py). 0이면 열지 않는다")
parser.add_argument("--film", metavar="장면", help="영상용 장면을 야간 조명으로 찍어 film/장면/ 에 숏마다 mp4로 남긴다(film.py의 SEQUENCES)")
parser.add_argument("--scout", action="store_true", help="--film과 함께: 영상 대신 숏마다 세 장씩만 PNG로 남긴다(구도 확인)")
args, _ = parser.parse_known_args()

app = SimulationApp({"headless": args.headless, "width": 1920 if args.film else 1280, "height": 1080 if args.film else 720})

# Kit이 뜬 뒤에만 임포트할 수 있다.
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.prims import RigidPrim  # noqa: E402
from isaacsim.core.experimental.utils.stage import is_stage_loading  # noqa: E402
from isaacsim.core.rendering_manager import ViewportManager  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402
from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport  # noqa: E402
from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

import shapes  # noqa: E402
from cell_cnc import CncCell  # noqa: E402
from dress import dress  # noqa: E402
from control import Control  # noqa: E402
from cell_ship import ShipCell  # noqa: E402
from cell_weld import WeldCell  # noqa: E402
from layout import ASSETS, BELT2, OPTI3_USD, PRODUCT_MASS, ROBOTS, WAREHOUSE_OFFSET  # noqa: E402
from line import Line  # noqa: E402
from parts import Parts  # noqa: E402

FIRE = not args.no_fire
if FIRE:
    for extension in ("omni.flowusd", "isaacsim.robot.policy.examples"):
        app_utils.enable_extension(extension)
    app.update()
    from firefighter import Firefighter  # noqa: E402  (확장이 켜진 뒤에 임포트한다)
alarms = sorted((float(when), robot) for robot, when in (item.split("@") for item in args.fire))  # (시각, 로봇)

DT = 1.0 / 60.0  # 화면 한 프레임에 흐르는 시뮬레이션 시간. 로봇 프로그램도 이 주기로 돈다
PHYSICS_DT = 1.0 / 120.0  # 물리는 그 안에서 더 잘게 돈다. 마찰로 쥔 소재가 미끄러지지 않으려면 1/120 이하여야 한다

missing = [str(ASSETS / name) for name in ROBOTS if not (ASSETS / name).exists()] + ([] if OPTI3_USD.exists() else [str(OPTI3_USD)])
assert not missing, f"에셋이 없습니다: {missing}. FANUC은 build_assets.py로 만듭니다."
assets = get_assets_root_path()
assert assets, "Isaac Sim 에셋 루트를 찾지 못했습니다(인터넷 연결 확인). AMR과 창고는 거기서 받아 옵니다."

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World")
if args.no_warehouse:
    # 충돌은 무한 평면이 맡고 상자는 보이기만 한다. 상자를 바닥 충돌체로 쓰면 AMR이 23mm 가라앉아 바퀴가 헛돈다(실측).
    UsdPhysics.CollisionAPI.Apply(UsdGeom.Plane.Define(stage, "/World/Ground").GetPrim())
    UsdGeom.Plane(stage.GetPrimAtPath("/World/Ground")).CreateAxisAttr("Z")
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Ground")).MakeInvisible()
    shapes.box(stage, "/World/Floor", (30, 16, 0.1), (5, 0, -0.05), "frame", collide=False)
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(800)
else:
    UsdGeom.Xform.Define(stage, "/World/Warehouse").AddTranslateOp().Set(Gf.Vec3d(*WAREHOUSE_OFFSET))
    stage_utils.add_reference_to_stage(assets + "/Isaac/Environments/Simple_Warehouse/warehouse.usd", "/World/Warehouse/building")

parts = Parts(stage)
line = Line(stage, parts, assets)
cells = [CncCell(stage, parts, line), WeldCell(stage, parts, line, glass=args.glass, stuck_shutter=args.stuck_shutter, coupon=not args.no_coupon and args.film in (None, "coupon", "track"), misfire=args.misfire, starve=args.starve, track=args.track or args.film == "track"), ShipCell(stage, parts, assets, eye=not args.no_eye)]
cnc, weld, ship = cells
frames = 0
clock = lambda: frames * DT  # noqa: E731
fire = Firefighter(stage, cnc, weld, ship, clock, panel=not args.headless) if FIRE else None
app.update()
while is_stage_loading():
    app.update()
for cell in cells:
    cell.finish_stage(stage)
for belt in (line.belt1, line.belt2):
    belt.finish_stage()
dress(stage)
director = None
if args.film:
    import film  # noqa: E402

    director = film.Director(stage, args.film, scout=args.scout)
    assert fire or not director.alarms, "이 장면은 불이 난다. --no-fire 없이 돌린다"
    weld.misfires.update(director.sequence.get("misfire", ()))  # 장면이 정한 점화 실패
    weld.starved.update(director.sequence.get("starve", ()))  # 장면이 정한 송급 불량
    alarms = sorted(alarms + director.alarms)
free = args.free or (director.sequence.get("free", 0) if director else 0)
if free:
    weld.build_free(stage)  # 자유 작업대는 이 시험에서만 놓는다. Play 전에 만든다

# 물리 씬은 하나만 둔다. 창고 에셋에 이미 있으면 그것을 쓰고, 접촉이 많은 파지에 맞게 TGS 솔버로 돌린다.
scenes = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.Scene)]
scene = scenes[0] if scenes else UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").GetPrim()
UsdPhysics.Scene(scene).CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
UsdPhysics.Scene(scene).CreateGravityMagnitudeAttr(9.81)
PhysxSchema.PhysxSceneAPI.Apply(scene).CreateSolverTypeAttr("TGS")

if not director:
    eye, target = VIEWS[args.view]
    ViewportManager.set_camera_view("/OmniverseKit_Persp", eye=np.array(eye), target=np.array(target))
SimulationManager.setup_simulation(dt=fire.physics_dt if fire else PHYSICS_DT, device="cpu")  # Spot의 정책은 1/500초를 요구한다
app_utils.play()
app.update()

parts.connect()
for cell in cells:
    cell.connect(clock)
arms = {cnc.arm: "J6_link", weld.arm: "J6_link", ship.arm: "J6_link", weld.welder: "link6"}
for arm in arms:
    arm.dt, arm.clock = DT, clock
for _ in range(10):  # 관절을 home으로 옮긴 것이 링크 위치에 반영되려면 물리가 몇 걸음 돌아야 한다
    app.update()
for arm, link in arms.items():
    # URDF로 푼 기구학이 이 USD와 맞는지 움직이기 전에 확인한다. 어긋나면 모든 자세가 틀린다.
    paths = [p for p in arm.art.link_paths[0] if p.endswith("/" + link)]
    arm.check(link, RigidPrim(paths[0]).get_world_poses()[0].numpy()[0])
scene = SimpleNamespace(parts=parts, line=line, cnc=cnc, weld=weld, ship=ship, fire=fire, arms=list(arms), part_mass=PRODUCT_MASS)
if director:
    director.start(scene)
control = None
if args.control:
    try:
        control = Control(args.control)
    except OSError as error:  # 포트를 다른 프로그램이 쓰고 있어도 시뮬레이션은 돈다
        print(f"[SIM] 경고: 제어 창구를 {args.control}번 포트에 열지 못했다({error}). 음성 서버 없이 돈다", flush=True)
if args.drill:  # 파지 시험: 빈과 로봇 C만 쓴다. 소재가 흘러오지 않게 앞의 두 셀은 세워 둔다
    for arm in (cnc.arm, weld.arm, weld.welder):
        arm.pause(True, "drill")
    ship.drill(args.drill)
if args.beads:  # 비드 표본 수집: OPTi3의 카메라만 쓴다. 소재가 흘러오지 않게 CNC 셀은 세워 둔다
    cnc.arm.pause(True, "drill")
    weld.sample(args.beads)
if free:  # 티칭 없는 용접 시험: OPTi3만 쓴다. 소재가 흘러오지 않게 CNC 셀은 세워 둔다
    cnc.arm.pause(True, "drill")
    weld.free(free)
print("[SIM] READY", flush=True)

hud = None
if not args.headless:
    import omni.ui as ui  # noqa: E402

    window = ui.Window("Factory", width=420, height=170)
    with window.frame:
        hud = ui.Label("", alignment=ui.Alignment.LEFT_TOP, word_wrap=True)
if args.capture:
    args.capture.mkdir(parents=True, exist_ok=True)

timeline = omni.timeline.get_timeline_interface()
shown, t0 = 0, time.time()
try:
    while app.is_running() and (args.seconds is None or clock() < args.seconds) and not ship.drill_done and not weld.finished:
        app.update()
        if not timeline.is_playing():
            continue  # 창의 정지·일시정지를 누르면 물리 뷰가 비워진다. 다시 재생할 때까지 아무것도 읽지 않는다
        frames += 1
        parts.update()
        for i in parts.fell:  # 빈에 떨어지기 전(벨트2 끝 이전)에 넘어졌다면 어딘가 잘못된 것이다
            if parts.xyz[i][0] < BELT2[1]:
                print(f"[{clock():7.1f}s] [SIM] 경고: 소재 {i}가 넘어졌다. 위치 {np.round(parts.xyz[i], 2)}", flush=True)
        if control:
            control.step(scene, clock())
        line.step(DT)
        for cell in cells:
            cell.step(DT)
        if fire:
            while alarms and alarms[0][0] <= clock():
                fire.ignite(alarms.pop(0)[1])
            fire.step(DT)
        if director and not director.step(clock()):
            break
        if frames % 30 == 0 and hud:
            hud.text = (
                f"t {clock():6.1f} s\n"
                f"CNC   {cnc.machine.status:8s} cycles {cnc.machine.cycles}\n"
                f"WELD  welds {weld.welds}  rejects {weld.rejects}\n"
                f"SHIP  {ship.state:9s} tote {ship.weight:4.1f} kg  shipped {ship.shipped}"
                + (f"\nFIRE  {fire.target or 'none'} {fire.phase or ''}  put out {fire.put_out}" if fire else "")
            )
        if frames % 600 == 0:
            fps = (frames - shown) / (time.time() - t0)
            shown, t0 = frames, time.time()
            print(
                f"[SIM] t={clock():.0f}s fps={fps:.0f} | CNC {cnc.machine.status} 가공 {cnc.machine.cycles} | 용접 {weld.welds} 불량 {weld.rejects}"
                f" | 상자 {ship.weight:.1f}kg AMR {ship.state} 출하 {ship.shipped}"
                + (f" | 화재 {fire.target or '없음'} 진압 {fire.put_out}" if fire else ""),
                flush=True,
            )
            if args.capture:
                capture_viewport_to_file(get_active_viewport(), str(args.capture / f"t{int(clock()):04d}.png"))
except Exception:  # 아래에서 앱을 닫으면 프로세스가 트레이스백을 찍기 전에 끝난다. 여기서 직접 남긴다
    print("[SIM] 오류로 멈춤:\n" + traceback.format_exc(), flush=True)
finally:
    if director:
        director.close()
    faults = [f"{cell.name}: {fault}" for cell in cells for fault in cell.faults]
    print(
        f"[SIM] 끝. t={clock():.0f}s 가공 {cnc.machine.cycles} 용접 {weld.welds} 불량 {weld.rejects} 출하 {ship.shipped} 왕복 {ship.trips}"
        + (f" 화재 진압 {fire.put_out}" if fire else "") + f" 정지 {faults}",
        flush=True,
    )
    for _ in range(5):
        app.update()
    app_utils.stop()
    app.close()
