"""FANUC URDF에 Robotiq 2F-140 그리퍼(gripper.py)를 달아 USD로 변환한다. assets/ 가 없을 때 한 번만 돌리면 된다.

실행: ~/isaacsim62_env/bin/python build_assets.py

그리퍼를 URDF에 직접 넣어 팔과 한 아티큘레이션(관절 12개: J1~J6 + 그리퍼 6개)으로 만든다.
따로 만든 그리퍼를 고정 관절로 붙이는 것보다 물리가 안정적이고, 관절 목표를 한 번에 줄 수 있다.
"""

import shutil
import xml.etree.ElementTree as ET

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402

import gripper  # noqa: E402
from layout import ASSETS, ROBOTS  # noqa: E402

app_utils.enable_extension("isaacsim.asset.importer.urdf")
app.update()
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402


for name, source in ROBOTS.items():
    tree = ET.parse(source)
    gripper.add_to(tree.getroot())
    for mesh in tree.iter("mesh"):  # 원본 폴더의 메시를 그대로 가리킨다(복사하지 않는다)
        mesh.set("filename", str(source.parent / mesh.get("filename")))
    out = ASSETS / name
    shutil.rmtree(out, ignore_errors=True)  # 남아 있으면 임포터가 덮어쓰지 않고 <이름>_1 폴더를 새로 만든다
    out.mkdir(parents=True)
    urdf = out / f"{name}.urdf"
    tree.write(urdf, encoding="utf-8", xml_declaration=True)
    usd = URDFImporter(
        URDFImporterConfig(
            urdf_path=str(urdf),
            usd_path=str(out),
            merge_fixed_joints=True,  # flange, ee_link 같은 질량 없는 프레임과 그리퍼 몸통을 J6에 합친다
            fix_base=True,
            joint_target_type="position",
        )
    ).import_urdf()
    print(f"[BUILD] {name} -> {usd}", flush=True)

app.close()
