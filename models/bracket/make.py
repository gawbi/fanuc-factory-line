"""베이스와 리브의 모양(mm)을 CAD로 만들어 STL과 STEP으로 내보낸다. 이 공정 치수에 맞춰 직접 설계한 부품이다.

실행: cadquery가 있는 파이썬으로  python models/bracket/make.py   (시뮬레이션은 내보낸 STL만 읽는다)

베이스: 80 x 80 x 25 강판. 윗면 가운데에 리브가 앉는 홈(폭 8.6, 길이 62, 깊이 3), 네 귀퉁이에 M6 카운터보어 구멍.
        옆면과 밑면은 깎지 않는다(물리의 충돌체는 80 x 80 x 25 상자이고, 그리퍼와 바이스가 그 옆면을 문다).
리브:   60 x 8 x 40 판. 아래 3mm가 베이스의 홈에 들어가고, 위쪽에 핀 구멍(지름 12)이 있는 러그 모양이다.
        원점은 '베이스 윗면에 닿는 높이'의 가운데다(z -3 ~ 37).
거치대: 리브 여섯 장을 50mm 간격으로 세워 두는 알루미늄 판(320 x 100 x 20). 홈은 베이스의 것과 같다. 원점은 윗면 가운데.
"""

from pathlib import Path

import cadquery as cq

HERE = Path(__file__).parent
BASE = (80.0, 80.0, 25.0)
SLOT = (8.6, 62.0, 3.0)  # 폭(x), 길이(y), 깊이
RIB = (8.0, 60.0, 40.0)  # 두께(x), 길이(y), 높이(홈에 들어가는 3mm 포함)
HOLES = 28.0  # 볼트 구멍의 중심: 가운데에서 ±28
RACK = (320.0, 100.0, 20.0)
PITCH, COUNT = 50.0, 6  # 거치대의 홈 간격과 수. layout.RIB_SLOTS와 같아야 한다

base = (
    cq.Workplane("XY")
    .box(*BASE, centered=(True, True, False))
    .faces(">Z").edges().chamfer(1.0)  # 윗면 둘레의 면취
    .faces(">Z").workplane().slot2D(SLOT[1], SLOT[0], 90).cutBlind(-SLOT[2])
    .faces(">Z").workplane().pushPoints([(x, y) for x in (-HOLES, HOLES) for y in (-HOLES, HOLES)]).cboreHole(6.6, 11.0, 6.5)
)
rib = (
    cq.Workplane("YZ")
    .moveTo(-RIB[1] / 2, -SLOT[2]).lineTo(RIB[1] / 2, -SLOT[2]).lineTo(RIB[1] / 2, RIB[2] - SLOT[2] - 12)
    .threePointArc((RIB[1] / 2 - 3.5, RIB[2] - SLOT[2] - 3.5), (RIB[1] / 2 - 12, RIB[2] - SLOT[2]))
    .lineTo(-RIB[1] / 2 + 12, RIB[2] - SLOT[2])
    .threePointArc((-RIB[1] / 2 + 3.5, RIB[2] - SLOT[2] - 3.5), (-RIB[1] / 2, RIB[2] - SLOT[2] - 12))
    .close()
    .extrude(RIB[0] / 2, both=True)
    .faces(">X").workplane(centerOption="CenterOfBoundBox").center(0, 5.0).hole(12.0)
    .edges("|X").edges(">Z or <Z or >Y or <Y").chamfer(0.5)
)
rack = (
    cq.Workplane("XY")
    .box(*RACK, centered=(True, True, False)).translate((0, 0, -RACK[2]))
    .faces(">Z").edges().chamfer(1.0)
    .faces(">Z").workplane().pushPoints([((k - (COUNT - 1) / 2) * PITCH, 0) for k in range(COUNT)]).slot2D(SLOT[1], SLOT[0], 90).cutBlind(-SLOT[2])
    .faces(">Z").workplane().pushPoints([(x, y) for x in (-150, 150) for y in (-40, 40)]).cboreHole(6.6, 11.0, 6.5)
)
for name, shape in (("base", base), ("rib", rib), ("rack", rack)):
    cq.exporters.export(shape, str(HERE / f"{name}.step"))
    cq.exporters.export(shape, str(HERE / f"{name}.stl"), tolerance=0.01, angularTolerance=0.1)
    box = shape.val().BoundingBox()
    print(f"{name}: x {box.xmin:.2f}~{box.xmax:.2f}  y {box.ymin:.2f}~{box.ymax:.2f}  z {box.zmin:.2f}~{box.zmax:.2f}  부피 {shape.val().Volume() / 1000:.1f} cm3  질량 {shape.val().Volume() * 7.85e-6:.3f} kg")
assembly = base.union(rib.translate((0, 0, BASE[2])))
cq.exporters.export(assembly, str(HERE / "preview.svg"), opt={"width": 900, "height": 700, "projectionDir": (1.0, -1.4, 0.9), "showHidden": False})
