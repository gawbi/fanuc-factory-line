"""씬을 만드는 기본 도형과 재질 (USD 저작). 충돌체는 전부 상자와 원기둥이고, 보이는 모양은 메시로 덧씌울 수 있다.

물리 규칙: body가 None이면 움직이지 않는 충돌체, 숫자(kg)면 그 질량의 강체.
강체 아래에 자식으로 만든 도형(parent 경로가 강체 밑)은 그 강체의 충돌체가 된다.
"""

from functools import lru_cache

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

# 이름: (색, 금속성, 거칠기, 불투명도, 발광색)
MATERIALS = {
    "steel": ((0.55, 0.57, 0.6), 1.0, 0.35, 1.0, None),
    "raw": ((0.3, 0.31, 0.33), 0.9, 0.7, 1.0, None),  # 가공 전 소재: 어둡고 거친 흑피
    "machined": ((0.78, 0.8, 0.83), 0.65, 0.3, 1.0, None),  # 가공면: 밝고 매끈하다. 금속성을 다 올리면 어두운 실내를 비춰 흑피보다 검게 보인다
    "bead": ((0.2, 0.19, 0.2), 0.9, 0.5, 1.0, None),  # 식은 용접 비드
    "hot": ((1.0, 0.45, 0.1), 0.0, 0.5, 1.0, (1.0, 0.35, 0.05)),  # 방금 용접한 자리
    "cast": ((0.80, 0.81, 0.80), 0.0, 0.42, 1.0, None),  # 공작기계 외장(밝은 회색 도장)
    "dark": ((0.14, 0.15, 0.17), 0.0, 0.6, 1.0, None),
    "frame": ((0.32, 0.34, 0.37), 0.6, 0.5, 1.0, None),
    "yellow": ((0.95, 0.72, 0.05), 0.0, 0.5, 1.0, None),
    "blue": ((0.03, 0.15, 0.45), 0.1, 0.38, 1.0, None),
    "belt": ((0.07, 0.07, 0.08), 0.0, 0.9, 1.0, None),
    "glass": ((0.75, 0.9, 0.95), 0.0, 0.05, 0.22, None),
    "screen": ((0.05, 0.25, 0.4), 0.0, 0.3, 1.0, (0.1, 0.5, 0.8)),
    "lamp_off": ((0.2, 0.2, 0.2), 0.0, 0.4, 1.0, None),
    "lamp_green": ((0.1, 0.9, 0.2), 0.0, 0.4, 1.0, (0.1, 2.5, 0.3)),
    "lamp_yellow": ((1.0, 0.8, 0.1), 0.0, 0.4, 1.0, (2.5, 1.8, 0.1)),
    "lamp_red": ((1.0, 0.1, 0.1), 0.0, 0.4, 1.0, (2.5, 0.1, 0.1)),
    "lamp_blue": ((0.1, 0.4, 1.0), 0.0, 0.4, 1.0, (0.15, 0.8, 2.5)),
    "button": ((0.05, 0.5, 0.12), 0.0, 0.35, 1.0, (0.01, 0.12, 0.02)),
    "tote": ((0.1, 0.25, 0.6), 0.0, 0.6, 1.0, None),
    "extinguisher": ((0.7, 0.04, 0.03), 0.4, 0.35, 1.0, None),  # 소화기 통(빨간 도장)
    "stainless": ((0.66, 0.67, 0.69), 1.0, 0.25, 1.0, None),
    "aluminum": ((0.74, 0.75, 0.77), 1.0, 0.42, 1.0, None),  # 알루미늄 프로파일
    "hardened": ((0.34, 0.35, 0.37), 1.0, 0.3, 1.0, None),  # 연마한 공구강(조, 테이블)
    "oxide": ((0.04, 0.04, 0.045), 0.8, 0.45, 1.0, None),  # 흑착색 볼트
    "rubber": ((0.025, 0.025, 0.025), 0.0, 0.85, 1.0, None),
    "pendant": ((0.62, 0.64, 0.66), 0.0, 0.4, 1.0, None),  # 조작반 하우징(회색 도장)
    "accent": ((0.04, 0.2, 0.42), 0.0, 0.35, 1.0, None),  # 외장의 띠
    "led": ((1.0, 1.0, 1.0), 0.0, 0.3, 1.0, (6.0, 6.0, 5.6)),  # 기내 작업등
    "estop": ((0.72, 0.03, 0.03), 0.0, 0.35, 1.0, None),  # 비상정지 버섯
    "smoked": ((0.015, 0.02, 0.025), 0.0, 0.08, 1.0, None),  # 짙은 창
    "coated": ((0.2, 0.4, 0.75), 0.0, 0.03, 0.4, None),  # 반사 방지 코팅 유리(푸른빛이 돈다)
}
GRIP_FRICTION = 1.2  # 손가락과 소재 사이. 강철-고무 패드 수준


def material(stage, name):
    """이름으로 재질을 찾거나 만든다(/World/Looks 아래)."""
    path = f"/World/Looks/{name}"
    if stage.GetPrimAtPath(path):
        return UsdShade.Material(stage.GetPrimAtPath(path))
    color, metallic, roughness, opacity, emissive = MATERIALS[name]
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    if emissive:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def printed(stage, image, glow=False):
    """그림 파일을 입힌 재질. glow면 스스로 빛난다(화면)."""
    path = f"/World/Looks/image_{image.stem}"
    if stage.GetPrimAtPath(path):
        return UsdShade.Material(stage.GetPrimAtPath(path))
    mat = UsdShade.Material.Define(stage, path)
    reader = UsdShade.Shader.Define(stage, path + "/st")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, path + "/texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(image))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader = UsdShade.Shader.Define(stage, path + "/shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    for name in ("diffuseColor", "emissiveColor") if glow else ("diffuseColor",):
        shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.25 if glow else 0.5)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def paint(prim, name):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material(prim.GetStage(), name))


def friction(stage, value):
    """마찰계수가 value인 물리 재질. 두 물체가 닿으면 큰 쪽 값을 쓴다(잡는 면이 미끄러운 쪽에 끌려가지 않게)."""
    path = f"/World/Looks/friction_{str(value).replace('.', '_')}"
    if not stage.GetPrimAtPath(path):
        mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(stage, path).GetPrim())
        mat.CreateStaticFrictionAttr(value)
        mat.CreateDynamicFrictionAttr(value)
        mat.CreateRestitutionAttr(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr("max")
    return UsdShade.Material(stage.GetPrimAtPath(path))


def grippy(prim):
    """이 충돌체에 잡기용 마찰을 준다."""
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        friction(prim.GetStage(), GRIP_FRICTION), UsdShade.Tokens.weakerThanDescendants, "physics"
    )


def _place(geom, pos, yaw, scale=None):
    geom.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in pos)))
    if yaw:
        geom.AddRotateZOp().Set(float(yaw) * 57.29577951308232)
    if scale is not None:
        geom.AddScaleOp().Set(Gf.Vec3f(*(float(v) for v in scale)))


def body(stage, path, pos, mass, yaw=0.0):
    """자식 도형들을 충돌체로 갖는 강체 하나(Xform). 질량은 도형 부피와 무관하게 mass로 고정한다."""
    xform = UsdGeom.Xform.Define(stage, path)
    _place(xform, pos, yaw)
    UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
    UsdPhysics.MassAPI.Apply(xform.GetPrim()).CreateMassAttr(float(mass))
    return xform.GetPrim()


def box(stage, path, size, pos, look, yaw=0.0, collide=True, mass=None, round=0.0):
    """size(x, y, z)인 상자. pos는 중심. mass를 주면 이 상자 하나가 강체가 된다.

    round를 주면 모서리를 그 반지름으로 굴린 모양으로 보인다. 충돌체는 각진 상자 그대로다(보이지 않는 path, 보이는 path_skin).
    """
    if round and not collide:
        return rounded(stage, path, size, pos, look, round, yaw)
    if round:
        assert mass is None, "강체 상자는 body() 아래에 box()와 rounded()를 따로 만든다"
        rounded(stage, path + "_skin", size, pos, look, round, yaw)
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
    _place(cube, pos, yaw, size)
    if round:
        show(cube.GetPrim(), False)
    return _finish(cube.GetPrim(), look, collide, mass)


def cylinder(stage, path, radius, height, pos, look, axis="Z", collide=True, mass=None):
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateAxisAttr(axis)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    half = [radius] * 3
    half["XYZ".index(axis)] = height / 2
    cyl.CreateExtentAttr([tuple(-h for h in half), tuple(half)])
    _place(cyl, pos, 0.0)
    return _finish(cyl.GetPrim(), look, collide, mass)


def mesh(stage, path, points, faces, normals, look, pos=(0, 0, 0), yaw=0.0, st=None):
    """삼각형 메시. 모양만 있다(충돌체 없음). normals는 꼭짓점마다 하나. look은 재질 이름이나 printed()가 준 재질."""
    geom = UsdGeom.Mesh.Define(stage, path)
    points = np.asarray(points, np.float32)
    geom.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    geom.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    geom.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, np.int32).ravel()))
    geom.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, np.float32)))
    geom.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    geom.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    geom.CreateExtentAttr([tuple(map(float, points.min(0))), tuple(map(float, points.max(0)))])
    if st is not None:
        UsdGeom.PrimvarsAPI(geom).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(np.asarray(st, np.float32)))
    _place(geom, pos, yaw)
    if isinstance(look, str):
        return _finish(geom.GetPrim(), look, False, None)
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(look)
    return geom.GetPrim()


@lru_cache(maxsize=None)
def stl(file):
    """mm 단위 STL을 mesh()에 넘길 (점, 면, 법선)으로 읽는다(m). 원점은 파일 그대로다."""
    import trimesh  # Isaac Sim 파이썬 환경에 들어 있다
    from trimesh.graph import smooth_shade

    model = trimesh.load(file)
    model.merge_vertices()
    model.apply_scale(0.001)
    model = smooth_shade(model, angle=np.radians(30))
    return model.vertices, model.faces, model.vertex_normals


def _rounded(size, radius, steps=4):
    """모서리를 굴린 상자의 (꼭짓점, 삼각형, 법선). 볼록하므로, 여덟 모서리에 놓은 구면 점들의 볼록 껍질이 곧 그 모양이다."""
    from scipy.spatial import ConvexHull

    half = np.array(size, float) / 2
    radius = min(radius, 0.98 * half.min())
    inner = half - radius
    angles = np.linspace(0, np.pi / 2, steps + 1)
    octant = np.unique(np.round([(np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)) for t in angles for a in angles], 9), axis=0)
    signs = np.array(np.meshgrid((-1, 1), (-1, 1), (-1, 1))).T.reshape(-1, 3)
    points = np.concatenate([(inner + radius * octant) * sign for sign in signs])
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = (points[faces[:, k]] for k in range(3))
    inward = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
    faces[inward] = faces[inward][:, ::-1]
    normals = points - np.clip(points, -inner, inner)
    return points, faces, normals / np.linalg.norm(normals, axis=1, keepdims=True)


def rounded(stage, path, size, pos, look, radius=0.004, yaw=0.0):
    """모서리를 굴린 상자. 모양만 있다(충돌체 없음)."""
    return mesh(stage, path, *_rounded(tuple(float(v) for v in size), float(radius)), look, pos, yaw)


def turned(stage, path, profile, pos, look, axis="Z", segments=64):
    """회전체(선반으로 깎은 모양). profile은 단면을 따라가는 (반지름, 높이) 점들. 모양만 있다.

    닫힌 물체는 밑면 가운데 (0, z0)에서 시작해 바깥으로 돌아 윗면 가운데 (0, z1)에서 끝낸다. 꺾인 자리는 각지게 보인다.
    """
    profile = np.asarray(profile, float)
    angles = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    cos, sin = np.cos(angles), np.sin(angles)
    points, normals, faces = [], [], []
    nxt = (np.arange(segments) + 1) % segments
    for (r0, z0), (r1, z1) in zip(profile[:-1], profile[1:]):
        n = np.array((z1 - z0, r0 - r1)) / np.hypot(z1 - z0, r0 - r1)  # 단면에서 바깥을 보는 방향 (반지름 쪽, 높이 쪽)
        base = sum(len(p) for p in points)
        for r, z in ((r0, z0), (r1, z1)):
            points.append(np.stack((r * cos, r * sin, np.full(segments, z)), axis=1))
            normals.append(np.stack((n[0] * cos, n[0] * sin, np.full(segments, n[1])), axis=1))
        low, high = base + np.arange(segments), base + segments + np.arange(segments)
        faces.append(np.stack((low, base + nxt, base + segments + nxt), axis=1))
        faces.append(np.stack((low, base + segments + nxt, high), axis=1))
    roll = {"Z": 0, "X": 1, "Y": 2}[axis]  # 축을 바꿀 때는 좌표를 돌려 가며 옮긴다(뒤집히지 않게)
    return mesh(stage, path, np.roll(np.concatenate(points), roll, axis=1), np.concatenate(faces), np.roll(np.concatenate(normals), roll, axis=1), look, pos)


def picture(stage, path, image, size, pos, facing=(0, -1, 0), up=(0, 0, 1), glow=False):
    """그림 한 장을 붙인 네모(화면, 명판, 표지). size는 (가로, 세로), facing은 그림이 바라보는 쪽, up은 그림의 위쪽."""
    facing, up = np.array(facing, float), np.array(up, float)
    right = np.cross(up, facing)
    corners = [x * right * size[0] / 2 + y * up * size[1] / 2 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return mesh(stage, path, corners, [(0, 1, 2), (0, 2, 3)], [facing] * 4, printed(stage, image, glow), pos, st=[(0, 0), (1, 0), (1, 1), (0, 1)])


def _finish(prim, look, collide, mass):
    paint(prim, look)
    if collide:
        UsdPhysics.CollisionAPI.Apply(prim)
    if mass is not None:
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(mass))
    return prim


def joint(stage, path, kind, body_prim, axis, anchor, limits, stiffness=0.0, damping=0.0, max_force=None):
    """body_prim을 월드에 관절 하나로 단다. kind는 "prismatic"(m) 또는 "revolute"(도). 드라이브를 돌려준다.

    anchor는 월드 좌표의 관절 위치. body_prim은 회전 없이 놓여 있어야 한다(관절 좌표계를 월드와 나란히 둔다).
    드라이브 목표는 0에서 시작하고, 돌려받은 드라이브의 GetTargetPositionAttr().Set()으로 바꾼다.
    """
    cls = UsdPhysics.PrismaticJoint if kind == "prismatic" else UsdPhysics.RevoluteJoint
    j = cls.Define(stage, path)
    origin = UsdGeom.Xformable(body_prim).GetOrderedXformOps()[0].Get()
    j.CreateAxisAttr(axis)
    j.CreateBody1Rel().SetTargets([body_prim.GetPath()])
    j.CreateLocalPos0Attr(Gf.Vec3f(*(float(v) for v in anchor)))
    j.CreateLocalPos1Attr(Gf.Vec3f(*(float(a - o) for a, o in zip(anchor, origin))))
    j.CreateLowerLimitAttr(float(limits[0]))
    j.CreateUpperLimitAttr(float(limits[1]))
    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear" if kind == "prismatic" else "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(float(stiffness))
    drive.CreateDampingAttr(float(damping))
    drive.CreateTargetPositionAttr(0.0)
    if max_force is not None:
        drive.CreateMaxForceAttr(float(max_force))
    return drive


def show(prim, visible):
    UsdGeom.Imageable(prim).MakeVisible() if visible else UsdGeom.Imageable(prim).MakeInvisible()
