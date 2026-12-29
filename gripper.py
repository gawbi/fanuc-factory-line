"""Robotiq 2F-140 그리퍼: URDF에 다는 부분과, 관절각과 벌림 폭 사이의 환산.

기구학 숫자와 메시는 ROS-Industrial의 robotiq_2f_140_gripper_visualization에서 그대로 가져왔다(BSD, models/robotiq_2f_140/).
구동 관절은 finger_joint 하나(0 = 다 벌림, 0.7 rad = 다 닫힘)이고, 나머지 다섯 관절은 그것을 따라 도는 mimic 관절이다.
두 패드는 어느 각도에서나 서로 평행하다. 닫힐수록 패드가 그리퍼 축을 따라 앞으로 나간다(다 벌렸을 때보다 24mm).

로봇의 플랜지 좌표계에 단다: +X가 툴이 뻗는 방향이고 패드는 ±Y로 벌어진다.
"""

import xml.etree.ElementTree as ET
from math import pi
from pathlib import Path

import numpy as np

MESHES = Path(__file__).parent / "models/robotiq_2f_140/meshes"
DRIVER = "finger_joint"
MIMIC = {  # 따라 도는 관절: finger_joint에 대한 배율
    "left_inner_knuckle_joint": -1,
    "left_inner_finger_joint": 1,
    "right_outer_knuckle_joint": -1,
    "right_inner_knuckle_joint": -1,
    "right_inner_finger_joint": 1,
}
JOINTS = [DRIVER, *MIMIC]
CLOSED = 0.7  # 다 닫힌 각 rad
COUPLING = 0.0139  # 플랜지와 그리퍼 사이 어댑터 판의 두께
PAD = (0.03, 0.07, 0.0075)  # 패드의 폭, 길이(툴이 뻗는 방향), 두께
BACK = 0.02  # 패드의 무는 면에서 손가락 바깥 면까지(패드 두께와 그 뒤의 링크). 옆 물체와의 간섭을 볼 때 쓴다
GAINS = (1000.0, 20.0)  # 구동 관절의 강성 N·m/rad, 감쇠 N·m·s/rad
# 원본 URDF의 손가락 링크는 10~30g이라 그리퍼 전체가 0.47kg밖에 안 된다(실물은 1.0kg). 링크가 이렇게 가벼우면
# PhysX에서 패드가 소재를 1mm씩 파고들고 쥐는 힘이 목표의 1/3만 나온다(실측). 실물 총중량에 맞게 다섯 배로 올린다.
HEAVIER = 5.0

# 링크: 이름 -> (질량 kg, 무게중심, 관성 ixx ixy ixz iyy iyz izz, 색)
_LINKS = {
    "outer_knuckle": (0.00853198276973456, (-0.0002, 0.0199435877845359, 0.0292245259211331), (2.89328108496468e-06, 0, 0, 1.86719750325683e-06, -1.21858577871576e-06, 1.21905238907251e-06), "0.79 0.82 0.93 1"),
    "outer_finger": (0.022614240507152, (0.00030115855001899, 0.0373907951953854, -0.0208027427000385), (1.52518312458174e-05, 0, 0, 6.17694243867776e-06, 6.78636130740228e-06, 1.16494917907219e-05), "0.1 0.1 0.1 1"),
    "inner_knuckle": (0.0271177346495152, (0.000123011831763771, 0.0507850843201817, 0.00103968640075166), (2.61910379223783e-05, 0, 0, 2.8270243746167e-06, -5.37200748039765e-07, 2.83695868220296e-05), "0.1 0.1 0.1 1"),
    "inner_finger": (0.0104003125914103, (0.0003, 0.0160078233491243, -0.0136945669206257), (2.71909453810972e-06, 0, 0, 7.69100314106116e-07, 6.74715432769696e-07, 2.30315190420171e-06), "0.1 0.1 0.1 1"),
}
_KNUCKLE = (0.030601, 0.054905)  # 바깥 너클 축의 위치: 중심에서 옆으로, 베이스에서 앞으로
_INNER_KNUCKLE = (0.0127, 0.06142)
_TILT = pi / 2 + 0.725
_OUTER_FINGER = (0, 0.01821998610742, 0.0260018192872234)  # 바깥 너클 -> 바깥 핑거(고정)
_INNER_FINGER = (0, 0.0817554015893473, -0.0282203446692936)  # 바깥 핑거 -> 안쪽 핑거(회전), 여기에 rpy(-0.725, 0, 0)
_PAD = (0, 0.0457554015893473, -0.0272203446692936)  # 안쪽 핑거 -> 패드(고정)


def _text(values):
    return " ".join(f"{v:.10g}" for v in values)


def _body(robot, name, mass, com, inertia, shapes, color):
    """링크 하나. shapes는 (종류, 값, 배율) 목록이고 종류는 "mesh"(파일 이름) 또는 "box"(크기)."""
    link = ET.SubElement(robot, "link", name=name)
    if mass:
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz=_text(com), rpy="0 0 0")
        ET.SubElement(inertial, "mass", value=f"{mass:.10g}")
        ET.SubElement(inertial, "inertia", **dict(zip(("ixx", "ixy", "ixz", "iyy", "iyz", "izz"), (f"{v:.10g}" for v in inertia))))
    for tag in ("visual", "collision"):
        for kind, value, scale in shapes:
            part = ET.SubElement(link, tag)
            ET.SubElement(part, "origin", xyz="0 0 0", rpy="0 0 0")
            geometry = ET.SubElement(part, "geometry")
            if kind == "box":
                ET.SubElement(geometry, "box", size=_text(value))
            else:
                ET.SubElement(geometry, "mesh", filename=str(MESHES / tag / value), scale=_text((scale,) * 3))
            if tag == "visual":
                ET.SubElement(ET.SubElement(part, "material", name=f"{name}_color"), "color", rgba=color)


def _joint(robot, name, kind, parent, child, pose, axis=None, limit=None, mimic=None):
    joint = ET.SubElement(robot, "joint", name=name, type=kind)
    ET.SubElement(joint, "origin", **_origin(pose))
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    if axis:
        ET.SubElement(joint, "axis", xyz=_text(axis))
        ET.SubElement(joint, "limit", lower=str(limit[0]), upper=str(limit[1]), velocity="2.0", effort="1000")
    if mimic:
        ET.SubElement(joint, "mimic", joint=DRIVER, multiplier=str(mimic), offset="0")


def _matrix(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    """URDF의 origin(xyz, rpy) -> 4x4. 회전은 Rz(yaw) Ry(pitch) Rx(roll)."""
    (cr, sr), (cp, sp), (cy, sy) = ((np.cos(a), np.sin(a)) for a in rpy)
    out = np.eye(4)
    out[:3, :3] = ((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr), (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr), (-sp, cp * sr, cp * cr))
    out[:3, 3] = xyz
    return out


def _origin(T):
    """4x4 -> URDF의 origin 속성(xyz, rpy). pitch가 ±90도(짐벌락)여도 같은 회전이 되는 값을 돌려준다."""
    R = T[:3, :3]
    if abs(R[2, 0]) > 1 - 1e-9:  # yaw를 0으로 두면 roll 하나로 정해진다
        rpy = (np.arctan2(-R[2, 0] * R[0, 1], R[1, 1]), -np.sign(R[2, 0]) * pi / 2, 0.0)
    else:
        rpy = (np.arctan2(R[2, 1], R[2, 2]), -np.arcsin(R[2, 0]), np.arctan2(R[1, 0], R[0, 0]))
    return {"xyz": _text(T[:3, 3]), "rpy": _text(rpy)}


def _moving_link(robot, name):
    """name에서 고정 관절을 거슬러 올라가 처음 만나는 '실제로 움직이는 링크'와, 그 링크 좌표계에서 본 name의 자세."""
    pose = np.eye(4)
    while True:
        joint = next((j for j in robot.findall("joint") if j.find("child").get("link") == name), None)
        if joint is None or joint.get("type") != "fixed":
            return name, pose
        origin = joint.find("origin")
        number = lambda key: [float(v) for v in (origin.get(key) if origin is not None and origin.get(key) else "0 0 0").split()]  # noqa: E731
        pose = _matrix(number("xyz"), number("rpy")) @ pose
        name = joint.find("parent").get("link")


def add_to(robot, parent="flange"):
    """URDF의 <robot> 요소에 그리퍼를 단다. parent는 플랜지 링크(좌표계만 있는 링크여도 된다).

    그리퍼의 관절은 parent가 아니라 그것이 붙어 있는 '실제로 움직이는 링크'에 직접 달고, 자세는 여기서 미리 곱해 넣는다.
    고정 관절로 이어 놓고 변환기(merge_fixed_joints)에 합치게 하면, 합친 회전이 pitch 90도일 때 오른쪽 손가락의 방향이 틀어진다
    (변환기가 회전을 오일러 각으로 바꿨다가 되돌리는데 그 자리가 짐벌락이다. CRX에서 오른쪽 패드가 손목 안쪽으로 가 있었다).
    """
    link, flange = _moving_link(robot, parent)
    base = flange @ _matrix((COUPLING, 0, 0), (0, pi / 2, 0))  # 그리퍼의 +Z(뻗는 방향)를 플랜지의 +X에 맞춘다. 벌어지는 방향(Y)은 그대로다
    body = next(item for item in robot.findall("link") if item.get("name") == link)
    for tag in ("visual", "collision"):  # 어댑터 판과 몸통은 그 링크의 모양으로 덧붙인다(질량 0.33kg은 넣지 않았다)
        for mesh, scale, pose in (("robotiq_arg2f_coupling.stl", 0.001, flange @ _matrix((COUPLING / 2, 0, 0), (0, pi / 2, 0))), ("robotiq_arg2f_base_link.stl", 1.0, base)):
            part = ET.SubElement(body, tag)
            ET.SubElement(part, "origin", **_origin(pose))
            ET.SubElement(ET.SubElement(part, "geometry"), "mesh", filename=str(MESHES / tag / mesh), scale=_text((scale,) * 3))
            if tag == "visual":
                ET.SubElement(ET.SubElement(part, "material", name=f"gripper_{mesh[:-4]}_color"), "color", rgba="0.1 0.1 0.1 1")
    for side, sign in (("left", 1), ("right", -1)):
        yaw = 0 if sign > 0 else pi
        for part, (mass, com, inertia, color) in _LINKS.items():
            _body(robot, f"{side}_{part}", mass * HEAVIER, com, [v * HEAVIER for v in inertia], [("mesh", f"robotiq_arg2f_140_{part}.stl", 1.0)], color)
        _body(robot, f"{side}_pad", None, None, None, [("box", PAD, None)], "0.85 0.85 0.85 1")
        knuckle = base @ _matrix((0, -sign * _KNUCKLE[0], _KNUCKLE[1]), (_TILT, 0, yaw))
        if sign > 0:  # 왼쪽 바깥 너클이 구동 관절이다
            _joint(robot, DRIVER, "revolute", link, "left_outer_knuckle", knuckle, (-1, 0, 0), (0, CLOSED))
        else:
            _joint(robot, "right_outer_knuckle_joint", "revolute", link, "right_outer_knuckle", knuckle, (1, 0, 0), (-0.725, 0.725), MIMIC["right_outer_knuckle_joint"])
        _joint(robot, f"{side}_outer_finger_joint", "fixed", f"{side}_outer_knuckle", f"{side}_outer_finger", _matrix(_OUTER_FINGER))
        inner = base @ _matrix((0, -sign * _INNER_KNUCKLE[0], _INNER_KNUCKLE[1]), (_TILT, 0, yaw))
        _joint(robot, f"{side}_inner_knuckle_joint", "revolute", link, f"{side}_inner_knuckle", inner, (1, 0, 0), (-0.8757, 0.8757), MIMIC[f"{side}_inner_knuckle_joint"])
        _joint(robot, f"{side}_inner_finger_joint", "revolute", f"{side}_outer_finger", f"{side}_inner_finger", _matrix(_INNER_FINGER, (-0.725, 0, 0)), (1, 0, 0), (-0.8757, 0.8757), MIMIC[f"{side}_inner_finger_joint"])
        _joint(robot, f"{side}_pad_joint", "fixed", f"{side}_inner_finger", f"{side}_pad", _matrix(_PAD))


# ── 관절각과 벌림 폭 ─────────────────────────────────────────────────────────
def _rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((1, 0, 0, 0), (0, c, -s, 0), (0, s, c, 0), (0, 0, 0, 1.0)))


def _move(xyz):
    out = np.eye(4)
    out[:3, 3] = xyz
    return out


def pad(q):
    """관절각 q에서 왼쪽 패드 중심의 (그리퍼 중심에서 옆으로 떨어진 거리, 그리퍼 베이스에서 앞으로 나간 거리)."""
    knuckle = _move((0, -_KNUCKLE[0], _KNUCKLE[1])) @ _rot_x(_TILT) @ _rot_x(-q)
    inner = knuckle @ _move(_OUTER_FINGER) @ _move(_INNER_FINGER) @ _rot_x(-0.725) @ _rot_x(q)
    y, z = (inner @ _move(_PAD))[1:3, 3]
    return -y, z


_Q = np.linspace(0, CLOSED, 141)
_SIDE, _FORWARD = np.array([pad(q) for q in _Q]).T
_GAP = 2 * (_SIDE - PAD[2] / 2)  # 두 패드의 안쪽 면 사이
OPEN = float(_GAP[0])  # 가장 넓게 벌린 폭(0.128)


def gap(q):
    """관절각 -> 두 패드 사이의 폭."""
    return float(np.interp(q, _Q, _GAP))


def angle(width):
    """벌림 폭 -> 관절각."""
    return float(np.interp(width, _GAP[::-1], _Q[::-1]))


def tip(width):
    """벌림 폭이 width일 때 플랜지에서 패드 끝까지의 거리. 닫힐수록 길어진다(0.235 ~ 0.259)."""
    return COUPLING + float(np.interp(angle(width), _Q, _FORWARD)) + PAD[1] / 2


def lever(width):
    """벌림 폭이 width일 때 d(폭)/d(관절각)의 크기 m/rad. 쥐는 힘 F를 내는 구동 토크는 F x lever다."""
    q = angle(width)
    return abs(gap(min(q + 0.005, CLOSED)) - gap(max(q - 0.005, 0.0))) / (min(q + 0.005, CLOSED) - max(q - 0.005, 0.0))



def couple(stage, robot):
    """robot 프림 아래의 따라 도는 관절들을 PhysX의 mimic 제약으로 묶는다. 에셋을 불러온 뒤, Play 전에 한 번 부른다.

    URDF 변환기는 mimic을 Newton 형식(NewtonMimicAPI)으로만 내보내서, PhysX로 돌리면 패드 관절이 풀려 있다.
    PhysX의 제약은 q + gearing x q_ref + offset = 0 이므로 gearing은 배율의 부호를 뒤집은 값이다.
    제약이 걸린 관절들은 처음부터 이 관계에 맞는 각으로 놓아야 한다. 어긋난 채 시작하면 500Hz에서 그것을 바로잡다가 발산한다(실측).
    """
    from pxr import PhysxSchema, Usd, UsdPhysics

    joints = {prim.GetName(): prim for prim in Usd.PrimRange(robot) if prim.IsA(UsdPhysics.RevoluteJoint) and prim.GetName() in JOINTS}
    assert sorted(joints) == sorted(JOINTS), f"그리퍼 관절이 다르다: {sorted(joints)}"
    axis = lambda name: "rot" + UsdPhysics.RevoluteJoint(joints[name]).GetAxisAttr().Get()  # noqa: E731
    for name, multiplier in MIMIC.items():
        mimic = PhysxSchema.PhysxMimicJointAPI.Apply(joints[name], axis(name))
        mimic.GetReferenceJointRel().SetTargets([joints[DRIVER].GetPath()])
        mimic.GetReferenceJointAxisAttr().Set(axis(DRIVER))
        mimic.GetGearingAttr().Set(float(-multiplier))
        mimic.GetOffsetAttr().Set(0.0)
