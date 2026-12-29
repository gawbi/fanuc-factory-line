"""kinematics.py 검증 (Isaac Sim 없이): python3 test_kinematics.py"""

from pathlib import Path

import numpy as np

from kinematics import Chain, frame, interpolate, pose, rot, rotvec

URDF = Path(__file__).parent / "fanuc_robots_urdf"
CRX20 = URDF / "crx/crx20ia_l/crx20ia_l.urdf"
rng = np.random.default_rng(0)


def test_rotvec_round_trip():
    for _ in range(200):
        v = rng.normal(size=3)
        v *= rng.uniform(0, np.pi) / np.linalg.norm(v)
        assert np.allclose(rotvec(rot(v / np.linalg.norm(v), np.linalg.norm(v))), v, atol=1e-7)
    for axis in np.eye(3):  # 정확히 180도
        assert np.allclose(np.abs(rotvec(rot(axis, np.pi))), np.pi * axis, atol=1e-6)


def test_fk_at_zero_matches_urdf():
    # CRX-20iA/L: 관절 원점을 그대로 더하면 플랜지는 (0.54+0.16, -0.15, 0.245+0.71)
    chain = Chain(CRX20, "base_link", "flange")
    assert chain.names == ["J1", "J2", "J3", "J4", "J5", "J6"]
    assert np.allclose(chain.fk(np.zeros(6))[:3, 3], (0.70, -0.15, 0.955))
    assert np.allclose(chain.fk(np.zeros(6))[:3, :3], np.eye(3))


def test_jacobian_matches_finite_difference():
    for urdf, base, tip in ((CRX20, "base_link", "flange"), (URDF / "m10/m10_12_14d/m10_12_14d.urdf", "base_link", "flange")):
        chain = Chain(urdf, base, tip, tool=pose((0.14, 0, 0)))
        q = rng.uniform(-1, 1, chain.n)
        t, jac = chain.fk(q, jacobian=True)
        for i in range(chain.n):
            dq = np.zeros(chain.n)
            dq[i] = 1e-6
            t2 = chain.fk(q + dq)
            assert np.allclose((t2[:3, 3] - t[:3, 3]) / 1e-6, jac[:3, i], atol=1e-5)
            assert np.allclose(rotvec(t2[:3, :3] @ t[:3, :3].T) / 1e-6, jac[3:, i], atol=1e-5)


def test_ik_recovers_reachable_poses():
    chain = Chain(CRX20, "base_link", "flange", tool=pose((0.14, 0, 0)))
    solved = 0
    for _ in range(100):
        q = rng.uniform(-1.2, 1.2, 6)
        target = chain.fk(q)
        found = chain.ik(target, q + rng.normal(scale=0.2, size=6))
        if found is not None:
            solved += 1
            assert np.allclose(chain.fk(found)[:3, 3], target[:3, 3], atol=3e-4)
    assert solved >= 95, solved


def test_ik_refuses_out_of_reach():
    chain = Chain(CRX20, "base_link", "flange")
    assert chain.ik(pose((3.0, 0, 0.5)), np.zeros(6)) is None


def test_line_is_straight_and_keeps_orientation():
    chain = Chain(CRX20, "base_link", "flange", tool=pose((0.14, 0, 0)))
    down = frame((0, 0, -1), (0, 1, 0), (0.7, 0.2, 0.5))  # 툴이 아래를 본다
    start = chain.ik(down, np.array((0.3, 0.5, 0.3, 0.0, -1.0, 0.0)))
    assert start is not None
    goal = down.copy()
    goal[:3, 3] = (0.7, -0.3, 0.2)
    path = chain.line(start, goal)
    assert path is not None and np.allclose(chain.fk(path[-1]), goal, atol=3e-3)
    for q in path:
        t = chain.fk(q)
        offset = t[:3, 3] - down[:3, 3]
        along = (goal[:3, 3] - down[:3, 3]) / np.linalg.norm(goal[:3, 3] - down[:3, 3])
        assert np.linalg.norm(offset - np.dot(offset, along) * along) < 1e-3  # 직선에서 1mm 안
        assert np.allclose(t[:3, 0], (0, 0, -1), atol=3e-3)  # 계속 아래를 본다
    assert chain.line(start, pose((3.0, 0, 0.5), down[:3, :3])) is None  # 닿지 않는 곳


def test_interpolate_endpoints():
    a, b = frame((0, 0, -1), (0, 1, 0), (0, 0, 0)), frame((0, 1, 0), (1, 0, 0), (1, 2, 3))
    assert np.allclose(interpolate(a, b, 0), a) and np.allclose(interpolate(a, b, 1), b)


def test_opti3_chain_with_tilted_axis():
    opti3 = Path.home() / "indy-ros2/indy_description/urdf_files/opti3.urdf"
    if not opti3.exists():
        return
    chain = Chain(opti3, "link0", "tcp")
    assert chain.n == 6 and abs(np.linalg.norm(chain.axes[5]) - 1) < 1e-12
    q = rng.uniform(-1, 1, 6)
    assert chain.ik(chain.fk(q), q + 0.1) is not None


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("통과:", name)
