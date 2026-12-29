"""파지 예측 서버: 점군을 받아 Robotiq 2F-140의 6자유도 파지 후보를 돌려준다(NVIDIA GraspGenX).

시뮬레이션(Isaac Sim 파이썬)과 GraspGenX(PyTorch 2.x, 자체 가상환경)는 한 프로세스에 같이 올릴 수 없어서 따로 띄운다.
Isaac Sim 쪽에 패키지를 더 깔지 않으려고 표준 라이브러리(multiprocessing.connection)로만 주고받는다.

  켜기:   ~/graspgen/GraspGenX/.venv/bin/python grasp_server.py        (모델을 올리는 데 약 5초, GPU 메모리 약 1GB)
  시험:   python3 grasp_server.py --ask models/bracket/base.stl         (켜 둔 서버에 메시 하나를 물어본다)

주고받는 것(전부 little-endian float32, 길이 m):
  요청: JSON 머리말 {"count": 뽑을 후보 수, "top": 돌려받을 수} + 점군 N x 3
  응답: JSON 머리말 {"count": M} + 파지 M x 4 x 4 + 점수 M (0~1, 높은 순)
파지 자세는 점군과 같은 좌표계에서 본 그리퍼 베이스의 자세다: +Z가 접근 방향, +X가 손가락이 닫히는 방향.
받아 온 저장소(~/graspgen/GraspGenX)의 코드는 임포트만 한다. 이 파일은 그 밖에 둔다.
"""

import json
import sys
from multiprocessing.connection import Client, Listener

import numpy as np

ADDRESS = ("127.0.0.1", 8771)  # 이 컴퓨터 안에서만 받는다
KEY = b"fanuc-factory-grasp"  # 같은 컴퓨터의 다른 프로그램이 실수로 붙지 않게 하는 표식(비밀이 아니다)
GRIPPER = "robotiq_2f_140"


def ask(points, count=200, top=100, timeout=10.0):
    """켜 둔 서버에 점군(N x 3, m)을 보내고 (파지 M x 4 x 4, 점수 M)을 받는다. 서버가 없거나 답이 없으면 예외."""
    with Client(ADDRESS, authkey=KEY) as conn:
        conn.send_bytes(json.dumps({"count": count, "top": top}).encode())
        conn.send_bytes(np.ascontiguousarray(points, "<f4").tobytes())
        if not conn.poll(timeout):
            raise TimeoutError(f"파지 서버가 {timeout:.0f}초 안에 답하지 않았다")
        found = json.loads(conn.recv_bytes())["count"]
        grasps = np.frombuffer(conn.recv_bytes(), "<f4").reshape(found, 4, 4)
        scores = np.frombuffer(conn.recv_bytes(), "<f4")
    return grasps.astype(float), scores.astype(float)


def serve():
    import torch
    from graspgenx import get_checkpoints_version_dir, get_gripper_descriptions_root
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.utils.checkpoint_io import load_model_cfg

    root = get_checkpoints_version_dir()
    sampler = GraspGenXSampler(load_model_cfg(str(root / "gen"), str(root / "dis"), None, None), GRIPPER, assets_dir=f"{get_gripper_descriptions_root()}/assets")
    warm = np.random.default_rng(0).normal(scale=0.03, size=(2000, 3)).astype(np.float32)
    GraspGenXSampler.run_inference(warm, sampler, num_grasps=50, topk_num_grasps=10, remove_outliers=False)  # 첫 호출은 2초 넘게 걸린다. 미리 한 번 돌려 둔다
    print(f"[GRASP] READY {GRIPPER} {ADDRESS[0]}:{ADDRESS[1]} GPU {torch.cuda.get_device_name(0)}", flush=True)
    with Listener(ADDRESS, authkey=KEY) as listener:
        while True:
            try:
                with listener.accept() as conn:
                    head = json.loads(conn.recv_bytes())
                    points = np.frombuffer(conn.recv_bytes(), "<f4").reshape(-1, 3)
                    center = points.mean(axis=0)  # 모델은 물체 중심 좌표에서 푼다. 답은 받은 좌표계로 되돌려 준다
                    grasps, scores = GraspGenXSampler.run_inference(points - center, sampler, grasp_threshold=-1.0, num_grasps=int(head["count"]), topk_num_grasps=int(head["top"]), remove_outliers=False)
                    grasps, scores = grasps.cpu().numpy().astype("<f4"), scores.cpu().numpy().astype("<f4")
                    if len(grasps):
                        order = np.argsort(-scores)
                        grasps, scores = grasps[order], scores[order]
                        grasps[:, :3, 3] += center
                        grasps[:, 3] = (0, 0, 0, 1)
                    conn.send_bytes(json.dumps({"count": len(grasps)}).encode())
                    conn.send_bytes(grasps.tobytes())
                    conn.send_bytes(scores.tobytes())
            except Exception as error:  # 요청 하나가 잘못돼도 서버는 계속 받는다
                print(f"[GRASP] 요청 실패: {type(error).__name__}: {error}", flush=True)


if __name__ == "__main__":
    if "--ask" in sys.argv:
        import trimesh

        mesh = trimesh.load(sys.argv[sys.argv.index("--ask") + 1])
        mesh.apply_scale(0.001)
        cloud = trimesh.sample.sample_surface(mesh, 3000, seed=0)[0]
        grasps, scores = ask(cloud)
        assert len(grasps) and np.allclose(np.linalg.det(grasps[:, :3, :3]), 1, atol=1e-3), "파지 자세가 회전 행렬이 아니다"
        print(f"파지 {len(grasps)}개, 점수 {scores.min():.2f}~{scores.max():.2f}, 가장 좋은 것의 접근 방향 {np.round(grasps[0, :3, 2], 2)}")
    else:
        serve()
