"""비드 외관 이상 탐지: 정상 비드의 겉모습만 모아 두고, 그와 다르게 생긴 자리를 가려낸다.

    토치 카메라의 깊이 영상 -> 용접선 하나를 따라 편 높이 지도(strip)
    -> 용접선의 1mm마다, 그 자리의 단면(구석에서 12mm까지의 높이 12칸)을 정상 비드에서 모아 둔 단면들(bank)과 견준다
    -> 가장 가까운 정상 단면과 다른 정도가 그 자리의 점수다(scores). 점수가 한계(limit)를 넘는 구간이 "정상과 다른" 자리다
    -> 한계는 학습에 쓰지 않고 떼어 둔 정상 표본에서 정한다(fit)

불량 표본은 학습에 쓰지 않는다. 어떤 불량이 나올지 미리 몰라도 정상과 다르면 걸린다. 그 대신 "왜" 다른지는 말해 주지 않는다.
높이 지도를 쓰는 까닭: 깊이는 조명과 비드의 색(달아오른 정도)에 좌우되지 않는다.

구조는 PatchCore(Roth 외, CVPR 2022)를 따랐다: 정상 특징의 기억 은행과 최근접 거리. 다만 특징은 사전학습 신경망이 아니라 높이 단면 그대로다.
논문대로 ImageNet ResNet18의 특징을 썼을 때는 갈리지 않았다(2026-12-07, 표본 120장으로 실측). 정상 대비 점수가, 뿌리 패스만 놓인 비드에서
신경망 특징 1.0~1.1배, 신경망 특징에 자리 정보를 더해 2.2배, 높이 단면 9~15배였다. 작은 비드가 "정상 비드의 바깥쪽 일부"와 닮아 보이는 탓으로 본다:
이웃 무늬만 보는 특징은 그 둘을 못 가르고, 구석에서부터 잰 단면은 가른다. 색 영상(비드 표면의 무늬, 기공, 스패터)을 본다면 신경망 특징이 다시 쓸모 있을 것이다.

만드는 법: sim.py --beads 60 으로 표본을 모으고(cell_weld.sample_beads), ~/isaacsim62_env/bin/python bead.py 로 BANK를 만든다.
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "models/bead-check"
BANK, SAMPLES = HERE / "bank-v1.npz", HERE / "strips.npz"
CELL = 0.001  # 높이 지도의 격자 m. 카메라의 화소 하나가 0.6mm라서 칸마다 점이 두세 개 든다
WIDE, TALL = 0.012, 0.008  # 구석에서 베이스 쪽으로 보는 폭, 높이를 자르는 값 m(위빙 패스까지 덮은 비드의 다리가 6mm)
MARGIN = 1.2  # 한계 = 떼어 둔 정상 표본에서 나온 가장 큰 점수의 이만큼
HOLES = 0.3  # 점이 없어 메운 칸이 이보다 많으면 그 지도로는 판정하지 않는다. 보호 유리가 교체 알림(오염 0.8)까지 더러워져도 0.17이었다(실측)


def strip(xyz, start, end, lean):
    """점군(N x 3, 월드)에서 용접선 하나를 따라 편 높이 지도와, 점이 없어 메운 칸의 비율.

    행은 시작점에서 용접선을 따라 간 거리, 열은 구석에서 베이스 쪽으로 나온 거리(둘 다 CELL 간격),
    값은 베이스 윗면(시작점의 높이)에서 솟은 높이(m, 0~TALL)다. 점이 없는 칸은 가장 가까운 칸의 값으로 메운다.
    """
    from scipy.ndimage import distance_transform_edt
    from scipy.stats import binned_statistic_2d

    long = float(np.linalg.norm(end - start))
    off = xyz - start
    high = off[:, 2]
    low = (high > -0.003) & (high < TALL + 0.004)  # 베이스 윗면에서 비드 높이까지. 리브의 윗변은 뺀다
    grid = binned_statistic_2d(off[low] @ (end - start) / long, -(off[low] @ lean), high[low], "median", (round(long / CELL), round(WIDE / CELL)), ((0, long), (0, WIDE))).statistic
    empty = np.isnan(grid)
    if empty.all():
        return np.zeros(grid.shape, np.float32), 1.0
    filled = grid[tuple(distance_transform_edt(empty, return_distances=False, return_indices=True))]
    return np.clip(filled, 0, TALL).astype(np.float32), float(empty.mean())


def scores(bank, strips):
    """높이 지도들(... x 행 x 열)의 용접선 위치마다 점수(... x 행): 그 자리의 단면이 정상 단면(bank, mm) 가운데 가장 가까운 것과 다른 정도(칸당 RMS, mm)."""
    from scipy.spatial.distance import cdist

    strips = np.asarray(strips)
    cuts = strips.reshape(-1, strips.shape[-1]) * 1000
    return (cdist(cuts, bank).min(axis=1) / np.sqrt(cuts.shape[1])).reshape(strips.shape[:-1])


class Bank:
    def __init__(self, path=BANK):
        data = np.load(path)
        self.bank, self.limit = data["bank"], float(data["limit"])

    def odd(self, strips):
        """높이 지도들(N x 행 x 열)의 용접선 위치마다(1mm 간격), 겉모습이 정상 비드와 다른가(N x 행, 참/거짓). 줄마다 평균을 내면 다른 구간의 비율이다."""
        return scores(self.bank, strips) > self.limit


def picture(strips, odd):
    """사람이 볼 그림(BGR): 용접선마다 높이 지도를 색으로 칠하고, 그 아래에 정상과 다른 구간(Bank.odd)을 빨간 띠로 긋는다. 왼쪽이 용접선의 시작점, 위가 구석이다."""
    import cv2

    rows = []
    for high, flags in zip(strips, odd):
        look = cv2.resize(cv2.applyColorMap(np.uint8(high.T / TALL * 255), cv2.COLORMAP_VIRIDIS), None, fx=16, fy=16, interpolation=cv2.INTER_NEAREST)
        band = np.where(np.repeat(flags, 16)[None, :, None], np.uint8((40, 40, 230)), np.uint8((70, 70, 70)))
        rows += [look, np.repeat(band, 24, axis=0), np.zeros((24, look.shape[1], 3), np.uint8)]
    return np.vstack(rows[:-1])


def fit(strips, out=BANK, hold=4):
    """정상 비드의 높이 지도들(촬영 M장 x 용접선 둘 x 행 x 열)로 모델 파일(out)을 만든다. 돌려주는 것은 떼어 둔 촬영의 번호들.

    hold장에 한 장은 떼어 두고, 나머지의 단면을 전부 모아 둔다. 한계는 떼어 둔 정상 표본의 가장 큰 점수에 MARGIN을 곱한 값이다.
    """
    held = np.arange(len(strips)) % hold == 0
    bank = strips[~held].reshape(-1, strips.shape[-1]) * 1000
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, bank=bank.astype(np.float32), limit=MARGIN * scores(bank, strips[held]).max())
    return np.flatnonzero(held)


if __name__ == "__main__":
    # 모아 둔 표본(SAMPLES)의 정상 비드로 BANK를 만들고, 학습에 쓰지 않은 표본이 어떻게 판정되는지 종류별로 찍는다
    data = np.load(SAMPLES)
    strips, kinds = data["strips"], data["kinds"]
    normal = np.flatnonzero((kinds == "정상").all(axis=1))
    held = normal[fit(strips[normal])]
    looks = Bank()
    print(f"BANK를 만들었다: {BANK} (정상 촬영 {len(normal)}장 중 {len(held)}장은 떼어 둠, 단면 {len(looks.bank)}개, 한계 {looks.limit:.2f}mm)")
    test = np.setdiff1d(np.arange(len(strips)), np.setdiff1d(normal, held))
    odd, far = looks.odd(strips[test]).mean(axis=2), np.median(scores(looks.bank, strips[test]), axis=2)
    for kind in dict.fromkeys(kinds.ravel()):
        mine = kinds[test] == kind
        print(f"  {kind:6s} 용접선 {mine.sum():3d}개: 정상과 다른 구간 {odd[mine].min():4.0%} ~ {odd[mine].max():4.0%}, 점수의 중앙값 {far[mine].min():.2f} ~ {far[mine].max():.2f}mm")
