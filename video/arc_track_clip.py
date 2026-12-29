"""아크 중 추적 클립: film/track의 네 숏에 센서가 본 영상(logs/track)을 얹고 자막을 넣는다.

먼저 찍는다: ~/isaacsim62_env/bin/python sim.py --headless --film track --no-fire   (film/track/<숏>.mp4와 logs/track/<시각>.png가 같은 실행에서 나와야 맞는다)
실행: ~/isaacsim62_env/bin/python video/arc_track_clip.py [결과.mp4]     (기본: video/out/arc-track.mp4. 30초)
"""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "video/out/arc-track.mp4"
FONTS = Path.home() / ".local/share/fonts/robossam-deck"
BOLD, REGULAR = str(FONTS / "Pretendard-Bold.otf"), str(FONTS / "Pretendard-Regular.otf")
W, H, FPS = 1920, 1080, 30
T0 = {"approach": 1.0, "arc_start": 10.0, "weave": 30.0, "finish": 61.0}  # film.py의 숏이 시작하는 시뮬레이션 시각
TAG = "용접 셀 AI  |  아크 속에서 읽는 용접선"
# (숏, 시뮬레이션 시각 a~b, 배속, 센서 그림을 둘 쪽, 큰 자막, 작은 자막)
SEGMENTS = [
    ("approach", 1.0, 5.6, 2, "R", "이번에는 미리 훑지 않고 바로 용접합니다", "센서가 앞을 보도록 이음매 끝에서 거꾸로 갑니다"),
    ("approach", 5.6, 9.5, 1, "R", "아크를 켜기 전에 첫 28 mm를 잽니다", "레이저 줄무늬가 꺾인 자리가 두 판이 만나는 구석입니다"),
    ("arc_start", 10.0, 16.0, 1, "R", "아크가 켜지면 센서에는 이렇게 보입니다", "아크 빛, 스패터, 흄 · 실제 아크가 아니라 합성한 잡음입니다"),
    ("arc_start", 16.0, 21.0, 2, "R", "신경망이 그 속에서 줄무늬만 가려냅니다", "읽은 줄무늬로 토치 앞 30 mm의 단면을 1 mm마다 잽니다"),
    ("weave", 30.0, 36.5, 2, "L", "앞쪽 가접도 센서가 먼저 봅니다", "줄무늬의 꺾인 자리가 뭉툭해지면 가접입니다"),
    ("weave", 36.5, 46.0, 2, "L", "7초 뒤 그 자리에서 토치를 올려 넘어갑니다", "정책이 1초에 열 번, 그때까지 잰 것만 보고 보정합니다"),
    ("finish", 61.0, 71.0, 2, "L", "토치 끝과 실제 이음매의 차이는 0.07 mm입니다", "미리 훑고 용접했을 때(0.06 mm)와 같은 수준입니다"),
    ("finish", 71.0, 77.0, 2, "L", "이 정도 잡음에서는 신경망 없이도 결과가 같았습니다", "잡음을 세 배로 올려야 차이가 납니다 · 잡음의 세기는 가정입니다"),
]
PANEL = (576, 432)  # 센서 그림(768 x 576)을 줄인 크기
PY = 150


def label(draw, text, font, center=None, left=None, top=0, pad=(18, 10), fill=(12, 14, 18, 200)):
    """어두운 상자 위의 흰 글자. center(가운데 x)나 left(왼쪽 x) 중 하나를 준다."""
    box = draw.textbbox((0, 0), text, font=font)
    wide, tall = box[2] - box[0], box[3] - box[1]
    x = center - wide / 2 if center is not None else left
    draw.rectangle((x - pad[0], top - pad[1], x + wide + pad[0], top + tall + pad[1]), fill=fill)
    draw.text((x - box[0], top - box[1]), text, font=font, fill=(255, 255, 255, 255))


def overlay(main, sub, speed, px):
    """구간 내내 바뀌지 않는 글자들(RGBA)."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    small, big, mid = ImageFont.truetype(REGULAR, 28), ImageFont.truetype(BOLD, 46), ImageFont.truetype(REGULAR, 32)
    label(draw, TAG, small, left=46, top=38)
    speed = "실제 속도" if speed == 1 else f"{speed}배속"
    label(draw, speed, small, left=W - 46 - draw.textlength(speed, font=small), top=38)
    label(draw, main, big, center=W / 2, top=H - 172, pad=(22, 16))
    label(draw, sub, mid, center=W / 2, top=H - 92, pad=(16, 10))
    if px is not None:
        PX = px
        head = ImageFont.truetype(REGULAR, 24)
        draw.rectangle((PX - 6, PY - 46, PX + PANEL[0] + 6, PY + PANEL[1] + 6), fill=(12, 14, 18, 215))
        draw.text((PX + 8, PY - 38), "센서가 본 영상", font=head, fill=(255, 255, 255, 255))
        draw.text((PX + PANEL[0] / 2 + 8, PY - 38), "신경망이 가려낸 줄무늬", font=head, fill=(140, 255, 160, 255))
    return np.asarray(layer).astype(np.float32)


stamps = sorted(int(p.stem) for p in (ROOT / "logs/track").glob("*.png"))
encoder = subprocess.Popen(
    ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
     "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT)],
    stdin=subprocess.PIPE,
)
total, videos = 0, {}
for shot, a, b, speed, side, main, sub in SEGMENTS:
    if shot not in videos:
        # 이 환경의 cv2에는 동영상 디코더가 없어 ffmpeg로 읽는다. [읽는 파이프, 다음에 읽을 프레임 번호, 마지막으로 읽은 프레임]
        reader = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(ROOT / f"film/track/{shot}.mp4"), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
        videos[shot] = [reader, 0, None]
    video = videos[shot]
    px = (W - PANEL[0] - 28 if side == "R" else 28) if any(a * 100 - 30 <= s <= b * 100 for s in stamps) else None
    text = overlay(main, sub, speed, px)
    alpha, color = text[..., 3:] / 255, text[..., 2::-1]
    for k in range(round((b - a) * FPS / speed)):
        now = a + k * speed / FPS
        while video[1] <= round((now - T0[shot]) * FPS):  # 차례로 읽어 나간다(건너뛰어 찾으면 느리고 어긋난다)
            raw = video[0].stdout.read(W * H * 3)
            video[1], video[2] = video[1] + 1, np.frombuffer(raw, np.uint8).reshape(H, W, 3) if len(raw) == W * H * 3 else video[2]
        frame = (video[2] * (1 - alpha) + color * alpha).astype(np.uint8)
        seen = [s for s in stamps if now * 100 - 30 <= s <= now * 100]  # 0.3초 안에 찍힌 가장 새 그림
        if px is not None and seen:
            frame[PY : PY + PANEL[1], px : px + PANEL[0]] = cv2.resize(cv2.imread(str(ROOT / f"logs/track/{seen[-1]:06d}.png")), PANEL, interpolation=cv2.INTER_AREA)
        encoder.stdin.write(frame.tobytes())
        total += 1
encoder.stdin.close()
encoder.wait()
for reader, _, _ in videos.values():  # 끝까지 읽지 않은 숏
    reader.kill()
print(f"{OUT}: {total / FPS:.1f}초, {total}프레임")
