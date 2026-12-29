"""조작반 화면과 표지 그림을 그린다(직접 그린 것이고 실제 제품의 화면이 아니다). 실행: python3 models/cnc/draw.py"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
FONTS = "/usr/share/fonts/truetype/dejavu/"
MONO, BOLD = FONTS + "DejaVuSansMono-Bold.ttf", FONTS + "DejaVuSans-Bold.ttf"


def font(path, size):
    return ImageFont.truetype(path, size)


def screen():
    """컨트롤러 화면: 프로그램, 좌표, 주축 회전수."""
    im = Image.new("RGB", (1024, 768), (5, 14, 24))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1024, 56), fill=(14, 44, 74))
    d.text((20, 12), "MEM   O0417   N0120", font=font(MONO, 30), fill=(220, 235, 245))
    d.rectangle((860, 10, 1004, 46), fill=(20, 150, 60))
    d.text((893, 12), "RUN", font=font(MONO, 28), fill=(255, 255, 255))
    lines = ["N0090 T04 M06", "N0100 G54 G90 S8000 M03", "N0110 G43 H04 Z50. M08", "N0120 G01 X-34. Y-40. F1200", "N0130 X34.", "N0140 Y-30.", "N0150 X-34.", "N0160 Y-20."]
    for k, text in enumerate(lines):
        y = 84 + 46 * k
        if k == 3:
            d.rectangle((16, y - 4, 560, y + 38), fill=(20, 80, 130))
        d.text((24, y), text, font=font(MONO, 28), fill=(235, 240, 245) if k == 3 else (120, 150, 170))
    d.text((610, 80), "ABSOLUTE", font=font(MONO, 26), fill=(110, 170, 200))
    for k, (axis, value) in enumerate((("X", " -12.480"), ("Y", " -40.000"), ("Z", "  43.000"))):
        d.text((610, 124 + 96 * k), axis, font=font(MONO, 76), fill=(90, 220, 240))
        d.text((690, 130 + 96 * k), value, font=font(MONO, 68), fill=(240, 250, 255))
    d.line((16, 470, 1008, 470), fill=(30, 70, 100), width=2)
    for k, (label, value) in enumerate((("S", "8000 rpm"), ("F", "1200 mm/min"), ("T", "04"), ("LOAD", "38 %"))):
        d.text((24 + 250 * k, 494), label, font=font(MONO, 26), fill=(110, 170, 200))
        d.text((24 + 250 * k, 530), value, font=font(MONO, 34), fill=(240, 250, 255))
    d.rectangle((24, 600, 1000, 624), outline=(40, 90, 120), width=2)
    d.rectangle((26, 602, 26 + int(974 * 0.38), 622), fill=(40, 190, 110))
    for k, label in enumerate(("PROG", "POS", "OFFSET", "GRAPH", "ALARM")):
        d.rectangle((16 + 202 * k, 684, 206 + 202 * k, 752), fill=(18, 52, 84), outline=(60, 110, 150), width=2)
        d.text((111 + 202 * k, 718), label, font=font(MONO, 28), fill=(215, 230, 240), anchor="mm")
    im.save(HERE / "screen.png")


def keys():
    """자판: 글자·숫자 키와 기능 키."""
    im = Image.new("RGB", (1024, 740), (16, 17, 19))
    d = ImageDraw.Draw(im)
    rows = ["O N G P 7 8 9", "X Y Z Q 4 5 6", "I J K R 1 2 3", "M S T L - 0 .", "F H D B / EOB ="]
    for r, row in enumerate(rows):
        for c, key in enumerate(row.split()):
            x, y = 28 + 100 * c, 28 + 100 * r
            d.rounded_rectangle((x, y, x + 84, y + 84), 10, fill=(196, 198, 200) if c < 4 else (232, 233, 234), outline=(60, 60, 62), width=3)
            d.text((x + 42, y + 42), key, font=font(BOLD, 34 if len(key) == 1 else 24), fill=(20, 20, 22), anchor="mm")
    for k, (label, color) in enumerate((("RESET", (200, 50, 45)), ("HELP", (90, 96, 104)), ("SHIFT", (90, 96, 104)), ("INPUT", (60, 110, 180)), ("DELETE", (90, 96, 104)))):
        y = 28 + 100 * k
        d.rounded_rectangle((748, y, 996, y + 84), 10, fill=color, outline=(40, 40, 42), width=3)
        d.text((872, y + 42), label, font=font(BOLD, 30), fill=(245, 245, 245), anchor="mm")
    for k, label in enumerate(("EDIT", "MEM", "MDI", "JOG", "HANDLE", "ZRN")):
        x = 28 + 163 * k
        d.rounded_rectangle((x, 560, x + 147, 706), 12, fill=(52, 56, 62), outline=(110, 114, 120), width=3)
        d.ellipse((x + 62, 578, x + 86, 602), fill=(60, 220, 110) if label == "MEM" else (40, 60, 46))
        d.text((x + 73, 660), label, font=font(BOLD, 28), fill=(235, 235, 235), anchor="mm")
    im.save(HERE / "keys.png")


def legend():
    """콘솔 윗면의 인쇄(0.40 x 0.28 m). 버튼과 노브 자리에 맞춘 글자와 눈금."""
    W, H, scale = 1200, 840, 3000  # px/m
    im = Image.new("RGB", (W, H), (22, 23, 25))
    d = ImageDraw.Draw(im)
    at = lambda dx, dy: (W / 2 + dx * scale, H / 2 - dy * scale)  # 콘솔 중심에서의 거리(m) -> 화소  # noqa: E731
    d.rounded_rectangle((12, 12, W - 12, H - 12), 24, outline=(90, 92, 96), width=3)
    for dx, text, color in ((0.0, "CYCLE START", (70, 220, 110)), (-0.12, "HANDLE", (225, 225, 225))):
        x, y = at(dx, -0.08)
        d.text((x, y - 128), text, font=font(BOLD, 32), fill=color, anchor="mm")
    x, y = at(0.12, -0.08)
    d.ellipse((x - 156, y - 156, x + 156, y + 156), fill=(240, 196, 20))
    d.text((x, y - 124), "EMERGENCY", font=font(BOLD, 22), fill=(20, 20, 20), anchor="mm")
    d.text((x, y + 126), "STOP", font=font(BOLD, 22), fill=(20, 20, 20), anchor="mm")
    for dx, text, marks in ((-0.12, "MODE", ("EDIT", "MEM", "MDI", "JOG")), (0.0, "FEED %", ("0", "50", "100", "150")), (0.12, "SPINDLE %", ("50", "80", "100", "120"))):
        x, y = at(dx, 0.06)
        d.text((x, y + 118), text, font=font(BOLD, 28), fill=(225, 225, 225), anchor="mm")
        d.arc((x - 86, y - 86, x + 86, y + 86), 200, 340, fill=(225, 225, 225), width=4)
        for k, mark in enumerate(marks):
            angle = __import__("math").radians(205 + 43.3 * k)
            mx, my = x + 116 * __import__("math").cos(angle), y + 116 * __import__("math").sin(angle)
            d.text((mx, my), mark, font=font(BOLD, 20), fill=(190, 190, 190), anchor="mm")
    im.save(HERE / "legend.png")


def plate():
    """기계 명판."""
    im = Image.new("RGB", (1200, 300), (12, 46, 92))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 250, 1200, 300), fill=(235, 236, 238))
    d.text((50, 122), "VMC 5700", font=font(BOLD, 128), fill=(245, 246, 248), anchor="lm")
    d.text((1140, 118), "VERTICAL\nMACHINING\nCENTER", font=font(BOLD, 36), fill=(170, 195, 225), anchor="rm", align="right")
    im.save(HERE / "plate.png")


def warn():
    """경고 표지."""
    im = Image.new("RGB", (400, 400), (245, 200, 20))
    d = ImageDraw.Draw(im)
    d.rectangle((6, 6, 394, 394), outline=(15, 15, 15), width=10)
    d.polygon(((200, 50), (350, 300), (50, 300)), fill=(15, 15, 15))
    d.polygon(((200, 96), (312, 280), (88, 280)), fill=(245, 200, 20))
    d.text((200, 210), "!", font=font(BOLD, 150), fill=(15, 15, 15), anchor="mm")
    d.text((200, 345), "MOVING PARTS", font=font(BOLD, 36), fill=(15, 15, 15), anchor="mm")
    im.save(HERE / "warn.png")


if __name__ == "__main__":
    for draw in (screen, keys, legend, plate, warn):
        draw()
