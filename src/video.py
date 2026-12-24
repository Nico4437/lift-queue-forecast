"""Render the demo videos: heatmap of the queue on top, count and forecast below.

    python src/video.py            # from 10 minutes to 2 hours ahead
"""
import pathlib, subprocess
import cv2
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from forecast import P
import heads

DAY = "2025-02-22"
FRAMES = pathlib.Path("data/demo_day")
HORIZONS = {10: "10 minutes", 30: "30 minutes", 60: "1 hour", 90: "1 h 30", 120: "2 hours"}
W, H, PHOTO = 1280, 720, 470                    # video size, height of the photo
CROP = (130, 330, 1040, 382)                    # x, y, w, h in the 1280x720 frame
FPS, HOLD, FADE = 30, 10, 5                     # frames per webcam image, of which FADE blend into the next
INK, SOFT, GRID, BLUE = (25, 25, 25), (105, 105, 105), (228, 228, 228), (37, 125, 224)
X0, X1, Y0, Y1 = 400, 1240, 512, 680            # chart area
TOP = 260                                       # people at the top of the chart


def font(size, weight="Regular"):
    for f in (f"/usr/share/fonts/opentype/inter/Inter-{weight}.otf",
              f"{matplotlib.get_data_path()}/fonts/ttf/DejaVuSans{'' if weight == 'Regular' else '-Bold'}.ttf"):
        if pathlib.Path(f).exists():
            return ImageFont.truetype(f, size)


BIG, MID, TXT = font(46, "SemiBold"), font(26, "SemiBold"), font(17)


def glow(rgb, heat, strength=0.9):
    """Lay the head heatmap over the image, from violet (few heads) to yellow (many)."""
    h, w = rgb.shape[:2]
    heat = cv2.GaussianBlur(cv2.resize(heat.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), w / 140)
    level = np.clip(heat / 0.030, 0, 1)
    color = cv2.applyColorMap((level * 255).astype(np.uint8), cv2.COLORMAP_PLASMA)[..., ::-1]
    alpha = (strength * np.clip(level * 3.2, 0, 1) ** 0.8)[..., None]
    grey = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    base = 0.72 * (0.45 * rgb + 0.55 * grey)
    return (base * (1 - 0.75 * alpha) + color * 0.75 * alpha + 0.18 * color * alpha).clip(0, 255).astype(np.uint8)


def detect(net, bgr):
    frame = cv2.resize(bgr, (1280, 720))
    full = np.zeros((720 * 2 // 4, 1280 * 2 // 4), np.float32)          # heatmap cells are 2 px of the frame
    full[200:360, 170:530] = heads.heatmap(net, heads.view(frame)) * heads.IN_QUEUE
    x, y, w, h = CROP
    crop = cv2.resize(frame[y:y + h, x:x + w], (W, PHOTO), interpolation=cv2.INTER_CUBIC)[..., ::-1]
    return glow(crop, full[y // 2:(y + h) // 2, x // 2:(x + w) // 2])


def clock(m):
    return f"{int(m) // 60}:{int(m) % 60:02d}"


def curve(img, pts, color, width):
    if len(pts) > 1:
        cv2.polylines(img, [np.int32(np.array(pts) * 16)], False, color, width, cv2.LINE_AA, 4)


def panel(i, minutes, people, forecast, horizon):
    """White strip: numbers on the left, curves on the right."""
    px = lambda m: X0 + (m - minutes[0]) / (minutes[-1] - minutes[0]) * (X1 - X0)
    py = lambda v: Y1 - min(v, TOP) / TOP * (Y1 - Y0)
    img = np.full((H - PHOTO, W, 3), 255, np.uint8)
    off = np.array([0, PHOTO])
    for v in (0, 100, 200):
        cv2.line(img, (X0, int(py(v)) - PHOTO), (X1, int(py(v)) - PHOTO), GRID, 1)
    now = minutes[i]
    seen = [(m, v) for m, v in forecast.items() if m <= now + horizon]
    curve(img, [np.array((px(m), py(v))) - off for m, v in seen], BLUE, 4)
    curve(img, [np.array((px(m), py(v))) - off for m, v in zip(minutes[:i + 1], people[:i + 1])], INK, 4)
    dots = [((px(now), py(people[i])), INK)] + ([((px(seen[-1][0]), py(seen[-1][1])), BLUE)] if seen else [])
    for (x, y), c in dots:
        cv2.circle(img, (int(x), int(y) - PHOTO), 9, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y) - PHOTO), 7, c, -1, cv2.LINE_AA)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    for v in (0, 100, 200):
        d.text((X0 - 12, py(v) - PHOTO), str(v), font=TXT, fill=SOFT, anchor="rm")
    for h in range(9, 17):
        d.text((px(h * 60), Y1 - PHOTO + 10), f"{h}:00", font=TXT, fill=SOFT, anchor="ma")
    d.text((40, 20), f"At {clock(now)}", font=MID, fill=INK)
    then = forecast.get(now)
    for y, value, label, color in ((62, people[i], "measured", INK), (124, then, "predicted", BLUE)):
        text = "–" if value is None else f"{value:.0f}"
        d.text((40, y), text, font=BIG, fill=color)
        d.text((40 + d.textlength(text, font=BIG) + 10, y + 22), label, font=MID, fill=color)
    d.text((40, 184), f"{HORIZONS[horizon]} before" if then is not None else f"starts at {clock(minutes[0] + horizon)}", font=TXT, fill=SOFT)
    if seen and horizon >= 60 and now + horizon <= minutes[-1]:    # what is coming next, clear of the curve
        x = px(seen[-1][0])
        y = min(py(v) for m, v in seen if m >= seen[-1][0] - 30) - PHOTO
        d.text((min(x, X1 - 30), y - 16), f"{seen[-1][1]:.0f} at {clock(seen[-1][0])}", font=TXT, fill=BLUE, anchor="mb", stroke_width=4, stroke_fill="white")
    x = X0 + 4
    for text, color, width in (("Measured queue", INK, 4), (f"Forecast made {HORIZONS[horizon]} before", BLUE, 4)):
        d.line((x, 21, x + 28, 21), fill=color, width=width)
        d.text((x + 38, 21), text, font=TXT, fill=INK, anchor="lm")
        x += 68 + d.textlength(text, font=TXT)
    return np.array(pil)


def render(horizon, photos, res):
    minutes, people = P.columns.to_numpy(), P.loc[DAY].to_numpy()
    r = res[(res.date == DAY) & (res.horizon == horizon)]
    forecast = dict(zip(r.minute, r.model))
    name = f"media/forecast_{horizon}min.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", name], stdin=subprocess.PIPE)
    full = [np.vstack([photos[i], panel(i, minutes, people, forecast, horizon)]) for i in range(len(minutes))]
    for i, img in enumerate(full):
        n = FPS * 2 if i == len(full) - 1 else HOLD
        for k in range(n):
            a = 0 if i == len(full) - 1 else max(0, k - (HOLD - FADE) + 1) / (FADE + 1)
            ff.stdin.write((img if a == 0 else cv2.addWeighted(img, 1 - a, full[i + 1], a, 0)).tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg failed")
    # light GIF for the README, one step per webcam image
    size = (800, 450) if horizon == 90 else (560, 315)
    small = [Image.fromarray(cv2.resize(f, size, interpolation=cv2.INTER_AREA)) for f in full]
    small = [s.quantize(128, dither=Image.Dither.NONE) for s in small]
    small[0].save(name.replace(".mp4", ".gif"), save_all=True, append_images=small[1:], duration=[330] * (len(small) - 1) + [2000], loop=0)
    print(name)


if __name__ == "__main__":
    net = heads.trained()
    photos = [detect(net, cv2.imread(str(FRAMES / f"{DAY}_{m // 60:02d}-{m % 60:02d}.jpg"))) for m in P.columns]
    res = pd.read_csv("results/forecasts.csv.gz")
    for h in HORIZONS:
        render(h, photos, res)
