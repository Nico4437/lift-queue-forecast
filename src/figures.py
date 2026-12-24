"""Draw the README figures."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from forecast import P
from matplotlib.patches import FancyArrowPatch
import heads
from measure import MASK, person_mask
from video import glow

INK, SOFT = "#191919", "#666666"
BLUE, ORANGE, GREEN, PURPLE = "#257de0", "#f47230", "#00a37d", "#8a63d2"
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#bbbbbb", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e4e4e4",
    "axes.axisbelow": True, "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": SOFT, "ytick.left": False,
    "text.color": INK, "lines.linewidth": 2.2, "axes.titlelocation": "left", "axes.titleweight": 600, "savefig.dpi": 150})
DAY = "2025-02-22"


def surface_view(rgb):
    """Pixels that look like people, in orange, on a zoomed view of the queue."""
    frame = cv2.resize(rgb[..., ::-1], (720, 320), interpolation=cv2.INTER_AREA)
    full = np.full((720, 1280, 3), 255, np.uint8)
    full[heads.VIEW] = frame
    m = (person_mask(full) & (MASK > 0))[heads.VIEW]
    out = (frame[..., ::-1] * 0.35).astype(np.uint8)
    out[m] = (255, 110, 20)
    return out


def how_it_works(minute=660):
    """The whole chain on one real image."""
    bgr = cv2.imread(f"data/demo_day/{DAY}_{minute // 60:02d}-{minute % 60:02d}.jpg")
    rgb = heads.view(bgr)
    heat = heads.heatmap(heads.trained(), rgb) * heads.IN_QUEUE
    r = pd.read_csv("results/forecasts.csv.gz")
    r = r[(r.date == DAY) & (r.minute - r.horizon == minute)]
    now = P.loc[DAY, minute]
    fig = plt.figure(figsize=(16, 5))
    cut = (slice(40, 640), slice(60, 1380))
    def picture(box, img, title):
        ax = fig.add_axes(box)
        ax.imshow(img, aspect="auto")
        ax.set_title(title, fontsize=13.5)
        ax.axis("off")
    picture((0.01, 0.25, 0.25, 0.46), rgb[cut], "1. Webcam image")
    picture((0.31, 0.53, 0.2, 0.37), glow(rgb, heat)[cut], "2a. Heads found by the network")
    picture((0.31, 0.05, 0.2, 0.37), cv2.resize(surface_view(rgb), (1440, 640))[cut], "2b. Surface covered by people")
    fig.text(0.555, 0.735, "3. Count", fontsize=13.5, fontweight=600, va="bottom")
    fig.text(0.555, 0.46, f"{now:.0f}", fontsize=52, fontweight=600)
    fig.text(0.555, 0.39, "people in line,\naverage of both", fontsize=12.5, color=SOFT, va="top")
    ax = fig.add_axes((0.715, 0.25, 0.275, 0.46))
    past = P.loc[DAY, :minute]
    ax.plot(past.index, past, color=INK, label="Measured queue")
    ax.plot([minute, *r.minute], [now, *r.model], color=BLUE, marker="o", ms=5, label="Forecast")
    ax.set_title("4. Next two hours", fontsize=13.5)
    ax.set_xlim(510, 790)
    ax.set_ylim(0, 250)
    ax.set_xticks(range(540, 781, 60), [f"{m // 60}:00" for m in range(540, 781, 60)])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, -0.12), ncol=2, fontsize=11)
    for a, b in (((0.265, 0.55), (0.305, 0.7)), ((0.265, 0.42), (0.305, 0.27)), ((0.515, 0.7), (0.55, 0.55)), ((0.515, 0.27), (0.55, 0.42)), ((0.65, 0.49), (0.69, 0.49))):
        fig.add_artist(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18, lw=2, color="#8a8a8a"))
    fig.savefig("media/how_it_works.jpg", pil_kwargs={"quality": 90})


def counting():
    """Counting error on frames the methods were not fitted on."""
    d = pd.read_csv("data/annotated_counts.csv").set_index("frame")
    d["heads"] = pd.read_csv("results/heads_cross_validation.csv").set_index("frame").heads
    y, x = d.people_in_queue, d.area
    d["surface"] = [np.polyval(np.polyfit(x.drop(f), y.drop(f), 1), x[f]) for f in d.index]
    d["both"] = (d.heads + d.surface) / 2
    e = [(d[c] - y).abs().mean() for c in ("pretrained_detectors", "surface", "heads", "both")]
    names = ["Pretrained detectors, as is", "Surface", "Network trained on this camera", "Average of the last two"]
    print(dict(zip(names, np.round(e, 1))))
    fig, ax = plt.subplots(figsize=(10, 3.2))
    fig.subplots_adjust(0.29, 0.03, 0.88, 0.98)
    ax.barh(range(4), e, color=[SOFT, ORANGE, PURPLE, BLUE], height=0.6)
    for i, v in enumerate(e):
        ax.text(v + 0.8, i, f"{v:.1f} people", va="center")
    ax.set_yticks(range(4), names, color=INK)
    ax.invert_yaxis()
    ax.grid(False)
    ax.set_xticks([])
    ax.spines.bottom.set_visible(False)
    fig.savefig("media/counting.png")


def two_methods():
    """Both counts on a busy frame that the network never saw."""
    k = heads.EXAMPLE
    rgb = cv2.imread(f"data/annotated/{k}.jpg")[..., ::-1]
    d = pd.read_csv("data/annotated_counts.csv").set_index("frame")
    n = pd.read_csv("results/heads_cross_validation.csv").set_index("frame").heads[k]
    o = d.drop(k)
    s = np.polyval(np.polyfit(o.area, o.people_in_queue, 1), d.area[k])
    heat = np.load(f"results/heatmap_{k}.npy") * heads.IN_QUEUE
    fig, axs = plt.subplots(1, 3, figsize=(16, 2.95))
    fig.subplots_adjust(0.004, 0.01, 0.996, 0.88, wspace=0.02)
    for ax, img, t in zip(axs, (rgb, glow(rgb, heat), cv2.resize(surface_view(rgb), (1440, 640))),
                          (f"Counted by hand: {d.people_in_queue[k]}", f"Network: {n:.0f}", f"Surface: {s:.0f}")):
        ax.imshow(img, aspect="auto")
        ax.set_title(t, fontsize=14)
        ax.axis("off")
    fig.savefig("media/two_methods.jpg", pil_kwargs={"quality": 90})


def curves():
    """The demo day at six horizons."""
    r = pd.read_csv("results/forecasts.csv.gz")
    r = r[r.date == DAY]
    fig, axs = plt.subplots(2, 3, figsize=(16, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(0.045, 0.055, 0.985, 0.84, hspace=0.34, wspace=0.05)
    names = {10: "10 minutes ahead", 20: "20 minutes ahead", 30: "30 minutes ahead", 60: "1 hour ahead", 90: "1 h 30 ahead", 120: "2 hours ahead"}
    for ax, (h, t) in zip(axs.flat, names.items()):
        g = r[r.horizon == h]
        ax.plot(P.columns, P.loc[DAY], color=INK, label="Measured queue")
        ax.plot(g.minute, g.model, color=BLUE, lw=3, label="Forecast")
        ax.set_title(f"{t}\n", fontsize=14)
        ax.text(0, 1.045, f"Average error: {(g.model - g.actual).abs().mean():.0f} people", transform=ax.transAxes, color=SOFT, fontsize=11.5)
        ax.set_xlim(510, 960)
        ax.set_ylim(0, 250)
        ax.set_xticks(range(540, 961, 60), [f"{m // 60}:00" for m in range(540, 961, 60)])
    for ax in axs[:, 0]:
        ax.set_ylabel("People in line")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.037, 0.995), ncol=2, frameon=False, fontsize=13)
    fig.savefig("media/curves.png")


def comparison():
    m = pd.read_csv("results/metrics.csv")
    m = m[m.days == "weekend_or_holiday"].set_index("horizon_min")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.subplots_adjust(0.075, 0.12, 0.8, 0.96)
    for col, name, c, dy in (("average_day", "Average day", SOFT, 0), ("last_count", "Last count", ORANGE, 0),
                             ("autoregression", "Autoregression", PURPLE, -0.4), ("linear", "Linear regression", GREEN, 1.7), ("model", "This model", BLUE, -0.8)):
        ax.plot(m.index, m[col], color=c, marker="o", ms=7, mec="white", mew=1.4, lw=3.2 if col == "model" else 2)
        ax.text(123, m[col].iloc[-1] + dy, name, va="center", fontweight=600 if col == "model" else 400, clip_on=False)
    ax.set_ylim(0, 50)
    ax.set_xlim(6, 121)
    ax.set_xticks(m.index)
    ax.set_xlabel("Minutes ahead")
    ax.set_ylabel("Average error (people)")
    fig.savefig("media/comparison.png")


if __name__ == "__main__":
    how_it_works()
    two_methods()
    counting()
    curves()
    comparison()
