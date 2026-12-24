"""Turn each frame into one number: the perspective-weighted area covered by people.

A pixel counts as "person" when it is much darker than the local snow, or vividly
coloured (and not sky/shadow blue). Shadows on snow are bluish and only moderately
dark, so the strict darkness ratio leaves most of them out.
"""
import argparse, pathlib
from multiprocessing import Pool
import cv2
import numpy as np
import pandas as pd

QUEUE = np.array([[380, 560], [600, 468], [760, 455], [860, 440], [985, 520], [985, 620], [760, 719], [380, 719]])
DARK_RATIO = 0.16
MASK = np.zeros((720, 1280), np.uint8)
cv2.fillPoly(MASK, [QUEUE], 1)
# a person near the camera covers more pixels: weight by 1 / (expected height)^2
HEIGHT = np.maximum(12, 12 + (np.arange(720) - 440) * 0.16)
WEIGHT = MASK * (1 / HEIGHT[:, None] ** 2).astype(np.float32)


def person_mask(bgr):
    light = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0]
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    small = cv2.morphologyEx(cv2.resize(light, (320, 180), interpolation=cv2.INTER_AREA), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    snow = cv2.resize(cv2.GaussianBlur(small.astype(np.float32), (0, 0), 6), (1280, 720))
    return (light < DARK_RATIO * snow) | ((s > 110) & (v > 60) & ~((h > 95) & (h < 125)))


def measure(path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    img = cv2.resize(img, (1280, 720))
    hsv = cv2.cvtColor(img[430:719, 240:1000], cv2.COLOR_BGR2HSV)
    snow = float(np.mean((hsv[..., 2] > 120) & (hsv[..., 1] < 100)))
    date, hm = path.stem.split("_")
    return date, int(hm[:2]) * 60 + int(hm[3:]), float((person_mask(img) * WEIGHT).sum()), snow


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", type=pathlib.Path)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    rows = [r for r in Pool().imap_unordered(measure, sorted(a.frames.glob("*.jpg")), chunksize=20) if r]
    d = pd.DataFrame(rows, columns=["date", "minute", "area", "snow"]).sort_values(["date", "minute"])
    d.round(3).to_csv("data/queue_area.csv", index=False)
