"""Head counter: a small network that turns a webcam image into a heatmap of heads.

A ResNet-18 pretrained on ImageNet is fine-tuned on 24 frames marked by hand. The
heatmap sums to the number of people, so crowds are counted without boxes.

    python src/heads.py test             # 6-fold cross-validation, about 30 min on 2 CPU cores
    python src/heads.py train            # final weights -> models/heads.pt
    python src/heads.py count frames/    # count every image -> data/head_counts.csv
"""
import json, pathlib, sys
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from measure import QUEUE

ANN = pathlib.Path("data/annotated")
EXAMPLE = "2025-02-08_11-10"                      # its heatmap is kept for the README figure
WEIGHTS = pathlib.Path("models/heads.pt")
H, W, CELL = 640, 1440, 4                         # zoomed view around the queue, one heatmap cell = 4 px
VIEW = (slice(400, 720), slice(340, 1060))        # that view in the 1280x720 frame
MARKED = [[80, 270], [520, 100], [840, 76], [1060, 50], [1310, 200], [1320, 400], [860, 630], [80, 630]]
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
SCALE = 100                                       # keeps the loss in a comfortable range


def polygon(points):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.array(points, np.int32)], 1)
    return m


# heads belong to the queue when the feet, a little lower, stand inside the queue area
_y, _x = np.mgrid[2:H:CELL, 2:W:CELL]
IN_QUEUE = polygon((QUEUE - [340, 400]) * 2)[np.clip((_y + 14 + 0.05 * _y).astype(int), 0, H - 1), _x].astype(np.float32)
LABELLED = cv2.resize(polygon(MARKED), (W // CELL, H // CELL), interpolation=cv2.INTER_AREA).astype(np.float32)


def view(frame):
    """1280x720 webcam frame (BGR) -> zoomed RGB view of the queue."""
    if frame.shape[:2] != (720, 1280):
        frame = cv2.resize(frame, (1280, 720))
    return cv2.resize(frame[VIEW], (W, H), interpolation=cv2.INTER_LANCZOS4)[..., ::-1].copy()


def target(points):
    """One small Gaussian per head, each summing to 1. Closer heads get larger ones."""
    out = np.zeros((H // CELL, W // CELL), np.float32)
    for x, y in points:
        s = max(0.8, (2.2 + 0.0075 * y) / CELL)
        cx, cy, r = x / CELL - 0.5, y / CELL - 0.5, int(4 * s) + 1
        ys, xs = slice(max(0, int(cy) - r), int(cy) + r + 2), slice(max(0, int(cx) - r), int(cx) + r + 2)
        a, b = np.mgrid[ys.start:min(ys.stop, out.shape[0]), xs.start:min(xs.stop, out.shape[1])]
        if a.size:
            g = np.exp(-((b - cx) ** 2 + (a - cy) ** 2) / 2 / s ** 2)
            out[ys, xs] += g / g.sum()
    return out


class HeadNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.a, self.p = nn.Sequential(r.conv1, r.bn1, r.relu), r.maxpool
        self.l1, self.l2, self.l3 = r.layer1, r.layer2, r.layer3
        block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.u2, self.u1, self.o = block(256 + 128, 96), block(96 + 64, 64), nn.Conv2d(64, 1, 1)
        nn.init.normal_(self.o.weight, 0, 0.01)
        nn.init.constant_(self.o.bias, 0.02)

    def forward(self, x):
        x = self.l1(self.p(self.a(x)))
        y = self.l2(x)
        z = self.l3(y)
        up = lambda t, like: F.interpolate(t, size=like.shape[2:], mode="bilinear", align_corners=False)
        y = self.u2(torch.cat([up(z, y), y], 1))
        return F.relu(self.o(self.u1(torch.cat([up(y, x), x], 1))))[:, 0] / SCALE


def load():
    pts = json.loads((ANN / "heads.json").read_text())
    return {k: (cv2.imread(str(ANN / f"{k}.jpg"))[..., ::-1].copy(), np.array(v)) for k, v in pts.items()}


def train(samples, steps=450, seed=0, crop=256):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    images, maps = [s[0] for s in samples], [target(s[1]) for s in samples]
    net = HeadNet(pretrained=True).train()
    enc = [p for n, p in net.named_parameters() if n[0] in "al"]
    dec = [p for n, p in net.named_parameters() if n[0] in "uo"]
    opt = torch.optim.AdamW([{"params": enc, "lr": 2e-4}, {"params": dec, "lr": 1e-3}], weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-4, 1e-3], total_steps=steps, pct_start=0.15)
    for step in range(steps):
        batch = []
        for _ in range(8):
            k = rng.integers(len(images))
            x, y = rng.integers(0, (W - crop) // 4) * 4, rng.integers(0, (H - crop) // 4 + 1) * 4
            cell = lambda x, y: (slice(y // 4, (y + crop) // 4), slice(x // 4, (x + crop) // 4))
            if maps[k][cell(x, y)].sum() < 1 and rng.random() < 0.7:      # prefer crops with people
                x, y = rng.integers(40, 250) * 4, rng.integers(0, 60) * 4
            a, d, m = images[k][y:y + crop, x:x + crop] / 255.0, maps[k][cell(x, y)], LABELLED[cell(x, y)]
            if rng.random() < 0.5:
                a, d, m = a[:, ::-1], d[:, ::-1], m[:, ::-1]
            a = np.clip(a ** rng.uniform(0.6, 1.6) * rng.uniform(0.75, 1.2) * rng.uniform(0.93, 1.07, 3), 0, 1)
            batch.append((torch.tensor(a.copy(), dtype=torch.float32).permute(2, 0, 1), torch.tensor(d.copy()), torch.tensor(m.copy())))
        a, d, m = (torch.stack(t) for t in zip(*batch))
        diff = (net((a - MEAN) / STD) - d) * m
        loss = ((diff * SCALE) ** 2).sum() / m.sum() + 0.1 * diff.sum((1, 2)).abs().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def heatmap(net, rgb, flip=False):
    """Heads per cell. With flip, average with the mirrored image: slower, slightly steadier."""
    x = (torch.tensor(rgb / 255.0, dtype=torch.float32).permute(2, 0, 1) - MEAN) / STD
    y = net(x[None])[0]
    if flip:
        y = (y + net(x[None].flip(3))[0].flip(1)) / 2
    return y.numpy()


def trained():
    net = HeadNet()
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(WEIGHTS, weights_only=True).items()})
    return net.eval()


def count(net, frame):
    return float((heatmap(net, view(frame)) * IN_QUEUE).sum())


def test():
    """Each frame is counted by a network trained without it. Folds mix quiet and busy images."""
    data, fold = load(), pd.read_csv("data/annotated_counts.csv").set_index("frame").fold
    rows = {}
    for f in range(fold.max() + 1):
        net = train([data[k] for k in fold.index[fold != f]], seed=f)
        for k in fold.index[fold == f]:
            heat = heatmap(net, data[k][0], flip=True)
            rows[k] = round(float((heat * IN_QUEUE).sum()), 1)
            if k == EXAMPLE:
                np.save(f"results/heatmap_{k}.npy", heat.astype(np.float16))
            print(k, rows[k], flush=True)
    pd.DataFrame([(k, rows[k]) for k in fold.index], columns=["frame", "heads"]).to_csv("results/heads_cross_validation.csv", index=False)


if __name__ == "__main__":
    todo = sys.argv[1]
    if todo == "test":
        test()
    elif todo == "train":
        net = train(list(load().values()), steps=600)
        WEIGHTS.parent.mkdir(exist_ok=True)
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, WEIGHTS)
    elif todo == "count":
        net = trained()
        rows = [(p.stem[:10], int(p.stem[11:13]) * 60 + int(p.stem[14:16]), round(count(net, cv2.imread(str(p))), 1))
                for p in sorted(pathlib.Path(sys.argv[2]).glob("*.jpg"))]
        pd.DataFrame(rows, columns=["date", "minute", "heads"]).to_csv("data/head_counts.csv", index=False)
