"""Fit area -> people on hand-annotated frames, with leave-one-out error."""
import json
import numpy as np
import pandas as pd

d = pd.read_csv("data/annotated_counts.csv")
x, y = d.area.values, d.people_in_queue.values
err = []
for i in range(len(d)):
    k = np.arange(len(d)) != i
    err.append(abs(np.polyval(np.polyfit(x[k], y[k], 1), x[i]) - y[i]))
slope, intercept = np.polyfit(x, y, 1)
out = dict(slope=slope, intercept=intercept, n_frames=len(d), n_heads=int(d.heads_total.sum()),
           loo_mae=float(np.mean(err)), mean_queue=float(y.mean()), r2=float(np.corrcoef(x, y)[0, 1] ** 2))
json.dump(out, open("results/calibration.json", "w"), indent=1)
print(out)
