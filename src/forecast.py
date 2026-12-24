"""Walk-forward test: every day is forecast by models trained on earlier days only."""
import datetime as dt, json, os
from multiprocessing import Pool
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

STEPS = (1, 2, 3, 6, 9, 12)          # horizons, in 10-minute steps
METHODS = ("average_day", "last_count", "autoregression", "linear", "model")
PARAMS = dict(max_iter=120, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=60, l2_regularization=5, random_state=0)


def holiday(d):
    return (d.month == 12 and d.day >= 20) or (d.month == 1 and d.day <= 5)


def spring_break(d):  # approximate window
    return (d.month == 2 and d.day >= 14) or (d.month == 3 and d.day <= 9)


def load(measure="both"):
    """One row per day, one column per time of day, in people."""
    c = json.load(open("results/calibration.json"))
    d = pd.read_csv("data/queue_area.csv").merge(pd.read_csv("data/head_counts.csv"), on=["date", "minute"])
    d["surface"] = np.maximum(0, c["slope"] * d.area + c["intercept"])
    d["both"] = (d.surface + d.heads) / 2
    p = d.pivot(index="date", columns="minute", values=measure).interpolate(axis=1, limit=2, limit_direction="both")
    snow = d.groupby("date").snow.median()
    keep = p.notna().all(axis=1) & (snow > 0.45) & (d.pivot(index="date", columns="minute", values="surface").max(axis=1) >= 15)
    return p[keep]


P = load(os.environ.get("MEASURE", "both"))
DAYS = [dt.date.fromisoformat(x) for x in P.index]
Y, T = P.values, P.columns.values
CAL = np.array([[d.weekday() == 5, d.weekday() == 6, d.weekday() == 4, holiday(d), spring_break(d),
                 abs((d - dt.date(d.year + (d.month > 6), 2, 5)).days) / 30] for d in DAYS], float)
BUSY = np.array([int(d.weekday() >= 5 or holiday(d)) for d in DAYS])
START = next(i for i in range(len(DAYS)) if min((BUSY[:i] == 1).sum(), (BUSY[:i] == 0).sum()) >= 8)


def features(i, k, habit):
    """Rows for day i, horizon k: model inputs, last six counts, target, average day."""
    f, y = habit[BUSY[i]], Y[i]
    t = np.arange(len(T) - k)
    ago = lambda j: np.maximum(t - j, 0)      # early in the day, look back to the first image
    gap = np.cumsum(y - f)
    cal = np.c_[f[t + k], f[t], T[t] / 60, np.repeat(CAL[i][None], len(t), 0), np.full(len(t), BUSY[i])]
    cam = np.c_[y[t], y[t] - y[ago(1)], y[t] - y[ago(3)], (y[t] + y[ago(1)] + y[ago(2)]) / 3,
                gap[t] / (t + 1), (gap[t] - np.where(t >= 6, gap[ago(6)], 0)) / np.minimum(t + 1, 6)]
    lags = np.stack([y[ago(j)] for j in range(6)], 1)
    return np.c_[cal, cam], lags, y[t + k], f[t + k], t


def forecast_day(i):
    habit = {}
    for g in (0, 1):
        m = Y[:i][BUSY[:i] == g].mean(0)
        habit[g] = np.convolve(np.pad(m, 1, "edge"), [0.25, 0.5, 0.25], "valid")
    out = []
    for k in STEPS:
        tr = [features(a, k, habit) for a in range(i)]
        x, lags, y, usual, t = features(i, k, habit)
        X, L, target = (np.concatenate([r[j] for r in tr]) for j in range(3))
        run = lambda m, a, b: np.maximum(0, m.fit(a, target).predict(b))
        out.append(pd.DataFrame(dict(
            date=str(DAYS[i]), busy_day=BUSY[i], horizon=k * 10, minute=T[t + k], actual=y,
            average_day=usual, last_count=lags[:, 0],
            autoregression=run(LinearRegression(), L, lags),
            linear=run(LinearRegression(), X, x),
            model=run(HistGradientBoostingRegressor(**PARAMS), X, x))))
    return pd.concat(out)


def summary(d):
    """Mean absolute error in people: averaged within each day, then over days."""
    err = d[list(METHODS)].sub(d.actual, axis=0).abs()
    day = err.groupby([d.busy_day, d.horizon, d.date]).mean()
    s = day.groupby(level=[0, 1]).mean()
    s.insert(0, "n_days", day.groupby(level=[0, 1]).size())
    return s.rename(index={0: "weekday", 1: "weekend_or_holiday"}, level=0).rename_axis(["days", "horizon_min"])


if __name__ == "__main__":
    with Pool() as pool:
        res = pd.concat(pool.imap(forecast_day, range(START, len(DAYS)))).round(2)
    res.to_csv("results/forecasts.csv.gz", index=False)
    s = summary(res)
    s.round(1).to_csv("results/metrics.csv")
    print(s.round(1).to_string())
