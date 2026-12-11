"""HGB on the rich chart_global features, with a train-MAE readout (ceiling check)."""
import os, sys, json
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _HERE)
import data as D
from train import build_split

cache = D.load_cache("cache/charts.npz")
tr, va, te = build_split(cache, "cache/split.npz")
notes, off = cache["notes"], cache["offsets"]
X = np.stack([D.chart_global(notes[off[c]:off[c+1]], cache["meta"][c]) for c in range(len(cache["y"]))])
y = cache["y"].astype(np.float64)
from sklearn.ensemble import HistGradientBoostingRegressor
m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_depth=6, l2_regularization=1.0, random_state=0)
m.fit(X[tr], y[tr])
pv, pt, ptr = m.predict(X[va]), m.predict(X[te]), m.predict(X[tr])
for name, idx, p in (("train", tr, ptr), ("val", va, pv), ("test", te, pt)):
    e = np.abs(p - y[idx]); print(f"{name}: MAE {e.mean():.4f} RMSE {np.sqrt((e**2).mean()):.4f}")
os.makedirs("outputs/hgb_rich", exist_ok=True)
import joblib; joblib.dump(m, "outputs/hgb_rich/model.joblib")
np.savez("outputs/hgb_rich/preds.npz", val_pred=pv, test_pred=pt, y_val=y[va], y_test=y[te],
         diff_val=cache["diff"][va], diff_test=cache["diff"][te])
np.save("outputs/hgb_rich/X.npy", X)
json.dump({"val": float(np.abs(pv-y[va]).mean()), "test": float(np.abs(pt-y[te]).mean()), "train": float(np.abs(ptr-y[tr]).mean())}, open("outputs/hgb_rich/metrics.json","w"), indent=2)
