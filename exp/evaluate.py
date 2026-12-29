"""Compare end-to-end runs with the predictions written by predict.py.

python evaluate.py MODEL SUFFIX -> table and exp/results/e2e_<model>.json
"""
import json, pathlib, sys
import numpy as np
from fit import load

HERE = pathlib.Path(__file__).parent


def curve(rows, steps):
    seeds = sorted({r["seed"] for r in rows})
    first = np.array([min([r["t"] for r in rows if r["seed"] == s and not r["ok"]] + [steps + 1]) for s in seeds])
    return np.array([(first > T).mean() for T in range(1, steps + 1)]), first


def main():
    model = sys.argv[1]
    pred = json.loads((HERE / "pred" / f"{model}.json").read_text())
    steps, res = pred["steps"], {}
    lo, hi = pred["seeds"]
    for arm, p in pred["arms"].items():
        rows = [r for r in load(f"e2e_{model.split('_')[0]}_{arm}{'_' + model.split('_')[1] if '_' in model else ''}.jsonl") if lo <= r["seed"] <= hi]
        if not rows:
            continue
        obs, first = curve(rows, steps)
        n = len(first)
        y = np.array([r["ok"] for r in rows], float)
        out = dict(n_runs=n, steps_ok=float(y.mean()), first_failure=sorted(map(int, first)), survival=obs.tolist(), models={})
        band = 1.36 / np.sqrt(n)   # Kolmogorov band, 95%
        for name in ("theory", "geom", "const"):
            q = np.clip([p[name]["step"][str(r["seed"])][r["t"] - 1] for r in rows], 0.005, 0.995)
            s = np.array(p[name]["survival"])
            ll = -float(np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
            # paired bootstrap over runs for the difference to the theory
            out["models"][name] = dict(logloss=ll, mean_pred=float(q.mean()), max_gap=float(np.abs(s - obs).max()), inside_band=bool(np.abs(s - obs).max() <= band),
                                       median_first=int(np.argmax(s < 0.5) + 1) if (s < 0.5).any() else steps + 1, pred=q.tolist())
        thirds = lambda v: [float(np.mean([v[i] for i, r in enumerate(rows) if a < r["t"] <= a + steps // 3])) for a in (0, steps // 3, 2 * steps // 3)]
        out["ok_by_third"] = thirds(y)
        for name in out["models"]:
            out["models"][name]["ok_by_third"] = thirds(out["models"][name]["pred"])
        base = y.mean()
        out["entropy_floor_constant_fit"] = -float(base * np.log(max(base, 1e-9)) + (1 - base) * np.log(max(1 - base, 1e-9))) if 0 < base < 1 else 0.0
        out["band"] = band
        out["median_first"] = float(np.median(first))
        out["share_failed_steps_inherited"] = float(np.mean([r["inherited"] for r in rows if not r["ok"]])) if (y == 0).any() else 0.0
        out["share_failed_steps_detected"] = float(np.mean([r["detected"] for r in rows if not r["ok"]])) if (y == 0).any() else 0.0
        res[arm] = out
        print(f"{model} {arm:5s} runs {n} steps ok {y.mean():.3f} median first failure {np.median(first):.0f}  band {band:.2f}")
        for name, m in out["models"].items():
            print(f"    {name:7s} mean pred {m['mean_pred']:.3f}  log loss {m['logloss']:.3f}  max survival gap {m['max_gap']:.3f} {'inside' if m['inside_band'] else 'OUTSIDE'}  predicted median {m['median_first']}  by third {np.round(m['ok_by_third'], 2)} observed {np.round(out['ok_by_third'], 2)}")
    (HERE / "results").mkdir(exist_ok=True)
    for a in res.values():
        for m in a["models"].values():
            m.pop("pred")
    (HERE / "results" / f"e2e_{model}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
