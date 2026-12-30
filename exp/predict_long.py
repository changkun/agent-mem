"""Predictions for the runs of 72 steps, from the calibration data only. Nothing is refitted.

python predict_long.py  ->  pred/long_claude-haiku-5-5.json (prediction 7)
python predict_long.py 520-556  ->  pred/long_claude-haiku-5-5_520-556.json (prediction 10: same model, other seeds)
Same method as predict.py. New: the harness SUMX, whose summary limit grows with the run (1500 + 200 characters per step, the size of
the index of IDX). Its capacity is scaled in proportion to the limit. FULL is not predicted: the calibration ends at 32 segments.
Two versions per harness with a store: lookups as fitted (they depend on the store size n), and lookups that stay at their value at n = 24."""
import json, math, pathlib, sys
import numpy as np
import fit as F, predict as P
from run_e2e import plan

M, WIN = "claude-haiku-5-5", ((1, 24), (25, 48), (49, 72))


def main(steps=72, seeds=range(500, 512), mc=2000):
    c = P.components(M)
    out = dict(model=M, steps=steps, seeds=[seeds[0], seeds[-1]], components=c, arms={})
    plans = {s: plan(s, steps)[1] for s in seeds}
    th = np.array(c["theta"]); lim = 1500 + 200 * np.arange(steps + 1)
    def pres(growing):
        r = {}
        for s in plans:
            m = F.MODELS[c["name"]][0]
            F.MODELS["tmp"] = ((lambda t, rows: F.sig(t[0]) * F.evict_growing(np.exp(t[1]) * lim / 1500, F.sig(t[4]), F.sig(t[2]), rows, t[3])) if growing else m, None)
            r[s] = P.present_curve("tmp", th, s, steps)
        return r
    base, grow = pres(False), pres(True)
    both = lambda t: float(F.sig(c["both"][0] + c["both"][1] * math.log(t)))
    for arm in ("SUM", "SUMX", "IDX", "GREP"):
        for flat in ((False, True) if arm in c["q"] else (False,)):
            q = c["q"].get(arm)
            look = (lambda t: float(F.sig(q[0] + q[1] * math.log(min(t, 24) if flat else t)))) if q else (lambda t: 0.0)
            pr, rd = (grow if arm == "SUMX" else base), (c["read"] if q else 1.0)
            st, sv = P.survival(lambda s, k, t: pr[s][k, t] * rd + (1 - pr[s][k, t]) * look(t), plans, (lambda t: 1.0) if q else both, mc)
            S = np.array(list(st.values()))
            out["arms"][arm + (" constant q" if flat else "")] = dict(fail=[round(1 - float(S[:, a - 1:b].mean()), 3) for a, b in WIN if b <= steps], step=S.mean(0).round(3).tolist(),
                held=[round(float(np.mean([pr[s][k, t] for s, p in plans.items() for x in p if a <= x["t"] <= b for k, t in [(kk, x["t"]) for kk in x["k"]]])), 3) for a, b in WIN if b <= steps])
    return out


if __name__ == "__main__":
    new = sys.argv[1:] and range(int(sys.argv[1].split("-")[0]), int(sys.argv[1].split("-")[1]) + 1)
    r = main(seeds=new) if new else main()
    (pathlib.Path(__file__).parent / "pred" / f"long_{M}{'_' + sys.argv[1] if new else ''}.json").write_text(json.dumps(r, indent=1))
    for a, v in r["arms"].items():
        print(f"{a:16s} wrong steps {v['fail']}   needed facts in the summary {v['held']}")
