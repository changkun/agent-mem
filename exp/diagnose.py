"""After the fact: which component of the end-to-end prediction is off? Uses the outcomes, so it is a diagnosis, not a prediction.

python diagnose.py  ->  exp/results/diagnose.json
held   share of needed facts whose value is in the summary (inherited errors count as not held)
both   share of steps with both values right, given that both are in the summary
"""
import json, math, pathlib
import numpy as np
import fit as F
from predict import present_curve

HERE = pathlib.Path(__file__).parent
out = {}
for model, arms in (("claude-haiku-5-5", ("SUM", "IDX", "GREP")), ("claude-sonnet-5-6", ("SUM", "GREP")), ("claude-opus-5-6", ("SUM", "GREP"))):
    c = json.loads((HERE / "pred" / f"{model}.json").read_text())["components"]
    for arm in arms:
        rows = [r for r in F.load(f"e2e_{model}_{arm}.jsonl") if r.get("held")]
        if not rows:
            continue
        pres = {s: present_curve(c["name"], np.array(c["theta"]), s, 24) for s in {r["seed"] for r in rows}}
        res = {}
        for name, lo, hi in (("1-8", 1, 8), ("9-16", 9, 16), ("17-24", 17, 24)):
            x = [r for r in rows if lo <= r["t"] <= hi]
            h = [v for r in x for v in r["held"]]; p = [pres[r["seed"]][k, r["t"]] for r in x for k in r["k"]]
            b = [r["ok"] for r in x if all(r["held"])]; q = [F.sig(c["both"][0] + c["both"][1] * math.log(r["t"])) for r in x if all(r["held"])]
            if arm != "SUM":
                q = [c["read"] ** 2] * len(b)
            m = [(g == t) for r in x for v, g, t in zip(r["held"], r["got"], r["truth"]) if not v]
            res[name] = dict(held_obs=float(np.mean(h)), held_pred=float(np.mean(p)), both_obs=float(np.mean(b)) if b else None, both_pred=float(np.mean(q)) if q else None, n_both=len(b),
                             right_if_not_held=float(np.mean(m)) if m else None, n_not_held=len(m))
        out[f"{model} {arm}"] = res
        print(model, arm)
        for k, v in res.items():
            print("  ", k, {a: round(b, 2) if isinstance(b, float) else b for a, b in v.items()})
(HERE / "results" / "diagnose.json").write_text(json.dumps(out, indent=1))
