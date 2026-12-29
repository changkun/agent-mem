"""Sum the list price of all cached calls -> exp/results/spend.json (needs the local call cache)."""
import json, pathlib
HERE = pathlib.Path(__file__).parent
c = [json.loads(f.read_text())["cost"] for f in (HERE / ".cache").glob("*/*.json")]
(HERE / "results" / "spend.json").write_text(json.dumps(dict(calls=len(c), usd=round(sum(c), 2))))
print(len(c), round(sum(c), 2))
