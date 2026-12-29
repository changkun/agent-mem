"""Synthetic operations log.

One segment = the work an agent did between two compactions. A segment covers
two services and states eight facts (service, attribute) -> value. Later
segments may update a fact, so the correct answer is always the latest value.
Names are confusable on purpose, some facts use an alias of the attribute, and
some refer to the service only as "it", so text search is not perfect.
"""
import random

DOMAINS = ["billing", "orders", "catalog", "search", "ledger", "fraud", "media", "pricing",
           "notify", "identity", "shipping", "returns"]
ROLES = ["ingest", "gateway", "worker", "cache", "indexer", "relay"]
REGIONS = ["eu", "us", "ap"]
ATTRS = {
    "pool_size": "pool size", "listen_port": "listen port", "retry_budget": "retry budget",
    "shard_count": "shard count", "ttl_seconds": "TTL (seconds)", "batch_limit": "batch limit",
    "queue_depth": "queue depth", "lease_ms": "lease (ms)", "heap_mb": "heap (MB)",
    "rate_limit": "rate limit", "schema_rev": "schema revision", "canary_weight": "canary weight",
}
FILLER = [
    "[{t}] $ kubectl rollout status deploy/{s} --timeout={n}s",
    "[{t}] Waiting for {n} pods to be ready, {m} restarts seen so far.",
    "[{t}] The integration suite finished in {n} s with {m} warnings, none of them new.",
    "[{t}] Read src/{s2}/handler.go lines {n}-{o}; the timeout path looks correct.",
    "[{t}] trace {h}: p99 latency {n} ms, p50 {m} ms.",
    "[{t}] I considered reverting commit {h}, but the diff only touches tests.",
    "[{t}] $ go test ./{s2}/... ok ({n} tests, {m} skipped)",
    "[{t}] Build {n} uploaded, digest {h}.",
    "[{t}] The dashboard shows {n} errors per hour, down from {o}.",
    "[{t}] Opened ticket OPS-{o} for the flaky test, not blocking.",
    "[{t}] Compared logs of {s} and {s2}; no difference that matters.",
    "[{t}] Next I check whether the health probe still passes after the restart.",
]
FACT = [
    "[{t}] $ cfgctl set {s}.{a} {v}  -> applied",
    "[{t}] {s}: {a} is now {v}.",
    "[{t}] After the load test I set {a} of {s} to {v}.",
]
FACT_ALIAS = ["[{t}] Changed the {alias} of {s} to {v}.", "[{t}] For {s} the {alias} is {v} from now on."]
FACT_COREF = ["[{t}] Its {alias} is now {v}.", "[{t}] I also set its {a} to {v}."]
FACT_SALIENT = "[{t}] IMPORTANT for later steps: {s} now runs with {a} = {v}."


class World:
    def __init__(self, seed, n_segments, facts_per_seg=8, p_update=0.2, filler=16):
        self.rng = random.Random(seed)
        self.facts_per_seg, self.p_update, self.filler = facts_per_seg, p_update, filler
        names = [f"{d}-{r}-{g}" for d in DOMAINS for r in ROLES for g in REGIONS]
        self.rng.shuffle(names)
        self.free = names
        self.used = []
        self.taken, self.fact_vals = set(), set()
        self.hist = {}       # (svc, attr) -> list of dict(value, seg, style)
        self.segments = []   # text
        for j in range(1, n_segments + 1):
            self.segments.append(self._segment(j))

    @staticmethod
    def fname(j):
        return f"seg_{j:03d}.log"

    def _val(self):
        """A value that no other fact and no filler number uses."""
        while True:
            v = self.rng.randint(1000, 99999)
            if v not in self.taken:
                self.taken.add(v)
                self.fact_vals.add(v)
                return str(v)

    def _num(self, lo, hi):
        while True:
            v = self.rng.randint(lo, hi)
            if v not in self.fact_vals:
                self.taken.add(v)
                return v

    def _fill(self, svcs):
        r = self.rng
        return r.choice(FILLER).format(t="{t}", s=r.choice(svcs), s2=r.choice(svcs).split("-")[0],
                                       n=self._num(10, 9999), m=r.randint(1, 99), o=self._num(1000, 99999),
                                       h="%08x" % r.getrandbits(32))

    def _segment(self, j):
        r = self.rng
        svcs = []
        for _ in range(2):
            if self.used and r.random() < 0.5:
                c = [s for s in self.used if s not in svcs]
                svcs.append(r.choice(c) if c else self.free.pop())
            else:
                svcs.append(self.free.pop())
        per = self.facts_per_seg // 2
        blocks = []
        for s in svcs:
            known = [a for (x, a) in self.hist if x == s]
            fresh = [a for a in ATTRS if a not in known]
            r.shuffle(fresh)
            attrs = []
            for _ in range(per):
                old = [a for a in known if a not in attrs]
                if old and (r.random() < self.p_update * 2 or not fresh):
                    attrs.append(r.choice(old))
                elif fresh:
                    attrs.append(fresh.pop())
            lines = [f"[{{t}}] Working on {s}."]
            salient_at = r.randrange(len(attrs))
            for i, a in enumerate(attrs):
                v = self._val()
                u = r.random()
                if i == salient_at:
                    style, tpl = "salient", FACT_SALIENT
                elif u < 0.15:
                    style, tpl = "coref", r.choice(FACT_COREF)
                elif u < 0.35:
                    style, tpl = "alias", r.choice(FACT_ALIAS)
                else:
                    style, tpl = "plain", r.choice(FACT)
                lines.append(tpl.format(t="{t}", s=s, a=a, alias=ATTRS[a], v=v))
                self.hist.setdefault((s, a), []).append(dict(value=v, seg=j, style=style))
                for _ in range(max(0, round(r.gauss(self.filler / self.facts_per_seg, 0.7)))):
                    lines.append(self._fill([s]))
            for x in svcs:
                if x not in self.used:
                    self.used.append(x)
            blocks += lines
        t = 9 * 3600 + j * 60
        out = []
        for ln in blocks:
            t += r.randint(5, 90)
            out.append(ln.replace("{t}", f"{t // 3600 % 24:02d}:{t // 60 % 60:02d}:{t % 60:02d}"))
        return f"=== {self.fname(j)} ===\n" + "\n".join(out)

    def truth(self, K):
        """Current facts after segment K: key -> dict(value, seg, style, old)."""
        res = {}
        for key, h in self.hist.items():
            h = [x for x in h if x["seg"] <= K]
            if h:
                res[key] = dict(h[-1], old=[x["value"] for x in h[:-1]])
        return res


if __name__ == "__main__":
    w = World(1, 32)
    print(w.segments[0]); print(len(w.segments[0].split()), "words")
    print(len(w.truth(32)), "live facts;", sum(bool(f["old"]) for f in w.truth(32).values()), "updated")
