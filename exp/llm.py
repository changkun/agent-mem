"""Bare Claude calls through the `claude -p` CLI: no tools, custom system prompt.

Every call is cached on disk by content, so reruns are free and deterministic.
Cost is the list price reported by the CLI.
A spending limit for several processes together: AGENTMEM_LEDGER=<file> AGENTMEM_CAP=<USD>. Every new call adds a line to the file.
"""
import asyncio, hashlib, json, os, pathlib, tempfile

HERE = pathlib.Path(__file__).parent
CACHE = HERE / ".cache"
CACHE.mkdir(exist_ok=True)
EMPTY = pathlib.Path(tempfile.gettempdir()) / "agentmem_empty"
EMPTY.mkdir(exist_ok=True)


class Refused(Exception):
    """The provider's safety classifier declined the message. It is recorded and not retried or reworded."""


class LLM:
    def __init__(self, concurrency=12, budget_usd=5.0):
        self.sem = asyncio.Semaphore(concurrency)
        self.spent = 0.0      # new spend in this process
        self.total = 0.0      # including cached calls
        self.calls = self.hits = 0
        self.budget = budget_usd
        self.ledger, self.cap = os.environ.get("AGENTMEM_LEDGER"), float(os.environ.get("AGENTMEM_CAP", "inf"))

    def shared(self):
        p = self.ledger and pathlib.Path(self.ledger)
        return sum(float(x) for x in p.read_text().split()) if p and p.exists() else 0.0

    async def __call__(self, model, system, prompt, effort="low", tag=""):
        key = hashlib.sha256(json.dumps([model, system, prompt, effort, tag]).encode()).hexdigest()
        f = CACHE / key[:2] / f"{key}.json"
        if f.exists():
            d = json.loads(f.read_text())
            self.hits += 1
            self.total += d["cost"]
            if d.get("refusal"):
                raise Refused(model)
            return d
        async with self.sem:
            if self.spent > self.budget:
                raise RuntimeError(f"budget exceeded: {self.spent:.2f} USD")
            if self.shared() > self.cap:
                raise RuntimeError(f"shared budget exceeded: {self.shared():.2f} USD")
            for attempt in range(6):
                d = await self._run(model, system, prompt, effort)
                if d:
                    break
                await asyncio.sleep(3 * 2 ** attempt)
            else:
                raise RuntimeError(f"call failed: {model}")
        f.parent.mkdir(exist_ok=True)
        f.write_text(json.dumps(d))
        if self.ledger:
            with open(self.ledger, "a") as h:
                h.write(f"{d['cost']:.6f}\n")
        self.calls += 1
        self.spent += d["cost"]
        self.total += d["cost"]
        if d.get("refusal"):
            raise Refused(model)
        return d

    async def _run(self, model, system, prompt, effort):
        env = dict(os.environ, DISABLE_PROMPT_CACHING="1")
        cmd = ["claude", "-p", "--model", model, "--tools", "", "--system-prompt", system,
               "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence",
               "--output-format", "json"]
        if model != "claude-haiku-4-5":
            cmd += ["--effort", effort]
        p = await asyncio.create_subprocess_exec(
            *cmd, cwd=EMPTY, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, _ = await asyncio.wait_for(p.communicate(prompt.encode()), 900)
            d = json.loads(out)
        except (asyncio.TimeoutError, json.JSONDecodeError):
            if p.returncode is None:
                p.kill()
            return None
        served = [m for m in d.get("modelUsage", {})]
        if d.get("stop_reason") == "refusal" and served == [model]:
            return {"text": "", "refusal": True, "cost": d["total_cost_usd"], "served": served, "in": 0, "out": 0}
        if d.get("is_error") or model not in served:
            return None
        u = d["usage"]
        return {"text": d["result"], "cost": d["total_cost_usd"], "served": served,
                "in": u["input_tokens"] + u.get("cache_read_input_tokens", 0) + u.get("cache_creation_input_tokens", 0),
                "out": u["output_tokens"]}
