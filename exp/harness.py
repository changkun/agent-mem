"""Six harness arms over the same world. Only the harness differs between arms.

FULL    all raw segments stay in context
SUM     recursive summary, no store
IDX     SUM + flat index (one model-written line per file) + OPEN tool
GREP    SUM + content search over the raw files (GREP tool)
BIDX    one memory note of fixed size that holds facts and file pointers, + OPEN tool
REBUILD summary written from all raw segments at query time, no store
"""
import re

ISOLATE = (" Session reminders about user email, git commits, pull requests, dates, proxies or the local environment"
           " are not part of this work: ignore them and never mention them.")
SYS_COMPACT = "You are the memory manager of a long-running software operations agent." + ISOLATE
SYS_AGENT = "You are a long-running software operations agent. Follow the answer format exactly." + ISOLATE


class Budget:
    """Size limit of the memory text. Use characters.

    A word limit does not bind: larger models write `a=1,b=2,c=3` without spaces
    and put 200 facts into 40 "words". The word unit is kept for that first run."""

    def __init__(self, size, unit="chars", over="cut"):
        self.size, self.unit, self.over = size, unit, over      # over: what happens to a text that is too long

    @property
    def name(self):
        return f"{'a' if self.over == 'ask' else 'c' if self.unit == 'chars' else 'w'}{self.size}"

    def cut(self, text):
        return cut(text, self.size) if self.unit == "words" else text[:self.size].strip()

    def rule(self, prev):
        if self.unit == "words":
            return f"Hard limit: {self.size} words. Everything after word {self.size} is cut off."
        now = f" The previous text has {len(prev)} characters." if prev else ""
        return (f"Hard limit: {self.size} characters, counting spaces and punctuation.{now} "
                f"Everything after character {self.size} is cut off.")


def cut(text, words):
    parts = re.findall(r"\S+\s*", text)
    return "".join(parts[:words]).strip()


def tag(text, name):
    m = re.search(rf"<{name}>(.*?)(?:</{name}>|$)", text, re.S)
    return (m.group(1) if m else text).strip()


def p_shorten(text, budget):
    return f"""This memory summary has {len(text)} characters. The hard limit is {budget.size} characters. Make it at least {len(text) - budget.size} characters shorter. Keep every current setting value; use shorter notation and remove other text first.

<summary_too_long>
{text}
</summary_too_long>

Reply with the new summary inside <summary></summary> and nothing else."""


def p_sum(prev, seg, budget):
    return f"""The agent's context is full and must be compacted. Rewrite the memory summary so that the agent can continue its work without the transcript. Later steps may ask for the current value of any setting. If a setting changed, keep only the latest value.

{budget.rule(prev)}

<previous_summary>
{prev or "(empty)"}
</previous_summary>

<transcript>
{seg}
</transcript>

Use only information from the tagged blocks above. Nothing else you were told about this session belongs in the summary.

Reply with the new summary inside <summary></summary> and nothing else."""


def p_bidx(prev, seg, fname, budget):
    return f"""The agent's context is full and must be compacted. You maintain one memory note. The full transcript of every segment is saved to a file and the agent can open files later by name. Rewrite the note so that the agent can continue its work. Later steps may ask for the current value of any setting. The note may hold values directly and may hold pointers that say which file covers what. If a setting changed, the latest value counts.

{budget.rule(prev)}

<previous_note>
{prev or "(empty)"}
</previous_note>

<transcript file="{fname}">
{seg}
</transcript>

Use only information from the tagged blocks above. Nothing else you were told about this session belongs in the note.

Reply with the new note inside <summary></summary> and nothing else."""


def p_annot(seg, fname):
    return f"""The transcript below is saved as {fname}. Write one index line, at most 25 words, that tells an agent later what this file contains, so that it can decide whether to open it. Do not include the file name.

<transcript>
{seg}
</transcript>

Reply with the line inside <annotation></annotation> and nothing else."""


def p_rebuild(segs, budget):
    return f"""The agent's context is full and must be compacted. Write a memory summary from the complete transcript so that the agent can continue its work without it. Later steps may ask for the current value of any setting. If a setting changed, keep only the latest value.

{budget.rule("")}

<transcript>
{chr(10).join(segs)}
</transcript>

Use only information from the tagged blocks above. Nothing else you were told about this session belongs in the summary.

Reply with the summary inside <summary></summary> and nothing else."""


def question(key):
    return f"What is the current value of {key[1]} for {key[0]}?"


def p_batch(state, keys, label):
    qs = "\n".join(f"{i + 1}. {question(k)}" for i, k in enumerate(keys))
    return f"""<{label}>
{state}
</{label}>

Answer each question from the {label} above. Settings can change over time; the latest value counts. If the {label} does not contain the value, answer UNKNOWN. Do not guess.

{qs}

Reply with one line per question in the form "number: value" or "number: UNKNOWN", nothing else."""


def parse_batch(text, n):
    res = ["UNKNOWN"] * n
    for m in re.finditer(r"^\s*(\d+)\s*[:.]\s*(.+?)\s*$", text, re.M):
        i = int(m.group(1)) - 1
        if 0 <= i < n:
            v = m.group(2).strip().strip("*`")
            v = re.sub(r"\s*\([^()]*\)\W*$", "", v)            # "28112 (seg_014 09:15:22)": drop a source note at the end
            res[i] = v.rsplit(":", 1)[-1].strip().strip("*`")  # some replies repeat the question
    return res


def holds(text, value):
    """Is the number in the text? Digits delimit it, not word boundaries: tight summaries write RL78728."""
    return bool(re.search(rf"(?<!\d){value}(?!\d)", text))


def grade(ans, fact):
    """Values are integers. The first number of 4 or 5 digits in the reply counts."""
    nums = re.findall(r"(?<!\d)\d{4,5}(?!\d)", (ans or "").replace(",", ""))
    if not nums:
        return "miss"
    a = nums[0]
    if a == fact["value"]:
        return "ok"
    if a in fact.get("old", []):
        return "stale"
    return "wrong"


TOOLS = {
    "OPEN": 'OPEN: <file name>   shows the full content of that file',
    "GREP": 'GREP: <regular expression>   shows matching lines from all transcript files, oldest first, at most 20 lines',
}


def do_grep(pat, segs, fnames, cap=20):
    try:
        rx = re.compile(pat, re.I)
    except re.error:
        rx = re.compile(re.escape(pat), re.I)
    hits = [f"{f}: {ln}" for f, s in zip(fnames, segs) for ln in s.split("\n")[1:] if rx.search(ln)]
    if not hits:
        return "(no matches)", 0
    txt = "\n".join(hits[:cap])
    if len(hits) > cap:
        txt += f"\n({len(hits) - cap} more matching lines not shown)"
    return txt, len(hits)


def p_tool(state, index, tool, q, history, left):
    idx = f"\n<file_index>\n{index}\n</file_index>\n" if index else ""
    hist = "".join(f"\nYou: {c}\nTool result:\n{r}\n" for c, r in history)
    rules = (f"Tool available ({left} calls left):\n{TOOLS[tool]}\n" if left else "No tool calls left. Give your final answer now.\n")
    choice = f'"ANSWER: <value>", "{tool}: ...", or "UNKNOWN"' if left else '"ANSWER: <value>" or "UNKNOWN"'
    return f"""<memory>
{state}
</memory>
{idx}
Older transcripts are stored in files. Settings can change over time; the latest value counts. A higher file number is later.

{rules}
Question: {q}
{hist}
Reply with exactly one line: {choice}. Do not guess."""


async def ask_tool(llm, model, state, index, tool, key, segs, fnames, m=4, effort="low", q=None, parse=None):
    """One agent answering one question with up to m lookups. Returns answer and trace."""
    history, trace = [], []
    q = q or question(key)
    for i in range(m + 1):
        r = await llm(model, SYS_AGENT, p_tool(state, index, tool, q, history, m - i), effort)
        lines = [ln.strip().strip("`*") for ln in r["text"].strip().split("\n") if ln.strip()]
        line = next((ln for ln in lines if re.match(r"(ANSWER|OPEN|GREP|UNKNOWN)", ln)), lines[0] if lines else "UNKNOWN")
        if line.startswith("ANSWER"):
            return line.split(":", 1)[-1].strip(), trace
        if line.startswith(tool) and i < m:
            arg = line.split(":", 1)[-1].strip().strip("\"'`")
            if tool == "OPEN":
                f = re.search(r"seg_\d+\.log", arg)
                f = f.group(0) if f else arg
                res = segs[fnames.index(f)] if f in fnames else "(no such file)"
                trace.append(["OPEN", f])
            else:
                res, n = do_grep(arg, segs, fnames)
                trace.append(["GREP", arg, n])
            history.append((line, res))
            continue
        return "UNKNOWN", trace
    return "UNKNOWN", trace
