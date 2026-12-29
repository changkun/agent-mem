import re

import harness as H
from world import World


def test_parse_batch_forms():
    assert H.parse_batch("1: 42\n2. UNKNOWN\n3: ttl for x: 77", 3) == ["42", "UNKNOWN", "77"]
    assert H.parse_batch("1: 28112 (seg_014 09:15:22)\n2: ttl (s) for x: 77 (updated).", 2) == ["28112", "77"]


def test_grade():
    f = dict(value="4242", old=["4141"])
    assert [H.grade(a, f) for a in ("4242", "ttl for a-b-us is 4242.", "4141", "4040", "UNKNOWN", "")] == \
        ["ok", "ok", "stale", "wrong", "miss", "miss"]


def test_holds_dense_notation():
    assert H.holds("fraud: RL78728*HM68989", "78728") and H.holds("a=1234,b", "1234")
    assert not H.holds("178728 787281", "78728")


def test_truth_is_latest_value_in_text():
    for seed in range(5):
        w = World(seed, 32)
        for (s, a), f in w.truth(32).items():
            def has(j):
                return re.search(rf"\b{f['value']}\b", w.segments[j])
            assert has(f["seg"] - 1)
            assert not any(has(j) for j in range(32) if j != f["seg"] - 1)


def test_cut():
    assert H.cut("a b  c d", 3) == "a b  c"


def test_grep_cap():
    txt, n = H.do_grep("x", ["h\n" + "\n".join(["x"] * 30)], ["seg_001.log"])
    assert n == 30 and "10 more" in txt


def test_char_budget_binds_without_spaces():
    b = H.Budget(50)
    assert len(b.cut("a=1," * 100)) == 50 and "characters" in b.rule("x")
