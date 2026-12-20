import json
import subprocess
import sys
from pathlib import Path

import pytest

from rlvr.checker import acceptable, build_source, indent_tactics, judge_response
from rlvr.problems import generate, split
from rlvr.reward import completion_text, extract_tactics, make_prompt, make_reward_fn

ROOT = Path(__file__).resolve().parent.parent


def test_extract_tactics():
    assert extract_tactics("Sure:\n```lean\nintro x\nomega\n```") == "intro x\nomega"
    assert extract_tactics("no block") is None
    assert extract_tactics("```lean\ntheorem goal : 1 = 1 := by\n  norm_num\n```") == "  norm_num"
    assert extract_tactics("```lean\n\n```") is None


def test_completion_text_shapes():
    assert completion_text("abc") == "abc"
    assert completion_text([{"role": "assistant", "content": "xyz"}]) == "xyz"


def test_indent_keeps_everything_inside_the_proof():
    src = build_source("1 = 1", "norm_num\n#eval 1")
    assert all(l.startswith("  ") for l in src.splitlines()[1:] if l.strip())  # no column-0 command
    assert indent_tactics("a\n  b") == "  a\n    b"


@pytest.mark.parametrize(
    "tactics,ok",
    [
        ("norm_num", True),
        ("intro x\nomega", True),
        ("", False),
        ("sorry", False),
        ("exact?", True),
        ("#eval IO.println 1", False),
        ("run_cmd Lean.logInfo \"x\"", False),
        ("import Lean", False),
        ("native_decide", False),
        ("decide +native", False),
        ("set_option maxRecDepth 100000 in simp", False),
    ],
)
def test_acceptable(tactics, ok):
    assert acceptable(tactics) is ok


def test_judge_response():
    assert judge_response({"env": 3})
    assert judge_response({"messages": [{"severity": "info", "data": "Try this"}]})
    assert not judge_response({"messages": [{"severity": "error", "data": "unsolved goals"}]})
    assert not judge_response({"messages": [{"severity": "warning", "data": "declaration uses 'sorry'"}]})
    assert not judge_response({"sorries": [{"goal": "x"}]})


def test_reward_fn_scores_and_logs(tmp_path):
    seen = []

    def fake(pairs):
        seen.extend(pairs)
        return [t == "norm_num" for _, t in pairs]

    log = tmp_path / "r.csv"
    fn = make_reward_fn(fake, log)
    comps = ["```lean\nnorm_num\n```", "no code at all", "```lean\nsimp\n```", [{"role": "assistant", "content": "```lean\nnorm_num\n```"}]]
    r = fn(prompts=[""] * 4, completions=comps, statement=["a", "b", "c", "d"])
    assert r == [1.0, 0.0, 0.0, 1.0]
    assert [s for s, _ in seen] == ["a", "c", "d"]  # the answer without code never reaches Lean
    rows = log.read_text().splitlines()
    assert rows[0] == "call,mean_reward,n,no_code" and rows[1] == "1,0.5000,4,1"


def test_prompt_is_chat():
    p = make_prompt("1 = 1")
    assert [m["role"] for m in p] == ["system", "user"] and "1 = 1" in p[1]["content"]


def test_problems():
    ps = generate()
    assert len(ps) >= 200
    assert len({p["statement"] for p in ps}) == len(ps)
    train, ev = split(ps)
    assert len(ev) == 40 and not ({p["id"] for p in train} & {p["id"] for p in ev})
    assert {p["family"] for p in ev} == {p["family"] for p in train}


def test_generated_files_are_in_sync():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_problems.py"), "--check"], check=True)
    assert json.loads((ROOT / "data" / "synthetic.json").read_text(encoding="utf-8"))
