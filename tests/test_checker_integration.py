"""Uses a real Lean REPL. Skipped unless REPL_EXE and LEAN_PROJECT are set (the CI sets them)."""
import json
import os
from pathlib import Path

import pytest

from rlvr.checker import LeanChecker

pytestmark = pytest.mark.skipif(
    not (os.environ.get("REPL_EXE") and os.environ.get("LEAN_PROJECT")), reason="needs a built Lean REPL and a Mathlib project"
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def checker():
    c = LeanChecker(os.environ["REPL_EXE"], os.environ["LEAN_PROJECT"], workers=2, timeout=120)
    yield c
    c.close()


def test_accepts_and_rejects(checker):
    assert checker.check("(2 : ℕ) + 2 = 4", "norm_num")
    assert not checker.check("(2 : ℕ) + 2 = 5", "norm_num")
    assert not checker.check("(2 : ℕ) + 2 = 4", "skip")  # leaves the goal open
    assert not checker.check("(2 : ℕ) + 2 = 4", "sorry")
    assert not checker.check("(2 : ℕ) + 2 = 4", "norm_num\n#eval 1")


def test_injection_cannot_start_a_new_command(checker):
    # indented, so Lean reads it as part of the proof and rejects it
    assert not checker.check("(2 : ℕ) + 2 = 5", "norm_num\ntheorem fake : (2 : ℕ) + 2 = 5 := rfl")


def test_all_reference_proofs_are_accepted(checker):
    problems = json.loads((ROOT / "data" / "synthetic.json").read_text(encoding="utf-8"))[:36]
    verdicts = checker.check_many([(p["statement"], p["reference"]) for p in problems])
    assert all(verdicts), [p["id"] for p, v in zip(problems, verdicts) if not v]


def test_a_wrong_tactic_is_rejected_in_every_family(checker):
    problems = json.loads((ROOT / "data" / "synthetic.json").read_text(encoding="utf-8"))[:12]
    assert not any(checker.check_many([(p["statement"], "rfl") for p in problems if p["family"] in ("ineq", "prod", "even")]))
