"""Ask Lean whether a tactic proof closes a theorem. This is the reward signal.

The REPL imports Mathlib once and keeps that environment, so each check costs well under a
second instead of the several seconds `lake env lean` needs to load Mathlib again.
"""
from __future__ import annotations

import queue
import re
import textwrap
from concurrent.futures import ThreadPoolExecutor

from .problems import HEADER
from .repl import LeanREPL, ReplError

# Model output is untrusted and Lean runs code while elaborating.
FORBIDDEN = re.compile(
    r"#eval|#print|#check|#reduce|run_cmd|run_elab|run_meta|\belab\b|\bmacro\b|\bsyntax\b|\binitialize\b|"
    r"\bunsafe\b|\bextern\b|IO\.|\bimport\b|open\s+Lean|\bimplemented_by\b|\bopaque\b|\baxiom\b|\bset_option\b|"
    r"\bsorry\b|\badmit\b|\bdecide\s*\+native|native_decide|\bsorryAx\b"
)


def indent_tactics(tactics: str) -> str:
    """Indent every line so the whole block stays inside the `by`. No line can start a new top-level command."""
    lines = textwrap.dedent(tactics).strip("\n").splitlines()
    return "\n".join("  " + l if l.strip() else l for l in lines)


def build_source(statement: str, tactics: str) -> str:
    return f"theorem rlvr_goal : {statement} := by\n{indent_tactics(tactics)}\n"


def acceptable(tactics: str) -> bool:
    return bool(tactics.strip()) and FORBIDDEN.search(tactics) is None


def judge_response(res: dict) -> bool:
    """True if Lean reported no error and no sorry."""
    for m in res.get("messages", []):
        if m.get("severity") == "error" or "sorry" in m.get("data", ""):
            return False
    return not res.get("sorries")


class LeanChecker:
    """A small pool of REPL workers, each with Mathlib already imported."""

    def __init__(self, repl_exe: str, project_dir: str, workers: int = 2, timeout: float = 60.0):
        self.repl_exe, self.project_dir, self.timeout = repl_exe, project_dir, timeout
        self.pool: queue.Queue = queue.Queue()
        for _ in range(workers):
            self.pool.put(self._start())
        self.executor = ThreadPoolExecutor(workers)

    def _start(self):
        repl = LeanREPL(self.repl_exe, self.project_dir, timeout=max(self.timeout, 300))
        env = repl.command(HEADER)["env"]  # slow once: imports Mathlib
        repl.timeout = self.timeout
        return repl, env

    def check(self, statement: str, tactics: str) -> bool:
        if not acceptable(tactics):
            return False
        repl, env = self.pool.get()
        try:
            res = repl._send({"cmd": build_source(statement, tactics), "env": env})
            ok = judge_response(res)
        except (ReplError, ValueError):
            repl.close()  # a hung or crashed worker is replaced
            repl, env = self._start()
            ok = False
        finally:
            self.pool.put((repl, env))
        return ok

    def check_many(self, pairs: list[tuple[str, str]]) -> list[bool]:
        return list(self.executor.map(lambda p: self.check(*p), pairs))

    def close(self) -> None:
        while not self.pool.empty():
            self.pool.get()[0].close()
        self.executor.shutdown(wait=False)
