"""Write data/synthetic.json and Problems/All.lean (run with --check in tests)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rlvr.problems import generate, render_lean  # noqa: E402


def main():
    problems = generate()
    js = json.dumps(problems, ensure_ascii=False, indent=1)
    lean = render_lean(problems)
    targets = {ROOT / "data" / "synthetic.json": js, ROOT / "Problems" / "All.lean": lean}
    for path, text in targets.items():
        if "--check" in sys.argv:
            if path.read_text(encoding="utf-8") != text:
                sys.exit(f"{path.name} is out of date: run python scripts/gen_problems.py")
        else:
            path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
