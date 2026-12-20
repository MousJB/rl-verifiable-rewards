"""Pass rate on held-out problems, before and after training (greedy, one try per problem).

    python -m rlvr.evaluate --repl ... --project ... --adapter runs/grpo/adapter
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .checker import LeanChecker
from .problems import split
from .reward import extract_tactics, make_prompt

ROOT = Path(__file__).resolve().parent.parent


def generate_answers(model, tok, statements: list[str], device: str, max_new: int = 192, batch: int = 8) -> list[str]:
    outs = []
    for i in range(0, len(statements), batch):
        chunk = statements[i : i + batch]
        texts = [tok.apply_chat_template(make_prompt(s), tokenize=False, add_generation_prompt=True) for s in chunk]
        tok.padding_side = "left"
        enc = tok(texts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return outs


def main() -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--repl", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    problems = json.loads((ROOT / "data" / "synthetic.json").read_text(encoding="utf-8"))
    _, held_out = split(problems)
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    checker = LeanChecker(args.repl, args.project)
    result = {}
    try:
        for name, adapter in (("base", None), ("grpo", args.adapter)):
            model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float16 if args.device.startswith("cuda") else torch.float32)
            if adapter:
                model = PeftModel.from_pretrained(model, adapter)
            model = model.to(args.device).eval()
            answers = generate_answers(model, tok, [p["statement"] for p in held_out], args.device)
            tactics = [extract_tactics(a) for a in answers]
            jobs = [(p["statement"], t) for p, t in zip(held_out, tactics) if t]
            verdicts = iter(checker.check_many(jobs))
            ok = [bool(next(verdicts)) if t else False for t in tactics]
            by_family: dict[str, list[bool]] = {}
            for p, o in zip(held_out, ok):
                by_family.setdefault(p["family"], []).append(o)
            result[name] = {
                "pass_rate": sum(ok) / len(ok),
                "n": len(ok),
                "no_code": sum(t is None for t in tactics),
                "by_family": {f: sum(v) / len(v) for f, v in sorted(by_family.items())},
            }
            print(name, result[name], flush=True)
            del model
    finally:
        checker.close()
    out = ROOT / "results" / "heldout.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
