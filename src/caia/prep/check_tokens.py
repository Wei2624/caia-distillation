"""Tokenizer checks for the spec, run on the Mac.

1. Each route name must begin with a distinct token after "ROUTE: " in both tokenizer families, so one
   position yields a route probability (plan, section 3).
2. Spec length in teacher tokens, for versions A (rules) and B (rules + examples).

    .venv/bin/python -I -m caia.prep.check_tokens
"""
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "spec"
TOKDIR = ROOT / "data" / "raw" / "tokenizers"
ROUTES = ["self_serve", "account", "urgent", "human", "decline"]
TOKENIZERS = {  # one family per tokenizer; the 0.5B, 1.5B and 7B Qwen2.5 models share theirs
    "qwen2.5": "Qwen/Qwen2.5-7B-Instruct",
    "smollm2": "HuggingFaceTB/SmolLM2-360M-Instruct",
}


def load(name: str, repo: str) -> Tokenizer:
    path = hf_hub_download(repo_id=repo, filename="tokenizer.json", local_dir=TOKDIR / name)
    return Tokenizer.from_file(path)


def route_tokens(tok: Tokenizer):
    out = {}
    for r in ROUTES:
        text = f"ROUTE: {r}\nThanks"
        enc = tok.encode(text, add_special_tokens=False)
        start = text.index(r)
        pieces = [(t, o) for t, o in zip(enc.tokens, enc.offsets) if o[1] > start and o[0] < start + len(r)]
        out[r] = {"first": pieces[0][0], "all": [t for t, _ in pieces],
                  "starts_cleanly": pieces[0][1][0] >= start - 1}
    return out


def main() -> None:
    spec_a = (SPEC / "caia_spec.md").read_text()
    spec_b = spec_a + (SPEC / "caia_spec_examples.md").read_text()
    report = {}
    for name, repo in TOKENIZERS.items():
        tok = load(name, repo)
        rt = route_tokens(tok)
        firsts = [v["first"] for v in rt.values()]
        report[name] = {"routes": rt, "first_tokens_distinct": len(set(firsts)) == len(firsts),
                        "spec_tokens": {"A": len(tok.encode(spec_a).ids), "B": len(tok.encode(spec_b).ids)}}
    out = ROOT / "data" / "audit" / "tokens.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
