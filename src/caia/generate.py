"""Generate replies with vLLM for evaluation: a student under the one-line prompt, or the teacher under the spec.

    ~/venvs/serve/bin/python -m caia.generate --model runs/smoke-qwen/final --items data/dev/dev_en.jsonl \
        --sample 40 --system student --eager --out runs/smoke-qwen/dev40.jsonl

Greedy decoding, at most 220 new tokens, explicit sampling settings. Each output row carries the item's gold
fields and the rule-based flags, so checks and judges read one file.
"""
import argparse
import collections

from . import checks
from .common import read_jsonl, rng, student_prompt, write_jsonl
from .teacher_tasks import Engine, answer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--sample", type=int, default=0, help="seeded random sample of this many items")
    ap.add_argument("--system", default="student", help="student, A or B")
    ap.add_argument("--eager", action="store_true", help="skip CUDA graphs: faster start for small models")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--dtype", default="bfloat16", help="auto for AWQ/GPTQ checkpoints")
    ap.add_argument("--label", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    items = [it for path in args.items for it in read_jsonl(path)]
    if args.sample and args.sample < len(items):
        items = rng(11).sample(items, args.sample)
    engine = Engine(args.model, dry_run=args.dry_run, eager=args.eager, gpu_mem=args.gpu_mem,
                    max_model_len=args.max_model_len, dtype=args.dtype)
    system = student_prompt() if args.system == "student" else None
    version = args.system if args.system in ("A", "B") else "student"
    rows = []
    for row, _ in answer(engine, args.label or "generate", items, version, system=system):
        row["model"] = args.label or args.model
        rows.append(row)
    write_jsonl(args.out, rows)
    s = checks.summarise([{"flags": r["flags"]} for r in rows])["all"]
    print(f"generate: {len(rows)} replies from {args.model} | route ok {s['route_ok']}, route correct "
          f"{s['route_correct']}, critical {s['critical']}, mean words {s['mean_words']} | "
          f"{dict(collections.Counter(r['source'] for r in rows))} | {dict(engine.stats)}", flush=True)


if __name__ == "__main__":
    main()
