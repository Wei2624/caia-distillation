"""GPTQ 4-bit weights for a trained student (plan §9, the Q systems): W4A16, group size 128, lm_head kept in
bf16. Calibration text is the student's own training format: one-line prompt, client message, teacher reply.

    ~/venvs/train/bin/python -m caia.quantize --model runs/S3-s0/final --calib data/teacher/transfer \
        --out runs/S3-s0-gptq/final

The output is a compressed-tensors checkpoint that vLLM serves with its 4-bit kernels (caia.generate --dtype auto).
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from .common import read_jsonl, student_prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--calib", required=True, help="teacher folder (replies.jsonl) or a replies JSONL")
    ap.add_argument("--n", type=int, default=256, help="calibration sequences")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import transformers
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(args.model, **{dtype_key: torch.bfloat16})

    calib = Path(args.calib)
    rows = read_jsonl(calib / "replies.jsonl" if calib.is_dir() else calib)
    rows = [r for r in rows if r.get("flags", {}).get("keep", True)]
    random.Random(0).shuffle(rows)
    system = student_prompt()
    texts = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": r["text"]},
                                      {"role": "assistant", "content": r["reply"]}], tokenize=False)
             for r in rows[:args.n]]
    ds = Dataset.from_dict({"text": texts}).map(
        lambda b: tok(b["text"], truncation=True, max_length=args.max_len, add_special_tokens=False),
        batched=True, remove_columns=["text"])

    t0 = time.time()
    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
    oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=args.max_len, num_calibration_samples=len(texts))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9
    info = {"model": args.model, "scheme": "W4A16", "calibration_sequences": len(texts), "seconds": round(time.time() - t0, 1),
            "weights_gb": round(size, 3), "out": str(out)}
    (out.parent / "quantize.json").write_text(json.dumps(info, indent=2))
    print("quantize: " + json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
