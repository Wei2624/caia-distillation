"""Calibrate vLLM generation on this GPU: engine start time and output tokens/s.

One model per process, because vLLM holds the GPU until the process exits. Run with the
serve environment, for example:

  ~/venvs/serve/bin/python infra/lambda/calib_gen.py --model Qwen/Qwen2.5-7B-Instruct \
      --n 512 --logprobs 20 --prefix spec --save-samples 8 --out calib/gen_teacher.json

--prefix spec  puts the ~850-token placeholder spec in the system prompt (teacher-style runs)
--prefix short uses the one-line student system prompt (student evaluation runs)
--save-samples K writes K replies with their top-k log-probs for calib_logprob_check.py
"""
import argparse
import json
import math
import subprocess
import time
from pathlib import Path

from calib_prompts import PLACEHOLDER_SPEC, SHORT_SYSTEM, questions


def gpu_info() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--logprobs", type=int, default=0, help="top-k log-probs per position (0 = none)")
    ap.add_argument("--prefix", choices=["spec", "short"], default="spec")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--eager", action="store_true", help="skip CUDA graphs and compilation (faster start)")
    ap.add_argument("--save-samples", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import os
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # see remote.sh
    import vllm
    from vllm import LLM, SamplingParams

    t0 = time.time()
    llm = LLM(
        model=args.model,
        dtype="auto",
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
        max_logprobs=max(20, args.logprobs),
        enforce_eager=args.eager,
        seed=0,
    )
    init_s = time.time() - t0

    system = PLACEHOLDER_SPEC if args.prefix == "spec" else SHORT_SYSTEM
    convs = [[{"role": "system", "content": system}, {"role": "user", "content": q}]
             for q in questions(args.n)]
    # Explicit parameters: greedy, no repetition penalty, raw log-probs requested.
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens,
                            logprobs=args.logprobs if args.logprobs > 0 else None)

    # Warm-up batch, excluded from timing. It also fills the prefix cache with the
    # system prompt, as the first batch of a real run would.
    llm.chat(convs[:8], params, use_tqdm=False)
    t1 = time.time()
    outs = llm.chat(convs, params, use_tqdm=False)
    gen_s = time.time() - t1

    out_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    prompt_tokens = sum(len(o.prompt_token_ids) for o in outs)
    hit_max = sum(1 for o in outs if o.outputs[0].finish_reason == "length")
    prefix_tokens = len(llm.get_tokenizer().encode(system))

    result = {
        "model": args.model, "prefix": args.prefix, "prefix_tokens": prefix_tokens,
        "n": args.n, "max_tokens": args.max_tokens, "logprobs": args.logprobs, "eager": args.eager,
        "gpu_mem_util": args.gpu_mem, "init_s": round(init_s, 1), "gen_s": round(gen_s, 1),
        "prompt_tokens": prompt_tokens, "output_tokens": out_tokens,
        "out_tok_per_s": round(out_tokens / gen_s, 1),
        "mean_out_len": round(out_tokens / args.n, 1),
        "frac_hit_max_tokens": round(hit_max / args.n, 3),
        "vllm": vllm.__version__, "gpu": gpu_info(),
    }

    if args.logprobs:
        # Sanity checks on the returned distribution. Under greedy decoding the chosen
        # token should be the top-ranked one, and raw (unrenormalised) top-k
        # probabilities should sum to at most 1.
        top1 = total = 0
        masses = []
        for o in outs[:64]:
            c = o.outputs[0]
            for i in range(len(c.token_ids)):
                pos = c.logprobs[i]
                ranked = sorted(pos.items(), key=lambda kv: kv[1].logprob, reverse=True)[:args.logprobs]
                top1 += int(ranked[0][0] == c.token_ids[i])
                total += 1
                masses.append(sum(math.exp(lp.logprob) for _, lp in ranked))
        result["greedy_token_is_top1"] = round(top1 / max(total, 1), 4)
        result["topk_mass_mean"] = round(sum(masses) / max(len(masses), 1), 4)
        result["topk_mass_max"] = round(max(masses) if masses else float("nan"), 4)

    if args.save_samples:
        samples = []
        for o in outs[:args.save_samples]:
            c = o.outputs[0]
            per_pos = []
            for i in range(len(c.token_ids)):
                ranked = sorted(c.logprobs[i].items(), key=lambda kv: kv[1].logprob, reverse=True)
                per_pos.append([[int(t), float(lp.logprob)] for t, lp in ranked[:max(args.logprobs, 1)]])
            samples.append({"prompt_token_ids": list(o.prompt_token_ids),
                            "token_ids": list(c.token_ids), "top_logprobs": per_pos, "text": c.text})
        sample_path = Path(args.out).with_suffix(".samples.json")
        sample_path.write_text(json.dumps(samples))
        result["samples_file"] = str(sample_path)
        result["sample_reply"] = outs[0].outputs[0].text[:400]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
