"""Check vLLM's top-20 log-probs against a Transformers forward pass of the same model.

Token-level KD (arm S3) needs the teacher's raw temperature-1 distribution. This script
recomputes it with Transformers for the replies saved by calib_gen.py --save-samples and
compares. It also reports how much probability mass the top-20 covers (plan §7).

  ~/venvs/train/bin/python infra/lambda/calib_logprob_check.py \
      --samples calib/gen_teacher.samples.json --out calib/logprob_check.json
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def load_model(name: str, dtype: torch.dtype):
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM
    key = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(name, **{key: dtype}, attn_implementation="sdpa")
    return model.to("cuda").eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    samples = json.loads(Path(args.samples).read_text())
    model = load_model(args.model, torch.bfloat16)
    k = args.k

    abs_diff, overlap, mass_hf, mass_vllm, agree = [], [], [], [], []
    with torch.no_grad():
        for s in samples:
            prompt, reply = s["prompt_token_ids"], s["token_ids"]
            keep = [t for t, pos in enumerate(s["top_logprobs"]) if len(pos) >= k]
            if not keep:
                continue
            ids = torch.tensor([prompt + reply], device="cuda")
            # Logits at position p predict token p+1, so reply token t comes from p = len(prompt)-1+t.
            logits = model(input_ids=ids).logits[0, len(prompt) - 1: len(prompt) - 1 + len(reply)]
            logp = F.log_softmax(logits.float(), dim=-1)[keep]
            v_ids = torch.tensor([[tok for tok, _ in s["top_logprobs"][t][:k]] for t in keep], device="cuda")
            v_lp = torch.tensor([[lp for _, lp in s["top_logprobs"][t][:k]] for t in keep], device="cuda")
            hf_top = logp.topk(k, dim=-1)

            abs_diff.append((logp.gather(-1, v_ids) - v_lp).abs().flatten().cpu())
            overlap.append((hf_top.indices.unsqueeze(-1) == v_ids.unsqueeze(-2)).any(-1).float().mean(-1).cpu())
            mass_hf.append(hf_top.values.exp().sum(-1).cpu())
            mass_vllm.append(v_lp.exp().sum(-1).cpu())
            chosen = torch.tensor([reply[t] for t in keep], device="cuda")
            agree.append((hf_top.indices[:, 0] == chosen).float().cpu())

    d = torch.cat(abs_diff)
    ov = torch.cat(overlap)
    mh, mv = torch.cat(mass_hf), torch.cat(mass_vllm)
    ag = torch.cat(agree)
    median_diff = d.median().item()
    p95_diff = d.quantile(0.95).item()
    mean_overlap = ov.mean().item()
    # Renormalised (processed) log-probs would sum to ~1 at every position.
    renormalised = bool((mv > 0.999).float().mean().item() > 0.95 and mh.mean().item() < 0.98)

    if median_diff <= 0.05 and mean_overlap >= 0.90 and not renormalised:
        verdict = "PASS"
    elif median_diff <= 0.15 and mean_overlap >= 0.80 and not renormalised:
        verdict = "WARN"
    else:
        verdict = "FAIL"

    result = {
        "verdict": verdict,
        "positions": int(ov.numel()),
        "median_abs_logprob_diff": round(median_diff, 4),
        "p95_abs_logprob_diff": round(p95_diff, 4),
        "mean_top20_overlap": round(mean_overlap, 4),
        "greedy_token_is_hf_argmax": round(ag.mean().item(), 4),
        "top20_mass_hf_mean": round(mh.mean().item(), 4),
        "top20_mass_hf_p05": round(mh.quantile(0.05).item(), 4),
        "top20_mass_vllm_mean": round(mv.mean().item(), 4),
        "looks_renormalised": renormalised,
        "note": "bf16 kernels differ between vLLM and Transformers, so small differences are expected.",
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if verdict == "FAIL":
        raise SystemExit("log-prob check FAILED: vLLM's log-probs do not match the raw distribution")


if __name__ == "__main__":
    main()
