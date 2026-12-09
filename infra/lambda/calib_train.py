"""Calibrate training on this GPU: tokens/s and peak memory for the PoC's training jobs.

  --task small : Qwen2.5-0.5B full fine-tuning; CE + top-20 KL, the S3 loss shape
  --task large : Qwen2.5-1.5B full fine-tuning with gradient checkpointing (S5)
  --task s4    : one on-policy step with both models resident (S4): 0.5B student rollouts
                 without the spec, 7B teacher scoring with an ~850-token prefix, student update

Synthetic batches at the maximum length (512), so the speeds are conservative and the memory
is the worst case. Run with the train environment, for example:

  ~/venvs/train/bin/python infra/lambda/calib_train.py --task small --mb 8 --out calib/train_small_mb8.json
"""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from calib_prompts import PLACEHOLDER_SPEC, SHORT_SYSTEM, questions

STUDENT = "Qwen/Qwen2.5-0.5B-Instruct"
LARGE = "Qwen/Qwen2.5-1.5B-Instruct"
TEACHER = "Qwen/Qwen2.5-7B-Instruct"
GB = 1e9


def load_model(name: str, dtype: torch.dtype):
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM
    key = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
    return AutoModelForCausalLM.from_pretrained(name, **{key: dtype}, attn_implementation="sdpa").to("cuda")


def kd_ce_loss(logits, targets, t_idx, t_logp, alpha=0.5):
    """(1-alpha)*CE + alpha*KL(teacher top-k || student), sharing one log-softmax."""
    s_logp = F.log_softmax(logits.float(), dim=-1)
    ce = -s_logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()
    p = F.softmax(t_logp.float(), dim=-1)  # teacher top-k, renormalised
    kl = (p * (torch.log(p.clamp_min(1e-12)) - s_logp.gather(-1, t_idx))).sum(-1).mean()
    return (1 - alpha) * ce + alpha * kl


def barrier(prefix: str, n: int) -> None:
    """Start timing only when n processes are ready (used for the two-runs-at-once test)."""
    if not prefix:
        return
    Path(f"{prefix}.{os.getpid()}").touch()
    deadline = time.time() + 600
    while len(glob.glob(f"{prefix}.*")) < n and time.time() < deadline:
        time.sleep(0.2)


def train_speed(name, mb, seq, steps, warmup, grad_ckpt, barrier_prefix, barrier_n):
    model = load_model(name, torch.float32)  # fp32 master weights; bf16 autocast compute
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    vocab = model.config.vocab_size
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    gen = torch.Generator(device="cuda").manual_seed(0)
    ids = torch.randint(0, 151_000, (mb, seq), device="cuda", generator=gen)
    t_idx = torch.randint(0, 151_000, (mb, seq - 1, 20), device="cuda", generator=gen)
    t_logp = torch.randn(mb, seq - 1, 20, device="cuda", generator=gen)
    barrier(barrier_prefix, barrier_n)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for i in range(warmup + steps):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids).logits[:, :-1]
        loss = kd_ce_loss(logits, ids[:, 1:], t_idx, t_logp)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    return {
        "model": name, "params_b": round(sum(p.numel() for p in model.parameters()) / 1e9, 3),
        "vocab": vocab, "micro_batch": mb, "seq_len": seq, "grad_ckpt": grad_ckpt, "steps": steps,
        "tokens_per_s": round(mb * seq * steps / dt, 1), "step_s": round(dt / steps, 3),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
        "loss_finite": bool(torch.isfinite(loss).item()),
    }


def chat_text(tok, system, user):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def s4_step(rollouts, new_tokens, score_mb, train_mb):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(STUDENT)
    tok.padding_side = "left"
    torch.cuda.reset_peak_memory_stats()
    teacher = load_model(TEACHER, torch.bfloat16).eval()
    teacher.requires_grad_(False)
    student = load_model(STUDENT, torch.float32)
    s_vocab = student.config.vocab_size
    mem_loaded = torch.cuda.memory_allocated() / GB

    # 1) Rollouts: the student samples at temperature 1 from its raw distribution, without the spec.
    enc = tok([chat_text(tok, SHORT_SYSTEM, q) for q in questions(rollouts, seed=1)],
              return_tensors="pt", padding=True).to("cuda")
    student.eval()
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        seqs = student.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                repetition_penalty=1.0, max_new_tokens=new_tokens,
                                pad_token_id=tok.pad_token_id)
    torch.cuda.synchronize()
    roll_s = time.time() - t0
    gen_len = seqs.shape[1] - enc["input_ids"].shape[1]
    gen_tokens = int((seqs[:, -gen_len:] != tok.pad_token_id).sum())

    # 2) Teacher scoring: the same rollouts behind an ~850-token spec prefix; keep top-20.
    spec_ids = tok(PLACEHOLDER_SPEC, return_tensors="pt")["input_ids"].to("cuda")
    t_in = torch.cat([spec_ids.expand(seqs.shape[0], -1), seqs], dim=1)
    idx_parts, val_parts = [], []
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, t_in.shape[0], score_mb):
            logits = teacher(input_ids=t_in[i:i + score_mb]).logits[:, -gen_len - 1:-1]
            top = F.log_softmax(logits.float(), dim=-1).topk(20, dim=-1)
            idx_parts.append(top.indices.clamp_max(s_vocab - 1))
            val_parts.append(top.values)
            del logits, top
    torch.cuda.synchronize()
    score_s = time.time() - t0
    t_idx, t_val = torch.cat(idx_parts), torch.cat(val_parts)

    # 3) Student update on its own rollouts (forward KL to the teacher's top-20).
    student.train()
    student.config.use_cache = False
    opt = torch.optim.AdamW(student.parameters(), lr=1e-6, fused=True)
    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(0, seqs.shape[0], train_mb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = student(input_ids=seqs[i:i + train_mb]).logits[:, -gen_len - 1:-1]
        s_logp = F.log_softmax(logits.float(), dim=-1)
        p = F.softmax(t_val[i:i + train_mb], dim=-1)
        loss = (p * (torch.log(p.clamp_min(1e-12)) - s_logp.gather(-1, t_idx[i:i + train_mb]))).sum(-1).mean()
        loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    train_s = time.time() - t0

    per_rollout_s = (roll_s + score_s + train_s) / rollouts
    return {
        "rollouts": rollouts, "max_new_tokens": new_tokens, "generated_tokens": gen_tokens,
        "spec_prefix_tokens": int(spec_ids.shape[1]),
        "rollout_tok_per_s": round(gen_tokens / roll_s, 1),
        "teacher_scored_tok_per_s": round(t_in.numel() / score_s, 1),
        "rollout_s": round(roll_s, 1), "score_s": round(score_s, 1), "train_s": round(train_s, 1),
        "mem_after_load_gb": round(mem_loaded, 2),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
        "loss_finite": bool(torch.isfinite(loss).item()),
        # Plan §7: 30 rounds x 256 prompts = 7,680 rollouts per S4 run.
        "s4_run_hours_est": round(per_rollout_s * 7680 / 3600, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["small", "large", "s4"], required=True)
    ap.add_argument("--mb", type=int, default=8, help="micro-batch (sequences)")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--rollouts", type=int, default=128)
    ap.add_argument("--new-tokens", type=int, default=256)
    ap.add_argument("--barrier", default="", help="file prefix for a start barrier")
    ap.add_argument("--barrier-n", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.task == "small":
        result = train_speed(STUDENT, args.mb, args.seq, args.steps, args.warmup, False, args.barrier, args.barrier_n)
    elif args.task == "large":
        result = train_speed(LARGE, args.mb, args.seq, max(10, args.steps // 2), args.warmup, True, "", 1)
    else:
        result = s4_step(args.rollouts, args.new_tokens, score_mb=8, train_mb=8)
    result.update({"task": args.task, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                   "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / GB, 1)})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
