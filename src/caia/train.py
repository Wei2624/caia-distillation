"""Train a student on teacher replies (or gold answers) with the plan's recipe.

  --mode ce   sequence-level KD or SFT: cross-entropy on the reply text, re-tokenised by the student's
              tokenizer, so it works for any student (Qwen or SmolLM2).
  --mode kd   token-level KD: (1 - alpha) * CE + alpha * KL(teacher top-k || student), aligned on the
              teacher's own reply tokens. Qwen students only (they share the teacher's tokenizer).

Every student sees the same one-line system prompt, never the spec. Loss covers reply tokens only.
Full fine-tuning, fp32 master weights with bf16 autocast, AdamW, cosine schedule with warm-up.

    ~/venvs/train/bin/python -m caia.train --student Qwen/Qwen2.5-0.5B-Instruct \
        --replies data/teacher/smoke --mode kd --alpha 0.5 --epochs 2 --lr 3e-5 --out runs/smoke-qwen
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import read_jsonl, student_prompt

IGNORE = -100


# ---------------------------------------------------------------- data

def load_rows(replies: str, keep_only: bool):
    """Rows from a teacher folder (replies.jsonl [+ topk.npz]) or a JSONL file of {text, reply}."""
    path = Path(replies)
    if path.is_dir():
        rows = read_jsonl(path / "replies.jsonl")
        topk = None
        if (path / "topk.npz").exists():
            z = np.load(path / "topk.npz")
            topk = {"idx": z["idx"], "lp": z["lp"], "offsets": z["offsets"]}
        for k, r in enumerate(rows):
            r["_row"] = k
    else:
        rows, topk = read_jsonl(path), None
    if keep_only:
        rows = [r for r in rows if r.get("flags", {}).get("keep", True)]
    return rows, topk


def chat_prefix_ids(tok, system: str, user: str) -> list:
    text = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def end_of_turn_id(tok) -> int:
    tid = tok.convert_tokens_to_ids("<|im_end|>")
    return tid if isinstance(tid, int) and tid != tok.unk_token_id and tid is not None else tok.eos_token_id


def build_examples(tok, rows, topk, mode: str, system: str, max_len: int, vocab: int):
    eot = end_of_turn_id(tok)
    examples, dropped = [], 0
    for r in rows:
        prompt = chat_prefix_ids(tok, system, r["text"])
        kd_rows = None
        if mode == "kd":
            reply = [int(t) for t in r["token_ids"]]
            start = int(topk["offsets"][r["_row"]])
            kd_rows = list(range(start, start + len(reply)))  # teacher distribution for each reply token
            if not reply or reply[-1] != eot:
                reply.append(eot)
                kd_rows.append(None)                          # no teacher distribution for an added end token
        else:
            reply = tok(r["reply"].strip(), add_special_tokens=False)["input_ids"] + [eot]
        if len(prompt) + 8 > max_len:
            dropped += 1
            continue
        reply = reply[:max_len - len(prompt)]
        ids = prompt + reply
        labels = [IGNORE] * len(prompt) + reply
        ex = {"ids": ids, "labels": labels}
        if mode == "kd":
            # logits at position p predict token p + 1; reply token j sits at len(prompt) + j
            ex["kd"] = [(len(prompt) + j - 1, kd_rows[j]) for j in range(len(reply)) if kd_rows[j] is not None]
        examples.append(ex)
    return examples, dropped


def collate(batch, pad_id: int, topk, k: int, vocab: int, device):
    L = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), L), IGNORE, dtype=torch.long)
    attn = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["ids"])
        ids[i, :n] = torch.tensor(b["ids"])
        labels[i, :n] = torch.tensor(b["labels"])
        attn[i, :n] = 1
    out = {"ids": ids.to(device), "labels": labels.to(device), "attn": attn.to(device)}
    if topk is not None and "kd" in batch[0]:
        t_idx = torch.zeros((len(batch), L - 1, k), dtype=torch.long)
        t_lp = torch.full((len(batch), L - 1, k), -1e4, dtype=torch.float32)
        mask = torch.zeros((len(batch), L - 1), dtype=torch.bool)
        for i, b in enumerate(batch):
            if not b["kd"]:
                continue
            pos = torch.tensor([p for p, _ in b["kd"]])
            src = np.array([s for _, s in b["kd"]])
            idx = torch.from_numpy(topk["idx"][src].astype(np.int64))
            lp = torch.from_numpy(topk["lp"][src].astype(np.float32))
            lp[idx >= vocab] = -1e4              # 7B rows can name ids past the student's embedding
            t_idx[i, pos] = idx.clamp_max(vocab - 1)
            t_lp[i, pos] = lp
            mask[i, pos] = True
        out.update(t_idx=t_idx.to(device), t_lp=t_lp.to(device), kd_mask=mask.to(device))
    return out


# ---------------------------------------------------------------- loss

def losses(model, batch, alpha: float, autocast: bool):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        logits = model(input_ids=batch["ids"], attention_mask=batch["attn"]).logits[:, :-1]
    s_logp = F.log_softmax(logits.float(), dim=-1)
    targets = batch["labels"][:, 1:]
    ce_mask = targets != IGNORE
    nll = -s_logp.gather(-1, targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    ce = nll[ce_mask].mean()
    out = {"ce": ce, "loss": ce, "tokens": int(ce_mask.sum())}
    if "t_idx" in batch and alpha > 0:
        p = F.softmax(batch["t_lp"], dim=-1)                 # teacher top-k, renormalised
        kl_tok = (p * (torch.log(p.clamp_min(1e-12)) - s_logp.gather(-1, batch["t_idx"]))).sum(-1)
        kl = kl_tok[batch["kd_mask"]].mean()
        out.update(kl=kl, loss=(1 - alpha) * ce + alpha * kl)
    return out


@torch.no_grad()
def evaluate(model, examples, args, pad_id, topk, k, vocab, device, autocast):
    model.eval()
    sums = {"ce": 0.0, "kl": 0.0, "n": 0}
    for i in range(0, len(examples), args.micro_batch):
        batch = collate(examples[i:i + args.micro_batch], pad_id, topk, k, vocab, device)
        out = losses(model, batch, args.alpha, autocast)
        sums["ce"] += float(out["ce"]) * out["tokens"]
        sums["kl"] += float(out.get("kl", 0.0)) * out["tokens"]
        sums["n"] += out["tokens"]
    model.train()
    return {"dev_ce": round(sums["ce"] / max(sums["n"], 1), 4), "dev_kl": round(sums["kl"] / max(sums["n"], 1), 4)}


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--replies", required=True, help="teacher folder (replies.jsonl, topk.npz) or JSONL of {text, reply}")
    ap.add_argument("--dev", default="", help="same format, for dev loss (learning-rate pick)")
    ap.add_argument("--mode", choices=["ce", "kd"], default="ce")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=32, help="effective batch (sequences)")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    ap.add_argument("--steps", type=int, default=0, help="exactly this many optimizer steps (data cycles); "
                    "every arm gets the same number (plan §7 fairness rule)")
    ap.add_argument("--only-source", default="", help="train on rows of this source only (S1: bitext)")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (the 1.5B student)")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all-rows", action="store_true", help="ignore the teacher filters")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = device.type == "cuda"
    if autocast:
        torch.backends.cuda.matmul.allow_tf32 = True
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.student)
    import transformers
    from packaging.version import Version
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(args.student, **{dtype_key: torch.float32},
                                                 attn_implementation="sdpa").to(device)
    model.config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    vocab = model.get_input_embeddings().weight.shape[0]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_of_turn_id(tok)
    system = student_prompt()

    rows, topk = load_rows(args.replies, keep_only=not args.all_rows)
    if args.only_source:
        rows = [r for r in rows if r.get("source") == args.only_source]
    if args.mode == "kd" and topk is None:
        raise SystemExit("--mode kd needs a teacher folder with topk.npz")
    k = topk["idx"].shape[1] if topk is not None else 0
    train_ex, dropped = build_examples(tok, rows, topk, args.mode, system, args.max_len, vocab)
    dev_ex, dev_topk = [], None
    if args.dev:
        dev_rows, dev_topk = load_rows(args.dev, keep_only=not args.all_rows)
        dev_ex, _ = build_examples(tok, dev_rows, dev_topk, args.mode, system, args.max_len, vocab)
    if not train_ex:
        raise SystemExit("no training examples")

    accum = max(1, args.batch // args.micro_batch)
    steps_per_epoch = math.ceil(len(train_ex) / (args.micro_batch * accum))
    total = max(1, int(round(steps_per_epoch * args.epochs)))
    if args.steps:
        total = args.steps
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = max(1, int(args.warmup_frac * total))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, fused=device.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    align = None
    if args.mode == "kd":
        # Greedy decoding: the teacher's top-1 at each aligned position must be the reply token itself.
        hits = n = 0
        for i in range(0, min(len(train_ex), 64), args.micro_batch):
            b = collate(train_ex[i:i + args.micro_batch], pad_id, topk, k, vocab, device)
            nxt = b["ids"][:, 1:]
            m = b["kd_mask"]
            hits += int((b["t_idx"][..., 0][m] == nxt[m]).sum())
            n += int(m.sum())
        align = round(hits / max(n, 1), 4)
        print(f"kd alignment: teacher top-1 equals the reply token at {align:.2%} of positions", flush=True)
        if align < 0.9:
            raise SystemExit("teacher log-probs are misaligned with the reply tokens; not training")
    log, step, t0 = [], 0, time.time()
    order = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    first = evaluate(model, dev_ex, args, pad_id, dev_topk, k, vocab, device, autocast) if dev_ex else {}
    while step < total:
        if len(order) < args.micro_batch * accum:
            perm = list(range(len(train_ex)))
            random.shuffle(perm)
            order += perm
        acc = {"loss": 0.0, "ce": 0.0, "kl": 0.0}
        for _ in range(accum):
            mb, order = order[:args.micro_batch], order[args.micro_batch:]
            batch = collate([train_ex[i] for i in mb], pad_id, topk, k, vocab, device)
            out = losses(model, batch, args.alpha, autocast)
            (out["loss"] / accum).backward()
            for key in acc:
                acc[key] += float(out.get(key, 0.0)) / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step == 1 or step % 10 == 0 or step == total:
            entry = {"step": step, **{k2: round(v, 4) for k2, v in acc.items()}, "lr": sched.get_last_lr()[0],
                     "s": round(time.time() - t0, 1)}
            log.append(entry)
            print(json.dumps(entry), flush=True)
    metrics = {
        "student": args.student, "mode": args.mode, "alpha": args.alpha if args.mode == "kd" else 0.0,
        "lr": args.lr, "epochs": round(step * args.batch / max(len(train_ex), 1), 2), "steps": step,
        "examples": len(train_ex), "dropped": dropped, "only_source": args.only_source or None, "seed": args.seed,
        "train_seconds": round(time.time() - t0, 1), "log": log,
        "loss_first": log[0]["loss"], "loss_last": log[-1]["loss"],
        "finite": all(math.isfinite(e["loss"]) for e in log),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
        "dev_before": first, "kd_top1_matches_reply": align,
    }
    if dev_ex:
        metrics["dev_after"] = evaluate(model, dev_ex, args, pad_id, dev_topk, k, vocab, device, autocast)
    if not args.no_save:
        final = out_dir / "final"
        model.to(torch.bfloat16).save_pretrained(final, safe_serialization=True)
        tok.save_pretrained(final)
        metrics["saved"] = str(final)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k2: v for k2, v in metrics.items() if k2 != "log"}), flush=True)
    if not metrics["finite"]:
        raise SystemExit("loss is not finite")


if __name__ == "__main__":
    main()
