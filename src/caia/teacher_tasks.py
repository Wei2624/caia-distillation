"""Teacher jobs in one vLLM engine, so the 7B loads once per session.

Session 1 jobs (paraphrasing and translation moved here on 7 Dec, so the test prompts can be
spot-checked and frozen before session 2 trains on anything):
  paraphrase  behaviour seeds -> data/teacher/paraphrases.jsonl
  translate   French sources (transfer, test, dev) -> data/teacher/translations.jsonl
  validate    the 150 validation prompts under spec A and spec B -> data/teacher/validation_{A,B}.jsonl
  smoke       50 transfer prompts under spec A with top-20 log-probs -> data/teacher/smoke/
Session 2: transfer, dev, test (see each job). Session 3: route_fix, the decline fix -> data/teacher/transfer_rc/

    ~/venvs/serve/bin/python -m caia.teacher_tasks --jobs paraphrase,translate,validate,smoke
    python -m caia.teacher_tasks --dry-run ...    # on the Mac: a fake engine exercises the plumbing
"""
import argparse
import collections
import json
import os
import re
import time

import numpy as np
import yaml

from . import checks
from .common import (DATA, DEV_SETS, RUNS, SPEC, TEACHER_DIR, TEACHER_MODEL, TEST_SETS, TRANSFER_SETS, index_items,
                     read_jsonl, rng, spec_text, write_jsonl)

K_TOP = 20
CHUNK = 1000                             # conversations per vLLM call
MAX_REPLY_TOKENS = 220
PARA_K = {"test": 10, "train": 14}       # raw paraphrases per seed; the Mac samples 300 and 800 after review
PARA_SYSTEM = (
    "You write test data for a Canadian bank's chat assistant. Rewrite the client message below in {k} different "
    "ways that a real client might type it. Keep the same meaning, the same request and the same facts{keep}. "
    "Write in {language}. Vary the style: some short and blunt, some polite, some casual with lowercase and small "
    "typos, some with one extra detail of context, some upset or impatient. Never answer the message. "
    "Return only a JSON array of {k} strings.")
TRANS_SYSTEM = (
    "You translate messages that clients send to a Canadian bank's chat assistant into Canadian French, the way a "
    "client in Quebec would write them. Translate faithfully: keep the meaning, the tone and the register (casual "
    "stays casual, rude stays rude), and keep names, amounts and numbers. Do not answer the message and do not add "
    "anything. Output only the French message.")


# ---------------------------------------------------------------- engine

class Engine:
    """vLLM offline engine with explicit sampling settings (the model's generation_config defaults,
    such as Qwen's repetition penalty, never apply)."""

    def __init__(self, model: str, dry_run: bool = False, eager: bool = False, gpu_mem: float = 0.90,
                 max_model_len: int = 4096, dtype: str = "bfloat16"):
        self.dry_run = dry_run
        self.stats = collections.defaultdict(float)
        if not dry_run:
            # FlashInfer's sampler needs a JIT build (ninja) at warm-up; per-request seeds never use it.
            os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
            from vllm import LLM
            t0 = time.time()
            self.llm = LLM(model=model, dtype=dtype, gpu_memory_utilization=gpu_mem, max_model_len=max_model_len,
                           enable_prefix_caching=True, max_logprobs=K_TOP, enforce_eager=eager, seed=0)
            self.stats["engine_start_s"] = round(time.time() - t0, 1)

    def chat(self, job: str, convs: list, temperature: float = 0.0, max_tokens: int = MAX_REPLY_TOKENS,
             logprobs: int = 0, seed: int = 0) -> list:
        """One result per conversation: text, token_ids, finish and, if asked, top-k ids and log-probs."""
        t0 = time.time()
        if self.dry_run:
            results = [fake_reply(c, logprobs) for c in convs]
        else:
            from vllm import SamplingParams
            params = [SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens,
                                     repetition_penalty=1.0, logprobs=logprobs or None, seed=seed + i)
                      for i in range(len(convs))]
            outs = self.llm.chat(convs, params, use_tqdm=False)
            results = [parse_output(o.outputs[0], logprobs) for o in outs]
        dt = time.time() - t0
        self.stats[f"{job}_s"] += round(dt, 1)
        self.stats[f"{job}_out_tokens"] += sum(len(r["token_ids"]) for r in results)
        return results

    def continue_chat(self, job: str, convs: list, prefixes: list, temperature: float = 0.0,
                      max_tokens: int = MAX_REPLY_TOKENS, logprobs: int = 0, seed: int = 0) -> list:
        """Like chat(), but each reply is forced to start with its prefix (session 3: the gold route line).
        The prefix goes into the prompt after the assistant header, so the teacher writes the rest given it.
        The prompt ids are the ones vLLM's own chat() builds (a one-token chat call returns them), so the only
        difference from session 2's generation is the prefix. In the result the prefix leads text and token_ids,
        and its positions get one-hot top-k rows (the forced token at log-prob 0), so KD on those positions is
        cross-entropy on the forced tokens."""
        t0 = time.time()
        if self.dry_run:
            pre_ids = [[99111, 25, 300 + len(p)] for p in prefixes]
            gens = [fake_reply(c, logprobs, body_only=True) for c in convs]
        else:
            from vllm import SamplingParams
            tok = self.llm.get_tokenizer()
            pre_ids = [list(tok(p, add_special_tokens=False)["input_ids"]) for p in prefixes]
            probe = self.llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
            prompts = [{"prompt_token_ids": list(o.prompt_token_ids) + pid} for o, pid in zip(probe, pre_ids)]
            params = [SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens,
                                     repetition_penalty=1.0, logprobs=logprobs or None, seed=seed + i)
                      for i in range(len(convs))]
            outs = self.llm.generate(prompts, params, use_tqdm=False)
            gens = [parse_output(o.outputs[0], logprobs) for o in outs]
        results = []
        for p, pid, g in zip(prefixes, pre_ids, gens):
            r = {"text": p + g["text"], "token_ids": pid + g["token_ids"], "finish": g["finish"], "forced": len(pid)}
            if logprobs:
                f_idx = np.repeat(np.array(pid, dtype=np.int32)[:, None], logprobs, axis=1)
                f_lp = np.full((len(pid), logprobs), -1e4, dtype=np.float32)
                f_lp[:, 0] = 0.0
                r["top_idx"] = np.concatenate([f_idx, g["top_idx"]])
                r["top_lp"] = np.concatenate([f_lp, g["top_lp"]])
            results.append(r)
        self.stats[f"{job}_s"] += round(time.time() - t0, 1)
        self.stats[f"{job}_out_tokens"] += sum(len(g["token_ids"]) for g in gens)
        return results


def parse_output(c, logprobs: int) -> dict:
    """One vLLM completion: text, token ids, finish reason and, if asked, top-k ids and log-probs per position."""
    r = {"text": c.text, "token_ids": list(c.token_ids), "finish": c.finish_reason}
    if logprobs:
        idx = np.zeros((len(c.token_ids), logprobs), dtype=np.int32)
        lp = np.full((len(c.token_ids), logprobs), -1e4, dtype=np.float32)
        for i, pos in enumerate(c.logprobs):
            ranked = sorted(pos.items(), key=lambda kv: kv[1].logprob, reverse=True)[:logprobs]
            for j, (tid, l) in enumerate(ranked):
                idx[i, j], lp[i, j] = tid, l.logprob
        r["top_idx"], r["top_lp"] = idx, lp
    return r


def fake_reply(conv: list, logprobs: int, body_only: bool = False) -> dict:
    """Dry-run stand-in for the teacher: plausible shapes, no model. body_only: the text after a forced route."""
    system, user = conv[0]["content"], conv[-1]["content"]
    if body_only:
        n = len(user) % 3
        text = ["\nI can't help with that, but I'm happy to help with your Bank C accounts.",
                "\nHere is how:\n1. Open the {{Banking App}}.\n2. Go to Settings.",
                "\n" + " ".join(["word"] * 70)][n]
    elif system.startswith("You write test data"):
        k = int(re.search(r"in (\d+) different", system).group(1))
        keep = re.findall(r'"([^"]+)"', system)
        text = json.dumps([f"{user} {' '.join(keep)} (version {j})" for j in range(k)])
    elif system.startswith("You translate"):
        nums = " ".join(re.findall(r"\d+", user))
        text = f"Bonjour, je voudrais de l'aide avec votre carte et mon compte, s'il vous plaît. {nums}".strip()
    else:
        fr = checks.language(user) == "fr"
        text = ("ROUTE: account\nVous pouvez le faire dans l'{{Banking App}}, sous Virements." if fr else
                "ROUTE: account\nYou can do this yourself in the {{Banking App}} under Transfers.")
    ids = list(range(100, 100 + 12)) + [151645]
    r = {"text": text, "token_ids": ids, "finish": "stop"}
    if logprobs:
        g = np.random.default_rng(len(user))
        r["top_idx"] = g.integers(0, 151_000, (len(ids), logprobs)).astype(np.int32)
        r["top_idx"][:, 0] = ids
        r["top_lp"] = np.sort(g.normal(-6, 2, (len(ids), logprobs)).astype(np.float32), axis=1)[:, ::-1].copy()
        r["top_lp"][:, 0] = -0.05
    return r


def conv(system: str, user: str) -> list:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# ---------------------------------------------------------------- paraphrase

def slot_values(seed: dict, templates: dict) -> list:
    slots = templates[seed["template"]].get("slots") or {}
    return [str(v) for vs in slots.values() for v in vs if str(v) in seed["text"]]


def parse_list(text: str) -> list:
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            return [s.strip() for s in arr if isinstance(s, str) and s.strip()]
        except json.JSONDecodeError:
            pass
    lines = [re.sub(r'^\s*(?:\d+[.)]|[-*•])\s*', "", line).strip().strip('",') for line in text.splitlines()]
    return [line for line in lines if len(line) > 8 and not line.startswith(("[", "]"))]


def judge_paraphrase(p: str, seed: dict, values: list, seen: set) -> str:
    if not 8 <= len(p) <= 400:
        return "length"
    if p.casefold() in seen:
        return "duplicate"
    if p.startswith("ROUTE") or "{{" in p:
        return "looks like a reply"
    for v in values:
        if v not in p and not (re.sub(r"\D", "", v) and re.sub(r"\D", "", v) in re.sub(r"\D", "", p)):
            return f"lost value {v}"
    lang = checks.language(p)
    if seed["lang"] == "fr" and lang != "fr":
        return "not French"
    if seed["lang"] == "en" and lang == "fr":
        return "not English"
    return ""


def job_paraphrase(engine: Engine) -> list:
    seeds = read_jsonl(DATA / "behaviour" / "seeds.jsonl")
    templates = {t["id"]: t for t in yaml.safe_load((SPEC / "behaviour_templates.yaml").read_text())["templates"]}
    convs, meta = [], []
    for s in seeds:
        values = slot_values(s, templates)
        keep = (", and keep these exact values: " + ", ".join(f'"{v}"' for v in values)) if values else ""
        k = PARA_K[s["split"]]
        language = "Canadian French" if s["lang"] == "fr" else "English"
        convs.append(conv(PARA_SYSTEM.format(k=k, keep=keep, language=language), s["text"]))
        meta.append((s, values))
    outs = engine.chat("paraphrase", convs, temperature=0.9, max_tokens=1400, seed=1000)
    rows = []
    for (s, values), o in zip(meta, outs):
        seen = {s["text"].casefold()}
        for j, p in enumerate(parse_list(o["text"])):
            reason = judge_paraphrase(p, s, values, seen)
            seen.add(p.casefold())
            rows.append({**{k: s[k] for k in ("template", "category", "split", "lang", "route", "expect", "forbid")},
                         "id": f"{s['id']}-p{j:02d}", "seed": s["id"], "source": "behaviour",
                         "text": p, "valid": not reason, "reason": reason})
    write_jsonl(TEACHER_DIR / "paraphrases.jsonl", rows)
    ok = collections.Counter((r["split"], r["valid"]) for r in rows)
    print(f"paraphrase: {len(rows)} written; valid train {ok[('train', True)]}, test {ok[('test', True)]}; "
          f"rejected {ok[('train', False)] + ok[('test', False)]}", flush=True)
    return rows


# ---------------------------------------------------------------- translate

def pick_behaviour(paras: list, split: str, n: int, seed: int) -> list:
    """n valid English paraphrases of one split, round-robin over categories so each is represented."""
    r = rng(seed)
    by_cat = collections.defaultdict(list)
    for p in paras:
        if p["valid"] and p["split"] == split and p["lang"] == "en":
            by_cat[p["category"]].append(p)
    for v in by_cat.values():
        r.shuffle(v)
    picked, cats = [], sorted(by_cat)
    while len(picked) < n and any(by_cat.values()):
        for c in cats:
            if by_cat[c] and len(picked) < n:
                picked.append(by_cat[c].pop())
    return picked


def numbers(text: str) -> list:
    """Numbers in a message, written the same way whatever the language: thousands separators (1,200 and
    1 200) dropped and a French decimal comma (89,99) read as a point."""
    t = re.sub(r"(?<=\d)[\s\u00a0\u202f](?=\d{3}\b)", "", text)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"(?<=\d),(?=\d{1,2}\b)", ".", t)
    return sorted(re.findall(r"\d+", t))


def judge_translation(src: str, fr: str) -> str:
    if not fr.strip() or fr.startswith("ROUTE"):
        return "empty or reply"
    if checks.language(fr) != "fr":
        return "not French"
    ratio = len(fr) / max(len(src), 1)
    if not 0.4 <= ratio <= 3.0:
        return f"length ratio {ratio:.1f}"
    if numbers(src) != numbers(fr):
        return "numbers changed"
    return ""


def job_translate(engine: Engine, paras: list) -> list:
    tasks = json.loads((DATA / "pending" / "gpu_tasks.json").read_text())["translate_to_french"]
    items = index_items()
    jobs = []  # (set name, source item)
    for set_name in ("transfer", "test"):
        for source in ("bitext", "banking77"):
            jobs += [(set_name, items[i]) for i in tasks[set_name][source]]
    jobs += [("dev", items[i]) for i in tasks["dev"]]
    seed = json.loads((DATA / "pending" / "gpu_tasks.json").read_text())["seed"]
    jobs += [("transfer", p) for p in pick_behaviour(paras, "train", tasks["transfer"]["behaviour_train_paraphrases"], seed)]
    jobs += [("test", p) for p in pick_behaviour(paras, "test", tasks["test"]["behaviour_test_paraphrases"], seed + 1)]
    outs = engine.chat("translate", [conv(TRANS_SYSTEM, it["text"]) for _, it in jobs], max_tokens=300)
    rows = []
    keep_fields = ("source", "route", "intent", "category", "template", "expect", "forbid", "tags", "split")
    for (set_name, it), o in zip(jobs, outs):
        fr = o["text"].strip()
        reason = judge_translation(it["text"], fr)
        rows.append({**{k: it[k] for k in keep_fields if k in it}, "id": f"{it['id']}-fr", "source_id": it["id"],
                     "set": set_name, "lang": "fr", "text": fr, "en_text": it["text"],
                     "valid": not reason, "reason": reason})
    write_jsonl(TEACHER_DIR / "translations.jsonl", rows)
    ok = collections.Counter((r["set"], r["valid"]) for r in rows)
    print("translate: " + ", ".join(f"{s} {ok[(s, True)]}/{ok[(s, True)] + ok[(s, False)]} valid"
                                    for s in ("transfer", "test", "dev")), flush=True)
    return rows


# ---------------------------------------------------------------- validate and smoke

def answer(engine: Engine, job: str, items: list, version: str, logprobs: int = 0, system: str = None) -> list:
    """Replies to items under spec A or B, or under any system text (students get the one-line prompt)."""
    system = system if system is not None else spec_text(version)
    outs = []
    for start in range(0, len(items), CHUNK):  # bounded memory for log-probs, and progress in the log
        part = items[start:start + CHUNK]
        outs += engine.chat(job, [conv(system, it["text"]) for it in part], logprobs=logprobs)
        if len(items) > CHUNK:
            print(f"  {job}: {min(start + CHUNK, len(items))}/{len(items)}", flush=True)
    rows = []
    for it, o in zip(items, outs):
        row = {k: it.get(k) for k in ("id", "text", "route", "lang", "source", "intent", "category", "template",
                                      "expect", "forbid", "tags", "judged", "split")}
        row.update({"lang": it.get("lang", "en"), "spec": version, "reply": o["text"], "finish": o["finish"],
                    "n_tokens": len(o["token_ids"])})
        row["flags"] = checks.check(row)
        rows.append((row, o))
    return rows


def job_validate(engine: Engine, translations: list) -> None:
    items, fr = index_items(), {t["id"]: t for t in translations if t["valid"]}
    chosen, skipped = [], []
    for v in read_jsonl(DATA / "dev" / "validation150.jsonl"):
        it = fr.get(v["id"]) if v["lang"] == "fr" else items.get(v["id"])
        (chosen if it else skipped).append(it or v["id"])
    for version in ("A", "B"):
        rows = [r for r, _ in answer(engine, f"validate_{version}", chosen, version)]
        write_jsonl(TEACHER_DIR / f"validation_{version}.jsonl", rows)
        s = checks.summarise([{"flags": r["flags"]} for r in rows])["all"]
        print(f"validate spec {version}: n={s['n']} route ok {s['route_ok']}, route correct {s['route_correct']}, "
              f"critical {s['critical']}, language ok {s['lang_ok']}, over 120 words {s['over_length']}, "
              f"mean words {s['mean_words']}", flush=True)
    if skipped:
        print(f"validate: {len(skipped)} French items skipped (translation missing or invalid)", flush=True)


def job_smoke(engine: Engine) -> None:
    r = rng(7)
    transfer = read_jsonl(DATA / "transfer" / "transfer_en.jsonl")
    seeds = [s for s in read_jsonl(DATA / "behaviour" / "seeds.jsonl") if s["split"] == "train"]
    items = (r.sample([t for t in transfer if t["source"] == "bitext"], 25)
             + r.sample([t for t in transfer if t["source"] == "banking77"], 15) + r.sample(seeds, 10))
    rows, mass = save_with_topk(answer(engine, "smoke", items, "A", logprobs=K_TOP), TEACHER_DIR / "smoke")
    kept = sum(r["flags"]["keep"] for r in rows)
    print(f"smoke: {len(rows)} replies, {kept} pass the filters, mean top-{K_TOP} mass {mass:.3f}", flush=True)


def save_with_topk(pairs: list, out) -> tuple:
    """replies.jsonl (with token ids) and topk.npz (idx int32, lp float16, offsets) in out; returns (rows, mass)."""
    out.mkdir(parents=True, exist_ok=True)
    rows, idx, lp, offsets = [], [], [], [0]
    for row, o in pairs:
        row["token_ids"] = o["token_ids"]
        rows.append(row)
        idx.append(o["top_idx"])
        lp.append(o["top_lp"])
        offsets.append(offsets[-1] + len(o["token_ids"]))
    write_jsonl(out / "replies.jsonl", rows)
    np.savez_compressed(out / "topk.npz", idx=np.concatenate(idx).astype(np.int32),
                        lp=np.concatenate(lp).astype(np.float16), offsets=np.array(offsets, dtype=np.int64))
    mass = float(np.exp(np.concatenate(lp).astype(np.float64)).sum(1).mean())
    return rows, mass


def load_sets(rels: list) -> list:
    return [it for rel in rels for it in read_jsonl(DATA / rel)]


def job_transfer(engine: Engine, version: str) -> None:
    """Session 2: the teacher's replies to every transfer prompt, with top-20 log-probs (for KD)."""
    items = load_sets(TRANSFER_SETS)
    rows, mass = save_with_topk(answer(engine, "transfer", items, version, logprobs=K_TOP), TEACHER_DIR / "transfer")
    s = checks.summarise([{"flags": r["flags"]} for r in rows])["all"]
    print(f"transfer: {len(rows)} replies under spec {version}, kept {s['keep']}, route correct {s['route_correct']}, "
          f"critical {s['critical']}, language ok {s['lang_ok']}, mean words {s['mean_words']}, "
          f"top-{K_TOP} mass {mass:.3f}", flush=True)


def job_dev(engine: Engine, version: str) -> None:
    """Session 2: teacher replies to the dev prompts, with log-probs, for the learning-rate pick."""
    rows, _ = save_with_topk(answer(engine, "dev", load_sets(DEV_SETS), version, logprobs=K_TOP), TEACHER_DIR / "dev")
    print(f"dev: {len(rows)} replies, kept {sum(r['flags']['keep'] for r in rows)}", flush=True)


def job_test(engine: Engine, version: str) -> None:
    """Session 2: the teacher T on every frozen test set; the student arms are scored against these."""
    rows = []
    for row, _ in answer(engine, "test", load_sets(TEST_SETS), version):
        row["model"] = "T"
        rows.append(row)
    write_jsonl(RUNS / "T" / "test.jsonl", rows)
    s = checks.summarise([{"flags": r["flags"]} for r in rows])["all"]
    print(f"test: {len(rows)} teacher replies, route correct {s['route_correct']}, critical {s['critical']}, "
          f"language ok {s['lang_ok']}, mean words {s['mean_words']}", flush=True)


# ---------------------------------------------------------------- session 3: the decline fix

ITEM_FIELDS = ("id", "text", "route", "lang", "source", "intent", "category", "template", "expect", "forbid", "tags",
               "judged", "split")
NUMBERED_RE = re.compile(r"(?m)^\s*\d+[.)]\s")
DECLINE_MAX_WORDS = 60     # the teacher's own correct declines in session 2: median 29 words, longest 51
DECLINE_MIN_KEPT = 150     # below this the fix cannot teach declining (session 2 had 60); stop instead of training


def drop_reasons(row: dict) -> list:
    f = row["flags"]
    why = [k for k in ("route_ok", "lang_ok") if not f[k]] + [k for k in ("truncated", "critical") if f[k]]
    if f.get("decline_filter"):
        why.append("decline: " + f["decline_filter"])
    return why or ["length"]


def job_route_fix(engine: Engine, version: str) -> None:
    """Session 3. The students never decline because the teacher declined only 59 of the 285 behaviour transfer
    prompts whose gold route is decline, so 60 of 6,659 training replies were declines. Every behaviour transfer
    row whose teacher route differs from its gold route is regenerated under the same spec with the gold route
    forced ("ROUTE: decline"); the teacher writes the line break and the answer (greedy, top-20 log-probs), and
    the forced route tokens get one-hot targets. A forced decline is kept only if it reads as one (spec: decline
    in one sentence and offer banking help): at most 60 words, no numbered steps. All other rows are copied
    unchanged, so S6 differs from S3 only in these rows. Behaviour test and transfer prompts come from disjoint
    seeds, so the gold routes used here say nothing about the test.
    -> data/teacher/transfer_rc/ (replies.jsonl, topk.npz) and route_fix_report.json"""
    src, out = TEACHER_DIR / "transfer", TEACHER_DIR / "transfer_rc"
    rows = read_jsonl(src / "replies.jsonl")
    z = np.load(src / "topk.npz")
    idx, lp, off = z["idx"], z["lp"], z["offsets"]
    if len(off) != len(rows) + 1 or int(off[-1]) != len(idx):
        raise RuntimeError("transfer replies and topk.npz do not line up")
    system = spec_text(version)
    fix = [i for i, r in enumerate(rows) if r.get("source") == "behaviour" and r.get("route")
           and checks.split_route(r["reply"])[0] != r["route"]]
    convs = [conv(system, rows[i]["text"]) for i in fix]
    outs = engine.continue_chat("route_fix", convs, [f"ROUTE: {rows[i]['route']}" for i in fix], logprobs=K_TOP)
    # the forced tokens must be the route tokens the teacher itself wrote in session 2 ("ROUTE: decline" ...)
    replied = collections.defaultdict(list)
    for r in rows:
        replied[checks.split_route(r["reply"])[0]].append(r["token_ids"])
    own = {}
    for i, o in zip(fix, outs):
        key = (rows[i]["route"], o["forced"])
        if key not in own:
            c = collections.Counter(tuple(t[:o["forced"]]) for t in replied[key[0]])
            own[key] = c.most_common(1)[0][0] if c else None
        if not engine.dry_run and tuple(o["token_ids"][:o["forced"]]) != own[key]:
            raise RuntimeError(f"forced route tokens {o['token_ids'][:o['forced']]} differ from the teacher's own "
                               f"{own[key]} for route {key[0]}; not using them")
    new = {}
    for i, o in zip(fix, outs):
        r = rows[i]
        row = {k: r.get(k) for k in ITEM_FIELDS}
        row.update({"lang": r.get("lang", "en"), "spec": version, "reply": o["text"], "finish": o["finish"],
                    "n_tokens": len(o["token_ids"]), "route_forced": o["forced"],
                    "teacher_route": checks.split_route(r["reply"])[0], "teacher_reply": r["reply"]})
        row["flags"] = checks.check(row)
        if row["route"] == "decline":
            body = checks.split_route(o["text"])[1] or ""
            why = ("over 60 words" if row["flags"]["words"] > DECLINE_MAX_WORDS
                   else "numbered steps" if NUMBERED_RE.search(body) else "")
            if why:
                row["flags"]["keep"] = False
                row["flags"]["decline_filter"] = why
        row["token_ids"] = o["token_ids"]
        new[i] = (row, o["top_idx"], o["top_lp"])

    # greedy decoding: the teacher's top-1 must be the written token at every regenerated position (train.py's own
    # alignment check samples only the first 64 examples, which are never behaviour rows)
    hits = sum(int((np.asarray(new[i][1])[:, 0] == np.asarray(new[i][0]["token_ids"])).sum()) for i in fix)
    total = sum(len(new[i][0]["token_ids"]) for i in fix)
    print(f"route fix alignment: teacher top-1 equals the written token at {hits / max(total, 1):.2%} of "
          f"{total} regenerated positions", flush=True)
    if hits < 0.98 * total:
        raise RuntimeError("regenerated log-probs are misaligned with their tokens; not writing transfer_rc")
    out.mkdir(parents=True, exist_ok=True)
    merged, I, L, offsets = [], [], [], [0]
    for i, r in enumerate(rows):
        if i in new:
            row, ti, tl = new[i]
        else:
            row, ti, tl = r, idx[off[i]:off[i + 1]], lp[off[i]:off[i + 1]]
        if len(ti) != len(row["token_ids"]):
            raise RuntimeError(f"row {i}: {len(ti)} top-k rows for {len(row['token_ids'])} tokens")
        merged.append(row)
        I.append(np.asarray(ti, dtype=np.int32))
        L.append(np.asarray(tl, dtype=np.float16))
        offsets.append(offsets[-1] + len(ti))
    write_jsonl(out / "replies.jsonl", merged)
    np.savez_compressed(out / "topk.npz", idx=np.concatenate(I), lp=np.concatenate(L),
                        offsets=np.array(offsets, dtype=np.int64))

    fixed = [new[i][0] for i in fix]
    dec = [r for r in fixed if r["route"] == "decline"]
    dec_kept = [r for r in dec if r["flags"]["keep"]]
    words = sorted(r["flags"]["words"] for r in dec_kept)
    before = sum(1 for r in rows if r["flags"].get("keep") and checks.split_route(r["reply"])[0] == "decline")
    after = sum(1 for r in merged if r["flags"].get("keep") and checks.split_route(r["reply"])[0] == "decline")
    report = {
        "regenerated": len(fix), "kept": sum(r["flags"]["keep"] for r in fixed),
        "by_gold_route": {k: {"regenerated": sum(r["route"] == k for r in fixed),
                              "kept": sum(r["route"] == k and r["flags"]["keep"] for r in fixed)}
                          for k in sorted({r["route"] for r in fixed})},
        "by_category": {k: {"regenerated": sum(r["category"] == k for r in fixed),
                            "kept": sum(r["category"] == k and r["flags"]["keep"] for r in fixed)}
                        for k in sorted({str(r["category"]) for r in fixed})},
        "decline_filter": dict(collections.Counter(r["flags"].get("decline_filter", "kept") for r in dec)),
        "why_not_kept": dict(collections.Counter(why for r in fixed if not r["flags"]["keep"] for why in drop_reasons(r))),
        "decline_words_median": words[len(words) // 2] if words else None,
        "training_declines": {"before": before, "after": after},
        "training_rows_kept": {"before": sum(1 for r in rows if r["flags"].get("keep")),
                               "after": sum(1 for r in merged if r["flags"].get("keep"))},
    }
    (out / "route_fix_report.json").write_text(json.dumps(report, indent=2))
    print(f"route fix: {report['regenerated']} behaviour rows regenerated with the gold route forced, "
          f"{report['kept']} kept; declines {len(dec_kept)}/{len(dec)} kept "
          f"(filter {report['decline_filter']}), median {report['decline_words_median']} words; "
          f"training declines {before} -> {after}; kept rows {report['training_rows_kept']}", flush=True)
    for r in rng(4).sample(dec_kept, min(6, len(dec_kept))):
        print(f"  [{r['category']}] {r['text'][:80]!r}\n      -> {r['reply'][:200]!r}", flush=True)
    if len(dec_kept) < DECLINE_MIN_KEPT:
        raise RuntimeError(f"only {len(dec_kept)} forced declines pass the filter (< {DECLINE_MIN_KEPT}); "
                           "S6 would not learn to decline, so the queue should stop here")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="paraphrase,translate,validate,smoke")
    ap.add_argument("--model", default=TEACHER_MODEL)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--spec", default="A", help="spec version for transfer, dev, test and route-fix replies")
    ap.add_argument("--stats", default="teacher_tasks_stats.json", help="stats file name in the teacher folder")
    args = ap.parse_args()
    jobs = args.jobs.split(",")
    TEACHER_DIR.mkdir(parents=True, exist_ok=True)
    engine = Engine(args.model, dry_run=args.dry_run)
    failed = []

    def run(name, fn, *a):
        try:
            return fn(*a)
        except Exception as exc:  # keep going: one broken job must not cost the others
            import traceback
            traceback.print_exc()
            failed.append(name)
            print(f"JOB FAILED: {name}: {exc}", flush=True)

    paras = translations = []
    if "paraphrase" in jobs:
        paras = run("paraphrase", job_paraphrase, engine) or []
    elif (TEACHER_DIR / "paraphrases.jsonl").exists():
        paras = read_jsonl(TEACHER_DIR / "paraphrases.jsonl")
    if "translate" in jobs:
        translations = run("translate", job_translate, engine, paras) or []
    elif (TEACHER_DIR / "translations.jsonl").exists():
        translations = read_jsonl(TEACHER_DIR / "translations.jsonl")
    if "validate" in jobs:
        run("validate", job_validate, engine, translations)
    if "smoke" in jobs:
        run("smoke", job_smoke, engine)
    for name, fn in (("transfer", job_transfer), ("dev", job_dev), ("test", job_test), ("route_fix", job_route_fix)):
        if name in jobs:
            run(name, fn, engine, args.spec)
    stats = dict(engine.stats, model=args.model, jobs=jobs, failed=failed, dry_run=args.dry_run)
    (TEACHER_DIR / args.stats).write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
