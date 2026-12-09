"""Turn session 1's teacher outputs into the final behaviour and French sets, then freeze every test set.
Runs on the Mac after session 1 has been pulled:

    .venv/bin/python -m caia.prep.curate              # write the sets, data/FROZEN.json and the audit
    .venv/bin/python -m caia.prep.curate --dry-run    # counts and spot-check only, writes nothing
    python -m caia.prep.curate --verify               # check every file against FROZEN.json (Mac or A100)

Inputs: data/teacher/{paraphrases,translations}.jsonl, data/behaviour/seeds.jsonl, data/pending/gpu_tasks.json
Outputs:
  data/test/behaviour_test.jsonl           300 English behaviour prompts from the test templates (all judged)
  data/transfer/behaviour_transfer.jsonl   800 English behaviour prompts from the training templates
  data/transfer/transfer_fr.jsonl          French transfer prompts (valid translations only)
  data/test/french_test.jsonl              French test prompts; 100 flagged "judged"
  data/dev/dev_fr.jsonl                    French dev prompts
  data/FROZEN.json                         sha256 and counts of every test, dev and transfer file
  data/audit/curation.json                 counts, rejection reasons and the spot-check sample

Selection is balanced: round-robin over categories, and within a category over seeds, so no template
dominates. Templates were split train/test before paraphrasing, and French was translated after the
split, so nothing crosses from transfer to test. Once FROZEN.json exists the script refuses to change a
test file unless --force is given (plan §6: test sets are frozen before the first training run).
"""
import argparse
import collections
import datetime
import hashlib
import json
import sys

from caia.common import DATA, TEACHER_DIR, read_jsonl, rng, write_jsonl

BEHAVIOUR_FIELDS = ("id", "source", "template", "category", "split", "lang", "text", "route", "expect", "forbid",
                    "seed", "variant")
TEST_FILES = ["test/bitext_test.jsonl", "test/banking77_test.jsonl", "test/behaviour_test.jsonl",
              "test/french_test.jsonl"]
OTHER_FILES = ["dev/dev_en.jsonl", "dev/dev_fr.jsonl", "dev/validation150.jsonl", "transfer/transfer_en.jsonl",
               "transfer/behaviour_transfer.jsonl", "transfer/transfer_fr.jsonl"]


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def behaviour_pool(split: str, seeds: list, paras: list) -> list:
    """Seeds plus their valid paraphrases for one split, without repeated texts."""
    pool, seen = [], set()
    for s in seeds:
        if s["split"] == split:
            pool.append({**s, "seed": s["id"], "variant": "seed"})
    for p in paras:
        if p["split"] == split and p["valid"]:
            pool.append({**p, "variant": "paraphrase"})
    out = []
    for item in pool:
        key = " ".join(item["text"].casefold().split())
        if key not in seen:
            seen.add(key)
            out.append({k: item.get(k) for k in BEHAVIOUR_FIELDS})
    return out


def balanced_pick(items: list, n: int, seed: int, group: str = "category", sub: str = "seed") -> list:
    """n items, round-robin over groups and, inside each group, over sub-groups (seeds)."""
    r = rng(seed)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for it in items:
        groups[it[group]][it[sub]].append(it)
    queues = {}
    for g, subs in groups.items():
        lanes = [v for _, v in sorted(subs.items())]
        for lane in lanes:
            r.shuffle(lane)
        r.shuffle(lanes)
        order = []
        while any(lanes):
            for lane in lanes:
                if lane:
                    order.append(lane.pop())
        queues[g] = order
    picked = []
    while len(picked) < n and any(queues.values()):
        for g in sorted(queues):
            if queues[g] and len(picked) < n:
                picked.append(queues[g].pop(0))
    return picked


def french_sets(translations: list, tasks: dict, seed: int):
    sets = collections.defaultdict(list)
    for t in translations:
        if t["valid"]:
            sets[t["set"]].append({**t, "lang": "fr", "split": t["set"]})
    judged_src = set(tasks["test"]["judged_english_sources"])
    test = sets["test"]
    beh = [t for t in test if t.get("source") == "behaviour"]
    for t in beh:
        t.setdefault("seed", t["source_id"].rsplit("-p", 1)[0])
    judged_beh = {t["id"] for t in balanced_pick(beh, tasks["test"]["judged_behaviour"], seed + 2)}
    for t in test:
        t["judged"] = t["source_id"] in judged_src or t["id"] in judged_beh
    return sets["transfer"], test, sets["dev"]


def spot_check(paras: list, translations: list, seed: int) -> dict:
    r = rng(seed + 3)
    by_cat = collections.defaultdict(list)
    for p in paras:
        if p["valid"]:
            by_cat[p["category"]].append(p)
    para_sample = []
    for cat in sorted(by_cat):
        for p in r.sample(by_cat[cat], min(2, len(by_cat[cat]))):
            para_sample.append({"category": cat, "split": p["split"], "id": p["id"], "text": p["text"]})
    valid = [t for t in translations if t["valid"]]
    trans_sample = [{"id": t["id"], "set": t["set"], "en": t["en_text"], "fr": t["text"]}
                    for t in r.sample(valid, min(12, len(valid)))]
    rejected = [t for t in translations if not t["valid"]]
    rej_sample = [{"id": t["id"], "reason": t["reason"], "en": t["en_text"], "fr": t["text"]}
                  for t in r.sample(rejected, min(5, len(rejected)))]
    return {"paraphrases": para_sample, "translations": trans_sample, "rejected_translations": rej_sample}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-freeze even though FROZEN.json exists")
    ap.add_argument("--verify", action="store_true", help="only check every file against data/FROZEN.json")
    args = ap.parse_args()
    if args.verify:
        frozen = json.loads((DATA / "FROZEN.json").read_text())["files"]
        bad = [rel for rel, f in frozen.items() if not (DATA / rel).exists() or sha256(DATA / rel) != f["sha256"]]
        print(f"FROZEN OK: {len(frozen)} files match" if not bad else f"CHANGED OR MISSING: {bad}")
        sys.exit(1 if bad else 0)

    tasks_all = json.loads((DATA / "pending" / "gpu_tasks.json").read_text())
    seed = tasks_all["seed"]
    seeds = read_jsonl(DATA / "behaviour" / "seeds.jsonl")
    paras = read_jsonl(TEACHER_DIR / "paraphrases.jsonl")
    translations = read_jsonl(TEACHER_DIR / "translations.jsonl")
    ptask = tasks_all["paraphrase"]

    test_pool, train_pool = behaviour_pool("test", seeds, paras), behaviour_pool("train", seeds, paras)
    beh_test = balanced_pick(test_pool, ptask["test_items_total"], seed)
    for it in beh_test:
        it["judged"] = True
    beh_transfer = balanced_pick(train_pool, ptask["transfer_items_total"], seed + 1)
    fr_transfer, fr_test, fr_dev = french_sets(translations, tasks_all["translate_to_french"], seed)

    reasons = collections.Counter(p["reason"].split(" ")[0] + (" value" if p["reason"].startswith("lost") else "")
                                  for p in paras if not p["valid"])
    treasons = collections.Counter(t["reason"].split(" ")[0] for t in translations if not t["valid"])
    audit = {
        "paraphrases": {"written": len(paras), "valid": sum(p["valid"] for p in paras),
                        "rejected_by_reason": dict(reasons),
                        "pool_test": len(test_pool), "pool_train": len(train_pool)},
        "behaviour_test": {"n": len(beh_test), "by_category": dict(collections.Counter(i["category"] for i in beh_test)),
                           "seeds_used": len({i["seed"] for i in beh_test}),
                           "variants": dict(collections.Counter(i["variant"] for i in beh_test))},
        "behaviour_transfer": {"n": len(beh_transfer),
                               "by_category": dict(collections.Counter(i["category"] for i in beh_transfer))},
        "translations": {"written": len(translations), "valid": sum(t["valid"] for t in translations),
                         "rejected_by_reason": dict(treasons)},
        "french": {"transfer": len(fr_transfer), "test": len(fr_test), "test_judged": sum(t["judged"] for t in fr_test),
                   "dev": len(fr_dev),
                   "test_by_source": dict(collections.Counter(t.get("source") for t in fr_test)),
                   "transfer_by_source": dict(collections.Counter(t.get("source") for t in fr_transfer))},
        "spot_check": spot_check(paras, translations, seed),
    }
    short = []
    if len(beh_test) < ptask["test_items_total"]:
        short.append(f"behaviour test {len(beh_test)}/{ptask['test_items_total']}")
    if len(beh_transfer) < ptask["transfer_items_total"]:
        short.append(f"behaviour transfer {len(beh_transfer)}/{ptask['transfer_items_total']}")
    audit["short"] = short

    print(json.dumps({k: v for k, v in audit.items() if k != "spot_check"}, indent=1))
    if args.dry_run:
        print("dry run: nothing written")
        return

    frozen_path = DATA / "FROZEN.json"
    outputs = {"test/behaviour_test.jsonl": beh_test, "transfer/behaviour_transfer.jsonl": beh_transfer,
               "transfer/transfer_fr.jsonl": fr_transfer, "test/french_test.jsonl": fr_test, "dev/dev_fr.jsonl": fr_dev}
    if frozen_path.exists() and not args.force:
        frozen = json.loads(frozen_path.read_text())["files"]
        changed = []
        for rel, rows in outputs.items():
            new = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
            if rel in frozen and hashlib.sha256(new).hexdigest() != frozen[rel]["sha256"]:
                changed.append(rel)
        if changed:
            sys.exit(f"FROZEN.json exists and these files would change: {changed}. Use --force only on purpose.")
    for rel, rows in outputs.items():
        write_jsonl(DATA / rel, rows)

    files = {}
    for rel in TEST_FILES + OTHER_FILES:
        path = DATA / rel
        if path.exists():
            rows = read_jsonl(path)
            files[rel] = {"sha256": sha256(path), "n": len(rows),
                          "judged": sum(1 for r in rows if r.get("judged")) or None}
    frozen_path.write_text(json.dumps({
        "frozen_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": "Test sets frozen before the first training run (plan §6). Check with: caia.prep.curate --verify",
        "files": files}, indent=2) + "\n")
    (DATA / "audit").mkdir(exist_ok=True)
    (DATA / "audit" / "curation.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(outputs)} sets; froze {len(files)} files in data/FROZEN.json")


if __name__ == "__main__":
    main()
