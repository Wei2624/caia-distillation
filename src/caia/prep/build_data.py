"""Build every split from the raw data and the spec files, audit leakage, and freeze the result.

    .venv/bin/python -I -m caia.prep.build_data

Inputs: data/raw/ (from download.py), spec/routing_map.csv, spec/behaviour_templates.yaml.
Outputs:
  data/splits/bitext_pool.jsonl     every Bitext row with its cluster and pool (train, dev or test)
  data/transfer/transfer_en.jsonl   English transfer prompts: Bitext 3,000 + BANKING77 2,500
  data/test/bitext_test.jsonl       400 held-out Bitext items, 250 flagged for judging
  data/test/banking77_test.jsonl    the official 3,080 test queries, 200 flagged for judging
  data/dev/dev_en.jsonl             English dev items: Bitext 100, BANKING77 100, behaviour 70
  data/dev/validation150.jsonl      the 150 dev items session 1 uses to validate the teacher
  data/behaviour/seeds.jsonl        every behaviour template expanded over its slots
  data/pending/gpu_tasks.json       what the teacher still produces: paraphrases and French translations
  data/audit/audit.json, AUDIT.md   counts, duplicates, credential mentions, leakage audit
  data/MANIFEST.json                SHA-256 and row count of every file above, plus the spec (the freeze)
"""
import collections
import csv
import hashlib
import itertools
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[3]
RAW, DATA, SPEC = ROOT / "data" / "raw", ROOT / "data", ROOT / "spec"
SEED = 20261207
N = dict(bitext_test=400, bitext_test_judged=250, bitext_dev=100, bitext_transfer=3000,
         b77_transfer=2500, b77_dev=100, b77_test_judged=200, beh_dev=70,
         beh_test=300, beh_transfer=800, fr_transfer=700, fr_test=150, fr_test_judged=100, fr_dev=30)
CLUSTER_THR, AUDIT_THR = 0.88, 0.90          # cluster at 0.88 so no cross-split pair reaches the 0.9 audit line
POOL_FRAC = dict(test=0.08, dev=0.04)        # share of each Bitext intent's rows held out, by whole clusters
BIG_CLUSTER = 50                             # clusters larger than this always stay in the train pool
ROUTES = ["self_serve", "account", "urgent", "human", "decline"]
CREDENTIAL_WORDS = ["CVV", "PIN", "password", "card number", "social security", "SSN", "SIN"]
# Decided 7 Dec: two Bitext intents mix routine and risky requests, so their items take the urgent route
# when the question itself signals loss, theft, fraud or a transaction the client didn't make.
URGENT_WHEN = {
    "block_card": r"lost|\blose\b|losing|stolen|\bstole\b|steal|theft|thief|fraud|unauthori[sz]|hack|compromis|suspicious|missing|can'?t find|cannot find|misplac",
    "dispute_ATM_withdrawal": r"recogni[sz]|unauthori[sz]|fraud|stolen|not mine|\bdid(n'?t| not|nt)\s+(make|do|authori)",
}


def bitext_route(intent: str, text: str, routes: dict):
    """Gold route for a Bitext question, and whether the urgent rule changed it."""
    pattern = URGENT_WHEN.get(intent)
    if pattern and re.search(pattern, text, re.I):
        return "urgent", True
    return routes[("bitext", intent)], False


# ---------------------------------------------------------------- helpers

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\{\{[^}]+\}\}", "SLOT", s)).strip().lower()


def vectorizer():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)


def max_sim(queries, corpus, vec):
    """For each query text, the highest cosine similarity to any corpus text, and its index."""
    Q, C = vec.transform(queries), vec.transform(corpus)
    S = (Q @ C.T).tocsr()
    best = np.zeros(len(queries))
    arg = np.full(len(queries), -1)
    for i in range(S.shape[0]):
        row = S.getrow(i)
        if row.nnz:
            j = row.indices[row.data.argmax()]
            best[i], arg[i] = row.data.max(), j
    return best, arg


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spread(total: int, groups: list, rng: random.Random) -> dict:
    """Split total as evenly as possible over groups; the remainder goes to randomly chosen groups."""
    base, extra = divmod(total, len(groups))
    lucky = set(rng.sample(groups, extra))
    return {g: base + (g in lucky) for g in groups}


# ---------------------------------------------------------------- load

def load_routing():
    routes = {}
    with (SPEC / "routing_map.csv").open() as fh:
        for row in csv.DictReader(fh):
            assert row["route"] in ROUTES, row
            routes[(row["source"], row["intent"])] = row["route"]
    return routes


def load_banking77():
    header = (RAW / "banking77" / "README.md").read_text().split("---")[1]
    names = yaml.safe_load(header)["dataset_info"]["features"][1]["dtype"]["class_label"]["names"]
    names = [names[str(i)] if isinstance(names, dict) else names[i] for i in range(len(names))]
    tr = pd.read_parquet(RAW / "banking77" / "data" / "train-00000-of-00001.parquet")
    te = pd.read_parquet(RAW / "banking77" / "data" / "test-00000-of-00001.parquet")
    for df in (tr, te):
        df["intent"] = df["label"].map(lambda i: names[i])
    return names, tr.reset_index(drop=True), te.reset_index(drop=True)


def load_bitext():
    bt = pd.read_parquet(RAW / "bitext" / "bitext-retail-banking-llm-chatbot-training-dataset.parquet")
    return bt.reset_index(drop=True)


def expand_templates():
    spec = yaml.safe_load((SPEC / "behaviour_templates.yaml").read_text())
    seeds = []
    for t in spec["templates"]:
        slots = t.get("slots") or {}
        keys = list(slots)
        combos = list(itertools.product(*[slots[k] for k in keys])) if keys else [()]
        for k, combo in enumerate(combos[:4]):
            text = t["text"].format(**dict(zip(keys, combo)))
            seeds.append({"id": f"{t['id']}-{k}", "source": "behaviour", "template": t["id"],
                          "category": t["category"], "split": t["split"], "lang": t.get("lang", "en"),
                          "text": text, "route": t["route"], "expect": t.get("expect", []),
                          "forbid": t.get("forbid", [])})
    return spec, seeds


# ---------------------------------------------------------------- Bitext: clusters, pools, samples

def bitext_vectors(bt: pd.DataFrame):
    """One TF-IDF space for questions and one for answers, fitted on all of Bitext. The clustering and the
    leakage audit use the same spaces, so the audit measures exactly what the split controls."""
    vq = vectorizer().fit(bt["instruction"].map(norm))
    va = vectorizer().fit(bt["response"].map(norm))
    return vq, va


def cluster_bitext(bt: pd.DataFrame, vq, va) -> np.ndarray:
    """Connected components of near-duplicates. An edge joins two rows whose questions have cosine >=
    CLUSTER_THR (any intents: Bitext reuses templates across intents), or whose answers do (same intent)."""
    Xq = vq.transform(bt["instruction"].map(norm)).astype(np.float32)
    Xa = va.transform(bt["response"].map(norm)).astype(np.float32)
    rows, cols = [], []
    XT = Xq.T.tocsc()
    for a in range(0, Xq.shape[0], 1000):
        S = (Xq[a:a + 1000] @ XT).tocoo()
        keep = S.data >= CLUSTER_THR
        rows.append(S.row[keep] + a)
        cols.append(S.col[keep])
    for _, g in bt.groupby("intent", sort=True):
        idx = g.index.to_numpy()
        S = (Xa[idx] @ Xa[idx].T).tocoo()
        keep = S.data >= CLUSTER_THR
        rows.append(idx[S.row[keep]])
        cols.append(idx[S.col[keep]])
    r, c = np.concatenate(rows), np.concatenate(cols)
    G = csr_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(len(bt), len(bt)))
    return connected_components(G, directed=False)[1]


def assign_pools(bt: pd.DataFrame, rng: random.Random) -> np.ndarray:
    """Hold out whole clusters for test and dev. A cluster belongs to the intent most of its rows have, and
    all of its rows move together, including rows of other intents, so no near-duplicate crosses pools."""
    pool = np.array(["train"] * len(bt), dtype=object)
    members = bt.groupby("cluster").indices
    home = bt.groupby("cluster")["intent"].agg(lambda s: s.value_counts().index[0])
    for intent, g in bt.groupby("intent", sort=True):
        ids = [c for c in home.index[home == intent] if len(members[c]) <= BIG_CLUSTER]
        rng.shuffle(ids)
        need = {p: POOL_FRAC[p] * len(g) for p in ("test", "dev")}
        got = {"test": 0, "dev": 0}
        for c in ids:
            target = next((p for p in ("test", "dev") if got[p] < need[p]), None)
            if target is None:
                break
            pool[members[c]] = target
            got[target] += len(members[c])
    return pool


def sample_one_per_cluster(g: pd.DataFrame, n: int, rng: random.Random) -> list:
    """n row indices from g, at most one per cluster while clusters last."""
    by_cluster = {c: list(rows.index) for c, rows in g.groupby("cluster")}
    order = list(by_cluster)
    rng.shuffle(order)
    picked = [rng.choice(by_cluster[c]) for c in order[:n]]
    if len(picked) < n:  # more rows than clusters: top up from the rest
        rest = [i for i in g.index if i not in set(picked)]
        picked += rng.sample(rest, min(n - len(picked), len(rest)))
    return picked


def bitext_item(bt, i, routes, **extra):
    r = bt.loc[i]
    route, upgraded = bitext_route(r["intent"], r["instruction"], routes)
    return {"id": f"bitext-{i:05d}", "source": "bitext", "lang": "en", "text": r["instruction"],
            "intent": r["intent"], "route": route, "route_from_text": upgraded, "category": r["category"],
            "tags": r["tags"], "cluster": int(r["cluster"]), "gold": r["response"], **extra}


# ---------------------------------------------------------------- main

def main() -> None:
    rng = random.Random(SEED)
    routes = load_routing()
    names, b77_tr, b77_te = load_banking77()
    bt = load_bitext()
    spec, seeds = expand_templates()

    missing = [("banking77", n) for n in names if ("banking77", n) not in routes] + \
              [("bitext", n) for n in sorted(bt["intent"].unique()) if ("bitext", n) not in routes]
    assert not missing, f"intents without a route: {missing}"
    assert len(names) == 77 and bt["intent"].nunique() == 26

    # ---- Bitext
    vq, va = bitext_vectors(bt)
    bt["cluster"] = cluster_bitext(bt, vq, va)
    bt["pool"] = assign_pools(bt, rng)
    intents = sorted(bt["intent"].unique())
    quota = {
        "test": spread(N["bitext_test"], intents, rng),
        "dev": spread(N["bitext_dev"], intents, rng),
        "transfer": spread(N["bitext_transfer"], intents, rng),
    }
    bx_test, bx_dev, bx_transfer = [], [], []
    for intent in intents:
        g = bt[bt["intent"] == intent]
        bx_test += sample_one_per_cluster(g[g["pool"] == "test"], quota["test"][intent], rng)
        bx_dev += sample_one_per_cluster(g[g["pool"] == "dev"], quota["dev"][intent], rng)
        train = list(g[g["pool"] == "train"].index)
        bx_transfer += rng.sample(train, quota["transfer"][intent])
    judged_q = spread(N["bitext_test_judged"], intents, rng)
    bx_judged = set()
    for intent in intents:
        mine = [i for i in bx_test if bt.at[i, "intent"] == intent]
        bx_judged |= set(rng.sample(mine, min(judged_q[intent], len(mine))))

    # ---- BANKING77: keep the official test set; drop train rows that duplicate or nearly duplicate it
    vec77 = vectorizer().fit(pd.concat([b77_tr["text"], b77_te["text"]]))
    sim77, _ = max_sim(b77_tr["text"].tolist(), b77_te["text"].tolist(), vec77)
    b77_tr["near_test"] = sim77 > AUDIT_THR
    b77_tr["dup"] = b77_tr["text"].str.lower().str.strip().duplicated()
    usable = b77_tr[~b77_tr["near_test"] & ~b77_tr["dup"]]
    t_quota = spread(N["b77_transfer"], names, rng)
    d_quota = spread(N["b77_dev"], names, rng)
    b77_transfer, b77_dev = [], []
    for name in names:
        rows = list(usable[usable["intent"] == name].index)
        rng.shuffle(rows)
        b77_transfer += rows[:t_quota[name]]
        b77_dev += rows[t_quota[name]:t_quota[name] + d_quota[name]]
    if len(b77_dev) < N["b77_dev"]:
        used = set(b77_transfer) | set(b77_dev)
        spare = [i for i in usable.index if i not in used]
        b77_dev += rng.sample(spare, N["b77_dev"] - len(b77_dev))
    j_quota = spread(N["b77_test_judged"], names, rng)
    b77_judged = set()
    for name in names:
        rows = list(b77_te[b77_te["intent"] == name].index)
        b77_judged |= set(rng.sample(rows, j_quota[name]))

    def b77_item(df, i, src_split, **extra):
        return {"id": f"b77-{src_split}-{i:05d}", "source": "banking77", "lang": "en", "text": df.at[i, "text"],
                "intent": df.at[i, "intent"], "route": routes[("banking77", df.at[i, "intent"])], **extra}

    # ---- behaviour: dev from training-template seeds (tests stay unseen)
    train_seeds = [s for s in seeds if s["split"] == "train"]
    by_cat = collections.defaultdict(list)
    for s in train_seeds:
        by_cat[s["category"]].append(s)
    cats = sorted(by_cat)
    beh_dev, k_quota = [], spread(N["beh_dev"], cats, rng)
    for c in cats:
        pool = by_cat[c][:]
        rng.shuffle(pool)
        beh_dev += pool[:k_quota[c]]
    short = N["beh_dev"] - len(beh_dev)  # categories with few seeds: fill from the rest
    if short > 0:
        rest = [s for s in train_seeds if s not in beh_dev]
        beh_dev += rng.sample(rest, short)

    # ---- assemble the files
    transfer = [bitext_item(bt, i, routes, split="transfer") for i in sorted(bx_transfer)] + \
               [b77_item(b77_tr, i, "train", split="transfer") for i in sorted(b77_transfer)]
    test_bitext = [bitext_item(bt, i, routes, split="test", judged=i in bx_judged) for i in sorted(bx_test)]
    test_b77 = [b77_item(b77_te, i, "test", split="test", judged=i in b77_judged) for i in b77_te.index]
    dev = [bitext_item(bt, i, routes, split="dev") for i in sorted(bx_dev)] + \
          [b77_item(b77_tr, i, "train", split="dev") for i in sorted(b77_dev)] + \
          [{**s, "split": "dev"} for s in beh_dev]
    pool_rows = [{"id": f"bitext-{i:05d}", "intent": bt.at[i, "intent"], "cluster": int(bt.at[i, "cluster"]),
                  "pool": bt.at[i, "pool"]} for i in bt.index]

    # validation150 for session 1: 50 Bitext + 40 BANKING77 + 45 behaviour (English and French seeds)
    # + 15 French translations of dev items, made by the teacher at the start of session 1
    v_bitext = rng.sample([d for d in dev if d["source"] == "bitext"], 50)
    v_b77 = rng.sample([d for d in dev if d["source"] == "banking77"], 40)
    v_beh = rng.sample([d for d in dev if d["source"] == "behaviour"], 45)
    chosen = {d["id"] for d in v_bitext + v_b77}
    fr_dev_src = rng.sample([d for d in dev if d["source"] in ("bitext", "banking77")], N["fr_dev"])
    v_fr = [d for d in fr_dev_src if d["id"] not in chosen][:15]
    if len(v_fr) < 15:
        v_fr += [d for d in fr_dev_src if d not in v_fr][:15 - len(v_fr)]
    validation = [{"id": d["id"], "lang": "en"} for d in v_bitext + v_b77 + v_beh] + \
                 [{"id": d["id"] + "-fr", "lang": "fr", "translate_from": d["id"]} for d in v_fr]

    # French sources: test items come from the judged English items, so English and French pair up
    fr_tr_bitext = rng.sample([t for t in transfer if t["source"] == "bitext"], 300)
    fr_tr_b77 = rng.sample([t for t in transfer if t["source"] == "banking77"], 250)
    fr_te_bitext = rng.sample([t for t in test_bitext if t["judged"]], 60)
    fr_te_b77 = rng.sample([t for t in test_b77 if t["judged"]], 60)
    judged_fr = set(t["id"] for t in rng.sample(fr_te_bitext, 40) + rng.sample(fr_te_b77, 40))
    gpu_tasks = {
        "note": "Produced by the teacher on the A100 in session 1 (decided 7 Dec), then spot-checked on the Mac. "
                "English sources are fixed here; behaviour items are chosen with the same seed after "
                "paraphrasing. Test sets are frozen and hashed before the first training run.",
        "stage": "session1",
        "seed": SEED,
        "paraphrase": {
            "test_templates": sorted({s["template"] for s in seeds if s["split"] == "test"}),
            "train_templates": sorted({s["template"] for s in seeds if s["split"] == "train"}),
            "test_items_total": N["beh_test"], "transfer_items_total": N["beh_transfer"],
            "rule": "paraphrases keep the meaning, slot values and language; vary register, length and typos",
        },
        "translate_to_french": {
            "transfer": {"bitext": [t["id"] for t in fr_tr_bitext], "banking77": [t["id"] for t in fr_tr_b77],
                         "behaviour_train_paraphrases": 150},
            "test": {"bitext": [t["id"] for t in fr_te_bitext], "banking77": [t["id"] for t in fr_te_b77],
                     "behaviour_test_paraphrases": 30, "judged_english_sources": sorted(judged_fr),
                     "judged_behaviour": 20},
            "dev": [d["id"] for d in fr_dev_src],
        },
    }

    # ---- leakage audit
    train_pool = bt[bt["pool"] == "train"]
    pool_q = train_pool["instruction"].map(norm).tolist()
    q_test, _ = max_sim([norm(t["text"]) for t in test_bitext], pool_q, vq)
    q_dev, _ = max_sim([norm(d["text"]) for d in dev if d["source"] == "bitext"], pool_q, vq)
    q_test_dev, _ = max_sim([norm(t["text"]) for t in test_bitext],
                            [norm(d["text"]) for d in dev if d["source"] == "bitext"], vq)
    a_test, _ = max_sim([norm(t["gold"]) for t in test_bitext], train_pool["response"].map(norm).tolist(), va)
    tr_texts = [t["text"] for t in transfer if t["source"] == "banking77"]
    q77, _ = max_sim(b77_te["text"].tolist(), tr_texts, vec77)
    exact77 = len(set(b77_te["text"].str.lower().str.strip()) & set(s.lower().strip() for s in tr_texts))
    vec_beh = vectorizer().fit([s["text"] for s in seeds])
    q_beh, _ = max_sim([s["text"] for s in seeds if s["split"] == "test"],
                       [s["text"] for s in seeds if s["split"] == "train"], vec_beh)

    def dist(x):
        return {"max": round(float(x.max()), 3), "p99": round(float(np.quantile(x, 0.99)), 3),
                "median": round(float(np.median(x)), 3), "above_0.9": int((x > AUDIT_THR).sum())}

    tags = collections.Counter(ch for t in bt["tags"] for ch in t)
    placeholders = collections.Counter(m for r in bt["response"] for m in re.findall(r"\{\{([^}]+)\}\}", r))
    sizes = bt.groupby("cluster").size()
    audit = {
        "seed": SEED,
        "banking77": {
            "train": len(b77_tr), "test": len(b77_te), "intents": len(names),
            "train_per_intent": [int(b77_tr["intent"].value_counts().min()), int(b77_tr["intent"].value_counts().max())],
            "test_per_intent": sorted(set(int(v) for v in b77_te["intent"].value_counts())),
            "exact_duplicates_train": int(b77_tr["dup"].sum()),
            "train_rows_matching_test": {"exact": int(len(set(b77_tr["text"].str.lower().str.strip()) &
                                                         set(b77_te["text"].str.lower().str.strip()))),
                                         "near_dup_over_0.9": int(b77_tr["near_test"].sum())},
            "excluded_from_transfer_and_dev": int((b77_tr["near_test"] | b77_tr["dup"]).sum()),
        },
        "bitext": {
            "rows": len(bt), "intents": int(bt["intent"].nunique()), "categories": bt["category"].value_counts().to_dict(),
            "tag_counts": dict(tags.most_common()),
            "tags_on_card_but_absent": [t for t in "BCIMLNPQWKEZ" if t not in tags],
            "exact_duplicate_questions": int(bt["instruction"].str.lower().str.strip().duplicated().sum()),
            "unique_answers": int(bt["response"].nunique()),
            "answer_chars_median": int(bt["response"].str.len().median()),
            "question_chars_median": int(bt["instruction"].str.len().median()),
            "distinct_placeholder_names": len(placeholders),
            "top_placeholders": dict(placeholders.most_common(12)),
            "answers_mentioning": {w: int(bt["response"].str.contains(w, case=w.isupper(), regex=False).sum())
                                   for w in CREDENTIAL_WORDS},
            "clusters": {"threshold": CLUSTER_THR, "count": int(len(sizes)), "largest": int(sizes.max()),
                         "singletons": int((sizes == 1).sum()), "rows_in_clusters_over_50": int(sizes[sizes > 50].sum())},
            "pools": bt["pool"].value_counts().to_dict(),
            "urgent_from_text": {intent: {"items": int(sum(bitext_route(intent, t, routes)[1]
                                                           for t in bt.loc[bt["intent"] == intent, "instruction"])),
                                          "of": int((bt["intent"] == intent).sum())} for intent in URGENT_WHEN},
        },
        "leakage": {
            "threshold": AUDIT_THR,
            "bitext_test_question_vs_train_pool": dist(q_test),
            "bitext_dev_question_vs_train_pool": dist(q_dev),
            "bitext_test_question_vs_dev": dist(q_test_dev),
            "bitext_test_answer_vs_train_pool_answers": dist(a_test),
            "banking77_test_vs_transfer": {**dist(q77), "exact": exact77},
            "behaviour_test_templates_vs_train_templates": dist(q_beh),
        },
        "sizes": {
            "transfer_en": collections.Counter(t["source"] for t in transfer),
            "bitext_test": len(test_bitext), "bitext_test_judged": sum(t["judged"] for t in test_bitext),
            "banking77_test": len(test_b77), "banking77_test_judged": sum(t["judged"] for t in test_b77),
            "dev_en": collections.Counter(d["source"] for d in dev), "validation150": len(validation),
            "behaviour_seeds": collections.Counter(s["split"] for s in seeds),
            "behaviour_templates": collections.Counter(t["split"] for t in spec["templates"]),
        },
        "routes": {
            "transfer_en": collections.Counter(t["route"] for t in transfer),
            "bitext_test": collections.Counter(t["route"] for t in test_bitext),
            "banking77_test": collections.Counter(t["route"] for t in test_b77),
            "behaviour_seeds": collections.Counter(s["route"] for s in seeds),
            "intents_per_route": collections.Counter(routes.values()),
        },
    }

    # ---- write and freeze
    out = {
        "splits/bitext_pool.jsonl": pool_rows,
        "transfer/transfer_en.jsonl": transfer,
        "test/bitext_test.jsonl": test_bitext,
        "test/banking77_test.jsonl": test_b77,
        "dev/dev_en.jsonl": dev,
        "dev/validation150.jsonl": validation,
        "behaviour/seeds.jsonl": seeds,
    }
    for rel, rows in out.items():
        write_jsonl(DATA / rel, rows)
    (DATA / "pending").mkdir(parents=True, exist_ok=True)
    (DATA / "pending" / "gpu_tasks.json").write_text(json.dumps(gpu_tasks, indent=2))
    (DATA / "audit").mkdir(parents=True, exist_ok=True)
    (DATA / "audit" / "audit.json").write_text(json.dumps(audit, indent=2, default=dict))
    manifest = {"seed": SEED, "files": {}, "spec": {}, "raw_manifest_sha256": sha256(RAW / "MANIFEST.json")}
    for rel, rows in out.items():
        manifest["files"][rel] = {"rows": len(rows), "sha256": sha256(DATA / rel)}
    manifest["files"]["pending/gpu_tasks.json"] = {"sha256": sha256(DATA / "pending" / "gpu_tasks.json")}
    for p in sorted(SPEC.glob("*")):
        if p.is_file():  # spec/archive/ holds superseded versions
            manifest["spec"][p.name] = sha256(p)
    (DATA / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(audit, indent=1, default=dict))


if __name__ == "__main__":
    main()
