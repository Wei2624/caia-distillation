"""Baseline R (plan §7): nearest-answer retrieval. Each test prompt gets the gold answer and route of the most
similar Bitext transfer prompt (character 3-5-gram TF-IDF, the same representation as the leakage audit).
If R scores well, the tests are mostly templates and a trained model adds little. Runs on the Mac, no GPU.

    .venv/bin/python -m caia.baseline_r          # writes runs/R/test.jsonl with the rule-based flags
"""
import collections

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from . import checks
from .common import DATA, RUNS, TEST_SETS, read_jsonl, write_jsonl


def main() -> None:
    bank = [r for r in read_jsonl(DATA / "transfer" / "b1_gold.jsonl")]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
    X = vec.fit_transform([r["text"] for r in bank])
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(X)
    items = [it for rel in TEST_SETS for it in read_jsonl(DATA / rel)]
    dist, idx = nn.kneighbors(vec.transform([it["text"] for it in items]))
    rows = []
    for it, d, i in zip(items, dist[:, 0], idx[:, 0]):
        hit = bank[int(i)]
        row = {k: it.get(k) for k in ("id", "text", "route", "lang", "source", "intent", "category", "template",
                                      "expect", "forbid", "tags", "judged", "split")}
        row.update({"lang": it.get("lang", "en"), "spec": "none", "reply": hit["reply"], "finish": "stop",
                    "n_tokens": None, "model": "R", "neighbour": hit["id"], "similarity": round(1 - float(d), 4)})
        row["flags"] = checks.check(row)
        rows.append(row)
    write_jsonl(RUNS / "R" / "test.jsonl", rows)
    s = checks.summarise([{"flags": r["flags"]} for r in rows], by=None)["all"]
    print(f"R: {len(rows)} replies | route correct {s['route_correct']}, critical {s['critical']}, "
          f"language ok {s['lang_ok']}, mean words {s['mean_words']} | {dict(collections.Counter(r['source'] for r in rows))}")


if __name__ == "__main__":
    main()
