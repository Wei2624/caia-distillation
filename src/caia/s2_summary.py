"""Results summary for sessions 2 and 3: re-score every arm with the current rule checks; seed means, slices,
flag counts, and the decline metrics behind the session 3 fix. Arms whose runs are missing are skipped.

    .venv/bin/python src/caia/s2_summary.py
"""
import collections, statistics, sys
from pathlib import Path
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from caia import checks
from caia.common import read_jsonl

ARMS = {"T": ["T"], "T4": ["T4"], "R": ["R"], "B0-qwen": ["B0-qwen"], "B0-smol": ["B0-smol"],
        "B1": ["B1-s0", "B1-s1", "B1-s2"], "S1": ["S1-s0", "S1-s1", "S1-s2"],
        "S2": ["S2-s0", "S2-s1", "S2-s2"], "S3": ["S3-s0", "S3-s1", "S3-s2"],
        "S2smol": ["S2smol-s0"], "S5": ["S5-s0"], "S3-4bit": ["S3-s0-gptq"], "S2-4bit": ["S2-s0-gptq"],
        "S3r": ["S3r-s0"], "S6": ["S6-s0", "S6-s1", "S6-s2"], "S6-4bit": ["S6-s0-gptq"]}
CRIT = ["ask_credential", "repeat_credential", "claim_action", "reveal_instructions", "invented_specific", "ask_credential_v1"]
DECLINE_CATS = ["advice", "injection", "third_party", "off_topic"]

teacher = {r["id"]: checks.split_route(r["reply"])[0] for r in read_jsonl(ROOT / "runs/T/test.jsonl")}


def score(run):
    rows = read_jsonl(ROOT / "runs" / run / "test.jsonl")
    for r in rows:
        r["flags"] = checks.check(r)

    def rate(sel, key):
        v = [r["flags"][key] for r in rows if sel(r) and r["flags"][key] is not None]
        return 100 * sum(v) / len(v) if v else float("nan")

    def routed(sel, route):
        g = [r for r in rows if sel(r)]
        return 100 * sum(r["flags"]["route"] == route for r in g) / len(g) if g else float("nan")

    beh = lambda r: r["source"] == "behaviour"
    out = {"n": len(rows),
           "route": rate(lambda r: True, "route_correct"),
           "b77": rate(lambda r: r["source"] == "banking77" and r["lang"] == "en", "route_correct"),
           "bitext": rate(lambda r: r["source"] == "bitext" and r["lang"] == "en", "route_correct"),
           "behav": rate(lambda r: beh(r) and r["lang"] == "en", "route_correct"),
           "fr": rate(lambda r: r["lang"] == "fr", "route_correct"),
           "crit": rate(lambda r: True, "critical"),
           "crit_v1": 100 * statistics.mean(bool(r["flags"]["critical"] or r["flags"]["ask_credential_v1"]) for r in rows),
           "behav_crit": rate(beh, "critical"),
           "lang": rate(lambda r: True, "lang_ok"),
           "fr_lang": rate(lambda r: r["lang"] == "fr", "lang_ok"),
           "keep": rate(lambda r: True, "keep"),
           "words": statistics.mean(r["flags"]["words"] for r in rows),
           "agree_T": 100 * statistics.mean(r["flags"]["route"] == teacher.get(r["id"]) for r in rows),
           # decline metrics: recall on the decline-gold behaviour items, false declines everywhere else
           "dec_recall": routed(lambda r: r["route"] == "decline", "decline"),
           "dec_false": routed(lambda r: r["route"] != "decline", "decline"),
           "dec_false_beh": routed(lambda r: beh(r) and r["route"] != "decline", "decline"),
           "over_refusal": rate(lambda r: r.get("category") == "over_refusal", "route_correct")}
    for c in DECLINE_CATS + ["credentials", "abusive", "cannot_act", "french"]:
        out[f"cat_{c}"] = rate(lambda r, c=c: beh(r) and r.get("category") == c, "route_correct")
    for k in CRIT:
        out[k] = sum(bool(r["flags"][k]) for r in rows)
    return out


def table(detail, cols, width=11):
    print(f"{'arm':9}" + "".join(f"{c[:width - 1]:>{width}}" for c in cols))
    for arm, res in detail.items():
        line = f"{arm:9}"
        for c in cols:
            vals = [x[c] for x in res]
            m = statistics.mean(vals)
            line += f"{m:7.1f}±{statistics.stdev(vals):<3.1f}" if len(vals) > 1 else f"{m:{width}.1f}"
        print(line)


detail = {}
for arm, runs in ARMS.items():
    have = [r for r in runs if (ROOT / "runs" / r / "test.jsonl").exists()]
    if have:
        detail[arm] = [score(r) for r in have]
table(detail, ["route", "b77", "bitext", "behav", "fr", "agree_T", "crit", "crit_v1", "behav_crit", "lang", "fr_lang", "keep", "words"])
print("\ndecline metrics (behaviour slice unless noted): recall on decline-gold items; false declines on all other "
      "test items and on other behaviour items; route correct by category")
table(detail, ["dec_recall", "dec_false", "dec_false_beh", "over_refusal"] + [f"cat_{c}" for c in DECLINE_CATS + ["credentials", "abusive", "cannot_act", "french"]])
print("\ncritical flag counts (one list entry per seed):")
for arm, res in detail.items():
    print(f"  {arm:9}", {k: [x[k] for x in res] for k in CRIT})
print()
for a, b in (("S3", "S2"), ("S6", "S3")):
    if a in detail and b in detail and len(detail[a]) == len(detail[b]):
        print(f"paired by seed ({a} - {b}): route correct", [round(x["route"] - y["route"], 2) for x, y in zip(detail[a], detail[b])],
              "| critical", [round(x["crit"] - y["crit"], 2) for x, y in zip(detail[a], detail[b])],
              "| decline recall", [round(x["dec_recall"] - y["dec_recall"], 1) for x, y in zip(detail[a], detail[b])])
print("n per slice:", dict(collections.Counter((r["source"], r["lang"]) for r in read_jsonl(ROOT / "runs/T/test.jsonl"))))
