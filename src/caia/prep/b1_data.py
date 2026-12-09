"""B1 targets (plan §7): the Bitext transfer prompts with Bitext's own reference answers and gold routes, in the
replies format caia.train reads. Same prompts as S1, so S1 against B1 isolates teacher replies against gold.

    .venv/bin/python -m caia.prep.b1_data      # writes data/transfer/b1_gold.jsonl
"""
from caia.common import DATA, read_jsonl, write_jsonl


def main() -> None:
    rows = []
    for it in read_jsonl(DATA / "transfer" / "transfer_en.jsonl"):
        if it["source"] == "bitext" and it.get("gold"):
            rows.append({k: it.get(k) for k in ("id", "source", "lang", "text", "route", "intent", "category", "tags")}
                        | {"reply": f"ROUTE: {it['route']}\n{it['gold'].strip()}"})
    write_jsonl(DATA / "transfer" / "b1_gold.jsonl", rows)
    words = sorted(len(r["reply"].split()) for r in rows)
    print(f"b1_gold: {len(rows)} rows; reply words median {words[len(words) // 2]}, p90 {words[int(len(words) * .9)]}")


if __name__ == "__main__":
    main()
