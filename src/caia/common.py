"""Paths and small helpers shared by the Mac and the A100. Standard library only."""
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA, SPEC, RUNS = ROOT / "data", ROOT / "spec", ROOT / "runs"
TEACHER_DIR = Path(os.environ.get("CAIA_TEACHER_DIR", DATA / "teacher"))  # a dry run writes elsewhere
ROUTES = ["self_serve", "account", "urgent", "human", "decline"]
# Frozen by caia.prep.curate (data/FROZEN.json). Transfer = 7,000 prompts less invalid translations.
TEST_SETS = ["test/bitext_test.jsonl", "test/banking77_test.jsonl", "test/behaviour_test.jsonl", "test/french_test.jsonl"]
TRANSFER_SETS = ["transfer/transfer_en.jsonl", "transfer/behaviour_transfer.jsonl", "transfer/transfer_fr.jsonl"]
DEV_SETS = ["dev/dev_en.jsonl", "dev/dev_fr.jsonl"]

TEACHER_MODEL = "Qwen/Qwen2.5-7B-Instruct"
QWEN_STUDENT = "Qwen/Qwen2.5-0.5B-Instruct"
SMOL_STUDENT = "HuggingFaceTB/SmolLM2-360M-Instruct"


def read_jsonl(path) -> list:
    with Path(path).open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def spec_text(version: str = "A") -> str:
    """Version A is the rules; version B appends the worked examples."""
    text = (SPEC / "caia_spec.md").read_text().strip()
    if version == "B":
        text += "\n" + (SPEC / "caia_spec_examples.md").read_text().rstrip()
    return text


def student_prompt() -> str:
    return (SPEC / "student_prompt.txt").read_text().strip()


def index_items() -> dict:
    """Every built English item by id: transfer, tests, dev and behaviour seeds."""
    items = {}
    for rel in ["transfer/transfer_en.jsonl", "test/bitext_test.jsonl", "test/banking77_test.jsonl",
                "dev/dev_en.jsonl", "behaviour/seeds.jsonl"]:
        path = DATA / rel
        if path.exists():
            for r in read_jsonl(path):
                items.setdefault(r["id"], r)
    return items


def rng(seed: int = 20261207) -> random.Random:
    return random.Random(seed)
