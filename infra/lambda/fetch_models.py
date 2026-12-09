"""Download the PoC's models into the Hugging Face cache (idempotent; resumes).

Called by setup.sh. Run by hand to add the 14B fallback teacher:
    ~/venvs/tools/bin/python ~/caia/infra/lambda/fetch_models.py --with-backup
"""
import os
import sys
import time

from huggingface_hub import snapshot_download

CORE = [
    "Qwen/Qwen2.5-7B-Instruct",            # teacher T, bf16 (15.2 GB)
    "Qwen/Qwen2.5-7B-Instruct-AWQ",        # quantize-only baseline T4 (5.6 GB)
    "Qwen/Qwen2.5-0.5B-Instruct",          # primary student
    "Qwen/Qwen2.5-1.5B-Instruct",          # S5 stretch student
    "HuggingFaceTB/SmolLM2-360M-Instruct", # cross-family student
]
BACKUP = ["Qwen/Qwen2.5-14B-Instruct-AWQ"]  # only if the 7B fails teacher validation
# Weights, configs and tokenizers only (skips ONNX and other exports).
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "LICENSE*"]


def size_gb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / 1e9


def main() -> None:
    repos = CORE + (BACKUP if "--with-backup" in sys.argv else [])
    grand = 0.0
    for repo in repos:
        t0 = time.time()
        for attempt in range(1, 4):
            try:
                path = snapshot_download(repo_id=repo, allow_patterns=PATTERNS)
                break
            except Exception as exc:  # network hiccups, rate limits
                print(f"retry {attempt}/3 for {repo}: {exc}", flush=True)
                time.sleep(15 * attempt)
        else:
            sys.exit(f"FAILED: {repo}")
        gb = size_gb(path)
        grand += gb
        print(f"ok  {repo:<38} {gb:6.2f} GB  {time.time() - t0:5.0f} s", flush=True)
    print(f"all models present: {grand:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
