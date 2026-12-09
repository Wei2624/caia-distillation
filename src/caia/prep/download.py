"""Download BANKING77 and Bitext Retail Banking at pinned commits.

Each dataset goes into its own new folder under data/raw/, and data/raw/MANIFEST.json records
the repository, commit, and the size and SHA-256 of every file, so the build is reproducible.

    .venv/bin/python -I -m caia.prep.download
"""
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw"
SOURCES = {
    "banking77": {
        "repo": "PolyAI/banking77",
        "revision": "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6",
        "patterns": ["data/*.parquet", "README.md"],
        "license": "CC-BY-4.0",
    },
    "bitext": {
        "repo": "bitext/Bitext-retail-banking-llm-chatbot-training-dataset",
        "revision": "3e3621092fc6baaf7f53ceb6f091c60ae99acb67",
        "patterns": ["*.parquet", "README.md"],
        "license": "CDLA-Sharing-1.0",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    manifest = {}
    for name, src in SOURCES.items():
        out = RAW / name
        out.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id=src["repo"], repo_type="dataset", revision=src["revision"],
                          local_dir=out, allow_patterns=src["patterns"])
        files = sorted(p for p in out.rglob("*") if p.is_file() and ".cache" not in p.parts)
        manifest[name] = {**{k: src[k] for k in ("repo", "revision", "license")},
                          "files": {str(p.relative_to(out)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                                    for p in files}}
        print(f"{name}: {len(files)} files from {src['repo']}@{src['revision'][:10]}")
    (RAW / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {RAW / 'MANIFEST.json'}")


if __name__ == "__main__":
    main()
