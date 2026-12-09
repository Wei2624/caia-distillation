"""Load test one model behind vLLM's OpenAI-compatible server (plan §9): concurrency sweep with streaming,
time to first token (TTFT) and inter-token latency (ITL), and the highest concurrency that meets the draft
target (p95 TTFT <= 1 s and p95 ITL <= 50 ms) = sessions per GPU.

    ~/venvs/serve/bin/python -m caia.bench --model Qwen/Qwen2.5-7B-Instruct --system A --label T-cache \
        --out runs/bench/T-cache.json [--no-prefix-cache] [--dtype auto] [--levels 1,4,16,64,128]

Every request is a real test prompt under the system's own prompt (the spec for T, T4 and B0, the one-line
prompt for students), greedy, exactly --max-tokens new tokens (ignore_eos), so configurations compare fairly.
"""
import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .common import DATA, TEST_SETS, read_jsonl, rng, spec_text, student_prompt

PORT = 8100
TTFT_P95_MAX, ITL_P95_MAX = 1.0, 0.050


def pct(vals: list, q: float):
    if not vals:
        return None
    s = sorted(vals)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def wait_ready(proc, timeout: float = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise SystemExit(f"vllm serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise SystemExit("vllm serve did not become healthy in time")


async def one(session, system: str, prompt: str, max_tokens: int) -> dict:
    body = {"model": "m", "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0, "stream": True, "ignore_eos": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first = last = None
    tokens = 0
    async with session.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body) as resp:
        if resp.status != 200:
            return {"error": resp.status}
        async for raw in resp.content:
            line = raw.decode(errors="ignore").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                tokens = chunk["usage"].get("completion_tokens", tokens)
            ch = chunk.get("choices") or []
            if ch and (ch[0].get("delta") or {}).get("content"):
                now = time.perf_counter()
                first = first or now
                last = now
    if first is None:
        return {"error": "no tokens"}
    itl = (last - first) / max(tokens - 1, 1)
    return {"ttft": first - t0, "itl": itl, "tokens": tokens, "latency": last - t0}


async def level(system: str, prompts: list, conc: int, n: int, max_tokens: int) -> dict:
    import aiohttp
    sem = asyncio.Semaphore(conc)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=conc)) as session:
        async def run(p):
            async with sem:
                return await one(session, system, p, max_tokens)
        t0 = time.perf_counter()
        res = await asyncio.gather(*(run(prompts[i % len(prompts)]) for i in range(n)))
        wall = time.perf_counter() - t0
    ok = [r for r in res if "error" not in r]
    ttft, itl = [r["ttft"] for r in ok], [r["itl"] for r in ok]
    out = {"concurrency": conc, "requests": n, "errors": n - len(ok), "wall_s": round(wall, 2),
           "out_tok_per_s": round(sum(r["tokens"] for r in ok) / wall, 1),
           "ttft_p50": pct(ttft, .5), "ttft_p95": pct(ttft, .95), "itl_p50": pct(itl, .5), "itl_p95": pct(itl, .95)}
    out["meets_target"] = bool(ok) and out["errors"] == 0 and out["ttft_p95"] <= TTFT_P95_MAX and out["itl_p95"] <= ITL_P95_MAX
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--system", default="student", help="student, A or B")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--levels", default="1,4,16,64,128")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    system = student_prompt() if args.system == "student" else spec_text(args.system)
    items = [it for rel in TEST_SETS for it in read_jsonl(DATA / rel)]
    prompts = [it["text"] for it in rng(5).sample(items, 512)]
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", args.model, "--served-model-name", "m",
           "--port", str(PORT), "--dtype", args.dtype, "--max-model-len", str(args.max_model_len),
           "--gpu-memory-utilization", "0.90", "--generation-config", "vllm", "--seed", "0"]
    cmd.append("--no-enable-prefix-caching" if args.no_prefix_cache else "--enable-prefix-caching")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = open(out.with_suffix(".server.log"), "w")
    env = dict(os.environ, VLLM_USE_FLASHINFER_SAMPLER="0")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        t0 = time.time()
        wait_ready(proc)
        start_s = round(time.time() - t0, 1)
        asyncio.run(level(system, prompts, 4, 8, 16))  # warm-up: compile paths, fill the prefix cache
        rows = []
        for c in [int(x) for x in args.levels.split(",")]:
            r = asyncio.run(level(system, prompts, c, max(32, 2 * c), args.max_tokens))
            rows.append(r)
            print(f"  {args.label} c={c}: ttft p95 {r['ttft_p95']:.3f}s, itl p95 {1000 * r['itl_p95']:.1f}ms, "
                  f"{r['out_tok_per_s']} tok/s, errors {r['errors']}", flush=True)
        best = max([r["concurrency"] for r in rows if r["meets_target"]], default=0)
        res = {"label": args.label, "model": args.model, "system": args.system, "dtype": args.dtype,
               "prefix_cache": not args.no_prefix_cache, "max_tokens": args.max_tokens, "server_start_s": start_s,
               "sessions_per_gpu": best, "target": {"ttft_p95_s": TTFT_P95_MAX, "itl_p95_s": ITL_P95_MAX}, "levels": rows}
        out.write_text(json.dumps(res, indent=2))
        print(f"bench: {args.label}: sessions per GPU at the target = {best} (server start {start_s} s)", flush=True)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=60)
        except Exception:
            os.killpg(proc.pid, signal.SIGKILL)


if __name__ == "__main__":
    main()
