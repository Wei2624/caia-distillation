"""Summarise calibration results against the plan's assumptions (plan §10).

  python infra/lambda/calib_report.py calib      # prints a table, writes calib/summary.json
Standard library only, so it runs on the A100 or the Mac.
"""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "calib")


def load(name):
    p = D / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


gt, g4, gs, gse = load("gen_teacher"), load("gen_t4"), load("gen_student"), load("gen_student_eager")
lpc = load("logprob_check")
ts8, ts4, tl, s4 = load("train_small_mb8"), load("train_small_mb4"), load("train_large"), load("s4")
pa, pb = load("train_pair_a"), load("train_pair_b")

rows, checks, proj = [], [], {}


def row(what, assumed, measured):
    rows.append((what, assumed, measured))


def check(name, ok, detail):
    checks.append(("PASS" if ok else "FAIL", name, detail))


# Generation
if gt:
    tps = gt["out_tok_per_s"]
    row("Teacher 7B bf16, top-20 log-probs, spec prefix", ">= 1,500 out tok/s", f"{tps:,.0f} out tok/s")
    row("vLLM start, 7B", "1-2 min", f"{gt['init_s']:.0f} s")
    check("teacher throughput", tps >= 1000, f"{tps:,.0f} tok/s; mean reply {gt['mean_out_len']} tokens; "
          f"{gt['frac_hit_max_tokens']:.0%} hit the 220-token cap; spec prefix {gt['prefix_tokens']} tokens")
    check("greedy token is top-1", gt.get("greedy_token_is_top1", 0) >= 0.99,
          f"{gt.get('greedy_token_is_top1')}")
    proj["transfer_set_h"] = 850_000 / tps / 3600 + gt["init_s"] / 3600
    proj["teacher_validation_h"] = 100_000 / tps / 3600 + 2 * gt["init_s"] / 3600
if g4:
    row("Teacher 4-bit AWQ (T4), spec prefix", "not assumed", f"{g4['out_tok_per_s']:,.0f} out tok/s")
student_gen = None
for g, label in ((gs, "graphs"), (gse, "eager")):
    if g:
        minutes = (g["init_s"] + g["gen_s"]) / 60
        row(f"Student 0.5B eval pass, 1,150 prompts ({label})", "vLLM start dominates",
            f"{minutes:.1f} min ({g['init_s']:.0f} s start, {g['out_tok_per_s']:,.0f} tok/s)")
        if student_gen is None or minutes < student_gen[0]:
            student_gen = (minutes, label)
if student_gen and gt:
    teacher_sys_min = (gt["init_s"] + 1150 * gt["mean_out_len"] / gt["out_tok_per_s"]) / 60
    # 2 teacher-size systems + 19 small ones; x1.3 for the route-only pass over 3,080 prompts.
    proj["evaluation_h"] = (2 * teacher_sys_min + 19 * student_gen[0]) * 1.3 / 60
    proj["eval_mode_for_students"] = student_gen[1]

# Log-prob check
if lpc:
    check("vLLM log-probs = raw distribution", lpc["verdict"] != "FAIL",
          f"{lpc['verdict']}: median |diff| {lpc['median_abs_logprob_diff']}, "
          f"top-20 overlap {lpc['mean_top20_overlap']:.1%}, renormalised: {lpc['looks_renormalised']}")
    row("Top-20 probability mass (teacher)", "report it", f"{lpc['top20_mass_hf_mean']:.3f} mean, "
        f"{lpc['top20_mass_hf_p05']:.3f} at p5")

# Training
small = [t for t in (ts8, ts4) if t]
if small:
    best = max(small, key=lambda t: t["tokens_per_s"])
    row("0.5B full FT, CE + top-20 KL, length 512", "10k-25k tok/s",
        f"{best['tokens_per_s']:,.0f} tok/s at micro-batch {best['micro_batch']} ({best['peak_mem_gb']} GB peak)")
    for t in small:
        check(f"0.5B fits, micro-batch {t['micro_batch']}", t["peak_mem_gb"] < 38 and t["loss_finite"],
              f"{t['peak_mem_gb']} GB peak")
    run_min = 2.5e6 / best["tokens_per_s"] / 60 + 6  # + load, dev eval, checkpoint
    proj["training_run_min"] = run_min
    proj["training_14_runs_h"] = 14 * run_min / 60
    if pa and pb:
        agg = pa["tokens_per_s"] + pb["tokens_per_s"]
        speedup = agg / best["tokens_per_s"]
        row("Two 0.5B runs at once (micro-batch 4 each)", "fits in 40 GB",
            f"{agg:,.0f} tok/s together, {speedup:.2f}x the best single run; "
            f"{pa['peak_mem_gb'] + pb['peak_mem_gb']:.1f} GB")
        proj["pair_speedup"] = speedup
        pair_min = 2.5e6 / (agg / 2) / 60 + 6  # one pair of runs side by side
        paired_h = 7 * pair_min / 60
        if speedup >= 1.25 and paired_h < proj["training_14_runs_h"]:
            proj["training_14_runs_h"] = paired_h
            proj["training_mode"] = "two runs at once"
        else:
            proj["training_mode"] = "one run at a time"
if tl:
    row("1.5B full FT, gradient checkpointing", "fits in 40 GB",
        f"{tl['tokens_per_s']:,.0f} tok/s, {tl['peak_mem_gb']} GB peak")
    check("1.5B fits (S5)", tl["peak_mem_gb"] < 38 and tl["loss_finite"], f"{tl['peak_mem_gb']} GB peak")
    proj["s5_h"] = 2.5e6 / tl["tokens_per_s"] / 3600 + 0.15
if s4:
    row("S4 step: rollouts / teacher scoring", "8k scored tok/s",
        f"{s4['rollout_tok_per_s']:,.0f} rollout tok/s; {s4['teacher_scored_tok_per_s']:,.0f} scored tok/s")
    row("S4 peak memory, both models resident", "about 30 GB", f"{s4['peak_mem_gb']} GB")
    check("S4 fits", s4["peak_mem_gb"] < 38 and s4["loss_finite"], f"{s4['peak_mem_gb']} GB peak")
    proj["s4_h"] = s4["s4_run_hours_est"] * (2 + 5 / 30)  # two runs plus a 5-round pilot

# GPU-hours against plan §10
plan = {"teacher_validation_h": 0.25, "transfer_set_h": 0.5, "training_14_runs_h": 3.0,
        "evaluation_h": 1.5, "s4_h": 2.0, "s5_h": 0.5}
fixed = {"setup_h": 1.0, "quant_and_load_tests_h": 1.75}

w = max(len(r[0]) for r in rows) if rows else 30
print("Measured against the plan's assumptions (§10)")
print(f"  {'':{w}}  {'plan assumed':<22} measured")
for what, assumed, measured in rows:
    print(f"  {what:<{w}}  {assumed:<22} {measured}")
print()
print("GPU-hours: plan vs projected from these rates")
core_keys = ["teacher_validation_h", "transfer_set_h", "training_14_runs_h", "evaluation_h"]
plan_core = sum(plan[k] for k in core_keys) + sum(fixed.values())
proj_core = sum(proj.get(k, plan[k]) for k in core_keys) + sum(fixed.values())
for k in core_keys + ["s4_h", "s5_h"]:
    got = proj.get(k)
    print(f"  {k:<24} plan {plan[k]:5.2f}   projected {got:5.2f}" if got is not None
          else f"  {k:<24} plan {plan[k]:5.2f}   projected  n/a")
print(f"  {'core total':<24} plan {plan_core:5.2f}   projected {proj_core:5.2f}  "
      f"(setup and quantization/load tests kept at plan values)")
print()
print("Checks")
for status, name, detail in checks:
    print(f"  {status}  {name}: {detail}")

(D / "summary.json").write_text(json.dumps(
    {"rows": rows, "checks": checks, "projected": proj, "plan": plan, "fixed": fixed,
     "core_plan_h": plan_core, "core_projected_h": proj_core}, indent=2))
