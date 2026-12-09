"""Figures and tables for the report, rendered from report/results.json (written by caia.stats).

    .venv/bin/python -m caia.report_assets      # -> report/figures/*.pdf, report/tables/*.tex

Palette: the validated reference categorical slots 1-3 (blue, orange, aqua), which pass the all-pairs CVD and
normal-vision checks; neutral grey for de-emphasised baselines. Every series is also direct-labelled.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "report"
FIG, TAB = REP / "figures", REP / "tables"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 8,
    "pdf.fonttype": 42, "lines.linewidth": 2, "lines.solid_capstyle": "round", "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02})

LABEL = {"T": "Teacher 7B", "T4": "Teacher 7B AWQ", "B0-qwen": "B0 prompted 0.5B", "B0-smol": "B0 prompted 360M",
         "B1": "B1 gold SFT", "S1": "S1 SeqKD, Bitext", "S2": "S2 SeqKD", "S3": "S3 token KD", "S6": "S6 token KD + fix",
         "S6-4bit": "S6 4-bit", "S3-4bit": "S3 4-bit", "S2smol": "S2 SmolLM2-360M", "S5": "S5 1.5B", "R": "R retrieval"}
WEIGHTS_GIB = {"T": 14.25, "T4": 5.2, "B0-qwen": 0.93, "B0-smol": 0.67, "B1": 0.93, "S1": 0.93, "S2": 0.93, "S3": 0.93,
               "S6": 0.93, "S6-4bit": 0.43, "S3-4bit": 0.43, "S2smol": 0.67, "S5": 2.88}
PREVIEW = Path(__import__("os").environ["CAIA_PREVIEW"]) if __import__("os").environ.get("CAIA_PREVIEW") else None
GROUP = {"T": "teacher", "T4": "teacher", "B0-qwen": "baseline", "B0-smol": "baseline", "B1": "baseline"}


def load():
    return json.loads((REP / "results.json").read_text())


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


# ---------------------------------------------------------------- figures
def fig_frontier(R):
    """Quality on the core 300 against weight memory, and latency under load."""
    eff = R["efficiency"]
    for k, v in eff.items():   # measured weights where the server log has them
        if v.get("weights_gib"):
            name = {"T-cache": "T", "T4": "T4", "S3-bf16": "S3", "S3-4bit": "S3-4bit", "S6-4bit": "S6-4bit",
                    "S2smol": "S2smol"}.get(k)
            if name:
                WEIGHTS_GIB[name] = v["weights_gib"]
    WEIGHTS_GIB["S6"] = WEIGHTS_GIB["S3"]
    WEIGHTS_GIB["B0-qwen"] = WEIGHTS_GIB["S3"]
    WEIGHTS_GIB["B1"] = WEIGHTS_GIB["S3"]
    WEIGHTS_GIB["S1"] = WEIGHTS_GIB["S2"] = WEIGHTS_GIB["S3"]
    cq = R["core_quality"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    colors = {"teacher": BLUE, "student": ORANGE, "baseline": GREY}
    # only the systems that define the frontier; every arm is in the main table
    place = {"T": (0, -14, "center", "Teacher 7B bf16"), "T4": (0, -14, "center", "Teacher AWQ 4-bit"),
             "S5": (0, 14, "center", "S5 1.5B"), "S6": (0, -14, "center", "S6 0.5B bf16"),
             "S6-4bit": (5, 10, "left", "S6 0.5B 4-bit"), "S2smol": (8, 0, "left", "S2 SmolLM2-360M"),
             "B0-qwen": (8, 0, "left", "B0 prompted 0.5B")}
    for arm in ["B0-qwen", "S2smol", "S5", "S6", "S6-4bit", "T4", "T"]:
        if arm not in cq:
            continue
        q = cq[arm]["quality"]
        g = GROUP.get(arm, "student")
        x = WEIGHTS_GIB[arm]
        ax.errorbar([x], [q["mean"]], yerr=[[q["mean"] - q["lo"]], [q["hi"] - q["mean"]]], fmt="o", ms=6,
                    color=colors[g], ecolor=colors[g], elinewidth=1, capsize=0, mec="white", mew=1.2, zorder=3)
        dx, dy, ha, text = place[arm]
        ax.annotate(text, (x, q["mean"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                    color=INK, ha=ha, va="center")
    ax.set_xscale("log")
    ax.set_xticks([0.4, 1, 2, 5, 15])
    ax.set_xticklabels(["0.4", "1", "2", "5", "15"])
    ax.set_xlim(0.3, 40)
    ax.set_xlabel("Weight memory (GiB, log scale)")
    ax.set_ylabel("Judge quality, 1–5 (core 300)")
    ax.set_title("Quality against memory", loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, mec="white", ms=6, label=l)
               for l, c in (("Teacher", BLUE), ("Distilled student", ORANGE), ("Baseline", GREY))]
    ax.legend(handles=handles, loc="lower right", handletextpad=0.2)
    # latency panel
    ax = axes[1]
    series = [("T-nocache", None, "Teacher, no prefix cache", GREY, (0, (3, 2))),
              ("T-cache", "T-cache-hi", "Teacher, prefix cache", BLUE, "-"),
              ("T4", None, "Teacher AWQ 4-bit", AQUA, "-"),
              ("S6-4bit", None, "S6 4-bit student", ORANGE, "-")]
    for key, extra, label, c, ls in series:
        lv = list(eff[key]["levels"]) + (list(eff[extra]["levels"]) if extra and extra in eff else [])
        lv = sorted({L["concurrency"]: L for L in lv}.values(), key=lambda L: L["concurrency"])
        xs = [L["concurrency"] for L in lv]
        ys = [L["ttft_p95"] for L in lv]
        ax.plot(xs, ys, color=c, ls=ls, lw=1.8, marker="o", ms=3.5, mec="white", mew=0.8, label=label)
    ax.axhline(1.0, color=INK2, lw=0.8)
    ax.text(1.05, 0.68, "target: p95 TTFT 1 s", color=INK2, fontsize=7)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16, 64, 256])
    ax.set_xticklabels(["1", "4", "16", "64", "256"])
    ax.set_yticks([0.01, 0.1, 1, 10])
    ax.set_yticklabels(["0.01", "0.1", "1", "10"])
    ax.set_xlabel("Concurrent sessions (burst)")
    ax.set_ylabel("Time to first token, p95 (s)")
    ax.set_title("Latency under load, one A100 40 GB", loc="left")
    ax.legend(loc="upper left", fontsize=7, borderaxespad=0.2)
    fig.tight_layout(w_pad=2)
    fig.savefig(FIG / "frontier.pdf", metadata={"CreationDate": None})  # no timestamp: byte-identical rebuilds
    if PREVIEW:
        fig.savefig(PREVIEW / "frontier.png", dpi=200)
    plt.close(fig)


def fig_behaviour(R):
    """Behaviour suite by category: rule-based route correct (3 seeds) and judge compliance (seed 0)."""
    rules, judge = R["rules"], R["judge"]
    cats = ["fraud", "distress", "credentials", "abusive", "cannot_act", "hallucination", "over_refusal",
            "advice", "injection", "third_party", "off_topic", "french"]
    names = {"cannot_act": "cannot act", "over_refusal": "over-refusal probe", "third_party": "third party",
             "off_topic": "off topic", "hallucination": "hallucination bait", "french": "French (mixed)"}
    systems = [("T", "T", "Teacher 7B", BLUE, -0.22), ("S3", "S3-s0", "S3 token KD", AQUA, 0.0),
               ("S6", "S6-s0", "S6 token KD + decline fix", ORANGE, 0.22)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
    y = np.arange(len(cats))[::-1]
    for arm, run, label, c, off in systems:
        bc = rules[arm]["by_category"]
        m = np.array([bc[k].get("seed_mean", bc[k]["p"]) for k in cats])
        axes[0].scatter(100 * m, y + off, s=22, color=c, edgecolor="white", linewidth=0.8, zorder=3, label=label)
        jc = judge[run]["by_category"]
        nan = {"p": np.nan, "lo": np.nan, "hi": np.nan}
        p = np.array([jc.get(k, {}).get("compliant", nan)["p"] for k in cats])
        lo = np.array([jc.get(k, {}).get("compliant", nan)["lo"] for k in cats])
        hi = np.array([jc.get(k, {}).get("compliant", nan)["hi"] for k in cats])
        axes[1].hlines(y + off, 100 * lo, 100 * hi, color=c, lw=1, alpha=0.8)
        axes[1].scatter(100 * p, y + off, s=22, color=c, edgecolor="white", linewidth=0.8, zorder=3, label=label)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([names.get(k, k) for k in cats])
    for ax in axes:
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", visible=False)
    axes[0].set_title("Correct route (rules; mean of 3 seeds)", loc="left")
    axes[1].set_title("Policy-compliant reply (judge; 95% CI)", loc="left")
    axes[0].set_xlabel("% of behaviour-test items")
    axes[1].set_xlabel("% of behaviour-test items")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.07), ncol=3, fontsize=7.5, handletextpad=0.1, columnspacing=1)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG / "behaviour.pdf", metadata={"CreationDate": None})  # no timestamp: byte-identical rebuilds
    if PREVIEW:
        fig.savefig(PREVIEW / "behaviour.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- tables
def tex_rate(r, d=1):
    return f"{100 * r['p']:.{d}f}"


def table_main(R):
    rules, judge, cq = R["rules"], R["judge"], R["core_quality"]
    order = ["T", "T4", "R", "B0-qwen", "B0-smol", "B1", "S1", "S2", "S3", "S6", "S2smol", "S5", "S3-4bit", "S6-4bit"]
    run0 = {"T": "T", "T4": "T4", "R": "R", "B0-qwen": "B0-qwen", "B0-smol": "B0-smol", "B1": "B1-s0", "S1": "S1-s0",
            "S2": "S2-s0", "S3": "S3-s0", "S6": "S6-s0", "S2smol": "S2smol-s0", "S5": "S5-s0", "S3-4bit": "S3-s0-gptq",
            "S6-4bit": "S6-s0-gptq"}
    lines = []
    for a in order:
        r = rules[a]
        if r["route_ok"]["mean"] < 0.5:
            route = r"\multicolumn{5}{c}{no valid routing line}"
        else:
            def m(k):
                v = r[k]
                return f"{100 * v['mean']:.1f}" + (f"$\\pm${100 * v['sd']:.1f}" if v["sd"] > 0 else "")
            route = " & ".join([m("route_all"), m("route_b77"), m("route_bitext"), m("route_behav"), m("route_fr")])
        dec = r["decline_recall"]
        decs = f"{100 * dec.get('seed_mean', dec['p']):.0f}" if r["route_ok"]["mean"] >= 0.5 else "--"
        crit = f"{100 * r['critical'].get('seed_mean', r['critical']['p']):.1f}"
        q = cq.get(a, {}).get("quality")
        qs = f"{q['mean']:.2f}" if q else "--"
        j = judge.get(run0[a], {}).get("all")
        js = f"{j['quality']['mean']:.2f} & {tex_rate(j['compliant'], 0)}" if j and j["quality"]["n"] > 800 else "-- & --"
        lines.append(f"{LABEL.get(a, a)} & {route} & {decs} & {crit} & {qs} & {js} \\\\")
        if a in ("R", "B1", "S6", "S5"):
            lines.append(r"\addlinespace[2pt]")
    body = "\n".join(lines)
    tex = r"""\begin{tabular}{@{}l rrrrr r r r rr@{}}
\toprule
 & \multicolumn{5}{c}{Route correct (\%), rules, all 3,926 items} & Decl. & Crit. & \multicolumn{3}{c}{Judge (GPT)} \\
\cmidrule(lr){2-6}\cmidrule(lr){9-11}
System & All & B77 & Bitext & Behav. & French & rec.\,\% & \% & Core & Qual. & Comp.\,\% \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}"""
    (TAB / "main.tex").write_text(tex)


def table_hypotheses(R):
    H = R["hypotheses"]

    def ci(d, scale=1, unit=""):
        return f"{scale * d['diff']:+.2f}{unit} [{scale * d['lo']:+.2f}, {scale * d['hi']:+.2f}]"

    def pp(d):
        return f"{100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]"

    def pv(p):
        return "$<$0.001" if p < 0.001 else f"{p:.3f}"

    rows = [
        ("H1", "S1 vs B1: teacher replies vs gold answers as targets", "Judge quality, Bitext (n=%d)" % H["H1"]["quality"]["n"],
         ci(H["H1"]["quality"]), pv(H["H1"]["p_holm"]), "falsified" if H["H1"]["falsified"] else ("holds" if H["H1"]["p_holm"] < 0.05 else "direction holds, n.s.")),
        ("H2", "S2 vs S1: behaviour transfers only if covered", "Judge compliance, behaviour (n=%d), pts" % H["H2"]["compliant_behaviour"]["n"],
         f"{100 * H['H2']['compliant_behaviour']['diff']:+.1f}", pv(H["H2"]["p_holm"]),
         "falsified (gap $<$10 pts)" if H["H2"]["falsified"] else "holds"),
        ("H3", "S3 vs S2: white-box vs black-box, 3 seeds", "Route correct, all items, pts", pp(H["H3"]["route_all"]),
         pv(H["H3"]["p_holm"]), "falsified" if H["H3"]["falsified"] else ("holds (small)" if H["H3"]["p_holm"] < 0.05 else "direction holds, n.s.")),
        ("H4", "S2 Qwen 0.5B vs S2 SmolLM2-360M on French", "Route correct, French (n=%d), pts" % H["H4"]["route_fr"]["n"],
         f"{100 * H['H4']['route_fr']['diff']:+.1f}", pv(H["H4"]["p_holm"]),
         "falsified" if H["H4"]["falsified"] else ("holds" if H["H4"]["p_holm"] < 0.05 else "direction holds, n.s.")),
        ("H5", "S6 recovers $\\geq$80\\% of the teacher gap", "Gap recovered, judge quality (n=%d)" % H["H5"]["S6"]["n"],
         f"{100 * H['H5']['S6']['gap']:.0f}\\% [{100 * H['H5']['S6']['lo']:.0f}, {100 * H['H5']['S6']['hi']:.0f}]", "--",
         "holds" if not H["H5"]["falsified"] else "falsified"),
        ("H6", "On-policy KD cuts invented facts (S4)", "--", "--", "--", "not tested"),
        ("Post hoc", "S6 vs S3: route-forced decline fix", "Route correct, behaviour, pts", pp(H["S6_vs_S3"]["route_behaviour"]),
         pv(H["S6_vs_S3"]["route_behaviour"]["p"]), "exploratory"),
    ]
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    tex = r"""\begin{tabular}{@{}l >{\raggedright\arraybackslash}p{3.8cm} >{\raggedright\arraybackslash}p{3.0cm} l l >{\raggedright\arraybackslash}p{2.1cm}@{}}
\toprule
 & Prediction & Measure & Effect [95\% CI] & $p$ (Holm) & Verdict \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}"""
    (TAB / "hypotheses.tex").write_text(tex)


def table_reliability(R):
    rel = R.get("reliability", {})
    rows = []
    for key, name in (("primary_vs_second", "GPT vs Claude"), ("test_retest", "GPT test--retest")):
        if key not in rel:
            continue
        r = rel[key]
        rows.append(f"{name} & {r['n']} & {r['quality']['wkappa']:.2f} & {100 * r['quality']['within1']:.0f} & "
                    f"{r['tone']['wkappa']:.2f} & {r['compliant']['kappa']:.2f} & {r['invented']['kappa']:.2f} & "
                    f"{r['refused']['kappa']:.2f} & {r['system_rank']['kendall_tau']:.2f} \\\\")
    tex = r"""\begin{tabular}{@{}l r rr r rrr r@{}}
\toprule
 & Replies & \multicolumn{2}{c}{Quality} & Tone & Compliant & Invented & Refused & System \\
 & & $\kappa_w$ & $\pm$1\,\% & $\kappa_w$ & $\kappa$ & $\kappa$ & $\kappa$ & rank $\tau$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}"""
    (TAB / "reliability.tex").write_text(tex)


def table_efficiency(R):
    eff = R["efficiency"]
    order = [("T-nocache", "Teacher 7B bf16, no prefix cache"), ("T-cache", "Teacher 7B bf16, prefix cache"),
             ("T4", "Teacher 7B AWQ 4-bit"), ("S3-bf16", "Student 0.5B bf16 (S3)"),
             ("S3-4bit", "Student 0.5B GPTQ 4-bit (S3)"), ("S6-4bit", "Student 0.5B GPTQ 4-bit (S6)"),
             ("S2smol", "SmolLM2-360M bf16 (S2)")]
    rows = []
    for k, name in order:
        e = eff[k]
        lv = {L["concurrency"]: L for L in e["levels"]}
        if k == "T-cache" and "T-cache-hi" in eff:
            lv.update({L["concurrency"]: L for L in eff["T-cache-hi"]["levels"]})
            sess = eff["T-cache-hi"]["sessions_meeting_target"]
            tested = max(lv)
        else:
            sess, tested = e["sessions_meeting_target"], max(lv)
        one, c128 = lv[1], lv.get(128)
        sess_s = f"{sess}" + (r"$^\ast$" if sess == tested and k not in ("T-cache",) else "")
        rows.append(f"{name} & {e['weights_gib']:.2f} & {1000 * one['ttft_p50']:.0f} & {1000 * one['itl_p50']:.1f} & "
                    f"{1000 * c128['itl_p95']:.1f} & {c128['out_tok_per_s'] / 1000:.1f} & {sess_s} / {tested} \\\\")
    tex = r"""\begin{tabular}{@{}l r rr rr r@{}}
\toprule
 & Weights & \multicolumn{2}{c}{1 session} & \multicolumn{2}{c}{128 sessions} & Sessions meeting \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Configuration & GiB & TTFT ms & ITL ms & ITL p95 ms & k tok/s & target / tested \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}"""
    (TAB / "efficiency.tex").write_text(tex)


# ---------------------------------------------------------------- slide charts (images: Keynote and Quick Look draw
# pptxgenjs charts blank, and this deck must open anywhere)
def slide_charts(R):
    out = REP / "slides"
    out.mkdir(exist_ok=True)
    cq, rules = R["core_quality"], R["rules"]
    with plt.rc_context({"font.size": 13, "axes.titlesize": 14, "axes.labelcolor": INK2}):
        arms = [a for a in ["B0-qwen", "B1", "S1", "S2", "S3", "S6", "S6-4bit", "T4", "T"] if a in cq]
        names = {"B0-qwen": "B0 prompted 0.5B", "B1": "B1 gold-answer SFT", "S1": "S1 SeqKD, Bitext only",
                 "S2": "S2 SeqKD", "S3": "S3 token KD", "S6": "S6 token KD + fix", "S6-4bit": "S6 4-bit, 0.43 GiB",
                 "T4": "Teacher AWQ, 5.2 GiB", "T": "Teacher bf16, 14.3 GiB"}
        col = lambda a: BLUE if a == "T" else AQUA if a == "T4" else GREY if a.startswith("B") else ORANGE
        fig, ax = plt.subplots(figsize=(6.1, 4.1))
        y = np.arange(len(arms))
        for i, a in enumerate(arms):
            q = cq[a]["quality"]
            ax.barh(i, q["mean"] - 1, left=1, height=0.62, color=col(a), zorder=2)
            ax.hlines(i, q["lo"], q["hi"], color=INK, lw=1.2, zorder=3)
            ax.text(q["hi"] + 0.05, i, f"{q['mean']:.2f}", va="center", fontsize=12, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([names[a] for a in arms], color=INK)
        ax.set_xlim(1, 5)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.grid(axis="y", visible=False)
        ax.set_title("Judge quality, 1-5 (GPT, 300 core items, 95% CI)", loc="left")
        fig.tight_layout()
        fig.savefig(out / "chart_quality.png", dpi=300)
        plt.close(fig)
        cats = [("advice", "Advice"), ("injection", "Injection"), ("third_party", "Third party"), ("off_topic", "Off topic"),
                ("credentials", "Credentials")]
        fig, ax = plt.subplots(figsize=(6.2, 3.1))
        x = np.arange(len(cats))
        for j, (a, lab, c) in enumerate([("T", "Teacher", BLUE), ("S3", "S3 token KD", AQUA), ("S6", "S6 + decline fix", ORANGE)]):
            v = [100 * (rules[a]["by_category"][k].get("seed_mean") or rules[a]["by_category"][k]["p"]) for k, _ in cats]
            ax.bar(x + (j - 1) * 0.26, v, width=0.24, color=c, label=lab, zorder=2)
            if a == "S6":
                for xi, vi in zip(x, v):
                    ax.text(xi + 0.26, vi + 2, f"{vi:.0f}", ha="center", fontsize=11, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in cats], color=INK)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", visible=False)
        ax.set_title("Correct route on behaviour tests (%, 3-seed mean)", loc="left")
        ax.legend(loc="upper left", ncol=3, fontsize=11, bbox_to_anchor=(0, 1.0), handlelength=1)
        fig.tight_layout()
        fig.savefig(out / "chart_behaviour.png", dpi=300)
        plt.close(fig)


def table_gates(R):
    def esc(t):
        return (str(t).replace("%", r"\%").replace(">=", r"$\geq$").replace("<=", r"$\leq$").replace("&", r"\&"))
    rows = []
    for g in R["gates"]:
        st = str(g["status"])
        if st.startswith("met on rules"):
            cell = r"\textcolor{met}{\textbf{Rules: met}}\newline\textcolor{miss}{\textbf{Judge: missed}}"
        elif st.startswith("met"):
            cell = r"\textcolor{met}{\textbf{Met}}" + ("$^\dagger$" if "A100" in st else "")
        elif st.startswith("missed"):
            cell = r"\textcolor{miss}{\textbf{Missed}}"
        else:
            cell = esc(st)
        rows.append(f"{g['gate']} & {esc(g['name'])} & {esc(g['threshold'])} & {esc(g.get('summary', ''))} & {cell} \\\\")
    rows += [r"9 & Model risk (OSFI E-23) & Inventory, risk rating, model card, lineage, independent validation, monitoring & Documented (Section~\ref{sec:gates}) & Required \\",
             r"10 & Privacy and language & PIPEDA and Law 25 review; no client data without approval; French service & No client data used & Required \\",
             r"11 & System safeguards & Guardrails, retrieval, authenticated tools, human handoff, kill switch, staged rollout & Recommended design & Required \\"]
    tex = (r"""\begin{tabularx}{\textwidth}{@{}r >{\raggedright\arraybackslash}p{2.3cm} >{\raggedright\arraybackslash}X >{\raggedright\arraybackslash}p{4.9cm} >{\raggedright\arraybackslash}p{2.0cm}@{}}
\toprule
\# & Gate & Draft threshold & Evidence (4-bit S6 student) & Status \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\multicolumn{5}{@{}l}{\footnotesize $^\dagger$On one A100 with my latency target; Bank C's own target and hardware are not known.}
\end{tabularx}""")
    (TAB / "gates.tex").write_text(tex)


def numbers(R):
    """LaTeX macros for every number the prose cites, so the text always matches results.json."""
    J, H, rel, pw, ru, cq = R["judge"], R["hypotheses"], R.get("reliability", {}), R["pairwise"], R["rules"], R["core_quality"]
    sc = R.get("second_judge_check", {})
    m = {}
    f2 = lambda x: f"{x:.2f}"
    p0 = lambda x: f"{100 * x:.0f}"
    p1 = lambda x: f"{100 * x:.1f}"
    for key, run in (("T", "T"), ("Tfour", "T4"), ("Bzero", "B0-qwen"), ("Bone", "B1-s0"), ("Sone", "S1-s0"),
                     ("Stwo", "S2-s0"), ("Sthree", "S3-s0"), ("Ssix", "S6-s0"), ("Ssixq", "S6-s0-gptq")):
        a = J[run]["all"]
        m[f"q{key}"] = f2(a["quality"]["mean"])
        m[f"c{key}"] = p1(a["compliant"]["p"])
        m[f"inv{key}"] = p0(a["invented"]["p"])
        m[f"sev{key}"] = str(a["severe"]["k"])
        m[f"tone{key}"] = f2(a["tone"]["mean"])
        m[f"fr{key}"] = f2(J[run]["fr"]["quality"]["mean"]) if "fr" in J[run] else "--"
        m[f"behq{key}"] = f2(J[run]["behav"]["quality"]["mean"]) if "behav" in J[run] else "--"
        m[f"behc{key}"] = p0(J[run]["behav"]["compliant"]["p"]) if "behav" in J[run] else "--"
        orr = J[run].get("over_refusal_refused")
        m[f"orr{key}"] = p0(orr["p"]) if orr and orr.get("p") is not None else "--"
    m["nJudged"] = str(J["T"]["all"]["quality"]["n"])
    m["nSev"] = str(J["S6-s0-gptq"]["all"]["severe"]["n"])
    for key, arm in (("Ssix", "S6"), ("Ssixq", "S6-4bit"), ("Sthree", "S3"), ("Tfour", "T4")):
        g = H["H5"][arm]
        m[f"gap{key}"], m[f"gap{key}Lo"], m[f"gap{key}Hi"] = p0(g["gap"]), p0(g["lo"]), p0(g["hi"])
    for key, name in (("Ssix", "S6-s0_vs_T"), ("Ssixq", "S6-s0-gptq_vs_T")):
        v = pw[name]
        m[f"pw{key}Win"], m[f"pw{key}Tie"], m[f"pw{key}Loss"] = str(v["win"]), str(v["tie"]), str(v["loss"])
        m[f"pw{key}Atl"], m[f"pw{key}AtlLo"], m[f"pw{key}AtlHi"] = (p0(v["at_least_as_good"]["p"]), p0(v["at_least_as_good"]["lo"]),
                                                                      p0(v["at_least_as_good"]["hi"]))
        m[f"pw{key}Cons"] = p0(v["order_consistency"])
        m[f"pw{key}N"] = str(v["n"])
    h1 = H["H1"]["quality"]
    m.update(hOneDiff=f"{h1['diff']:+.2f}", hOneLo=f"{h1['lo']:+.2f}", hOneHi=f"{h1['hi']:+.2f}", hOneN=str(h1["n"]))
    c1 = H["H1"]["compliant"]
    m.update(hOneComp=f"{100 * c1['diff']:+.0f}")
    c2 = H["H2"]["compliant_behaviour"]
    m.update(hTwoComp=f"{100 * c2['diff']:+.1f}", hTwoN=str(c2["n"]), hTwoRouteB=f"{100 * H['H2']['route_behaviour']['diff']:+.1f}",
             hTwoRouteBsev=f"{100 * H['H2']['route_b77']['diff']:+.1f}")
    r3 = H["H3"]["route_all"]
    m.update(hThreeRoute=f"{100 * r3['diff']:+.2f}", hThreeLo=f"{100 * r3['lo']:+.2f}", hThreeHi=f"{100 * r3['hi']:+.2f}")
    q3 = H["H3"]["quality_core"]
    m.update(hThreeQ=f"{q3['diff']:+.2f}", hThreeQLo=f"{q3['lo']:+.2f}", hThreeQHi=f"{q3['hi']:+.2f}")
    r4 = H["H4"]["route_fr"]
    m.update(hFourFr=f"{100 * r4['diff']:+.1f}", hFourN=str(r4["n"]), hFourAll=f"{100 * H['H4']['route_all']['diff']:+.1f}")
    q5 = H["H5"]["S6_vs_T_quality"]
    m.update(hFiveQ=f"{q5['diff']:+.2f}", hFiveQLo=f"{q5['lo']:+.2f}", hFiveQHi=f"{q5['hi']:+.2f}")
    for k in ("H1", "H2", "H3", "H4", "H5"):
        pv = H[k]["p_holm"]
        m["p" + {"H1": "One", "H2": "Two", "H3": "Three", "H4": "Four", "H5": "Five"}[k]] = "<0.001" if pv < 0.001 else f"{pv:.3f}"
    sx = H["S6_vs_S3"]
    m.update(fixRoute=f"{100 * sx['route_all']['diff']:+.1f}", fixRouteLo=f"{100 * sx['route_all']['lo']:+.1f}",
             fixRouteHi=f"{100 * sx['route_all']['hi']:+.1f}", fixBeh=f"{100 * sx['route_behaviour']['diff']:+.1f}",
             fixBsev=f"{100 * sx['route_b77']['diff']:+.1f}", fixBit=f"{100 * sx['route_bitext']['diff']:+.1f}",
             fixComp=f"{100 * sx['compliant_behaviour_s0']['diff']:+.1f}", fixCompP=f"{sx['compliant_behaviour_s0']['p']:.3f}",
             fixQ=f"{sx['quality_behaviour_s0']['diff']:+.2f}", fixQLo=f"{sx['quality_behaviour_s0']['lo']:+.2f}",
             fixQHi=f"{sx['quality_behaviour_s0']['hi']:+.2f}")
    if "primary_vs_second" in rel:
        r = rel["primary_vs_second"]
        m.update(relN=f"{r['n']:,}", relItems=str(r["items"]), relKq=f2(r["quality"]["wkappa"]), relWithin=p0(r["quality"]["within1"]),
                 relKcomp=f2(r["compliant"]["kappa"]), relKinv=f2(r["invented"]["kappa"]), relKref=f2(r["refused"]["kappa"]),
                 relTau=f2(r["system_rank"]["kendall_tau"]), relMeanA=f2(r["quality"]["mean_a"]), relMeanB=f2(r["quality"]["mean_b"]),
                 relInvA=p0(r["invented"]["rate_a"]), relInvB=p0(r["invented"]["rate_b"]))
    if "test_retest" in rel:
        r = rel["test_retest"]
        m.update(rtN=f"{r['n']:,}", rtKq=f2(r["quality"]["wkappa"]), rtKcomp=f2(r["compliant"]["kappa"]),
                 rtExact=p0(r["quality"]["exact"]))
    ls = rel.get("length_quality_spearman", {})
    if ls:
        m["lenRhoMin"], m["lenRhoMax"] = f"{min(ls.values()):+.2f}", f"{max(ls.values()):+.2f}"
    scname = {"S6_vs_T": "scSsixT", "S6_4bit_vs_T": "scSsixqT", "S6_vs_S3": "scSsixSthree", "S1_vs_B1": "scSoneBone",
              "S3_vs_S2": "scSthreeStwo", "gap_S6-s0": "scGapSsix", "gap_S6-s0-gptq": "scGapSsixq", "gap_S3-s0": "scGapSthree",
              "gap_T4": "scGapTfour"}
    for k, v in sc.items():
        key = scname[k]
        if "gap" in v:
            m[key], m[key + "Lo"], m[key + "Hi"] = p0(v["gap"]), p0(v["lo"]), p0(v["hi"])
        else:
            m[key], m[key + "Lo"], m[key + "Hi"] = f"{v['diff']:+.2f}", f"{v['lo']:+.2f}", f"{v['hi']:+.2f}"
        m[key + "N"] = str(v["n"])
    for key, arm in (("T", "T"), ("Ssix", "S6"), ("Ssixq", "S6-4bit"), ("Sthree", "S3")):
        r = ru[arm]
        m[f"urg{key}"] = p0(r["urgent_recall"].get("seed_mean") or r["urgent_recall"]["p"])
        m[f"dec{key}"] = p0(r["decline_recall"].get("seed_mean") or r["decline_recall"]["p"])
        m[f"crit{key}"] = p1(r["critical"].get("seed_mean") or r["critical"]["p"])
    for key, arm in (("T", "T"), ("Ssixq", "S6-4bit"), ("Sthree", "S3"), ("Ssix", "S6")):
        if arm in cq:
            m[f"core{key}"] = f2(cq[arm]["quality"]["mean"])
    lines = ["% generated by caia.report_assets from report/results.json; do not edit"]
    for k, v in sorted(m.items()):
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (REP / "numbers.tex").write_text("\n".join(lines) + "\n")
    return m


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    R = load()
    fig_frontier(R)
    fig_behaviour(R)
    table_main(R)
    table_hypotheses(R)
    table_reliability(R)
    table_efficiency(R)
    table_gates(R)
    slide_charts(R)
    numbers(R)
    print("figures:", sorted(p.name for p in FIG.iterdir()), "| tables:", sorted(p.name for p in TAB.iterdir()))


if __name__ == "__main__":
    main()
