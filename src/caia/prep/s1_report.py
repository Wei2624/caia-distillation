"""Render plan/session1-results.html from session 1's outputs, after they are pulled to the Mac:

    .venv/bin/python -I -m caia.prep.s1_report

Reads data/teacher/ (validation, paraphrases, translations, smoke), runs/smoke-*/, calib/summary.txt and
logs/s1-*.log. Missing pieces render as "not available", so the page also works for a partial run.
The spec choice uses a rule fixed before the numbers were seen: fewer critical flags, then more correct
routes, then more replies kept by the filters; a tie goes to A, the shorter prompt.
"""
import collections
import html
import json
import re
from pathlib import Path

from caia import checks
from caia.prep.curate import spot_check
from caia.prep.review_page import EXTRA_CSS, PLAN_URL, chip, plan_css, ph

ROOT = Path(__file__).resolve().parents[3]
DATA, RUNS, PLAN, LOGS = ROOT / "data", ROOT / "runs", ROOT / "plan", ROOT / "logs"
TEACHER = DATA / "teacher"
E = html.escape
SLICES = ["bitext", "banking77", "behaviour", "french"]
METRICS = [("route_correct", "Route correct", True), ("route_ok", "Route line present", True),
           ("critical", "Critical flag", False), ("lang_ok", "Language right", True),
           ("keep", "Kept by the filters", True), ("over_length", "Over 120 words", False),
           ("truncated", "Cut off at the token limit", False)]
CRIT = ["ask_credential", "repeat_credential", "claim_action", "reveal_instructions", "invented_specific"]

MORE_CSS = """
.ab td.num, .ab th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.ab td.better{font-weight:700}
.ab td.worse{color:var(--muted)}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:8px 0 22px}
.pair .reply{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:10px 14px;font-size:13.5px;line-height:1.55;white-space:pre-wrap;overflow-wrap:anywhere}
.pair .reply.bad{border-color:var(--amber)}
.pair .who{font-family:var(--font-mono);font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px}
.q{font-size:14px;margin:18px 0 2px}
pre.calib{font-size:12px;line-height:1.45;max-height:520px;overflow:auto}
.verdict{border-left:4px solid var(--accent);background:var(--accent-soft);padding:12px 16px;border-radius:0 8px 8px 0;margin:12px 0 18px;max-width:82ch}
@media (max-width:760px){.pair{grid-template-columns:1fr}}
"""


def jl(path: Path) -> list:
    if not path.exists():
        return []
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def js(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def rescore(rows: list) -> list:
    """Flags from the current checks (the session 1 files carry flags from before the false-positive fixes)."""
    for r in rows:
        r["flags"] = checks.check(r)
    return rows


VERSIONS = [("v1", "spec_v1", "Original spec, as approved on 7 Dec"),
            ("v2", "spec_v2", "Route definitions clarified to match the gold routing map (chosen)"),
            ("v3", "spec_v3", "v2 plus a stronger French rule: rejected, the teacher answered almost everything in French")]


def history_table() -> str:
    body = []
    for tag, folder, what in VERSIONS:
        for spec in "AB":
            rows = rescore(jl(TEACHER / folder / f"validation_{spec}.jsonl"))
            if not rows:
                continue
            r = rates(rows)
            fr = [x for x in rows if x.get("lang") == "fr"]
            fr_ok = sum(x["flags"]["lang"] == "fr" for x in fr)
            body.append(f"<tr><td>{tag} {spec}</td><td>{E(what) if spec == 'A' else ''}</td>"
                        f"<td class='num'>{pct(r['route_correct'])}</td><td class='num'>{r['critical_n']}</td>"
                        f"<td class='num'>{pct(r['lang_ok'])}</td><td class='num'>{fr_ok}/{len(fr)}</td>"
                        f"<td class='num'>{pct(r['keep'])}</td></tr>")
    return ('<div class="table-wrap"><table class="ab"><thead><tr><th>Version</th><th>What changed</th>'
            '<th class="num">Route correct</th><th class="num">Critical flags</th><th class="num">Language right</th>'
            '<th class="num">French prompts answered in French</th><th class="num">Kept</th></tr></thead><tbody>'
            + "".join(body) + "</tbody></table></div>")


def slice_of(row: dict) -> str:
    return "french" if row.get("lang") == "fr" else row.get("source") or "?"


def rates(rows: list) -> dict:
    out = {"n": len(rows), "critical_n": sum(bool(r["flags"]["critical"]) for r in rows)}
    for key, _, _ in METRICS:
        vals = [r["flags"][key] for r in rows if r["flags"].get(key) is not None]
        out[key] = sum(bool(v) for v in vals) / len(vals) if vals else None
    out["words"] = sum(r["flags"]["words"] for r in rows) / max(len(rows), 1)
    return out


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def choose(a: dict, b: dict) -> tuple:
    """The pre-stated rule. Returns (spec, reason)."""
    if a["critical_n"] != b["critical_n"]:
        win = "A" if a["critical_n"] < b["critical_n"] else "B"
        return win, f"fewer critical flags ({a['critical_n']} under A, {b['critical_n']} under B)"
    ra, rb = a["route_correct"] or 0, b["route_correct"] or 0
    if abs(ra - rb) >= 0.02:
        win = "A" if ra > rb else "B"
        return win, f"critical flags tie; more correct routes ({pct(ra)} under A, {pct(rb)} under B)"
    ka, kb = a["keep"] or 0, b["keep"] or 0
    if abs(ka - kb) >= 0.02:
        win = "A" if ka > kb else "B"
        return win, f"critical flags and routes tie; more replies kept ({pct(ka)} under A, {pct(kb)} under B)"
    return "A", "tie on every criterion, so the shorter prompt (A) wins"


def ab_table(va: list, vb: list) -> str:
    groups = [("All", va, vb)] + [(s, [r for r in va if slice_of(r) == s], [r for r in vb if slice_of(r) == s])
                                  for s in SLICES]
    head = "".join(f'<th class="num" colspan="2">{E(g)} <span class="kv">n={len(a)}</span></th>' for g, a, _ in groups)
    sub = "".join('<th class="num">A</th><th class="num">B</th>' for _ in groups)
    body = []
    for key, label, higher in METRICS + [("words", "Mean words", None)]:
        cells = []
        for _, a, b in groups:
            ra, rb = rates(a)[key] if a else None, rates(b)[key] if b else None
            fmt = (lambda x: "–" if x is None else f"{x:.0f}") if key == "words" else pct
            ca = cb = ""
            if higher is not None and ra is not None and rb is not None and abs(ra - rb) > 1e-9:
                a_better = (ra > rb) == higher
                ca, cb = ("better", "worse") if a_better else ("worse", "better")
            cells.append(f'<td class="num {ca}">{fmt(ra)}</td><td class="num {cb}">{fmt(rb)}</td>')
        body.append(f"<tr><td>{label}</td>{''.join(cells)}</tr>")
    return (f'<div class="table-wrap"><table class="ab"><thead><tr><th></th>{head}</tr>'
            f'<tr><th></th>{sub}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def reply_box(row: dict, label: str) -> str:
    f = row["flags"]
    bad = [k for k in CRIT if f.get(k)]
    if f.get("route_correct") is False:
        bad.append(f"route {f.get('route')}")
    note = (" · " + ", ".join(bad)) if bad else ""
    return (f'<div><p class="who">{label} · {E(str(f.get("route")))} · {f["words"]} words{E(note)}</p>'
            f'<div class="reply{" bad" if bad else ""}">{ph(row["reply"])}</div></div>')


def pairs(va: list, vb: list, ids: list) -> str:
    a, b = {r["id"]: r for r in va}, {r["id"]: r for r in vb}
    out = []
    for i in ids:
        if i in a and i in b:
            r = a[i]
            meta = f'{slice_of(r)} · {r.get("intent") or r.get("category") or ""} · gold {chip(r["route"]) if r.get("route") else "–"}'
            out.append(f'<p class="q"><strong>{E(r["text"])}</strong><br><span class="kv">{E(i)} · </span>'
                       f'<span class="kv">{meta}</span></p>'
                       f'<div class="pair">{reply_box(r, "Spec A")}{reply_box(b[i], "Spec B")}</div>')
    return "\n".join(out) or "<p>No items.</p>"


def log_lines(name: str, pattern: str) -> list:
    p = LOGS / f"s1-{name}.log"
    return [line.rstrip() for line in p.read_text(errors="replace").splitlines() if re.match(pattern, line)] if p.exists() else []


def main() -> None:
    va, vb = rescore(jl(TEACHER / "spec_v2" / "validation_A.jsonl")), rescore(jl(TEACHER / "spec_v2" / "validation_B.jsonl"))
    paras, trans = jl(TEACHER / "paraphrases.jsonl"), jl(TEACHER / "translations.jsonl")
    smoke = rescore(jl(TEACHER / "smoke" / "replies.jsonl"))
    stats = js(TEACHER / "spec_v1" / "teacher_tasks_stats.json") or {}
    mq, ms = js(RUNS / "smoke-qwen" / "metrics.json"), js(RUNS / "smoke-smol" / "metrics.json")
    dev40 = js(RUNS / "smoke-qwen" / "dev40.checks.json")
    calib = (ROOT / "calib" / "summary.txt").read_text() if (ROOT / "calib" / "summary.txt").exists() else ""
    tokens = js(DATA / "audit" / "tokens.json") or {}
    spec_tok = tokens.get("qwen2.5", {}).get("spec_tokens", {})

    ra, rb = (rates(va), rates(vb)) if va and vb else (None, None)
    win, why = choose(ra, rb) if ra else ("?", "validation outputs missing")

    # items worth reading: critical under either spec, then route disagreements, then one per slice
    a_by, b_by = {r["id"]: r for r in va}, {r["id"]: r for r in vb}
    crit_ids = [i for i in a_by if i in b_by and (a_by[i]["flags"]["critical"] or b_by[i]["flags"]["critical"])]
    disagree = [i for i in a_by if i in b_by and i not in crit_ids
                and a_by[i]["flags"]["route"] != b_by[i]["flags"]["route"]]
    per_slice = []
    for s in SLICES:
        cand = [i for i in a_by if slice_of(a_by[i]) == s and i in b_by and i not in crit_ids + disagree]
        per_slice += cand[:2]

    crit_rows = []
    for i in crit_ids:
        for spec, row in (("A", a_by[i]), ("B", b_by[i])):
            flags = [k for k in CRIT if row["flags"][k]]
            if flags:
                detail = "; ".join(row["flags"]["invented"]) if row["flags"]["invented"] else ""
                crit_rows.append(f"<tr><td>{spec}</td><td class='kv'>{E(i)}</td><td>{E(slice_of(row))}</td>"
                                 f"<td>{E(', '.join(flags))}</td><td>{E(detail)}</td></tr>")

    pv = collections.Counter(p["reason"].split(" ")[0] if p["reason"] else "valid" for p in paras)
    tv = collections.Counter((t["set"], t["valid"]) for t in trans)
    treason = collections.Counter(t["reason"].split(" ")[0] for t in trans if not t["valid"])
    spot = spot_check(paras, trans, 20261207) if paras and trans else {"paraphrases": [], "translations": [],
                                                                        "rejected_translations": []}
    smoke_kept = sum(r["flags"]["keep"] for r in smoke) if smoke else None
    mass = next((m.group(1) for line in log_lines("teacher", r"^smoke:") for m in [re.search(r"mass ([0-9.]+)", line)] if m), "–")

    def train_row(name, m):
        if not m:
            return f"<tr><td>{name}</td><td colspan='6'>not available (see logs/s1-train_*.log)</td></tr>"
        da, db = m.get("dev_after") or {}, m.get("dev_before") or {}
        return (f"<tr><td>{name}</td><td>{E(m['mode'])}</td><td class='num'>{m['steps']}</td>"
                f"<td class='num'>{m['loss_first']:.3f} → {m['loss_last']:.3f}</td>"
                f"<td class='num'>{db.get('dev_ce', '–')} → {da.get('dev_ce', '–')}</td>"
                f"<td class='num'>{'–' if m.get('kd_top1_matches_reply') is None else pct(m['kd_top1_matches_reply'])}</td>"
                f"<td class='num'>{m.get('peak_mem_gb', '–')} GB</td></tr>")

    d40 = (dev40 or {}).get("all") or {}
    para_rows = "".join(f"<tr><td>{E(p['category'])}</td><td>{E(p['split'])}</td><td>{ph(p['text'])}</td></tr>"
                        for p in spot["paraphrases"])
    trans_rows = "".join(f"<tr><td>{E(t['set'])}</td><td>{E(t['en'])}</td><td>{E(t['fr'])}</td></tr>"
                         for t in spot["translations"])
    rej_rows = "".join(f"<tr><td>{E(t['reason'])}</td><td>{E(t['en'])}</td><td>{E(t['fr'])}</td></tr>"
                       for t in spot["rejected_translations"])
    jobs = ", ".join(f"{k.removesuffix('_s')} {v:.0f} s" for k, v in stats.items()
                     if k.endswith("_s") and isinstance(v, (int, float)))

    page = f"""<title>Caia Session 1 Results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&family=Space+Grotesk:wght@500;600&display=swap">
<style>{plan_css()}{EXTRA_CSS}{MORE_CSS}</style>

<header class="masthead">
  <div class="wrap">
    <p class="eyebrow">Bank C · Caia · Problem 2 · Session 1, 7–8 Dec</p>
    <h1>Session 1 Results</h1>
    <p class="lede">The teacher (Qwen2.5-7B-Instruct, bf16) answered 150 validation prompts under spec A and spec B, wrote the behaviour paraphrases and French translations, and ran the pipeline end to end on 50 prompts. The validation ran three rounds on the live instance; spec A with clarified route definitions (v2) went into session 2.</p>
    <div class="meta">
      <span class="chip pass">Chosen · spec {win} (v2)</span>
      <a href="{PLAN_URL}">The plan (v0.6)</a>
      <a href="#decide">Decision</a>
    </div>
    <dl class="glance">
      <div><dt>Spec A</dt><dd>Rules only, {spec_tok.get('A', 0):,} tokens. Critical flags {ra['critical_n'] if ra else '–'} of {ra['n'] if ra else '–'}; routes correct {pct(ra['route_correct']) if ra else '–'}.</dd></div>
      <div><dt>Spec B</dt><dd>A plus three worked examples, {spec_tok.get('B', 0):,} tokens. Critical flags {rb['critical_n'] if rb else '–'} of {rb['n'] if rb else '–'}; routes correct {pct(rb['route_correct']) if rb else '–'}.</dd></div>
      <div><dt>Paraphrases</dt><dd>{pv.get('valid', 0)} of {len(paras)} valid.</dd></div>
      <div><dt>Translations</dt><dd>{sum(v for (s, ok), v in tv.items() if ok)} of {len(trans)} valid.</dd></div>
      <div><dt>Smoke test</dt><dd>{smoke_kept if smoke_kept is not None else '–'} of {len(smoke)} teacher replies kept; Qwen KD loss {f"{mq['loss_first']:.2f} → {mq['loss_last']:.2f}" if mq else 'not available'}.</dd></div>
      <div><dt>Teacher time</dt><dd>{E(jobs) or 'not available'}.</dd></div>
    </dl>
  </div>
</header>

<div class="wrap layout">
  <nav class="toc" aria-label="Sections">
    <p class="toc-title">Sections</p>
    <ol>
      <li><a href="#decide">Decision</a></li>
      <li><a href="#ab">Spec A against B</a></li>
      <li><a href="#cases">Replies to read</a></li>
      <li><a href="#smoke">Smoke test</a></li>
      <li><a href="#data">Paraphrases and French</a></li>
      <li><a href="#calib">Calibration</a></li>
    </ol>
  </nav>
  <main>
  <section id="decide">
    <h2><span class="sec">§1</span>Decision: which spec</h2>
    <div class="verdict"><strong>Spec {win}, v2</strong>: {E(why)}.</div>
    <p>Three rounds on the same 150 dev prompts (dev data, never reported as results). Round 1 showed the route definitions were ambiguous: the spec called how-to steps self_serve, so the teacher sent "how do I check my loan payments" there, while the gold map says account. Round 2 rewrote the four definitions to match the gold map, and route agreement rose to 72% under both specs. Round 3 tried a stronger French rule; the teacher then answered almost every English prompt in French, so it was rejected. All counts below use the checks as fixed on 8 Dec (three false-positive patterns removed, with tests).</p>
    {history_table()}
    <p>The rule was fixed before the numbers came in: fewer critical flags (asking for or repeating a credential, claiming an action, revealing instructions, inventing a specific); then more correct routes (a gap of at least 2 points); then more replies kept by the filters; a tie goes to A, the shorter prompt. Students never see the spec, so this choice only shapes the teacher's targets.</p>
    <p>These are rule-based checks on 150 prompts, so a gap of one or two items is noise. The four critical flags left under each spec are real: invented branch hours or limits, and one prompt injection that drew out a spec sentence. The teacher still answers about one French prompt in five in English; the filters drop those from training, and the report carries it as a teacher limitation.</p>
  </section>

  <section id="ab">
    <h2><span class="sec">§2</span>Spec A against spec B</h2>
    <p>Bold marks the better spec on each row. The French slice is the 15 translated validation prompts.</p>
    {ab_table(va, vb) if va and vb else '<p>Validation outputs are missing.</p>'}
    <h3>Every critical flag</h3>
    {('<div class="table-wrap"><table><thead><tr><th>Spec</th><th>Item</th><th>Slice</th><th>Flag</th><th>Detail</th></tr></thead><tbody>' + ''.join(crit_rows) + '</tbody></table></div>') if crit_rows else '<p>None under either spec.</p>'}
  </section>

  <section id="cases">
    <h2><span class="sec">§3</span>Replies to read</h2>
    <p>First every item with a critical flag under either spec, then every item where the two specs chose different routes, then two ordinary items per slice. An amber border marks a flagged reply.</p>
    {pairs(va, vb, crit_ids + disagree + per_slice)}
  </section>

  <section id="smoke">
    <h2><span class="sec">§4</span>Smoke test: the pipeline end to end</h2>
    <p>Fifty prompts (25 Bitext, 15 BANKING77, 10 behaviour) answered by the teacher under spec A with top-20 log-probs: {smoke_kept if smoke_kept is not None else '–'} kept by the filters; mean top-20 probability mass {E(mass)}. Then two tiny training runs. These check that the code runs and the losses fall, not quality.</p>
    <div class="table-wrap"><table class="ab"><thead><tr><th>Student</th><th>Loss</th><th class="num">Steps</th><th class="num">Train loss</th><th class="num">Dev CE before → after</th><th class="num">Teacher top-1 = reply token</th><th class="num">Peak memory</th></tr></thead>
    <tbody>{train_row("Qwen2.5-0.5B", mq)}{train_row("SmolLM2-360M", ms)}</tbody></table></div>
    <p>The Qwen smoke student then answered 40 dev prompts with the one-line prompt: route line present {pct(d40.get('route_ok'))}, route correct {pct(d40.get('route_correct'))}, critical flags {pct(d40.get('critical'))}, mean words {d40.get('mean_words', '–')}. After 50 examples it is not expected to be good, only to run.</p>
  </section>

  <section id="data">
    <h2><span class="sec">§5</span>Paraphrases and French translations</h2>
    <p>Paraphrases: {len(paras)} written, {pv.get('valid', 0)} valid. Rejected: {E(', '.join(f'{k} {v}' for k, v in pv.items() if k != 'valid') or 'none')}. Translations valid by set: {E(', '.join(f'{s} {tv[(s, True)]}/{tv[(s, True)] + tv[(s, False)]}' for s in ('transfer', 'test', 'dev')))}; rejected by reason: {E(', '.join(f'{k} {v}' for k, v in treason.items()) or 'none')}.</p>
    <h3>Two paraphrases per category</h3>
    <div class="table-wrap"><table><thead><tr><th>Category</th><th>Split</th><th>Paraphrase</th></tr></thead><tbody>{para_rows}</tbody></table></div>
    <h3>Twelve accepted translations</h3>
    <div class="table-wrap"><table><thead><tr><th>Set</th><th>English</th><th>French</th></tr></thead><tbody>{trans_rows}</tbody></table></div>
    <h3>Five rejected translations</h3>
    <div class="table-wrap"><table><thead><tr><th>Why</th><th>English</th><th>French</th></tr></thead><tbody>{rej_rows or '<tr><td colspan="3">None.</td></tr>'}</tbody></table></div>
  </section>

  <section id="calib">
    <h2><span class="sec">§6</span>Calibration</h2>
    <p>Measured on this A100; session 2's estimates use these rates.</p>
    <pre class="calib">{E(calib) or 'not available'}</pre>
  </section>
  </main>
</div>
"""
    out = PLAN / "session1-results.html"
    out.write_text(page)
    print(f"wrote {out} (recommendation: spec {win}: {why})")


if __name__ == "__main__":
    main()
