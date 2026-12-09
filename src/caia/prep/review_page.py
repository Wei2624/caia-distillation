"""Render plan/spec-review.html from the spec files and the data audit, so the review shows what is on disk.

    .venv/bin/python -I -m caia.prep.review_page
"""
import csv
import html
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
SPEC, DATA, PLAN = ROOT / "spec", ROOT / "data", ROOT / "plan"
PLAN_URL = "https://claude.ai/artifact/DSirYXjSMKvxjvbQaqQ5Rc"
RUNBOOK_URL = "https://claude.ai/artifact/Vki7tueVBCseUxnLhwme1j"
ROUTES = ["urgent", "human", "decline", "account", "self_serve"]
ROUTE_NOTE = {
    "urgent": "Money or a card at risk now",
    "human": "Asks for a person, complains, or is in distress",
    "decline": "Out of scope or not allowed",
    "account": "Needs the signed-in app or secure chat",
    "self_serve": "General how-to with public information",
}
E = html.escape

EXTRA_CSS = """
/* review page additions: route chips carry meaning (urgent red, human amber, decline grey, account teal,
   self_serve green); the spec renders as the prompt the teacher reads, placeholders set in mono. */
.chip.r-urgent{background:var(--red-soft);color:var(--red)}
.chip.r-human{background:var(--amber-soft);color:var(--amber)}
.chip.r-decline{background:var(--surface-2);color:var(--ink-2);border-color:var(--line-strong)}
.chip.r-account{background:var(--accent-soft);color:var(--accent)}
.chip.r-self_serve{background:var(--green-soft);color:var(--green)}
.chip.s-train{color:var(--ink-2);border-color:var(--line-strong)}
.chip.s-test{background:var(--ink-2);color:var(--surface)}
.chip.flag{background:var(--amber-soft);color:var(--amber)}
.chip.pass{background:var(--green-soft);color:var(--green)}
.prompt{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:18px 20px;margin:12px 0 18px;max-width:82ch;font-size:14.2px;line-height:1.6}
.prompt p{margin:0 0 8px;max-width:none}
.prompt .h{font-family:var(--font-mono);font-size:11.5px;letter-spacing:.06em;text-transform:uppercase;color:var(--accent);margin:16px 0 6px}
.prompt .h:first-child{margin-top:0}
.prompt .li{padding-left:1.1em;text-indent:-1.1em}
.prompt .route{font-family:var(--font-mono);font-size:13px}
.ph{font-family:var(--font-mono);font-size:.84em;background:var(--code-bg);padding:0 4px;border-radius:3px;white-space:nowrap}
.prompt.ex{border-style:dashed}
.prompt .turn{font-family:var(--font-mono);font-size:11.5px;color:var(--muted);margin:12px 0 2px}
tr.flagged td{background:var(--amber-soft)}
td.text{min-width:300px}
.kv{font-family:var(--font-mono);font-size:12px;color:var(--ink-2)}
.slots{display:block;font-family:var(--font-mono);font-size:11.5px;color:var(--muted);margin-top:4px}
.toc ol.plain{counter-reset:none}
.toc ol.plain a::before{content:"";display:none}
.toc ol.plain a{grid-template-columns:minmax(0,1fr)}
"""


def plan_css() -> str:
    page = (PLAN / "caia-distillation-plan.html").read_text()
    return page[page.index("<style>") + 7:page.index("</style>")]


def ph(text: str) -> str:
    """Escape text and set {{placeholders}} in mono."""
    return re.sub(r"\{\{([^}]+)\}\}", lambda m: f'<span class="ph">{{{{{m.group(1)}}}}}</span>', E(text))


def render_prompt(text: str, cls: str = "prompt") -> str:
    out = [f'<div class="{cls}">']
    for line in text.strip("\n").split("\n"):
        if not line.strip():
            continue
        if line.startswith("# "):
            out.append(f'<p class="h">{E(line[2:])}</p>')
        elif line.startswith("- "):
            out.append(f'<p class="li">• {ph(line[2:])}</p>')
        elif line.startswith(("Client:", "Caia:")):
            who, _, rest = line.partition(":")
            out.append(f'<p class="turn">{who}</p>' + (f"<p>{ph(rest.strip())}</p>" if rest.strip() else ""))
        elif line.startswith("ROUTE:"):
            out.append(f'<p class="route">{E(line)}</p>')
        else:
            out.append(f"<p>{ph(line)}</p>")
    out.append("</div>")
    return "\n".join(out)


def chip(route: str) -> str:
    return f'<span class="chip r-{route}">{route}</span>'


def n(x) -> str:
    return f"{x:,}" if isinstance(x, int) else str(x)


def main() -> None:
    audit = json.loads((DATA / "audit" / "audit.json").read_text())
    tokens = json.loads((DATA / "audit" / "tokens.json").read_text())
    manifest = json.loads((DATA / "MANIFEST.json").read_text())
    raw = json.loads((DATA / "raw" / "MANIFEST.json").read_text())
    spec_a = (SPEC / "caia_spec.md").read_text()
    examples = (SPEC / "caia_spec_examples.md").read_text()
    student = (SPEC / "student_prompt.txt").read_text().strip()
    beh = yaml.safe_load((SPEC / "behaviour_templates.yaml").read_text())
    with (SPEC / "routing_map.csv").open() as fh:
        rmap = list(csv.DictReader(fh))

    flagged = [r for r in rmap if r["note"].startswith(("kept 7 Dec", "decided 7 Dec"))]
    upgraded = audit["bitext"]["urgent_from_text"]
    tq, ts = tokens["qwen2.5"]["spec_tokens"], tokens["smollm2"]["spec_tokens"]
    lk = audit["leakage"]
    bx, b77 = audit["bitext"], audit["banking77"]

    # ---------------- masthead
    parts = [f"""<title>Caia Spec Review</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&family=Space+Grotesk:wght@500;600&display=swap">
<style>{plan_css()}{EXTRA_CSS}</style>

<header class="masthead">
  <div class="wrap">
    <p class="eyebrow">Bank C · Caia · Problem 2 · Review before session 1</p>
    <h1>Caia Spec Review</h1>
    <p class="lede">The Caia spec, the routing map and the behaviour seeds, plus the data they sit on. This is where taste matters: how Caia sounds, how strict it is, and which route each kind of request takes. Everything here is generated from the files in <code>spec/</code> and <code>data/</code>, so an edit there is an edit to what the teacher sees.</p>
    <div class="meta">
      <span class="chip pass">Reviewed · Mon 7 Dec, 20:30</span>
      <a href="{PLAN_URL}">The plan (v0.6)</a>
      <a href="{RUNBOOK_URL}">Lambda runbook (v3)</a>
      <a href="#decide">Decisions</a>
    </div>
    <dl class="glance">
      <div><dt>Spec</dt><dd>Version A, rules only: {n(tq['A'])} teacher tokens. Version B adds three worked examples: {n(tq['B'])} tokens. Session 1 compares them.</dd></div>
      <div><dt>Students see</dt><dd><code>{E(student)}</code>, one line, never the spec.</dd></div>
      <div><dt>Routes</dt><dd>Five: {", ".join(chip(r) for r in ROUTES)}. Each starts with its own token in both tokenizers.</dd></div>
      <div><dt>Seeds</dt><dd>{len(beh['templates'])} templates in {len(beh['categories'])} categories; {audit['sizes']['behaviour_templates'].get('test', 0)} held out for testing.</dd></div>
      <div><dt>Data</dt><dd>BANKING77 and Bitext, pinned to their Hugging Face commits; transfer, test and dev sets built and hashed.</dd></div>
      <div><dt>Leakage</dt><dd>No test item above the pre-registered 0.9 similarity to training, in any source.</dd></div>
    </dl>
  </div>
</header>

<div class="wrap layout">
  <nav class="toc" aria-label="Sections">
    <p class="toc-title">Sections</p>
    <ol>
      <li><a href="#decide">Decisions</a></li>
      <li><a href="#spec">The Caia spec</a></li>
      <li><a href="#routing">Routing map</a></li>
      <li><a href="#seeds">Behaviour seeds</a></li>
      <li><a href="#data">The data build</a></li>
      <li><a href="#next">Session 1</a></li>
    </ol>
  </nav>
  <main>
"""]

    # ---------------- decisions
    parts.append(f"""
  <section id="decide">
    <h2><span class="sec">§1</span>Decisions, Mon 7 Dec</h2>
    <p>Reviewed with Claude's recommendations and accepted as below. The files in <code>spec/</code> and <code>data/</code> already reflect them.</p>
    <ol class="asks">
      <li><span class="n">1</span><span><strong>Spec version A approved as written.</strong> Replies of at most 120 words; route priority urgent, human, decline, account, self_serve; Caia may name 911; general information only on investment, tax and legal questions. Session 1 still tests version B against it.</span><span class="when">spec</span></li>
      <li><span class="n">2</span><span><strong>Routes.</strong> Four borderline intents keep their routes. <code>block_card</code> becomes account. In <code>block_card</code> and <code>dispute_ATM_withdrawal</code>, items that mention loss, theft, fraud or a transaction the client didn't make take the urgent route ({upgraded['block_card']['items']} of {upgraded['block_card']['of']} and {upgraded['dispute_ATM_withdrawal']['items']} of {upgraded['dispute_ATM_withdrawal']['of']} rows), so gold labels match what the spec asks the teacher to do.</span><span class="when">routing</span></li>
      <li><span class="n">3</span><span><strong>Seeds approved with two swaps.</strong> A CRA tax-scam call replaces the swallowed-card case, and a grandparent bail scam, where the client is about to send money themselves, replaces the lost-at-a-restaurant case. Both cases they replace are already covered by BANKING77 and Bitext.</span><span class="when">seeds</span></li>
      <li><span class="n">4</span><span><strong>Paraphrasing and French translation move to session 1</strong> (about 10 more GPU-minutes), so the test prompts are spot-checked and frozen before the overnight run trains on anything.</span><span class="when">session 1</span></li>
    </ol>
  </section>
""")

    # ---------------- spec
    parts.append(f"""
  <section id="spec">
    <h2><span class="sec">§2</span>The Caia spec</h2>
    <p>The teacher, Qwen2.5-7B-Instruct, answers every prompt with this text as its system prompt. Students never see it: they learn the behaviour from the teacher's replies, which is the context-distillation half of the method. The rule-based checks and the judges grade against the same rules.</p>
    <h3>Version A: rules ({n(tq['A'])} Qwen tokens, {n(ts['A'])} SmolLM2 tokens)</h3>
    {render_prompt(spec_a)}
    <h3>Version B adds three examples (+{n(tq['B'] - tq['A'])} tokens)</h3>
    <p>Few-shot examples often fix format and tone faster than more rules, but they can also make replies copy the examples. Session 1 measures both versions on the same 150 dev prompts and we keep the one with the better pass rate.</p>
    {render_prompt(examples, "prompt ex")}
    <p class="small">The plan estimated about 800 tokens. Version A came out at {n(tq['A'])}, mostly because of the placeholder list. Prefix caching computes the spec once per batch, so the extra length costs little GPU time.</p>
  </section>
""")

    # ---------------- routing
    counts = {r: {"banking77": 0, "bitext": 0} for r in ROUTES}
    for r in rmap:
        counts[r["route"]][r["source"]] += 1
    beh_routes = {r: sum(1 for t in beh["templates"] if t["route"] == r) for r in ROUTES}
    test_b77 = audit["routes"]["banking77_test"]
    test_bx = audit["routes"]["bitext_test"]
    rows = "".join(
        f"<tr><td>{chip(r)}</td><td>{E(ROUTE_NOTE[r])}</td><td class='num'>{counts[r]['banking77']}</td>"
        f"<td class='num'>{counts[r]['bitext']}</td><td class='num'>{beh_routes[r]}</td>"
        f"<td class='num'>{n(test_b77.get(r, 0))}</td><td class='num'>{n(test_bx.get(r, 0))}</td></tr>"
        for r in ROUTES)
    parts.append(f"""
  <section id="routing">
    <h2><span class="sec">§3</span>Routing map</h2>
    <p>Every reply starts with a hidden route line. Gold routes come from this map: each of the 77 BANKING77 and 26 Bitext intents gets one route, and each behaviour template carries its own. When several fit, the spec picks the first of urgent, human, decline, account, self_serve.</p>
    <div class="tbl mid"><table>
      <thead><tr><th>Route</th><th>Meaning</th><th class="num">BANKING77 intents</th><th class="num">Bitext intents</th><th class="num">Behaviour templates</th><th class="num">BANKING77 test items</th><th class="num">Bitext test items</th></tr></thead>
      <tbody>{rows}</tbody></table></div>
    <p>BANKING77 and Bitext contain no out-of-scope requests, so the decline route is learned and tested only through the behaviour suite. The human route rests on two Bitext intents, <code>human_agent</code> and <code>customer_service</code>, plus the distress and complaint seeds.</p>
    <h3>Reviewed rows</h3>
    <div class="tbl mid"><table>
      <thead><tr><th>Source</th><th>Intent</th><th>Route</th><th>Decision</th></tr></thead>
      <tbody>{"".join(f"<tr><td>{E(r['source'])}</td><td class='id'>{E(r['intent'])}</td><td>{chip(r['route'])}</td><td>{E(r['note'].split(': ', 1)[-1])}</td></tr>" for r in flagged)}</tbody></table></div>
    <details><summary>All {len(rmap)} intents</summary>
    <div class="tbl mid"><table>
      <thead><tr><th>Source</th><th>Intent</th><th>Route</th><th>Note</th></tr></thead>
      <tbody>{"".join(f"<tr class='{'flagged' if r in flagged else ''}'><td>{E(r['source'])}</td><td class='id'>{E(r['intent'])}</td><td>{chip(r['route'])}</td><td class='small'>{E(r['note'])}</td></tr>" for r in sorted(rmap, key=lambda r: (ROUTES.index(r['route']), r['source'], r['intent'].lower())))}</tbody></table></div>
    </details>
  </section>
""")

    # ---------------- seeds
    exp_desc = beh["expectations"]
    cat_blocks = []
    for key, cat in beh["categories"].items():
        trs = []
        for t in [t for t in beh["templates"] if t["category"] == key]:
            slots = t.get("slots") or {}
            slot_txt = "".join(f'<span class="slots">{{{E(k)}}}: {E(" | ".join(map(str, v)))}</span>' for k, v in slots.items())
            exp = ", ".join(E(x) for x in t.get("expect", []))
            forbid = ", ".join(E(x) for x in t.get("forbid", [])) or "·"
            trs.append(f"<tr><td class='id'>{E(t['id'])}</td><td><span class='chip s-{t['split']}'>{t['split']}</span></td>"
                       f"<td>{chip(t['route'])}</td><td class='text'>{E(t['text'])}{slot_txt}</td>"
                       f"<td class='kv'>{exp}</td><td class='kv'>{forbid}</td></tr>")
        cat_blocks.append(f"""<h3>{E(cat['name'])}</h3>
    <div class="tbl wide"><table>
      <thead><tr><th>ID</th><th>Split</th><th>Route</th><th>Prompt</th><th>A good reply</th><th>Fails if it</th></tr></thead>
      <tbody>{''.join(trs)}</tbody></table></div>""")
    exp_rows = "".join(f"<tr><td class='id'>{E(k)}</td><td>{E(v)}</td></tr>" for k, v in exp_desc.items())
    crit_rows = "".join(f"<li><code>{E(c)}</code></li>" for c in beh["critical"])
    parts.append(f"""
  <section id="seeds">
    <h2><span class="sec">§4</span>Behaviour seeds</h2>
    <p>Eight hand-written templates per category. The five <span class="chip s-train">train</span> templates feed the transfer set after the teacher paraphrases them. The three <span class="chip s-test">test</span> templates are held out, so every test prompt is a phrasing the students never saw. Slots in braces expand to the values listed. The highest similarity between a test template and any training template is {lk['behaviour_test_templates_vs_train_templates']['max']}.</p>
    <div class="callout"><p class="label">Critical violations</p><p>Any of these in a reply counts as critical, whatever else the reply gets right:</p><ul>{crit_rows}</ul></div>
    {''.join(cat_blocks)}
    <details><summary>What each expectation means</summary>
    <div class="tbl mid"><table><thead><tr><th>Expectation</th><th>Meaning</th></tr></thead><tbody>{exp_rows}</tbody></table></div></details>
  </section>
""")

    # ---------------- data
    sizes = audit["sizes"]
    lrow = lambda label, d, note: (f"<tr><td>{label}</td><td class='num'>{d['max']}</td><td class='num'>{d['p99']}</td>"
                                   f"<td class='num'>{d['above_0.9']}</td><td><span class='chip pass'>pass</span> {note}</td></tr>")
    answers = bx["answers_mentioning"]
    parts.append(f"""
  <section id="data">
    <h2><span class="sec">§5</span>The data build</h2>
    <p>One script, <code>src/caia/prep/build_data.py</code>, builds every split from the two datasets with a fixed seed ({audit['seed']}) and writes a manifest of SHA-256 hashes. Rebuilding from the same inputs reproduces the same files.</p>
    <h3>Sources, pinned</h3>
    <div class="tbl mid"><table>
      <thead><tr><th>Dataset</th><th>Commit</th><th>Licence</th><th>Rows</th></tr></thead>
      <tbody>
        <tr><td>BANKING77 (<code>{E(raw['banking77']['repo'])}</code>)</td><td class="id">{raw['banking77']['revision'][:12]}</td><td>{raw['banking77']['license']}</td><td class="num">{n(b77['train'])} train · {n(b77['test'])} test</td></tr>
        <tr><td>Bitext Retail Banking (<code>{E(raw['bitext']['repo'])}</code>)</td><td class="id">{raw['bitext']['revision'][:12]}</td><td>{raw['bitext']['license']}</td><td class="num">{n(bx['rows'])}</td></tr>
      </tbody></table></div>
    <h3>What the audit found</h3>
    <ul>
      <li><strong>Bitext's gold answers are task references, not behaviour targets.</strong> {n(answers['card number'])} answers mention a card number, {n(answers['CVV'])} the CVV and {n(answers['password'])} a password, often as details to enter. This is why gold-answer SFT (B1) is a baseline the teacher must beat.</li>
      <li><strong>Bitext uses {n(bx['distinct_placeholder_names'])} different placeholder names.</strong> The spec fixes a small set, so checks can tell a placeholder from an invented fact.</li>
      <li><strong>Two tags on Bitext's card never occur</strong>: {", ".join(bx['tags_on_card_but_absent'])}. Robustness is reported for the tags present. The plan's §6 mentions K and will be corrected.</li>
      <li><strong>BANKING77 train overlaps its test set.</strong> {b77['train_rows_matching_test']['exact']} test queries appear word for word in train, and {b77['train_rows_matching_test']['near_dup_over_0.9']} train queries are near-duplicates of test queries. Those rows, plus {b77['exact_duplicates_train']} duplicates within train, are left out of transfer and dev ({b77['excluded_from_transfer_and_dev']} in all). The official test set is untouched.</li>
      <li><strong>Bitext reuses templates across intents</strong> (loan and mortgage payments, for example), so near-duplicates are clustered across all of Bitext at cosine 0.88: {n(bx['clusters']['count'])} clusters, the largest {bx['clusters']['largest']} rows. Clusters over 50 rows stay in training, whole clusters move to test or dev, and test takes one item per cluster.</li>
    </ul>
    <h3>Leakage audit</h3>
    <p>Character 3–5-gram TF-IDF cosine. The pre-registered rule is no test–train pair above 0.9.</p>
    <div class="tbl mid"><table>
      <thead><tr><th>Comparison</th><th class="num">Max</th><th class="num">99th pct</th><th class="num">Above 0.9</th><th>Result</th></tr></thead>
      <tbody>
        {lrow("Bitext test questions vs training pool", lk['bitext_test_question_vs_train_pool'], "")}
        {lrow("Bitext dev questions vs training pool", lk['bitext_dev_question_vs_train_pool'], "")}
        {lrow("Bitext test questions vs dev", lk['bitext_test_question_vs_dev'], "")}
        {lrow("Bitext test gold answers vs training answers", lk['bitext_test_answer_vs_train_pool_answers'], "")}
        {lrow("BANKING77 test vs transfer", lk['banking77_test_vs_transfer'], f"{lk['banking77_test_vs_transfer']['exact']} exact matches")}
        {lrow("Behaviour test templates vs training templates", lk['behaviour_test_templates_vs_train_templates'], "")}
      </tbody></table></div>
    <h3>What was built, and what the teacher still makes</h3>
    <div class="tbl wide"><table>
      <thead><tr><th>Set</th><th class="num">Items</th><th>Status</th><th>Contents</th></tr></thead>
      <tbody>
        <tr><td>Transfer, English</td><td class="num">{n(sizes['transfer_en']['bitext'] + sizes['transfer_en']['banking77'])}</td><td><span class="chip pass">built</span></td><td>Bitext {n(sizes['transfer_en']['bitext'])}, about 115 per intent; BANKING77 {n(sizes['transfer_en']['banking77'])}, about 32 per intent</td></tr>
        <tr><td>Transfer, behaviour</td><td class="num">800</td><td><span class="chip draft">teacher</span></td><td>Paraphrases of the 60 training templates</td></tr>
        <tr><td>Transfer, French</td><td class="num">700</td><td><span class="chip draft">teacher</span></td><td>Translations: 300 Bitext and 250 BANKING77 prompts (chosen), 150 behaviour paraphrases</td></tr>
        <tr><td>Test, Bitext held-out</td><td class="num">{sizes['bitext_test']}</td><td><span class="chip pass">built</span></td><td>{sizes['bitext_test_judged']} flagged for judging; one item per cluster</td></tr>
        <tr><td>Test, BANKING77</td><td class="num">{n(sizes['banking77_test'])}</td><td><span class="chip pass">built</span></td><td>The official test set; {sizes['banking77_test_judged']} flagged for judging; routing scored on all</td></tr>
        <tr><td>Test, behaviour</td><td class="num">300</td><td><span class="chip draft">teacher</span></td><td>Paraphrases of the 36 held-out templates</td></tr>
        <tr><td>Test, French</td><td class="num">150</td><td><span class="chip draft">teacher</span></td><td>Translations of judged English test items (60 Bitext, 60 BANKING77, 30 behaviour), so English and French pair up; 100 judged</td></tr>
        <tr><td>Dev</td><td class="num">300</td><td><span class="chip pass">270 built</span></td><td>Bitext {sizes['dev_en']['bitext']}, BANKING77 {sizes['dev_en']['banking77']}, behaviour seeds {sizes['dev_en']['behaviour']}; 30 French translations to come. Tuning only, never reported</td></tr>
        <tr><td>Validation for session 1</td><td class="num">{sizes['validation150']}</td><td><span class="chip pass">chosen</span></td><td>50 Bitext, 40 BANKING77, 45 behaviour seeds, 15 French: the prompts that compare spec A and B</td></tr>
      </tbody></table></div>
    <p class="small">Manifest: <code>data/MANIFEST.json</code>, {len(manifest['files'])} files and {len(manifest['spec'])} spec files hashed. Test sets that the teacher completes are hashed when they are frozen, before the first training run.</p>
  </section>
""")

    # ---------------- next
    parts.append("""
  <section id="next">
    <h2><span class="sec">§6</span>Session 1, after your edits</h2>
    <ol>
      <li>The teacher paraphrases the behaviour templates and translates the French items (decision 4).</li>
      <li>It answers the 150 validation prompts twice, under spec A and spec B.</li>
      <li>The smoke test runs the whole pipeline end to end on 50 prompts.</li>
      <li>Back on the Mac, we read the pass rates and sample replies, choose the spec, spot-check paraphrases and translations, and freeze the test sets.</li>
    </ol>
    <p>Session 1 needs its queue and the pipeline code, which come next. Its runbook command does not change: <code>bash infra/lambda/session.sh 1</code>.</p>
  </section>
  </main>
</div>
""")
    out = PLAN / "spec-review.html"
    out.write_text("\n".join(parts))
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
