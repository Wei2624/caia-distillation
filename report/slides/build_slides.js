// Three slides for the Caia distillation PoC, built from report/results.json.
//   NODE_PATH=<dir with pptxgenjs> node report/slides/build_slides.js
// Colours follow the report figures: teacher blue, student orange, quantized teacher aqua, baselines grey.
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "../..");
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "report/results.json"), "utf8"));
const OUT = path.join(ROOT, "report/slides/caia_distillation.pptx");

const INK = "1B2430", INK2 = "5B6573", TINT = "F3F5F8", LINE = "D5DAE1";
const BLUE = "257DE0", ORANGE = "F47230", AQUA = "00B894", GREY = "8C96A3", GREEN = "006C10", RED = "B42318";
const FONT = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.author = "Caia distillation PoC";
pres.title = "Distilling Caia into a 0.5B model";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

const pct = (x, d = 0) => (100 * x).toFixed(d);
const rules = R.rules, eff = R.efficiency, judge = R.judge || {}, cq = R.core_quality || {}, pw = R.pairwise || {};
const H = R.hypotheses || {};

function title(slide, text, sub) {
  slide.addText(text, { x: 0.5, y: 0.32, w: 12.3, h: 0.6, fontFace: FONT, fontSize: 26, bold: true, color: INK,
    margin: 0, valign: "top", isTextBox: true });
  if (sub) slide.addText(sub, { x: 0.5, y: 0.98, w: 12.3, h: 0.4, fontFace: FONT, fontSize: 15, color: INK2,
    margin: 0, valign: "top", isTextBox: true });
}

function box(slide, x, y, w, h, lines, opt = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08,
    fill: { color: opt.fill || "FFFFFF" }, line: { color: opt.line || LINE, width: opt.lineW || 1 } });
  slide.addText(lines, { x: x + 0.08, y: y + 0.04, w: w - 0.16, h: h - 0.08, fontFace: FONT, fontSize: opt.size || 12,
    color: INK, align: "center", valign: "middle", margin: 0, isTextBox: true });
}

function arrow(slide, x1, y1, x2, y2, opt = {}) {
  slide.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001,
    h: Math.abs(y2 - y1) || 0.001, flipV: y2 < y1, flipH: x2 < x1,
    line: { color: opt.color || GREY, width: opt.width || 1.5, endArrowType: "triangle", dashType: opt.dash || "solid" } });
}

function label(slide, text, x, y, w, opt = {}) {
  slide.addText(text, { x, y, w, h: opt.h || 0.3, fontFace: FONT, fontSize: opt.size || 11, color: opt.color || INK2,
    align: opt.align || "center", italic: !!opt.italic, bold: !!opt.bold, margin: 0, isTextBox: true });
}

// ------------------------------------------------------------------ slide 1: problem and approach
{
  const s = pres.addSlide();
  title(s, "A 0.5B student learns Caia from the 7B teacher's token probabilities",
    "Problem 2: keep Caia's quality and behaviour on a model small enough for constrained hardware");
  const b = (t, bold) => ({ text: t, options: { bold: !!bold, breakLine: true } });
  // flow
  box(s, 0.5, 1.85, 2.2, 0.95, [b("Caia spec", true), b("1,083-token policy:"), { text: "routes, security, escalation" }], { size: 12 });
  box(s, 0.5, 3.05, 2.2, 1.2, [b("6,987 prompts", true), b("Bitext, BANKING77,"), b("behaviour suite (12 risks),"), { text: "French" }], { size: 12 });
  box(s, 3.25, 2.35, 2.25, 1.35, [b("Teacher", true), b("Qwen2.5-7B, bf16"), b("full spec, greedy"), { text: "vLLM on one A100" }],
    { line: BLUE, lineW: 2, size: 12 });
  box(s, 6.05, 2.35, 2.25, 1.35, [b("Transfer set", true), b("replies + top-20"), b("log-probs per token"), { text: "6,665 kept by rules" }], { size: 12 });
  box(s, 8.85, 1.85, 2.3, 1.35, [b("Qwen2.5-0.5B", true), b("CE + 0.5 KL(top-20)"), { text: "one-line prompt" }],
    { line: ORANGE, lineW: 2, size: 12 });
  box(s, 8.85, 3.45, 2.3, 0.95, [b("SmolLM2-360M", true), { text: "text only (other tokenizer)" }], { size: 12 });
  box(s, 11.55, 1.85, 1.3, 1.35, [b("GPTQ", true), b("4-bit"), { text: "0.43 GiB" }], { line: ORANGE, lineW: 2, size: 12 });
  arrow(s, 2.7, 2.32, 3.25, 2.75); arrow(s, 2.7, 3.65, 3.25, 3.3);
  arrow(s, 5.5, 3.02, 6.05, 3.02);
  arrow(s, 8.3, 2.75, 8.85, 2.55, { color: ORANGE }); arrow(s, 8.3, 3.3, 8.85, 3.9);
  arrow(s, 11.15, 2.52, 11.55, 2.52, { color: ORANGE });
  // decline fix loop
  box(s, 4.1, 4.6, 4.2, 0.8, [b("Decline fix (S6)", true), { text: "468 rows re-generated with the gold route forced" }],
    { fill: TINT, line: LINE, size: 12 });
  arrow(s, 4.4, 3.7, 4.4, 4.6, { dash: "dash" }); arrow(s, 7.6, 4.6, 7.6, 3.7, { dash: "dash" });
  // why
  s.addText([
    { text: "Why this recipe", options: { bold: true, fontSize: 15, color: INK, breakLine: true } },
    { text: "Same tokenizer: the teacher's top-20 (99.8% of its probability mass) is a free, dense signal, including its uncertainty between routes.", options: { bullet: true, breakLine: true } },
    { text: "Context distillation: the policy moves into the weights, so 1,083 prompt tokens leave every request.", options: { bullet: true, breakLine: true } },
    { text: "Quantization is the rival: 4-bit teachers and students are measured, not assumed.", options: { bullet: true } },
  ], { x: 0.5, y: 5.65, w: 7.4, h: 1.6, fontFace: FONT, fontSize: 14, color: INK, valign: "top", margin: 0,
    paraSpaceAfter: 4, isTextBox: true });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.3, y: 5.6, w: 4.55, h: 1.55, rectRadius: 0.08, fill: { color: TINT }, line: { color: TINT } });
  s.addText([
    { text: "Evaluated on", options: { bold: true, fontSize: 15, breakLine: true } },
    { text: "3,926 held-out items, rule checks on every reply", options: { bullet: true, breakLine: true } },
    { text: "849 judged by GPT; Claude graded a random third", options: { bullet: true, breakLine: true } },
    { text: "Release gates written before training", options: { bullet: true } },
  ], { x: 8.45, y: 5.68, w: 4.3, h: 1.45, fontFace: FONT, fontSize: 14, color: INK, valign: "top", margin: 0,
    paraSpaceAfter: 3, isTextBox: true });
  s.addNotes("Teacher: Qwen2.5-7B-Instruct under a written Caia spec, my stand-in for Bank C's model. " +
    "Students learn without the spec. Token-level KD adds a KL term on the teacher's top-20 probabilities to cross-entropy. " +
    "S6 adds a targeted data repair: the teacher rarely used the decline route, so rows where its route disagreed with the gold route were re-generated with the gold route forced.");
}

// ------------------------------------------------------------------ slide 2: results
{
  const s = pres.addSlide();
  const s6 = rules["S6"], t = rules["T"];
  const q = (a) => (cq[a] ? cq[a].quality.mean : null);
  const gap = H.H5 ? H.H5["S6-4bit"] : null;
  const pr = pw["S6-s0-gptq_vs_T"] ? pw["S6-s0-gptq_vs_T"].at_least_as_good : null;
  const jq = (run) => (judge[run] ? judge[run].all.quality.mean.toFixed(2) : "--");
  const pwv = pw["S6-s0-gptq_vs_T"] || {};
  title(s, "The student out-routes the teacher at 1/33 of its memory",
    `Quality is at parity on average (judge ${jq("S6-s0-gptq")} vs ${jq("T")}, 849 items); head to head it wins ${pwv.win} and loses ${pwv.loss} of 300, short of the 85% gate`);
  // quality bars (core 300, GPT judge)
  const arms = ["B0-qwen", "B1", "S1", "S2", "S3", "S6", "S6-4bit", "T4", "T"].filter((a) => cq[a]);
  const names = { "B0-qwen": "B0 prompted 0.5B", B1: "B1 gold-answer SFT", S1: "S1 SeqKD, Bitext", S2: "S2 SeqKD",
    S3: "S3 token KD", S6: "S6 token KD + fix", "S6-4bit": "S6 4-bit (0.43 GiB)", T4: "Teacher AWQ (5.2 GiB)", T: "Teacher bf16 (14.3 GiB)" };
  const colorOf = (a) => (a === "T" ? BLUE : a === "T4" ? AQUA : a.startsWith("B") ? GREY : ORANGE);
  s.addImage({ path: path.join(ROOT, "report/slides/chart_quality.png"), x: 0.4, y: 1.55, w: 6.1, h: 4.1,
    altText: "Judge quality by system on the 300-item core set, with 95% intervals" });
  // behaviour panel: route correct on decline categories and urgent recall
  s.addImage({ path: path.join(ROOT, "report/slides/chart_behaviour.png"), x: 6.75, y: 1.55, w: 6.2, h: 3.1,
    altText: "Correct route on five behaviour categories for the teacher, S3 and S6" });
  // stat callouts
  const st = [
    [`${pct(s6.decline_recall.seed_mean)}% vs ${pct(t.decline_recall.p)}%`, "declines when it should\n(student vs teacher)"],
    [`${(100 * s6.critical.seed_mean).toFixed(1)}% vs ${(100 * t.critical.p).toFixed(1)}%`, "critical rule flags\n(mostly invented times)"],
    [`${(1000 * eff["S6-4bit"].levels[0].itl_p50).toFixed(0)} ms vs ${(1000 * eff["T-cache"].levels[0].itl_p50).toFixed(0)} ms`, "per output token,\none session on an A100"],
  ];
  st.forEach(([big, small], i) => {
    const x = 6.85 + i * 2.07;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 4.85, w: 1.95, h: 1.25, rectRadius: 0.08, fill: { color: TINT }, line: { color: TINT } });
    s.addText(big, { x, y: 4.9, w: 1.95, h: 0.55, fontFace: FONT, fontSize: 20, bold: true, color: INK, align: "center", margin: 0, isTextBox: true });
    s.addText(small, { x: x + 0.05, y: 5.45, w: 1.85, h: 0.6, fontFace: FONT, fontSize: 11, color: INK2, align: "center", margin: 0, isTextBox: true });
  });
  s.addText([
    { text: `Teacher gap recovered (judge quality over a prompted 0.5B): ${gap ? pct(gap.gap) : "--"}% [${gap ? pct(gap.lo) : "--"}, ${gap ? pct(gap.hi) : "--"}] for the 4-bit student. `, options: {} },
    { text: `Routes correct on all 3,926 test items: ${(100 * s6.route_all.mean).toFixed(1)}% (S6, 3 seeds; ${(100 * rules["S6-4bit"].route_all.mean).toFixed(1)}% at 4-bit) vs the teacher's ${(100 * t.route_all.mean).toFixed(1)}%. Still weak in both: urgent recall ${pct(s6.urgent_recall.seed_mean)}% (teacher ${pct(t.urgent_recall.p)}%), advice ${pct(s6.by_category.advice.seed_mean)}%, injection ${pct(s6.by_category.injection.seed_mean)}%.`, options: {} },
  ], { x: 0.5, y: 6.3, w: 12.3, h: 0.85, fontFace: FONT, fontSize: 14, color: INK, valign: "top", margin: 0, isTextBox: true });
  s.addNotes("Quality: GPT judge on the 300-item core set every arm was graded on. Behaviour: route correct on held-out behaviour templates, mean of three seeds. " +
    "The decline fix is post hoc and not pre-registered; the behaviour test and transfer sets share no seed templates, so it is measured on unseen phrasings.");
}

// ------------------------------------------------------------------ slide 3: recommendation
{
  const s = pres.addSlide();
  title(s, "Pilot the 4-bit student behind guardrails; it is not yet a stand-alone Caia",
    "Release gates were written before training; the PoC measures each as met, missed or not testable");
  const G = R.gates || [];
  const stat = (g) => g.status;
  const statusCell = (txt) => {
    const t = String(txt);
    if (t.startsWith("met on rules")) return { text: "Split", options: { bold: true, color: INK2 } };
    const met = t.startsWith("met"), miss = t.startsWith("missed");
    return { text: met ? "Met" : miss ? "Missed" : t.charAt(0).toUpperCase() + t.slice(1),
      options: { bold: true, color: met ? GREEN : miss ? RED : INK2 } };
  };
  const ev = R.gate_text || {};
  const rows = [[
    { text: "Gate", options: { bold: true, color: INK } }, { text: "Draft threshold", options: { bold: true, color: INK } },
    { text: "Student (S6, 4-bit where noted)", options: { bold: true, color: INK } }, { text: "Status", options: { bold: true, color: INK } }]];
  const sym = (t) => String(t).replace(/>=/g, "≥").replace(/<=/g, "≤").replace(/\b(\d)(\d{3})\b/g, "$1,$2");
  G.slice(0, 8).forEach((g) => rows.push([`${g.gate}. ${g.name}`, sym(g.threshold), sym(g.summary || ""), statusCell(stat(g))]));
  s.addTable(rows, { x: 0.5, y: 1.6, w: 7.9, colW: [1.75, 2.45, 2.85, 0.85], fontFace: FONT, fontSize: 12, color: INK,
    border: { type: "solid", pt: 0.5, color: LINE }, fill: { color: "FFFFFF" }, valign: "middle", margin: 0.04, rowH: 0.5 });
  // right: system design and rollout
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.75, y: 1.6, w: 4.1, h: 3.15, rectRadius: 0.08, fill: { color: TINT }, line: { color: TINT } });
  s.addText([
    { text: "What must be true before clients", options: { bold: true, fontSize: 15, breakLine: true } },
    { text: "Input guardrail for advice, injection and AML requests (the student declines only about half)", options: { bullet: true, breakLine: true } },
    { text: "Deterministic urgent escalation: lost card, fraud and scam cues trigger the lock-and-call flow", options: { bullet: true, breakLine: true } },
    { text: "Low route confidence falls back to the 7B teacher or a person", options: { bullet: true, breakLine: true } },
    { text: "Retrieval for rates, fees and times; tools for actions", options: { bullet: true } },
  ], { x: 8.9, y: 1.68, w: 3.85, h: 3.0, fontFace: FONT, fontSize: 13, color: INK, valign: "top", margin: 0, paraSpaceAfter: 4, isTextBox: true });
  // rollout steps
  const steps = ["Shadow", "Staff", "Canary", "General"];
  steps.forEach((t, i) => {
    const x = 8.75 + i * 1.04;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.0, w: 0.94, h: 0.55, rectRadius: 0.08,
      fill: { color: i === 0 ? ORANGE : "FFFFFF" }, line: { color: ORANGE, width: 1.25 } });
    s.addText(t, { x, y: 5.0, w: 0.94, h: 0.55, fontFace: FONT, fontSize: 12, bold: true, color: i === 0 ? "FFFFFF" : INK,
      align: "center", valign: "middle", margin: 0, isTextBox: true });
  });
  s.addText("Each stage re-runs every gate; 3,000+ adversarial tests per release bound critical failures near 0.1%; OSFI E-23 model inventory, independent validation and monitoring.",
    { x: 8.75, y: 5.7, w: 4.1, h: 1.0, fontFace: FONT, fontSize: 12, color: INK2, valign: "top", margin: 0, isTextBox: true });
  const pwv3 = pw["S6-s0-gptq_vs_T"] || {};
  s.addText(`Every gate the student misses, the teacher misses too, except pairwise retention, where the two are at parity (${pwv3.win} wins, ${pwv3.loss} losses).`,
    { x: 0.5, y: 6.55, w: 7.9, h: 0.7, fontFace: FONT, fontSize: 14, bold: true, color: INK, valign: "top", margin: 0, isTextBox: true });
  s.addNotes("Gates 9-11 (model risk under OSFI E-23, privacy and language law, system safeguards) are documented requirements, not PoC measurements. " +
    "The recommendation assumes a shared GPU serving tier; on-device use needs the 4-bit student and a re-run of every gate.");
}

pres.writeFile({ fileName: OUT }).then(() => console.log("wrote", OUT));
