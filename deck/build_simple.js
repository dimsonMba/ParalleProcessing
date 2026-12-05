// Plain-language deck for a general audience, plain white style: node build_simple.js
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "data.json"), "utf8"));
const IMG = (f) => path.join(__dirname, "img", f);
const OUT = path.join(__dirname, "Quantum_vs_AI_Chest_Xrays_simple.pptx");

const THEME = {
  name: "Plain", headFontFace: "Calibri", bodyFontFace: "Calibri",
  colors: { dk1: "222222", lt1: "FFFFFF", dk2: "1F3A5F", lt2: "F2F2F2", accent1: "2E7D6B", accent2: "C8761E",
            accent3: "3A6EA5", accent4: "7F7F7F", accent5: "6B8F3A", accent6: "A23B3B", hlink: "1F5FA5", folHlink: "6B4E9B" },
};
const X = THEME.colors, CL = X.accent3, QU = X.accent2, DL = X.accent1, GREY = "666666", LINE = "888888";
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.author = "Dimitri Nanmejo";
pres.title = "Can a quantum computer read chest X-rays better?";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor, W = 13.333, H = 7.5, M = 0.75;

pres.defineSlideMaster({ title: "COVER", background: { color: C.text2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: M, y: 1.9, w: 8.2, h: 2.2, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: M, y: 4.3, w: 8.2, h: 1.6, fontSize: 18, color: "D6DEE8", valign: "top", align: "left" }, text: "" } } ] });
pres.defineSlideMaster({ title: "PLAIN", background: { color: C.background1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: M, y: 0.45, w: W - 2 * M, h: 0.9, fontSize: 30, bold: true, color: C.text2, valign: "top", align: "left" }, text: "" } } ],
  slideNumber: { x: W - 1.0, y: H - 0.5, w: 0.5, h: 0.3, fontSize: 10, color: "999999", align: "right" } });

const t = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 20, color: C.text1 }, o));
const bullets = (items, o = {}) => items.map((x, i) => ({ text: x, options: Object.assign({ bullet: { indent: 18 }, breakLine: i < items.length - 1 }, o) }));
// paragraphs of mixed bold/plain runs: paras = [[[text, bold], ...], ...]
const paras = (list, { bullet = false, gap = true } = {}) => {
  const out = [];
  list.forEach((runs, pi) => {
    runs.forEach(([txt, bold], ri) => out.push({ text: txt, options: Object.assign({ bold: !!bold }, bullet && ri === 0 ? { bullet: { indent: 18 } } : {},
      ri === runs.length - 1 && pi < list.length - 1 ? { breakLine: true } : {}) }));
    if (gap && !bullet && pi < list.length - 1) out.push({ text: " ", options: { fontSize: 10, breakLine: true } });
  });
  return out;
};
const box = (s, x, y, w, h, name) => s.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: "FFFFFF" }, line: { color: LINE, width: 1 }, objectName: name });
const arrow = (s, x1, y1, x2, y2, name) => s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
  flipH: x2 < x1, flipV: y2 < y1, line: { color: LINE, width: 1.5, endArrowType: "triangle" }, objectName: name });
const plain = (title) => { const s = pres.addSlide({ masterName: "PLAIN" }); s.addText(title, { placeholder: "title" }); return s; };

const E = D.cond.effusion.lines, P = D.cond.pneumothorax.lines, RT = D.cond.effusion.runtime_n1500;
const sc = (p) => D.scaling.find((r) => r.component.startsWith(p));
const it = Object.fromEntries(D.scaling_extra.items);
const ratio = Math.round(it["Cached statevectors + BLAS overlap, 1 thread"] / it["PennyLane lightning.qubit, one circuit per entry, 1 rank"] / 1000) * 1000;
const NF = D.n_fits.toLocaleString("en-US");
const KC = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "results", "kernel_concentration.json"), "utf8"));
const QN = [2, 4, 6, 8, 10, 12, 14, 16];

// 1 ---------------------------------------------------------------- cover (the only coloured slide)
let s = pres.addSlide({ masterName: "COVER" });
s.addText("Can a quantum computer\nread chest X-rays better?", { placeholder: "title" });
s.addText([{ text: "A fair test against today's AI, run in parallel", options: { breakLine: true } },
  { text: "Dimitri Nanmejo  ·  Parallel Processing  ·  MTSU", options: { fontSize: 15, color: "A9B7C6" } }], { placeholder: "body" });
s.addImage({ path: IMG("cxr_effusion.png"), x: 9.4, y: 1.6, w: 3.2, h: 3.2, objectName: "cover x-ray" });
s.addNotes("Tonight I want to answer one question: when a hospital only has a few examples of a rare problem on chest X-rays, can a quantum computer learn to spot it better than the AI we use today? And because this experiment is big, I'll show how I split the work across processors to make it run.");

// 2 ---------------------------------------------------------------- the problem
s = plain("The most dangerous findings are often the rarest");
s.addImage({ path: IMG("cxr_pneumothorax.png"), x: M, y: 1.75, w: 4.1, h: 4.1, objectName: "pneumothorax x-ray" });
t(s, "Collapsed lung (pneumothorax)", { x: M, y: 5.95, w: 4.1, h: 0.4, fontSize: 13, color: GREY });
t(s, paras([
  [["Only about "], ["5 in 100", true], [" X-rays in our data show a collapsed lung, and about "], ["12 in 100", true], [" show fluid around the lung."]],
  [["Both can be emergencies."]],
  [["A hospital that wants its own AI may have only "], ["25 confirmed cases", true], [" to teach it what to look for."]],
]), { x: 5.6, y: 1.9, w: 6.9, h: 4.0, fontSize: 22 });
s.addNotes("A collapsed lung or fluid around the lung can be an emergency, but they show up in only a small share of X-rays. If a hospital wants to train its own AI, it might have only a couple dozen confirmed cases. That's the hard situation I'm looking at: rare findings, very few examples.");

// 3 ---------------------------------------------------------------- what they look like
s = plain("What doctors look for");
const F = [["normal", "Healthy", "Clear lungs, sharp corners at the bottom"], ["pneumothorax", "Collapsed lung", "Air outside the lung; often just a thin line"],
  ["effusion", "Fluid around the lung", "Bottom corner turns white and rounded"], ["edema", "Fluid in the lung", "Hazy, cloudy patches"], ["atelectasis", "Partly collapsed lung", "A section shrinks and looks streaky"]];
const tw = 2.2, gp = (W - 2 * M - 5 * tw) / 4;
F.forEach(([f, n, d], i) => { const x = M + i * (tw + gp);
  s.addImage({ path: IMG(`cxr_${f}.png`), x, y: 1.75, w: tw, h: tw, objectName: n });
  t(s, n, { x, y: 4.1, w: tw, h: 0.4, fontSize: 17, bold: true });
  t(s, d, { x, y: 4.5, w: tw, h: 1.0, fontSize: 14, color: GREY }); });
t(s, "Real X-rays from a public NIH dataset, at the size the computer sees them (28 × 28 pixels).", { x: M, y: 6.2, w: W - 2 * M, h: 0.4, fontSize: 14, color: GREY });
s.addNotes("Here's what these findings look like. Doctors check every X-ray in the same order so they don't miss anything. A collapsed lung is the hardest: sometimes it's just a thin line. Keep in mind these images are tiny, 28 by 28 pixels, which is what my pilot used. That will matter later.");

// 4 ---------------------------------------------------------------- why quantum
s = plain("Why bring a quantum computer into this?");
t(s, "What the research says", { x: M, y: 1.75, w: 5.6, h: 0.5, fontSize: 22, bold: true, color: C.text2 });
t(s, "From my reading, most researchers agree: quantum computing is not ready to analyse chest X-rays yet. Today's quantum machines are small and noisy, and reported gains usually disappear against strong classical AI.", { x: M, y: 2.35, w: 5.4, h: 3.2, fontSize: 20 });
s.addShape(pres.shapes.LINE, { x: 6.65, y: 1.85, w: 0, h: 3.6, line: { color: "CCCCCC", width: 1 }, objectName: "divider" });
t(s, "My question", { x: 7.0, y: 1.75, w: 5.6, h: 0.5, fontSize: 22, bold: true, color: C.text2 });
t(s, [{ text: "Can we find a better DQC design (distributed quantum computing) that helps doctors analyse X-rays better?", options: { breakLine: true } },
  { text: " ", options: { fontSize: 10, breakLine: true } },
  { text: "To find out, I put it in a fair race against good classical AI and modern deep learning, with the same data for everyone.", options: { fontSize: 17, color: GREY } }],
  { x: 7.0, y: 2.35, w: 5.5, h: 3.4, fontSize: 20 });
s.addNotes("From what I read, the research community mostly agrees that quantum computing isn't ready to analyse chest X-rays today. The machines are small and noisy, and when a paper reports a gain, it usually disappears once you compare against a strong classical model. So my question isn't 'is quantum ready?'. It's: can we find a better design, a distributed quantum computing design that splits the quantum work across many processors, that actually helps doctors read X-rays better? To answer that honestly, I put it in a fair race against good classical AI and modern deep learning, with the same data for everyone.");

// 5 ---------------------------------------------------------------- quantum in one slide
s = plain("Quantum computing in one slide");
s.addImage({ path: IMG("bit_qubit.png"), x: M, y: 1.7, w: 6.4, h: 3.2, objectName: "bit vs qubit" });
t(s, bullets([
  "We turn each X-ray into angles that rotate the arrows.",
  "Qubits can be linked, so one depends on another (\"entanglement\").",
  "8 qubits together describe 256 numbers at once. That big space is the hoped-for advantage.",
  "8 qubits are still small enough to simulate exactly on a normal computer, so no quantum hardware was needed.",
]), { x: 7.5, y: 1.8, w: 5.1, h: 4.6, fontSize: 19, paraSpaceAfter: 12 });
s.addNotes("You only need this much quantum computing for tonight. A normal bit is a switch, on or off. A qubit is more like an arrow that can point anywhere between 0 and 1. We set those arrows using numbers from the X-ray, and qubits can be linked so they influence each other. Eight qubits describe 256 numbers at once, which is where the hope comes from. And eight qubits are small enough that I can simulate them exactly on an ordinary computer, so I didn't need real quantum hardware.");

// 6 ---------------------------------------------------------------- the race
s = plain("The race: same examples, same test, three teams");
s.addImage({ path: IMG("cxr_normal.png"), x: M, y: 2.35, w: 1.6, h: 1.6, objectName: "race x-ray" });
box(s, 2.8, 2.45, 2.7, 1.4, "encoder box");
t(s, "A pretrained AI turns each X-ray into 8 numbers", { x: 2.95, y: 2.45, w: 2.4, h: 1.4, fontSize: 15, align: "center", valign: "middle" });
arrow(s, 2.35, 3.15, 2.8, 3.15, "a1");
const lanes = [["Classical AI", "standard machine-learning models", CL, 1.75], ["Quantum AI", "simulated 4, 6 or 8 qubits", QU, 2.95], ["Deep learning", "learns straight from the image", DL, 4.15]];
lanes.forEach(([n, d, c, y], i) => { box(s, 6.4, y, 3.3, 0.95, n);
  t(s, [{ text: n, options: { bold: true, color: c, fontSize: 17, breakLine: true } }, { text: d, options: { fontSize: 13, color: GREY } }], { x: 6.55, y, w: 3.0, h: 0.95, valign: "middle" });
  if (i < 2) arrow(s, 5.5, 3.15, 6.4, y + 0.47, "l" + i); });
s.addShape(pres.shapes.LINE, { x: 1.55, y: 3.95, w: 0, h: 0.67, line: { color: LINE, width: 1.5 }, objectName: "dl down" });
arrow(s, 1.55, 4.62, 6.4, 4.62, "dl lane");
lanes.forEach(([, , , y], i) => arrow(s, 9.7, y + 0.47, 10.35, 3.15, "f" + i));
box(s, 10.35, 2.6, 2.2, 1.1, "score box");
t(s, "Graded on 5,000 X-rays never seen in training", { x: 10.45, y: 2.6, w: 2.0, h: 1.1, fontSize: 14, align: "center", valign: "middle" });
t(s, "Everyone trains on exactly the same examples.", { x: M, y: 5.6, w: W - 2 * M, h: 0.5, fontSize: 18, color: GREY });
s.addNotes("Here's the race. First, a pretrained AI reads each X-ray and boils it down to eight numbers, because a quantum circuit can only take a few inputs. Those same eight numbers go to the classical team and the quantum team. The deep-learning team gets to look at the image itself. Everyone trains on the same examples and gets graded on the same five thousand X-rays they've never seen.");

// 7 ---------------------------------------------------------------- how quantum decides
s = plain("How the quantum model makes a decision");
s.addImage({ path: IMG("cxr_effusion.png"), x: M, y: 1.75, w: 1.8, h: 1.8, objectName: "xray A" });
s.addImage({ path: IMG("cxr_normal.png"), x: M, y: 4.05, w: 1.8, h: 1.8, objectName: "xray B" });
t(s, "New X-ray", { x: M, y: 3.6, w: 1.8, h: 0.3, fontSize: 13, color: GREY, align: "center" });
t(s, "Known example", { x: M, y: 5.9, w: 1.8, h: 0.3, fontSize: 13, color: GREY, align: "center" });
box(s, 3.1, 2.75, 2.6, 2.1, "circuit box");
t(s, [{ text: "Quantum circuit", options: { bold: true, breakLine: true, fontSize: 17, color: QU } }, { text: "load the new X-ray, then undo the known one", options: { fontSize: 14 } }], { x: 3.25, y: 2.75, w: 2.3, h: 2.1, align: "center", valign: "middle" });
arrow(s, 2.6, 2.65, 3.1, 3.3, "in a"); arrow(s, 2.6, 4.95, 3.1, 4.3, "in b"); arrow(s, 5.7, 3.8, 6.2, 3.8, "out");
box(s, 6.2, 3.05, 2.1, 1.5, "similarity box");
t(s, [{ text: "How alike?", options: { bold: true, breakLine: true } }, { text: "0 = not at all", options: { fontSize: 14, color: GREY, breakLine: true } }, { text: "1 = identical", options: { fontSize: 14, color: GREY } }], { x: 6.3, y: 3.05, w: 1.9, h: 1.5, fontSize: 17, align: "center", valign: "middle" });
t(s, bullets([
  "Repeat against every known example.",
  "If the new X-ray looks most like the sick ones, flag it.",
  "Like two people humming: play one tune, then the other backwards. If it was the same song, you end up back in silence.",
]), { x: 8.9, y: 2.0, w: 3.7, h: 4.3, fontSize: 17, paraSpaceAfter: 10 });
s.addNotes("The main quantum model works by comparing. It loads the new X-ray into the qubits, then undoes a known example. If the two were the same, the qubits go back exactly to where they started; how close they get tells us how alike the two X-rays are. Do that against every known example, and a standard classifier decides: if it looks like the sick ones, flag it. The catch: that's one quantum run for every pair of X-rays, so a thousand examples means about half a million runs.");

// 8 ---------------------------------------------------------------- the test
s = plain("How big the test was");
t(s, paras([
  [["2 findings", true], [": collapsed lung and fluid around the lung"]],
  [["25, 50, 100, 250 or 500 examples", true], [" of the finding, from very rare to less rare"]],
  [["8 repeats", true], [" with different random examples, so results aren't just luck"]],
  [[`${NF} models`, true], [" trained and graded in total"]],
], { bullet: true }), { x: M, y: 1.8, w: 11.5, h: 3.2, fontSize: 22, paraSpaceAfter: 14 });
t(s, "The score rewards finding the rare cases. A model that always says \"healthy\" would be right 95% of the time and still be useless.", { x: M, y: 5.3, w: 11.5, h: 0.9, fontSize: 18, color: GREY });
s.addNotes("The test was big on purpose. Two findings, five levels of rarity from 25 to 500 examples, and eight repeats each with different random examples, because with only 25 examples results can swing a lot by luck. In total about two thousand models trained and graded. And the score rewards finding the rare cases; a model that always says 'healthy' would be right 95% of the time and still be useless.");

// 9 ---------------------------------------------------------------- why parallel
s = plain("Why this needed parallel computing");
t(s, bullets([`${NF} separate models to train`, "About 1.1 million quantum comparisons for one set of 1,500 examples", "5,000 test X-rays to grade, for every model"]),
  { x: M, y: 1.8, w: 11.5, h: 2.2, fontSize: 22, paraSpaceAfter: 12 });
t(s, "It's like grading a thousand exams. Alone it takes all week; split among a team, everyone grades a stack at the same time.", { x: M, y: 4.4, w: 11.0, h: 1.2, fontSize: 20, italic: true, color: GREY });
s.addNotes("This is where parallel computing comes in. Two thousand models, over a million quantum comparisons for a single training set, and thousands of test X-rays to grade. Done one after another it takes far too long. It's like grading a thousand exams: alone it takes all week; split the stack among a team and everyone works at the same time.");

// 10 --------------------------------------------------------------- how we split it
s = plain("How I split the work");
const pw = (W - 2 * M - 0.8) / 3;
const shade = ["F2C14E", "F08A4B", "D1495B"];   // processor 1, 2, 3 (warm "heat" ramp, distinct from the team colours)
let x0 = M;
box(s, x0 + pw / 2 - 0.85, 1.85, 1.7, 0.55, "boss"); t(s, "Coordinator", { x: x0 + pw / 2 - 0.85, y: 1.85, w: 1.7, h: 0.55, fontSize: 14, align: "center", valign: "middle", bold: true });
[0, 1, 2].forEach((k) => { const bw = 1.05, bx = x0 + 0.1 + k * (bw + 0.2);
  s.addShape(pres.shapes.RECTANGLE, { x: bx, y: 3.05, w: bw, h: 0.5, fill: { color: shade[k] }, line: { color: shade[k], width: 1 }, objectName: "w" + k });
  t(s, `Worker ${k + 1}`, { x: bx, y: 3.05, w: bw, h: 0.5, fontSize: 12, align: "center", valign: "middle" });
  arrow(s, x0 + pw / 2, 2.4, bx + bw / 2, 3.05, "wa" + k); });
t(s, [{ text: "Running the experiments", options: { bold: true, breakLine: true } }, { text: "A coordinator hands out jobs. When a worker finishes, it asks for the next one, so nobody sits idle. (MPI)", options: { fontSize: 15, color: GREY } }], { x: x0, y: 3.95, w: pw, h: 2.2, fontSize: 18 });
x0 = M + pw + 0.4;
for (let i = 0; i < 9; i++) s.addShape(pres.shapes.RECTANGLE, { x: x0 + 0.1 + i * 0.4, y: 2.05, w: 0.34, h: 1.05, fill: { color: shade[i % 3] }, line: { color: "FFFFFF" }, objectName: "img " + i });
t(s, "processor 1, 2, 3, 1, 2, 3 …", { x: x0 + 0.1, y: 3.2, w: 3.6, h: 0.3, fontSize: 12, color: GREY });
t(s, "Colour = which processor does that piece of work", { x: M, y: 6.35, w: W - 2 * M, h: 0.35, fontSize: 14, color: GREY });
t(s, [{ text: "Reading the images", options: { bold: true, breakLine: true } }, { text: "X-rays are dealt out like cards. Each processor (or graphics card) handles its own share; they only meet at the end.", options: { fontSize: 15, color: GREY } }], { x: x0, y: 3.95, w: pw, h: 2.2, fontSize: 18 });
x0 = M + 2 * (pw + 0.4);
for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) s.addShape(pres.shapes.RECTANGLE, { x: x0 + 0.6 + j * 0.3, y: 1.85 + i * 0.27, w: 0.3, h: 0.27, fill: { color: j >= i ? shade[Math.floor(i / 2)] : "FFFFFF" }, line: { color: j >= i ? "FFFFFF" : "EEEEEE" }, objectName: `g${i}${j}` });
t(s, [{ text: "The quantum comparisons", options: { bold: true, breakLine: true } }, { text: "The table of \"how alike\" scores is split by rows; each processor fills in its own rows.", options: { fontSize: 15, color: GREY } }], { x: x0, y: 3.95, w: pw, h: 2.2, fontSize: 18 });
s.addNotes("I split the work at three levels. First, the experiments: one coordinator hands out jobs, and workers ask for a new one as soon as they finish, so nobody waits around. That's done with MPI, the standard tool for this. Second, reading the images: each processor or graphics card takes its own share of X-rays. Third, the quantum comparisons: the big table of similarity scores is split by rows, and each processor fills in its rows.");

// 11 --------------------------------------------------------------- result effusion
s = plain("Fluid around the lung: quantum kept up, but never pulled ahead");
const lab = D.cond.effusion.n_pos.map(String);
s.addChart(pres.charts.LINE, [
  { name: "Classical AI", labels: lab, values: E.svm_rbf.auprc },
  { name: "Quantum AI", labels: lab, values: E.qsvm_z.auprc },
  { name: "Deep learning", labels: lab, values: E.dl_cnn.auprc },
], { x: M, y: 1.6, w: 8.0, h: 5.1, chartColors: [CL, QU, DL], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7,
  showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: "333333",
  catAxisTitle: "examples of the finding used for training", showCatAxisTitle: true, catAxisTitleFontSize: 13, catAxisTitleColor: GREY,
  valAxisTitle: "score (higher is better)", showValAxisTitle: true, valAxisTitleFontSize: 13, valAxisTitleColor: GREY,
  catAxisLabelFontSize: 13, valAxisLabelFontSize: 12, catAxisLabelColor: GREY, valAxisLabelColor: GREY, valAxisMinVal: 0.15, valAxisMaxVal: 0.35, valAxisMajorUnit: 0.05,
  valAxisLabelFormatCode: "0.00", valGridLine: { color: "E6E6E6", size: 0.75 }, catGridLine: { style: "none" } });
t(s, bullets([
  "Quantum and classical were neck and neck at every level.",
  "With few examples, deep learning did worst: it needs more data.",
  `With 500 examples, deep learning won clearly (${E.dl_cnn.auprc[4].toFixed(2)} vs ${E.qsvm_z.auprc[4].toFixed(2)} for quantum).`,
]), { x: 9.1, y: 1.9, w: 3.5, h: 4.5, fontSize: 17, paraSpaceAfter: 14 });
s.addNotes("Here's the main result, for fluid around the lung. The orange quantum line sits right on top of the blue classical line the whole way. Deep learning, in green, starts lowest because it needs lots of examples, but with 500 examples it pulls clearly ahead. So quantum kept up with classical AI, but never beat it.");

// 11b -------------------------------------------------------------- why deep learning struggles with few examples
s = plain("Why deep learning did worst with few examples");
const knobs = [["Classical AI (simplest)", 9, CL], ["Trainable quantum circuit", 34, QU], ["Deep learning", 35089, DL]];
s.addChart(pres.charts.BAR, [{ name: "settings to learn", labels: knobs.map((r) => r[0]), values: knobs.map((r) => r[1]) }],
  { x: M, y: 1.6, w: 7.2, h: 3.6, barDir: "bar", chartColors: knobs.map((r) => r[2]), showValue: true, dataLabelFormatCode: "#,##0", dataLabelFontSize: 14, dataLabelColor: "333333",
    valAxisHidden: true, valGridLine: { style: "none" }, catAxisLabelFontSize: 14, catAxisLabelColor: "333333", showLegend: false, valAxisMinVal: 0, valAxisMaxVal: 42000,
    showTitle: true, title: "How many settings each model has to learn from the examples", titleFontSize: 14, titleColor: "333333" });
t(s, bullets([
  "Deep learning starts from zero and has to set 35,089 numbers itself. From 25 examples it memorises them instead of learning the disease.",
  "Classical and quantum only tune a handful, because a pretrained network already turned each X-ray into 8 useful numbers.",
  "With 500 examples there is finally enough data, and deep learning wins.",
]), { x: 8.3, y: 1.8, w: 4.3, h: 4.6, fontSize: 16, paraSpaceAfter: 12 });
t(s, [{ text: "Score with only 25 examples:  ", options: { bold: true } },
  { text: `simplest classical ${E.logreg.auprc[0].toFixed(2)}   ·   quantum ${E.qsvm_z.auprc[0].toFixed(2)}   ·   deep learning ${E.dl_cnn.auprc[0].toFixed(2)}`, options: {} }],
  { x: M, y: 5.55, w: W - 2 * M, h: 0.4, fontSize: 16 });
t(s, "Like a student who memorises 25 past answers: perfect on those, lost on a new question.", { x: M, y: 6.05, w: W - 2 * M, h: 0.5, fontSize: 15, italic: true, color: GREY });
s.addNotes("Why did deep learning do worst when examples were rare? Look at how many settings each model has to learn. The simplest classical model tunes 9 numbers. The quantum circuit tunes 34. The deep-learning network starts from nothing and has to set thirty-five thousand numbers on its own. With only 25 examples, it memorises those examples instead of learning what fluid looks like, like a student memorising past answers. The classical and quantum models had help: a network already trained on hundreds of thousands of X-rays turned each image into 8 meaningful numbers, so they only had to learn a little on top. Once we reach 500 examples, there's enough data, and deep learning pulls ahead. So it's not that deep learning is bad; it's hungry for data.");

// 12 --------------------------------------------------------------- result pneumothorax
s = plain("Collapsed lung: too hard for everyone at this image size");
s.addChart(pres.charts.BAR, [{ name: "score with 500 examples", labels: ["Random guessing", "Classical AI", "Quantum AI", "Deep learning"],
  values: [D.cond.pneumothorax.prev, P.svm_rbf.auprc[4], P.qsvm_z.auprc[4], P.dl_cnn.auprc[4]] }],
  { x: M, y: 1.6, w: 7.4, h: 4.9, barDir: "col", chartColors: ["BFBFBF", CL, QU, DL], showValue: true, dataLabelFormatCode: "0.000", dataLabelFontSize: 14, dataLabelColor: "333333",
    valAxisHidden: true, valGridLine: { style: "none" }, catAxisLabelFontSize: 14, catAxisLabelColor: "333333", showLegend: false, valAxisMinVal: 0 });
t(s, bullets([
  "Every team was only a little better than guessing.",
  "The sign is a thin line, and at 28 × 28 pixels it mostly disappears.",
  "That's a limit of the small images, not of the method. Next step: full-size X-rays.",
]), { x: 8.7, y: 1.9, w: 3.9, h: 4.5, fontSize: 17, paraSpaceAfter: 14 });
s.addNotes("For the collapsed lung, nobody did well. Every team was only slightly better than random guessing. That's because the sign is a thin line, and in these tiny 28-pixel images it mostly vanishes. That's a problem with the pilot images, which is why the next step uses full-size X-rays.");

// 13 --------------------------------------------------------------- heatmaps
s = plain("Where each model looks on the X-ray");
const HM_H = 5.45, HM_W = HM_H / 0.76875;
s.addImage({ path: IMG("heatmap_simple.png"), x: M, y: 1.55, w: HM_W, h: HM_H, objectName: "heatmaps" });
t(s, bullets([
  "Three X-rays with fluid. Red is where a model found its evidence.",
  "Classical and quantum light up the same spots. The quantum model isn't seeing anything new.",
  "Deep learning sometimes looks at the edge of the picture instead of the lungs (top row). That's a warning sign.",
]), { x: M + HM_W + 0.45, y: 1.8, w: W - M - (M + HM_W + 0.45), h: 4.8, fontSize: 17, paraSpaceAfter: 14 });
s.addNotes("I also wanted to see what each model actually looks at. These heatmaps show, for three X-rays with fluid, where each model found its evidence; red means 'this is what convinced me'. The classical and quantum maps are almost identical, 99 percent the same, so the quantum model isn't picking up anything the classical one misses. The deep-learning model sometimes focuses on the edge of the picture, like in the top row. That's a known problem called a shortcut: the model learns something about the image rather than the patient.");

// 14 --------------------------------------------------------------- did quantum ever win
s = plain("Did quantum ever clearly win?");
const pe = D.cond.effusion.paired.svm_rbf, pp = D.cond.pneumothorax.paired.svm_rbf, BS = D.bestshot;
t(s, paras([
  [["Head to head against its closest classical rival, on the same examples, quantum clearly won "], [`${pe.better + pp.better} of ${pe.cells + pp.cells}`, true], [" matchups and clearly lost "], [`${pe.worse + pp.worse}`, true], ["."]],
  [["Then I gave quantum extra help: better inputs, more qubits, two newer designs. It edged ahead in "], [`${BS.better} of ${BS.cells}`, true], [" matchups, by less than 0.01."]],
  [["I had decided beforehand that a real win needs at least "], ["0.02", true], [". So: no clear win."]],
]), { x: M, y: 1.8, w: 11.4, h: 4.5, fontSize: 22 });
s.addNotes("Because every model saw exactly the same examples, I could compare them head to head. Against its closest classical rival, quantum clearly won once in a hundred and twenty matchups, and clearly lost seventy-seven times. Then I tried to give quantum every advantage: better inputs, more qubits, newer designs. It edged ahead a few times, but by less than one hundredth, and I had set the bar for a real win at two hundredths before running it.");

// 14b -------------------------------------------------------------- why quantum didn't win
s = plain("Why quantum didn't win");
t(s, [
  { text: "1.  It saw the same information.", options: { bold: true, breakLine: true } },
  { text: "Quantum got the same 8 numbers as classical AI. It can't find a sign of disease that isn't in those numbers, and the heatmaps show it looked at the same spots.", options: { fontSize: 16, color: "444444", breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "2.  Its huge space made it confused.", options: { bold: true, breakLine: true } },
  { text: "With more qubits, every X-ray ends up far from every other one, so similar X-rays stop looking similar (next slide).", options: { fontSize: 16, color: "444444", breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "3.  To stop being confused, it made itself less quantum.", options: { bold: true, breakLine: true } },
  { text: `In ${D.cond.effusion.qsvm_scale_counts["0.1"]} of ${Object.values(D.cond.effusion.qsvm_scale_counts).reduce((a, b) => a + b, 0)} runs, tuning picked the setting that shrinks the quantum part the most. Shrunk that far, it behaves like an ordinary classical model, so it can tie but not win.`, options: { fontSize: 16, color: "444444", breakLine: true } },
  { text: " ", options: { fontSize: 8, breakLine: true } },
  { text: "4.  It is harder to train and slower, and a real chip would add noise.", options: { bold: true, breakLine: true } },
  { text: "This was a perfect, noise-free simulation. Real quantum hardware today would do worse, not better.", options: { fontSize: 16, color: "444444" } },
], { x: M, y: 1.65, w: 11.6, h: 5.2, fontSize: 20 });
s.addNotes("So why didn't quantum win? Four reasons. First, it saw exactly the same information as the classical model, the same 8 numbers, so there was no hidden signal for it to find; the heatmaps confirm it looked at the same places. Second, and this surprised me, the huge quantum space actually works against it. The more qubits you add, the more every X-ray looks completely different from every other one, so the model loses track of which ones are similar. I'll show that on the next slide. Third, the model protected itself: during tuning it almost always chose the setting that shrinks the quantum part as much as possible, and once shrunk it behaves like an ordinary classical model, so at best it ties. Fourth, it's slower and harder to train, and this was a perfect simulation; a real quantum chip adds noise and would do worse.");

// 14c -------------------------------------------------------------- concentration chart
s = plain("More qubits, more confusion");
s.addChart(pres.charts.LINE, [
  { name: "Quantum with linked qubits (entanglement)", labels: QN.map(String), values: QN.map((n) => KC[`zz_1.0_${n}`][0]) },
  { name: "Quantum without linking", labels: QN.map(String), values: QN.map((n) => KC[`z_1.0_${n}`][0]) },
], { x: M, y: 1.6, w: 7.6, h: 5.0, chartColors: [QU, "8A8A8A"], lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7,
  showLegend: true, legendPos: "b", legendFontSize: 13, legendColor: "333333",
  catAxisTitle: "number of qubits", showCatAxisTitle: true, catAxisTitleFontSize: 13, catAxisTitleColor: GREY,
  valAxisTitle: "how alike two different X-rays look (1 = identical)", showValAxisTitle: true, valAxisTitleFontSize: 12, valAxisTitleColor: GREY,
  catAxisLabelFontSize: 13, valAxisLabelFontSize: 12, catAxisLabelColor: GREY, valAxisLabelColor: GREY, valAxisMinVal: 0, valAxisMaxVal: 0.5, valAxisMajorUnit: 0.1,
  valAxisLabelFormatCode: "0.0", valGridLine: { color: "E6E6E6", size: 0.75 }, catGridLine: { style: "none" } });
t(s, bullets([
  `With 8 linked qubits, two different X-rays score about ${KC["zz_1.0_8"][0].toFixed(3)} out of 1. To the model, every X-ray looks totally unlike every other one, sick or healthy.`,
  "When everything looks equally different, there's nothing left to compare.",
  `The linked version, the "most quantum" one, scored worst of all: ${E.qsvm_zz.auprc[0].toFixed(2)} with 25 examples, versus ${E.logreg.auprc[0].toFixed(2)} for the simplest classical model.`,
]), { x: 8.7, y: 1.8, w: 3.9, h: 4.8, fontSize: 16, paraSpaceAfter: 12 });
s.addNotes("This chart shows what I mean by confused. For pairs of different X-rays, I measured how alike the quantum model thinks they are, as I add qubits. With 2 qubits, they look somewhat alike, which is reasonable. By 8 linked qubits, the average is 0.005 out of 1: every X-ray looks completely different from every other one. A sick X-ray looks as far from another sick X-ray as from a healthy one, so the comparison stops carrying information. That's why the version with linked qubits, the most 'quantum' design, actually scored worst. More quantum processing didn't mean better; past a point, it washes the signal out. Researchers call this kernel concentration, and it's one of the main open problems in quantum machine learning. A better design has to control it, which is exactly the DQC question I'm asking.");

// 15 --------------------------------------------------------------- cost
s = plain("And quantum cost more to run");
const rows = [["Classical AI (simplest model)", RT.logreg, CL], ["Quantum comparison model", RT.qsvm_z, QU], ["Deep learning", RT.dl_cnn, DL], ["Trainable quantum circuit", RT.vqc_z, QU]];
s.addChart(pres.charts.BAR, [{ name: "seconds", labels: rows.map((r) => r[0]), values: rows.map((r) => r[1]) }],
  { x: M, y: 1.6, w: 7.8, h: 4.6, barDir: "bar", chartColors: rows.map((r) => r[2]), showValue: true, dataLabelFormatCode: '0.0#" s"', dataLabelFontSize: 14, dataLabelColor: "333333",
    valAxisHidden: true, valGridLine: { style: "none" }, catAxisLabelFontSize: 14, catAxisLabelColor: "333333", showLegend: false, valAxisMinVal: 0 });
t(s, `Seconds to train one model on 1,500 X-rays, on one processor. The trainable quantum circuit took about ${Math.round(RT.vqc_z / RT.logreg)} times longer than the simplest classical model, for no better result.`,
  { x: 9.0, y: 2.0, w: 3.6, h: 3.5, fontSize: 17 });
s.addNotes("Cost matters too. The simplest classical model trains in less than a tenth of a second. The trainable quantum circuit took about 28 seconds, around 400 times longer, for no better result. And on real quantum hardware the comparison model would need over a million separate runs.");

// 16 --------------------------------------------------------------- parallel payoff
s = plain("Splitting the work paid off, and smarter math paid off more");
const sp = [["Quantum comparisons", sc("Quantum Gram matrix, MPI").speedup], ["Reading the images", sc("DenseNet feature extraction, data").speedup], ["Running the experiments", sc("Experiment sweep, MPI static").speedup]];
s.addChart(pres.charts.BAR, [{ name: "times faster with 2 processors", labels: sp.map((r) => r[0]), values: sp.map((r) => r[1]) }],
  { x: M, y: 1.6, w: 6.6, h: 4.4, barDir: "bar", chartColors: [X.dk2], showValue: true, dataLabelFormatCode: '0.0"× faster"', dataLabelFontSize: 14, dataLabelColor: "333333",
    valAxisMinVal: 0, valAxisMaxVal: 2.6, valAxisHidden: true, valGridLine: { style: "none" }, catAxisLabelFontSize: 14, catAxisLabelColor: "333333", showLegend: false,
    showTitle: true, title: "Going from 1 to 2 processors (best possible: 2×)", titleFontSize: 14, titleColor: "333333" });
t(s, [
  ...paras([
    [["With 2 processors, each part ran almost exactly "], ["twice as fast", true], [", the best possible."]],
    [["Changing how the quantum part is simulated made it about "], [`${ratio.toLocaleString("en-US")} times faster`, true], [", far more than adding processors."]],
  ]),
  { text: " ", options: { fontSize: 10, breakLine: true } },
  { text: "", options: { breakLine: true } },
  { text: "Lesson: split the work, but first make sure each piece is done the smart way.", options: { italic: true, color: GREY } },
], { x: 7.8, y: 1.9, w: 4.8, h: 4.5, fontSize: 18 });
s.addNotes("The parallel part worked. With two processors, each piece ran almost exactly twice as fast, which is the best you can get. But the biggest win came from rethinking the math: computing each X-ray's quantum state once and reusing it was tens of thousands of times faster. The lesson I took: splitting work is great, but first make sure each piece is done the smart way.");

// 17 --------------------------------------------------------------- what we learned
s = plain("What I learned");
t(s, [
  { text: "Quantum did not beat today's AI here.", options: { bold: true, bullet: { type: "number" }, breakLine: true } },
  { text: "It matched classical models, never clearly beat them, and cost more.", options: { color: GREY, fontSize: 18, indentLevel: 1, breakLine: true } },
  { text: "More examples favour deep learning.", options: { bold: true, bullet: { type: "number" }, breakLine: true } },
  { text: "With 500 examples, a network trained on the images won.", options: { color: GREY, fontSize: 18, indentLevel: 1, breakLine: true } },
  { text: "Parallel computing made the test possible.", options: { bold: true, bullet: { type: "number" }, breakLine: true } },
  { text: "About 2× faster with 2 processors, and a smarter method on top.", options: { color: GREY, fontSize: 18, indentLevel: 1 } },
], { x: M, y: 1.8, w: 11.5, h: 3.9, fontSize: 22, paraSpaceAfter: 8 });
t(s, "Limits: small 28-pixel images, two findings, and the quantum computer was simulated rather than real.", { x: M, y: 5.9, w: 11.5, h: 0.5, fontSize: 16, color: GREY });
s.addNotes("Three things I learned. Quantum didn't beat today's AI on this problem; it kept up but never pulled ahead, and it cost more. When there are more examples, deep learning wins. And parallel computing is what made a test this size possible. To be fair about the limits: the images were small, I tested two findings, and the quantum computer was simulated.");

// 18 --------------------------------------------------------------- next
s = plain("What's next: give every team a fairer shot");
const NX = [
  ["Bigger, sharper data", "Stanford's CheXpert: 224,316 chest X-rays at full size (224 pixels and up) instead of 28-pixel thumbnails, so a thin collapsed-lung line is actually visible."],
  ["Better algorithms", "Pass the quantum model the details that matter for the disease, not just a general summary. Try newer quantum designs that learn their own way of comparing X-rays."],
  ["Better quantum simulation", "Move the simulation onto graphics cards to go from 8 qubits to 20 or more, and add the noise a real quantum chip has, so results reflect real hardware."],
  ["More parallelism, deeper networks", "Train deep learning on many graphics cards at once. That makes it affordable to use deeper networks (more hidden layers) on full-size images."],
];
NX.forEach(([h, d], i) => { const cx = M + (i % 2) * 6.0, cy = 1.75 + Math.floor(i / 2) * 2.4;
  t(s, h, { x: cx, y: cy, w: 5.5, h: 0.5, fontSize: 21, bold: true, color: C.text2 });
  t(s, d, { x: cx, y: cy + 0.55, w: 5.4, h: 1.7, fontSize: 16, color: "333333" }); });
t(s, "Same fair rule: quantum only counts as better if it wins by a clear margin, on two different datasets.", { x: M, y: 6.55, w: 11.5, h: 0.4, fontSize: 15, italic: true, color: GREY });
s.addNotes("For the next round I want to give every team a fairer shot. First, bigger and sharper data: CheXpert from Stanford, over two hundred thousand X-rays at full size, so a thin collapsed-lung line is actually visible. Second, better algorithms: hand the quantum model the details that matter for the disease, and try newer quantum designs that learn their own way of comparing X-rays. Third, better quantum simulation: running it on graphics cards lets me go from 8 qubits to 20 or more, and I can add the kind of noise a real quantum chip has. Fourth, more parallelism for deep learning: training across many graphics cards at once makes deeper networks, with more hidden layers, affordable on full-size images. And the rule stays the same: quantum only counts as better if it wins clearly, on two different datasets.");

// 19 --------------------------------------------------------------- thanks
s = plain("Thank you. Questions?");
t(s, ["Data: NIH ChestX-ray14 (via MedMNIST). Next: Stanford CheXpert.", "Quantum simulated with PennyLane; parallel runs with MPI (mpi4py) and Slurm."].join("\n"),
  { x: M, y: 1.8, w: 11.5, h: 1.2, fontSize: 18, color: GREY });
s.addNotes("Thank you. I'm happy to take questions; I have more detailed backup slides on the quantum circuits and the scaling numbers if anyone wants to go deeper.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
