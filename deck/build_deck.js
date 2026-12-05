// Build the presentation: node build_deck.js  (reads data.json produced by deck_data.py)
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const path = require("path");
const fs = require("fs");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "data.json"), "utf8"));
const IMG = (f) => path.join(__dirname, "img", f);
const OUT = path.join(__dirname, "Quantum_vs_DeepLearning_CXR.pptx");

const THEME = {
  name: "Radiograph",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "141B22", lt1: "FFFFFF", dk2: "0B2230", lt2: "EEF3F6",
    accent1: "0E7490", accent2: "D97706", accent3: "2563EB", accent4: "64748B",
    accent5: "16A34A", accent6: "B91C1C", hlink: "0E7490", folHlink: "6B21A8",
  },
};
const HEX = THEME.colors;
const FAM = { classical: HEX.accent3, quantum: HEX.accent2, dl: HEX.accent1 };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.author = "Dimitri Nanmejo";
pres.title = "Can quantum machine learning beat deep learning on rare chest X-ray findings?";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333, H = 7.5, MX = 0.6;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 2.0, w: 9.6, h: 2.2, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left", fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: MX, y: 4.4, w: 9.6, h: 1.6, fontSize: 18, color: "CADCE6", valign: "top", align: "left" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "SECTION_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.5, w: W - 2 * MX, h: 1.1, fontSize: 34, bold: true, color: C.background1, valign: "top", align: "left", fontFace: THEME.headFontFace }, text: "" } },
  ],
  slideNumber: { x: W - 1.0, y: H - 0.5, w: 0.5, h: 0.3, fontSize: 10, color: "8FA6B3", align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: W - 2 * MX, h: 1.05, fontSize: 30, bold: true, color: C.text2, valign: "top", align: "left", fontFace: THEME.headFontFace }, text: "" } },
    { text: { text: "Hybrid quantum-classical learning for rare chest X-ray findings  ·  Parallel Processing project", options: { x: MX, y: H - 0.45, w: 8, h: 0.3, fontSize: 10, color: "7B8794", margin: 0 } } },
  ],
  slideNumber: { x: W - 1.0, y: H - 0.45, w: 0.5, h: 0.3, fontSize: 10, color: "7B8794", align: "right" },
});

// ---------------------------------------------------------------- helpers
async function icon(Comp, color = "FFFFFF", size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const png = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + png.toString("base64");
}
async function iconCircle(slide, Comp, x, y, d, fill, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: name + " circle" });
  const pad = d * 0.25;
  slide.addImage({ data: await icon(Comp, "FFFFFF"), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, objectName: name + " icon" });
}
function tb(slide, text, o) {
  slide.addText(text, Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 15, color: C.text1 }, o));
}
function card(slide, x, y, w, h, name, fill = C.background2) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
}
const pct = (v) => (100 * v).toFixed(1) + "%";
const f3 = (v) => v.toFixed(3);
const num = (v) => v.toLocaleString("en-US");
function arrow(slide, x1, y1, x2, y2, name) {
  slide.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color: "94A3B8", width: 1.75, endArrowType: "triangle" }, objectName: name });
}

const eff = D.cond.effusion, ptx = D.cond.pneumothorax;
const sc = Object.fromEntries(D.scaling.map((r) => [r.component, r]));
const scRow = (prefix) => D.scaling.find((r) => r.component.startsWith(prefix));

(async () => {
  // ---------------------------------------------------------------- circuit-drawing helpers (inserted)
  const WIRE = "94A3B8", GATE_Q = HEX.accent2, GATE_T = HEX.accent1, INKD = "141B22";
  function wires(s, x0, x1, y0, n, dy, labels, name) {
    for (let i = 0; i < n; i++) {
      const y = y0 + i * dy;
      tb(s, labels ? labels[i] : `q${i}`, { x: x0 - 0.55, y: y - 0.16, w: 0.5, h: 0.32, fontSize: 12, color: "52606D", align: "right", fontFace: "Consolas" });
      s.addShape(pres.shapes.LINE, { x: x0, y, w: x1 - x0, h: 0, line: { color: WIRE, width: 1.25 }, objectName: `${name} wire ${i}` });
    }
  }
  function gate(s, x, y, label, fill, name, w = 0.62, h = 0.36, fs = 10.5) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x - w / 2, y: y - h / 2, w, h, rectRadius: 0.05, fill: { color: fill }, line: { color: fill }, objectName: name });
    tb(s, label, { x: x - w / 2, y: y - h / 2, w, h, fontSize: fs, color: "FFFFFF", bold: true, align: "center", valign: "middle" });
  }
  function bigGate(s, x, y0, y1, w, label, fill, name, fs = 12) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x - w / 2, y: y0 - 0.22, w, h: y1 - y0 + 0.44, rectRadius: 0.06, fill: { color: fill }, line: { color: fill }, objectName: name });
    tb(s, label, { x: x - w / 2, y: y0 - 0.22, w, h: y1 - y0 + 0.44, fontSize: fs, color: "FFFFFF", bold: true, align: "center", valign: "middle" });
  }
  function cnot(s, x, yc, yt, name) {
    s.addShape(pres.shapes.LINE, { x, y: Math.min(yc, yt), w: 0, h: Math.abs(yt - yc), line: { color: INKD, width: 1.5 }, objectName: name + " link" });
    s.addShape(pres.shapes.OVAL, { x: x - 0.07, y: yc - 0.07, w: 0.14, h: 0.14, fill: { color: INKD }, line: { color: INKD }, objectName: name + " control" });
    s.addShape(pres.shapes.OVAL, { x: x - 0.15, y: yt - 0.15, w: 0.3, h: 0.3, fill: { color: "FFFFFF" }, line: { color: INKD, width: 1.5 }, objectName: name + " target" });
    tb(s, "+", { x: x - 0.15, y: yt - 0.17, w: 0.3, h: 0.3, fontSize: 15, bold: true, color: INKD, align: "center", valign: "middle" });
  }
  function bracket(s, x0, x1, y, label, name) {
    s.addShape(pres.shapes.LINE, { x: x0, y, w: x1 - x0, h: 0, line: { color: "52606D", width: 1 }, objectName: name });
    s.addShape(pres.shapes.LINE, { x: x0, y: y - 0.1, w: 0, h: 0.1, line: { color: "52606D", width: 1 }, objectName: name + " l" });
    s.addShape(pres.shapes.LINE, { x: x1, y: y - 0.1, w: 0, h: 0.1, line: { color: "52606D", width: 1 }, objectName: name + " r" });
    tb(s, label, { x: x0, y: y + 0.04, w: x1 - x0, h: 0.3, fontSize: 11.5, color: "52606D", align: "center", italic: true });
  }
  function meter(s, x, y, label, name) {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x - 0.32, y: y - 0.2, w: 0.64, h: 0.4, rectRadius: 0.05, fill: { color: "FFFFFF" }, line: { color: INKD, width: 1.25 }, objectName: name });
    tb(s, label, { x: x - 0.32, y: y - 0.2, w: 0.64, h: 0.4, fontSize: 11, bold: true, color: INKD, align: "center", valign: "middle" });
  }
  const wk = D.scaling_extra.weak, ue = D.sweep_util.effusion, up = D.sweep_util.pneumothorax;
  let s;
  // ================================================================= 1. title
  pres.addSection({ title: "Question" });
  s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Question" });
  s.addText("Can quantum machine learning beat deep learning on rare chest X-ray findings?", { placeholder: "title" });
  s.addText([
    { text: "A fair, parallel benchmark of hybrid quantum-classical classifiers", options: { breakLine: true } },
    { text: "Dimitri Nanmejo  ·  M.S. Computer Science, MTSU  ·  Parallel Processing", options: { fontSize: 14, color: "8FA6B3" } },
  ], { placeholder: "body" });
  s.addImage({ path: IMG("cxr_effusion.png"), x: 10.55, y: 1.6, w: 2.2, h: 2.2, objectName: "title x-ray", rounding: true });
  await iconCircle(s, fa.FaAtom, 11.15, 4.25, 1.0, HEX.accent2, "quantum");
  s.addNotes("Tonight's question: if a hospital has only a handful of confirmed cases of a rare finding, does a quantum classifier detect it better than modern deep learning? We test that claim fairly, and we build the experiment as a parallel system because it involves thousands of model fits and expensive quantum simulation.");

  // ================================================================= 2. the question
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Question" });
  s.addText("Rare findings, few labels: the regime where quantum ML is claimed to help", { placeholder: "title" });
  const ctx = [
    [fa.FaLungs, HEX.accent1, "Rare but urgent", "Collapsed lung or fluid around the lung appears in only about 5–12% of X-rays, yet missing one is dangerous."],
    [fa.FaHospital, HEX.accent4, "Few labelled positives", "A new hospital may have 25–100 confirmed cases to train on, not thousands. The classifier has little to learn from."],
    [fa.FaAtom, HEX.accent2, "The quantum claim", "Quantum models map data into a huge state space; several papers report gains on medical images, often against weak baselines."],
  ];
  for (let i = 0; i < 3; i++) {
    const x = MX + i * 4.1;
    card(s, x, 1.75, 3.8, 3.1, "context card " + (i + 1));
    await iconCircle(s, ctx[i][0], x + 0.3, 2.0, 0.75, ctx[i][1], "context " + (i + 1));
    tb(s, ctx[i][2], { x: x + 0.3, y: 2.95, w: 3.2, h: 0.45, fontSize: 19, bold: true, color: C.text2, fontFace: THEME.headFontFace });
    tb(s, ctx[i][3], { x: x + 0.3, y: 3.45, w: 3.2, h: 1.3, fontSize: 14 });
  }
  card(s, MX, 5.15, W - 2 * MX, 1.25, "question band", C.text2);
  tb(s, [
    { text: "Research question  ", options: { bold: true, color: "F2B544" } },
    { text: "Under which rare-data conditions, if any, does a hybrid quantum-classical classifier measurably beat strong classical and deep-learning baselines, and what does it cost to find out at scale?", options: { color: "FFFFFF" } },
  ], { x: MX + 0.35, y: 5.3, w: W - 2 * MX - 0.7, h: 1.0, fontSize: 16, valign: "middle" });
  s.addNotes("Three facts set up the question. Findings like pneumothorax and effusion are rare. Hospitals often have few labelled positives. And quantum machine learning is repeatedly proposed for small-data problems, but most reported gains compare against untuned baselines. So the hypothesis we test is the skeptical one: no quantum benefit, unless the data show one.");

  // ================================================================= 3. how X-rays are read
  pres.addSection({ title: "Data and methods" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText("Radiologists read each film systematically; every finding has its own signature", { placeholder: "title" });
  const finds = [
    ["normal", "Normal", "Clear lungs, sharp angles at the lung bases"],
    ["pneumothorax", "Pneumothorax", "Air outside the lung: thin pleural line, no markings beyond it; often tiny"],
    ["effusion", "Pleural effusion", "Fluid at the base: blunted angle, curved meniscus"],
    ["edema", "Edema", "Fluid in the lung: hazy, bat-wing shadows, prominent vessels"],
    ["atelectasis", "Atelectasis", "Collapsed segment: volume loss, streaky bands"],
  ];
  const tw = 2.25, gap = (W - 2 * MX - 5 * tw) / 4;
  finds.forEach(([f, name, sign], i) => {
    const x = MX + i * (tw + gap);
    s.addImage({ path: IMG(`cxr_${f}.png`), x, y: 1.7, w: tw, h: tw, objectName: name + " x-ray" });
    tb(s, name, { x, y: 4.05, w: tw, h: 0.4, fontSize: 17, bold: true, color: i === 0 ? C.accent4 : C.text2 });
    tb(s, sign, { x, y: 4.45, w: tw, h: 1.0, fontSize: 13, color: "374151" });
  });
  tb(s, "Read order: image quality → tubes and lines → heart and mediastinum → lungs → pleura → bones → review areas (behind the heart, apices, below the diaphragm). Images above are 28 × 28 pixels, exactly what our models see.",
     { x: MX, y: 5.65, w: W - 2 * MX, h: 0.8, fontSize: 13, color: "52606D", italic: true });
  s.addNotes("Radiologists check the same areas in the same order on every film so nothing is missed. Each finding has a visual signature. Pneumothorax is the hardest: the sign is a thin line that can disappear at low resolution. Effusion is more visible. Note these thumbnails are 28 by 28 pixels, which is the resolution of our pilot data; that matters for the pneumothorax results.");

  // ================================================================= 4. data
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText("Data: NIH ChestX-ray14 (ChestMNIST, 28 × 28 px) with patient-level splits", { placeholder: "title" });
  const stats = [
    [num(D.pool.n_train), "training-pool X-rays", "from the official train split"],
    [num(D.pool.n_test), "fixed test X-rays", "natural prevalence, never resampled"],
    [pct(ptx.prev), "pneumothorax in test", `${D.pool.test_pos.pneumothorax} positives`],
    [pct(eff.prev), "effusion in test", `${D.pool.test_pos.effusion} positives`],
  ];
  stats.forEach(([big, lab, sub], i) => {
    const x = MX + i * 3.05;
    card(s, x, 1.7, 2.8, 2.35, "stat card " + (i + 1));
    tb(s, big, { x: x + 0.25, y: 1.9, w: 2.4, h: 0.95, fontSize: 40, bold: true, color: i < 2 ? C.text2 : C.accent1, fontFace: THEME.headFontFace });
    tb(s, lab, { x: x + 0.25, y: 2.9, w: 2.4, h: 0.4, fontSize: 15, bold: true });
    tb(s, sub, { x: x + 0.25, y: 3.3, w: 2.4, h: 0.6, fontSize: 12, color: "52606D" });
  });
  tb(s, [
    { text: "Source  ", options: { bold: true, color: HEX.dk2 } },
    { text: "ChestMNIST (MedMNIST v2) = NIH ChestX-ray14, 112,120 frontal X-rays, labels mined from reports. File verified against the official checksum.", options: { breakLine: true } },
    { text: "Encoder  ", options: { bold: true, color: HEX.dk2 } },
    { text: "DenseNet-121 pretrained on MIMIC-CXR only (TorchXRayVision), so it never saw these NIH patients.", options: { breakLine: true } },
    { text: "Next  ", options: { bold: true, color: HEX.dk2 } },
    { text: "MIMIC-CXR-JPG (PhysioNet, credentialed access) at full resolution on the cluster." },
  ], { x: MX, y: 4.4, w: W - 2 * MX, h: 1.9, fontSize: 14, paraSpaceAfter: 6 });
  s.addNotes("We used ChestMNIST, a 28 by 28 pixel version of NIH ChestX-ray14, because MIMIC-CXR requires credentialed access. Training samples are drawn from a 15,394-image pool; the 5,000-image test set stays fixed and has the natural prevalence of each finding. The image encoder was trained on MIMIC-CXR only, so there is no leakage from these NIH patients.");

  // ================================================================= 4b. labeled datasets (inserted)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText("Labeled chest X-ray datasets we can use for supervised learning", { placeholder: "title" });
  const dsRows = [
    ["Dataset", "Images", "Labels", "Who labeled", "Access", "Our use"],
    ["NIH ChestX-ray14", "112,120", "14 findings", "NLP on reports", "Open", "Pilot (as ChestMNIST, 28 px)"],
    ["CheXpert (Stanford)", "224,316 (65,240 patients)", "14 observations, incl. “uncertain”", "Report labeler; validation set by radiologists", "Free registration", "Next main dataset"],
    ["MIMIC-CXR-JPG", "377,110", "14 CheXpert labels", "Report labeler", "PhysioNet, credentialed", "External test"],
    ["PadChest (Spain)", "160,868", "174 findings", "27% by physicians, rest NLP", "Registration (BIMCV)", "External test"],
    ["VinDr-CXR (Vietnam)", "18,000", "22 boxed + 6 global labels", "17 radiologists (3–5 per image)", "PhysioNet, credentialed", "Clean-label test"],
    ["SIIM-ACR Pneumothorax", "12,047 (2,669 positive)", "Pixel masks", "Radiologists", "Kaggle (research use)", "Check heatmaps vs masks"],
    ["RSNA Pneumonia", "≈30,000 (NIH subset)", "Pneumonia boxes", "Radiologists", "Kaggle", "Optional extra finding"],
  ];
  s.addTable(dsRows.map((r, i) => r.map((t, j) => ({ text: t, options: {
    bold: i === 0 || j === 0, fontSize: i === 0 ? 11.5 : 11, color: i === 0 ? "FFFFFF" : HEX.dk1,
    fill: { color: i === 0 ? HEX.dk2 : (i === 2 ? "E6F2F4" : (i % 2 ? "FFFFFF" : HEX.lt2)) }, valign: "middle",
  } }))), { x: MX, y: 1.5, w: W - 2 * MX, colW: [2.0, 1.9, 2.1, 2.35, 1.85, 1.93].map((v) => v * (W - 2 * MX) / 12.13), rowH: 0.52,
    border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fontFace: THEME.bodyFontFace });
  tb(s, "Most labels are mined from radiology reports, so they are noisy; radiologist-labeled sets (CheXpert validation, VinDr-CXR, SIIM masks) give a clean check.",
     { x: MX, y: 6.4, w: W - 2 * MX, h: 0.4, fontSize: 12.5, color: "52606D", italic: true });
  s.addNotes("These are the public, already-labeled chest X-ray datasets a supervised system can learn from. Our pilot used NIH ChestX-ray14. CheXpert, highlighted, is the next main dataset: 224,316 images with 14 labels, free after registration. MIMIC-CXR and PadChest let us test whether results hold at other hospitals. VinDr-CXR and the SIIM pneumothorax masks were labeled by radiologists, so they give a clean check, including whether a model's heatmap points at the actual pneumothorax.");

  // ================================================================= 5. pipeline
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText("One pipeline, three kinds of classifier on top", { placeholder: "title" });
  const box = (x, y, w, h, t, sub, fill, name, txt = "FFFFFF") => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
    tb(s, [{ text: t, options: { bold: true, fontSize: 15, breakLine: !!sub } }].concat(sub ? [{ text: sub, options: { fontSize: 11.5 } }] : []),
       { x: x + 0.12, y, w: w - 0.24, h, color: txt, valign: "middle", align: "center" });
  };
  s.addImage({ path: IMG("cxr_normal.png"), x: MX, y: 2.15, w: 1.45, h: 1.45, objectName: "pipeline x-ray" });
  tb(s, "Chest X-ray", { x: MX, y: 3.65, w: 1.45, h: 0.3, fontSize: 12, align: "center", color: "52606D" });
  box(2.55, 2.15, 2.15, 1.45, "DenseNet-121", "pretrained encoder, frozen", HEX.dk2, "encoder box");
  box(5.15, 2.15, 1.75, 1.45, "1,024 features", "per image", "475569", "features box");
  box(7.35, 2.15, 1.65, 1.45, "PCA", "→ 4, 6 or 8 numbers", "475569", "pca box");
  arrow(s, 2.1, 2.88, 2.55, 2.88, "arrow 1"); arrow(s, 4.7, 2.88, 5.15, 2.88, "arrow 2"); arrow(s, 6.9, 2.88, 7.35, 2.88, "arrow 3");
  box(9.55, 1.55, 3.2, 1.0, "Classical ML", "logistic regression · RBF-SVM · MLP", FAM.classical, "classical box");
  box(9.55, 2.75, 3.2, 1.0, "Quantum ML (4/6/8 qubits)", "quantum-kernel SVM · variational circuit", FAM.quantum, "quantum box");
  arrow(s, 9.0, 2.6, 9.55, 2.05, "arrow 4"); arrow(s, 9.0, 3.1, 9.55, 3.25, "arrow 5");
  box(9.55, 4.15, 3.2, 1.0, "Deep learning: transfer", "all 1,024 features → neural-network head", FAM.dl, "dl transfer box");
  s.addShape(pres.shapes.LINE, { x: 6.03, y: 3.6, w: 0, h: 1.05, line: { color: "94A3B8", width: 1.75 }, objectName: "branch down" });
  arrow(s, 6.03, 4.65, 9.55, 4.65, "arrow 6");
  box(9.55, 5.35, 3.2, 1.0, "Deep learning: end-to-end", "CNN trained from scratch on pixels", FAM.dl, "dl cnn box");
  s.addShape(pres.shapes.LINE, { x: MX + 0.72, y: 3.98, w: 0, h: 1.87, line: { color: "94A3B8", width: 1.75 }, objectName: "cnn branch down" });
  arrow(s, MX + 0.72, 5.85, 9.55, 5.85, "arrow 7");
  tb(s, "Every model sees the same training sample and is scored on the same 5,000-image test set.", { x: MX, y: 1.55, w: 8.4, h: 0.4, fontSize: 14, color: "52606D", italic: true });
  s.addNotes("Every X-ray goes through a pretrained DenseNet-121, which turns it into 1,024 numbers. Quantum circuits can only take a few inputs, so PCA compresses those to 4, 6 or 8 numbers, one per qubit. Classical and quantum models then classify those same numbers. Two deep-learning references get more: one uses all 1,024 features, the other is a CNN trained directly on the pixels.");

  // ================================================================= 6. three teams, one protocol
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText("Ten models, one protocol: same data, same tuning, same scoring", { placeholder: "title" });
  const teams = [
    [fa.FaChartLine, FAM.classical, "Classical ML", ["Logistic regression", "RBF-kernel SVM", "Small neural network (MLP)", "Reference: logistic regression on 64 features"]],
    [fa.FaAtom, FAM.quantum, "Quantum ML (simulated)", ["Quantum-kernel SVM, Z map", "Quantum-kernel SVM, ZZ (entangling) map", "Variational quantum classifier, Z map", "Variational quantum classifier, ZZ map"]],
    [fa.FaBrain, FAM.dl, "Deep learning", ["Transfer learning: DenseNet features + neural-network head", "CNN trained end-to-end on the images", "Both runnable on GPU"]],
  ];
  for (let i = 0; i < 3; i++) {
    const x = MX + i * 4.1;
    card(s, x, 1.65, 3.8, 3.35, "team card " + (i + 1));
    await iconCircle(s, teams[i][0], x + 0.3, 1.85, 0.7, teams[i][1], "team " + (i + 1));
    tb(s, teams[i][2], { x: x + 1.15, y: 1.95, w: 2.55, h: 0.5, fontSize: 19, bold: true, color: C.text2, fontFace: THEME.headFontFace });
    tb(s, teams[i][3].map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < teams[i][3].length - 1 } })),
       { x: x + 0.3, y: 2.75, w: 3.3, h: 2.15, fontSize: 14, paraSpaceAfter: 5 });
  }
  const rules = ["Identical training samples (fixed seeds)", "Hyper-parameters tuned by cross-validation inside the training data", "Calibration and decision threshold set on training data only", "Primary score: AUPRC, the right metric for rare classes"];
  tb(s, rules.map((t, k) => ({ text: t, options: { bullet: { type: "number" }, breakLine: k < rules.length - 1 } })),
     { x: MX, y: 5.3, w: W - 2 * MX, h: 1.2, fontSize: 14, paraSpaceAfter: 3 });
  s.addNotes("Fairness is the core of the design. All ten models train on exactly the same sample, get comparable tuning, and are calibrated without ever touching the test set. We score with AUPRC, area under the precision-recall curve, because on a rare class accuracy and even AUROC can look good while the model finds few true cases.");

  // ================================================================= 7a. quantum encoding (inserted)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText("Quantum setup ①: 8 numbers become an 8-qubit state", { placeholder: "title" });
  {
    const y0 = 1.95, dy = 0.58, X0 = 1.3, ys = [0, 1, 2, 3].map((i) => y0 + i * dy);
    tb(s, "ZZ feature map, shown on 4 of the 8 qubits", { x: MX, y: 1.45, w: 8, h: 0.35, fontSize: 13, bold: true, color: "52606D" });
    wires(s, X0, 8.55, y0, 4, dy, null, "fm");
    ys.forEach((y, i) => gate(s, 1.7, y, "H", HEX.dk2, `H ${i}`, 0.42));
    ys.forEach((y, i) => gate(s, 2.4, y, `P(2x${"₀₁₂₃"[i]})`, GATE_Q, `P ${i}`));
    for (let k = 0; k < 3; k++) {
      const xa = 3.15 + k * 1.86;
      cnot(s, xa, ys[k], ys[k + 1], `cx a ${k}`);
      gate(s, xa + 0.62, ys[k + 1], `P(φ${"₀₁₂₃"[k]}${"₀₁₂₃"[k + 1]})`, GATE_Q, `phi ${k}`, 0.66);
      cnot(s, xa + 1.24, ys[k], ys[k + 1], `cx b ${k}`);
    }
    bracket(s, 1.45, 8.45, ys[3] + 0.42, "one repetition, applied twice (reps = 2)", "rep bracket");
    tb(s, [
      { text: "Read left to right. ", options: { bold: true } },
      { text: "H puts every qubit in superposition. P(2xᵢ) rotates qubit i by the X-ray's i-th number. Each CNOT–P–CNOT block adds a phase φᵢⱼ = 2(π − xᵢ)(π − xⱼ) that depends on two numbers at once, which entangles the qubits. The Z map stops after the P(2xᵢ) column: no entanglement." },
    ], { x: MX, y: 4.75, w: 8.0, h: 1.6, fontSize: 14 });
    card(s, 9.05, 1.5, 3.7, 4.9, "encoding card", C.text2);
    tb(s, "What this buys and costs", { x: 9.3, y: 1.7, w: 3.25, h: 0.4, fontSize: 16, bold: true, color: "F2B544" });
    tb(s, [
      { text: "8 qubits hold 2⁸ = 256 complex amplitudes: the X-ray becomes a point in a 256-dimensional space.", options: { bullet: true, breakLine: true } },
      { text: "Input scale α multiplies each PCA number before encoding; it acts like the width of an RBF kernel.", options: { bullet: true, breakLine: true } },
      { text: "Too large a scale makes all X-rays look unrelated (kernel concentration); too small makes the map nearly classical.", options: { bullet: true } },
    ], { x: 9.3, y: 2.2, w: 3.25, h: 4.0, fontSize: 13.5, color: "FFFFFF", paraSpaceAfter: 8 });
  }
  s.addNotes("This is how a chest X-ray enters a quantum computer. After the deep network and PCA, each X-ray is eight numbers. Each number sets a rotation on one qubit. The ZZ map then couples neighbouring qubits with phases that depend on pairs of numbers, which creates entanglement; the simpler Z map leaves the qubits independent. The whole block runs twice. Eight qubits describe a 256-dimensional state, and the input scale controls how spread out the X-rays are in that space.");

  // ================================================================= 7b. quantum kernel
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText("Quantum setup ②: similarity = quantum state overlap", { placeholder: "title" });
  {
    const y0 = 1.95, dy = 0.58, X0 = 1.3, ys = [0, 1, 2, 3].map((i) => y0 + i * dy);
    tb(s, "One overlap circuit for one pair of X-rays (x, x′)", { x: MX, y: 1.45, w: 7, h: 0.35, fontSize: 13, bold: true, color: "52606D" });
    wires(s, X0, 5.8, y0, 4, dy, ["|0⟩", "|0⟩", "|0⟩", "|0⟩"], "k");
    bigGate(s, 2.35, ys[0], ys[3], 1.3, "U(x)\nencode X-ray A", GATE_Q, "U x");
    bigGate(s, 4.0, ys[0], ys[3], 1.45, "U†(x′)\nun-encode X-ray B", "B45309", "U dagger");
    ys.forEach((y, i) => meter(s, 5.95, y, "0?", `meter ${i}`));
    tb(s, [
      { text: "k(x, x′) = probability that every qubit reads 0 = |⟨φ(x′)|φ(x)⟩|²", options: { bold: true, breakLine: true } },
      { text: "1 when the two X-rays encode to the same state, near 0 when they look unrelated. An ordinary SVM then uses these similarities in place of its RBF kernel." },
    ], { x: MX, y: 4.55, w: 6.4, h: 1.6, fontSize: 14 });
    const n1 = 1025, n2 = 1500;
    const kRows = [
      ["Training set", "Circuits per Gram matrix"],
      [`${num(n1)} X-rays (25 positives)`, num(n1 * (n1 + 1) / 2)],
      [`${num(n2)} X-rays (500 positives)`, num(n2 * (n2 + 1) / 2)],
      [`Scoring 5,000 test X-rays`, num(5000 * n2)],
      ["× 4 input scales tuned", "≈ 4× the above"],
    ];
    s.addTable(kRows.map((r, i) => r.map((t, j) => ({ text: t, options: {
      bold: i === 0, fontSize: 13, color: i === 0 ? "FFFFFF" : HEX.dk1, fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? "FFFFFF" : HEX.lt2) },
      align: j === 1 ? "right" : "left", valign: "middle" } }))), { x: 7.5, y: 1.5, w: 5.25, colW: [3.0, 2.25], rowH: 0.5,
      border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fontFace: THEME.bodyFontFace });
    card(s, 7.5, 4.25, 5.25, 2.1, "kernel note");
    tb(s, [
      { text: "On hardware: ", options: { bold: true } },
      { text: "each entry is a separate circuit, repeated for many shots. That is the embarrassingly parallel job we split across MPI ranks.", options: { breakLine: true } },
      { text: "In simulation: ", options: { bold: true } },
      { text: "we can compute one state per X-ray and get all overlaps with one matrix multiply." },
    ], { x: 7.75, y: 4.4, w: 4.8, h: 1.85, fontSize: 13.5, paraSpaceAfter: 6 });
  }
  s.addNotes("The quantum kernel measures how similar two X-rays are. Encode X-ray A, then run the inverse encoding of X-ray B, and measure. If the two states are identical, every qubit returns to zero; the probability of reading all zeros is the similarity. Doing that for every pair gives the kernel matrix the SVM needs. The table shows why this must be parallel: over a million circuits for one 1,500-image training set, and 7.5 million more to score the test set.");

  // ================================================================= 7c. variational classifier
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText("Quantum setup ③: the classifier is a trainable circuit", { placeholder: "title" });
  {
    const y0 = 1.95, dy = 0.58, X0 = 1.3, ys = [0, 1, 2, 3].map((i) => y0 + i * dy);
    tb(s, "Variational quantum classifier, shown on 4 of the 8 qubits", { x: MX, y: 1.45, w: 8, h: 0.35, fontSize: 13, bold: true, color: "52606D" });
    wires(s, X0, 7.6, y0, 4, dy, null, "v");
    bigGate(s, 2.0, ys[0], ys[3], 1.05, "U(x)\nZ map", GATE_Q, "vqc encode");
    ys.forEach((y, i) => gate(s, 3.1, y, "RY(θ)", GATE_T, `ry ${i}`));
    ys.forEach((y, i) => gate(s, 3.8, y, "RZ(φ)", GATE_T, `rz ${i}`));
    [[0, 1], [1, 2], [2, 3], [3, 0]].forEach(([c, t], k) => cnot(s, 4.5 + k * 0.62, ys[c], ys[t], `ring ${k}`));
    bracket(s, 2.75, 6.6, ys[3] + 0.42, "trainable layer, × 2", "layer bracket");
    meter(s, 7.15, ys[0], "⟨Z⟩", "readout");
    tb(s, [
      { text: "Teal gates carry trainable angles. ", options: { bold: true } },
      { text: "Measuring qubit 0 gives ⟨Z⟩ between −1 and +1; the model outputs a·⟨Z⟩ + b as the logit for “finding present”. Training adjusts the angles exactly like neural-network weights." },
    ], { x: MX, y: 4.75, w: 7.1, h: 1.5, fontSize: 14 });
    card(s, 8.35, 1.5, 4.4, 4.85, "vqc card", C.text2);
    tb(s, "Training setup", { x: 8.6, y: 1.7, w: 4.0, h: 0.4, fontSize: 16, bold: true, color: "F2B544" });
    tb(s, [
      { text: "34 parameters at 8 qubits (2 layers × 8 qubits × 2 angles + 2 readout); the MLP has hundreds.", options: { bullet: true, breakLine: true } },
      { text: "Loss: class-weighted cross-entropy, so rare positives count.", options: { bullet: true, breakLine: true } },
      { text: "Adam optimizer, learning rate 0.2, 80 full-batch steps.", options: { bullet: true, breakLine: true } },
      { text: "Exact gradients by automatic differentiation through the simulated state (PyTorch, CPU or GPU).", options: { bullet: true, breakLine: true } },
      { text: "On hardware, each gradient needs extra circuit runs per parameter (parameter-shift rule).", options: { bullet: true } },
    ], { x: 8.6, y: 2.2, w: 3.95, h: 4.0, fontSize: 13.5, color: "FFFFFF", paraSpaceAfter: 7 });
  }
  s.addNotes("The second quantum model is trained, like a tiny neural network made of gates. After encoding, each layer rotates every qubit by trainable angles and links the qubits in a ring with CNOT gates. We do this twice and measure the first qubit. With eight qubits that is only 34 trainable numbers. We train it with the same class-weighted loss as the other models, and in simulation we get exact gradients.");

  // ================================================================= 7d. configuration table
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText("Quantum setup ④: configuration at a glance", { placeholder: "title" });
  const scE = eff.qsvm_scale_counts, scTot = Object.values(scE).reduce((a, b) => a + b, 0);
  const qRows = [
    ["Setting", "Value"],
    ["Qubits", "4, 6, 8 (one PCA component per qubit)"],
    ["Feature maps", "Z (no entanglement) and ZZ (neighbour entanglement); 2 repetitions in the kernel, 1 in the classifier"],
    ["Kernel SVM tuning", "Input scale α ∈ {0.1, 0.25, 0.5, 1.0} × C ∈ {0.1, 1, 10}, 3-fold cross-validation on AUPRC"],
    ["Variational classifier", "2 layers of RY + RZ + CNOT ring; 34 parameters at 8 qubits; Adam, 80 steps; α fixed at 0.25 (Z) / 0.1 (ZZ)"],
    ["Simulator", "Exact statevector: NumPy fast Walsh–Hadamard (kernel), PyTorch autograd (classifier), PennyLane lightning.qubit (circuit per pair)"],
    ["Verification", "States, kernels and classifier outputs match PennyLane to 10⁻¹⁰"],
    ["Not yet modelled", "Shot noise, gate noise, real quantum hardware"],
  ];
  s.addTable(qRows.map((r, i) => r.map((t, j) => ({ text: t, options: {
    bold: i === 0 || j === 0, fontSize: i === 0 ? 13 : 13, color: i === 0 ? "FFFFFF" : HEX.dk1,
    fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? "FFFFFF" : HEX.lt2) }, valign: "middle" } }))),
    { x: MX, y: 1.5, w: 8.6, colW: [2.3, 6.3], rowH: 0.56, border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fontFace: THEME.bodyFontFace });
  card(s, 9.55, 1.5, 3.2, 4.5, "scale card");
  tb(s, `${scE["0.1"] || 0} of ${scTot}`, { x: 9.8, y: 1.75, w: 2.8, h: 0.9, fontSize: 40, bold: true, color: C.accent2, fontFace: THEME.headFontFace });
  tb(s, "effusion kernel fits where cross-validation picked the smallest input scale, α = 0.1", { x: 9.8, y: 2.7, w: 2.8, h: 1.1, fontSize: 14, bold: true });
  tb(s, "At that scale the quantum kernel behaves almost like a smooth classical kernel: the data pushed it away from the “quantum” regime.", { x: 9.8, y: 3.85, w: 2.8, h: 2.0, fontSize: 13, color: "52606D" });
  s.addNotes("Here is the full quantum configuration in one place, so anyone can reproduce it. One detail is telling: when cross-validation was free to choose the input scale, it picked the smallest one in most effusion fits. At that scale the quantum kernel is close to an ordinary smooth kernel, so the data itself steered the model away from its most quantum behaviour.");

  // ================================================================= 8. experiment grid
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText(`The experiment: ${eff.tasks + ptx.tasks} tasks and ${num(D.n_fits)} model fits`, { placeholder: "title" });
  const grid = [["2", "findings", "pneumothorax, effusion"], ["5", "rarity levels", "25, 50, 100, 250, 500 positives"], ["3", "qubit sizes", "4, 6, 8 qubits / features"], [String(eff.seeds), "repeats", "fixed random seeds"]];
  grid.forEach(([b, l, sub], i) => {
    const x = MX + i * 3.05;
    tb(s, b, { x, y: 1.75, w: 2.8, h: 1.1, fontSize: 60, bold: true, color: i === 2 ? C.accent2 : C.text2, fontFace: THEME.headFontFace });
    tb(s, l, { x, y: 2.95, w: 2.8, h: 0.4, fontSize: 17, bold: true });
    tb(s, sub, { x, y: 3.35, w: 2.8, h: 0.5, fontSize: 13, color: "52606D" });
    if (i < 3) tb(s, "×", { x: x + 2.45, y: 1.95, w: 0.5, h: 0.8, fontSize: 36, color: "94A3B8" });
  });
  card(s, MX, 4.35, W - 2 * MX, 1.55, "grid note");
  tb(s, [
    { text: "Each training sample = the positives above + 1,000 negatives, so rarity grows as positives shrink (2.4% to 33%).", options: { bullet: true, breakLine: true } },
    { text: "Every task runs all 7 qubit-dependent models; the 3 qubit-independent references run once per sample.", options: { bullet: true, breakLine: true } },
    { text: "Reported: AUPRC (primary), AUROC, recall, F1, calibration error, runtime, peak memory.", options: { bullet: true } },
  ], { x: MX + 0.3, y: 4.5, w: W - 2 * MX - 0.6, h: 1.6, fontSize: 15, paraSpaceAfter: 6 });
  s.addNotes("The grid crosses two findings, five rarity levels, three qubit sizes and eight repeats with different random samples. That gives 240 tasks and about two thousand model fits. Repeats matter: with 25 positives the result swings a lot from sample to sample, so we compare models on the same sample, paired.");

  // ================================================================= 9. parallel design
  pres.addSection({ title: "Parallel design" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Parallel design" });
  s.addText("Parallelism at every level of the pipeline", { placeholder: "title" });
  const levels = [
    [fa.FaServer, "Experiment grid", "MPI master–worker with non-blocking sends and task prefetch; or static scatter/gather; or Slurm job arrays", "mpi4py · Slurm"],
    [fa.FaImages, "Feature extraction", "Data-parallel: each rank (one per GPU) encodes its own shard of the X-rays; rank 0 merges", "PyTorch · torchrun/srun"],
    [fa.FaAtom, "Quantum kernel", "n² overlap circuits split into row blocks across ranks; scatter rows, gather blocks", "PennyLane · MPI"],
    [fa.FaMicrochip, "Shared memory", "Multithreaded BLAS for PCA and kernel overlaps; process pools for circuits and CV folds", "OpenMP/BLAS · joblib"],
    [fa.FaBolt, "Batched / GPU simulation", "One batched statevector per sample instead of one circuit per pair; CuPy / lightning.gpu", "NumPy · CuPy"],
  ];
  for (let i = 0; i < levels.length; i++) {
    const y = 1.6 + i * 0.98;
    await iconCircle(s, levels[i][0], MX, y, 0.72, i === 2 || i === 4 ? HEX.accent2 : HEX.dk2, "level " + (i + 1));
    tb(s, levels[i][1], { x: MX + 0.95, y: y + 0.03, w: 3.2, h: 0.65, fontSize: 17, bold: true, color: C.text2, valign: "middle" });
    tb(s, levels[i][2], { x: 4.85, y: y + 0.03, w: 5.7, h: 0.7, fontSize: 13.5, valign: "middle" });
    tb(s, levels[i][3], { x: 10.75, y: y + 0.03, w: 2.0, h: 0.7, fontSize: 12, color: "52606D", italic: true, valign: "middle" });
  }
  tb(s, "Measured here on a 2-core machine; Slurm scripts for 4 nodes × 16 ranks and multi-GPU are written and ready for the cluster.",
     { x: MX, y: 6.55, w: W - 2 * MX, h: 0.35, fontSize: 12, color: "52606D", italic: true });
  s.addNotes("The parallel design has five levels. At the top, MPI distributes the experiment grid: a master hands tasks to workers with non-blocking messages, and workers prefetch the next task so they never sit idle. Feature extraction is data-parallel, one rank per GPU. The quantum kernel is split by rows of the n-squared matrix. Shared-memory threading handles linear algebra. And batched statevector simulation, on CPU or GPU, replaces one circuit per pair with one simulation per image.");

  // ================================================================= 9b. MPI scheduler (inserted)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Parallel design" });
  s.addText("Parallel ①: an MPI master–worker runs the experiment grid", { placeholder: "title" });
  {
    card(s, MX, 1.6, 3.1, 4.6, "master box", C.text2);
    tb(s, "Rank 0 · master", { x: MX + 0.25, y: 1.75, w: 2.7, h: 0.4, fontSize: 16, bold: true, color: "F2B544" });
    tb(s, "Task queue, largest first", { x: MX + 0.25, y: 2.2, w: 2.7, h: 0.35, fontSize: 12.5, color: "CADCE6" });
    ["effusion·500 pos·seed 3·8q", "effusion·500 pos·seed 4·8q", "effusion·250 pos·seed 0·8q", "…  240 tasks"].forEach((t, i) => {
      s.addShape(pres.shapes.RECTANGLE, { x: MX + 0.25, y: 2.6 + i * 0.5, w: 2.6, h: 0.4, fill: { color: i < 3 ? "1E3A4C" : HEX.dk2 }, line: { color: "3B5566" }, objectName: "queue " + i });
      tb(s, t, { x: MX + 0.35, y: 2.6 + i * 0.5, w: 2.45, h: 0.4, fontSize: 10.5, color: "FFFFFF", valign: "middle", fontFace: "Consolas" });
    });
    tb(s, "Also runs tasks itself when there are ≤ 4 ranks", { x: MX + 0.25, y: 4.75, w: 2.7, h: 0.7, fontSize: 12, color: "CADCE6", italic: true });
    for (let k = 0; k < 3; k++) {
      const y = 1.6 + k * 1.6;
      card(s, 6.0, y, 2.75, 1.35, "worker " + k);
      tb(s, `Rank ${k + 1} · worker`, { x: 6.2, y: y + 0.12, w: 2.4, h: 0.35, fontSize: 14, bold: true, color: C.text2 });
      tb(s, "runs 10 models per task, keeps 1 task buffered", { x: 6.2, y: y + 0.5, w: 2.4, h: 0.75, fontSize: 12 });
      arrow(s, 5.95, y + 0.45, 3.75, y + 0.45, "ready " + k);
      arrow(s, 3.75, y + 0.9, 5.95, y + 0.9, "task " + k);
      tb(s, "READY", { x: 4.35, y: y + 0.17, w: 1.2, h: 0.25, fontSize: 10.5, bold: true, color: "52606D", align: "center" });
      tb(s, "TASK or STOP", { x: 4.2, y: y + 0.95, w: 1.5, h: 0.25, fontSize: 10.5, bold: true, color: HEX.accent2, align: "center" });
      arrow(s, 8.8, y + 0.68, 9.25, y + 0.68, "write " + k);
      tb(s, `rank_${k + 1}.jsonl`, { x: 9.3, y: y + 0.52, w: 1.5, h: 0.32, fontSize: 11, color: "52606D", fontFace: "Consolas" });
    }
    tb(s, [
      { text: "Non-blocking: ", options: { bold: true } }, { text: "master polls with irecv/test, replies with isend.", options: { breakLine: true } },
      { text: "Prefetch: ", options: { bold: true } }, { text: "each worker asks for its next task before finishing the current one.", options: { breakLine: true } },
      { text: "Restartable: ", options: { bold: true } }, { text: "finished tasks are skipped on rerun.", options: { breakLine: true } },
      { text: "Alternatives: ", options: { bold: true } }, { text: "static scatter/gather with cost balancing; Slurm job arrays (no MPI)." },
    ], { x: 10.85, y: 1.6, w: 1.95, h: 4.7, fontSize: 11.5, paraSpaceAfter: 6 });
    tb(s, `Measured: both ranks busy ${pct((ue.util + up.util) / 2)} of the time over the two 240-task sweeps (${num(Math.round(ue.wall / 60))} and ${num(Math.round(up.wall / 60))} min wall time).`,
       { x: MX, y: 6.4, w: W - 2 * MX, h: 0.4, fontSize: 13, color: "52606D", italic: true });
  }
  s.addNotes("The experiment grid is many independent tasks of very different sizes. Rank zero keeps a queue sorted largest first. Workers send READY, the master answers with a task or STOP, all with non-blocking messages. Each worker asks for its next task before finishing the current one, so it never waits on the master. Results go to one file per rank, which makes the run restartable. A static version with scatter and gather, and a Slurm job-array version, are also implemented.");

  // ================================================================= 9c. distributing the kernel
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Parallel design" });
  s.addText("Parallel ②: splitting the quantum kernel matrix across ranks", { placeholder: "title" });
  {
    const N = 10, cs = 0.42, gx = MX + 0.3, gy = 1.75, rc = [HEX.accent3, HEX.accent2, HEX.accent1, "7C3AED"];
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      const up = j >= i;
      s.addShape(pres.shapes.RECTANGLE, { x: gx + j * cs, y: gy + i * cs, w: cs, h: cs, fill: { color: up ? rc[i % 4] : "E5E7EB" }, line: { color: "FFFFFF", width: 1 }, objectName: `cell ${i} ${j}` });
    }
    ["rank 0", "rank 1", "rank 2", "rank 3"].forEach((t, k) => {
      s.addShape(pres.shapes.RECTANGLE, { x: gx + k * 1.05, y: 6.3, w: 0.22, h: 0.22, fill: { color: rc[k] }, line: { color: rc[k] }, objectName: "leg " + k });
      tb(s, t, { x: gx + k * 1.05 + 0.28, y: 6.26, w: 0.75, h: 0.3, fontSize: 11.5, color: "374151" });
    });
    tb(s, "Each rank owns every 4th row (upper triangle). Grey = mirror image, not computed.", { x: gx, y: 6.6, w: 4.6, h: 0.3, fontSize: 11, color: "52606D", italic: true });
    const steps = [
      ["1", "Broadcast", "rank 0 sends the 1,500 × 8 feature table to every rank (comm.bcast)"],
      ["2", "Scatter rows", "rows are dealt round-robin; since row i has n − i entries, interleaving balances the triangle"],
      ["3", "Compute", "each rank runs one overlap circuit per entry in its rows, upper triangle only (k is symmetric)"],
      ["3", "Gather", "rank 0 collects the row blocks (comm.gather), mirrors the triangle, checks it against the exact kernel"],
    ];
    steps.forEach(([n, t, d], i) => {
      const y = 1.7 + i * 1.12;
      s.addShape(pres.shapes.OVAL, { x: 6.2, y, w: 0.55, h: 0.55, fill: { color: HEX.dk2 }, line: { color: HEX.dk2 }, objectName: "kstep " + i });
      tb(s, String(i + 1), { x: 6.2, y, w: 0.55, h: 0.55, fontSize: 15, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
      tb(s, t, { x: 6.95, y: y - 0.02, w: 5.8, h: 0.35, fontSize: 16, bold: true, color: C.text2 });
      tb(s, d, { x: 6.95, y: y + 0.33, w: 5.8, h: 0.7, fontSize: 13 });
    });
    const kr = scRow("Quantum Gram matrix, MPI");
    tb(s, `Measured, 20,100 circuits at 8 qubits: ${kr.t1_s.toFixed(0)} s on 1 rank → ${kr.tp_s.toFixed(0)} s on 2 ranks (${kr.speedup.toFixed(2)}×); every result matched the exact kernel.`,
       { x: 6.2, y: 6.2, w: 6.55, h: 0.6, fontSize: 13, color: "52606D", italic: true });
  }
  s.addNotes("The kernel matrix is symmetric, so we only compute the upper triangle. Rows have different lengths, so instead of giving each rank a contiguous block, we deal rows round-robin; that balances the work. Rank zero broadcasts the data, scatters row indices, every rank runs its circuits independently, and rank zero gathers the blocks. On two ranks this nearly halved the time, and we verify every distributed matrix against the exact answer.");

  // ================================================================= 9d. data-parallel image analysis
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Parallel design" });
  s.addText("Parallel ③: data-parallel image analysis, one rank per GPU", { placeholder: "title" });
  {
    const lanes = ["Rank 0 · GPU 0", "Rank 1 · GPU 1", "Rank 2 · GPU 2"], cols = [HEX.accent3, HEX.accent2, HEX.accent1];
    tb(s, "X-ray index (strided shards: rank r takes images r, r + P, r + 2P …)", { x: MX, y: 1.45, w: 8, h: 0.3, fontSize: 12, bold: true, color: "52606D" });
    for (let i = 0; i < 12; i++) s.addShape(pres.shapes.RECTANGLE, { x: MX, y: 1.85 + i * 0.33, w: 0.95, h: 0.3, fill: { color: cols[i % 3] }, line: { color: "FFFFFF" }, objectName: "idx " + i });
    for (let i = 0; i < 12; i++) tb(s, String(i), { x: MX, y: 1.85 + i * 0.33, w: 0.95, h: 0.3, fontSize: 10.5, color: "FFFFFF", bold: true, align: "center", valign: "middle" });
    const stages = ["Decode JPEG", "Resize 224 px", "Normalize", "DenseNet-121", "1,024 features"];
    lanes.forEach((ln, k) => {
      const y = 1.95 + k * 1.45;
      tb(s, ln, { x: 2.85, y: y - 0.05, w: 1.6, h: 0.5, fontSize: 12.5, bold: true, color: cols[k] });
      stages.forEach((st, j) => {
        const x = 4.4 + j * 1.38;
        s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: y - 0.08, w: 1.2, h: 0.6, rectRadius: 0.06, fill: { color: j === 3 ? HEX.dk2 : HEX.lt2 }, line: { color: j === 3 ? HEX.dk2 : "CBD5DC" }, objectName: `stage ${k} ${j}` });
        tb(s, st, { x, y: y - 0.08, w: 1.2, h: 0.6, fontSize: 11, color: j === 3 ? "FFFFFF" : HEX.dk1, align: "center", valign: "middle", bold: j === 3 });
        if (j < 4) arrow(s, x + 1.2, y + 0.22, x + 1.38, y + 0.22, `sa ${k} ${j}`);
      });
      arrow(s, 11.3, y + 0.22, 11.6, 3.62, "merge " + k);
    });
    card(s, 11.6, 3.15, 1.15, 0.95, "merge box", C.text2);
    tb(s, "rank 0 merges", { x: 11.6, y: 3.15, w: 1.15, h: 0.95, fontSize: 11.5, color: "FFFFFF", bold: true, align: "center", valign: "middle" });
    const e1 = D.extract.find((e) => e.world === 1 && e.threads === 1), e2 = D.extract.filter((e) => e.world === 2);
    const thr2 = e2.reduce((a, e) => a + e.n, 0) / Math.max(...e2.map((e) => e.seconds));
    tb(s, [
      { text: "No gradients, no communication until the merge: ", options: { bold: true } },
      { text: `nearly perfect scaling. Measured on CPU: ${e1.img_per_s.toFixed(1)} → ${thr2.toFixed(1)} images/s from 1 to 2 ranks. For CheXpert (224,316 JPEGs) the same code runs under torchrun/srun with one rank per GPU; a parallel JPEG decode-and-resize stage feeds it.` },
    ], { x: MX, y: 6.15, w: W - 2 * MX, h: 0.75, fontSize: 13 });
  }
  s.addNotes("Analysing the pictures is the most data-heavy step. Each rank takes every P-th image, decodes, resizes and normalizes it, and runs the DenseNet to produce 1,024 numbers. Ranks never talk to each other until rank zero merges the results, so scaling is nearly perfect: on two CPU ranks throughput doubled. On the cluster this runs with one rank per GPU, which is how we will process CheXpert's 224,000 images.");

  // ================================================================= 9e. scaling laws
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Parallel design" });
  s.addText("Parallel ④: how we judge scaling (Amdahl and Gustafson)", { placeholder: "title" });
  {
    const kr = scRow("Quantum Gram matrix, MPI"), f = kr.amdahl_serial_fraction;
    const am = (p) => 1 / (f + (1 - f) / p), gu = (p) => p - f * (p - 1);
    card(s, MX, 1.55, 5.9, 2.3, "amdahl card");
    tb(s, "Amdahl: fixed problem, more ranks (strong scaling)", { x: MX + 0.3, y: 1.7, w: 5.4, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
    tb(s, "S(p) = 1 / ( f + (1 − f) / p )", { x: MX + 0.3, y: 2.2, w: 5.4, h: 0.55, fontSize: 22, color: HEX.dk1, fontFace: "Cambria Math" });
    tb(s, "f = serial fraction. Speedup can never exceed 1 / f, however many ranks.", { x: MX + 0.3, y: 2.85, w: 5.4, h: 0.8, fontSize: 13.5, color: "52606D" });
    card(s, 6.85, 1.55, 5.9, 2.3, "gustafson card");
    tb(s, "Gustafson: bigger problem with more ranks (weak scaling)", { x: 7.15, y: 1.7, w: 5.4, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
    tb(s, "S(p) = p − f · (p − 1)", { x: 7.15, y: 2.2, w: 5.4, h: 0.55, fontSize: 22, color: HEX.dk1, fontFace: "Cambria Math" });
    tb(s, "Fits our goal: more ranks let us run more seeds, findings and larger kernels in the same time.", { x: 7.15, y: 2.85, w: 5.4, h: 0.8, fontSize: 13.5, color: "52606D" });
    const pr = [["Ranks", "2 (measured)", "16", "64"], ["Amdahl speedup", kr.speedup.toFixed(2) + "×", am(16).toFixed(1) + "×", am(64).toFixed(1) + "×"], ["Gustafson scaled speedup", (2 * wk.efficiency).toFixed(2) + "×", gu(16).toFixed(1) + "×", gu(64).toFixed(1) + "×"]];
    s.addTable(pr.map((r, i) => r.map((t, j) => ({ text: t, options: { bold: i === 0 || j === 0, fontSize: 14, color: i === 0 ? "FFFFFF" : HEX.dk1,
      fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? "FFFFFF" : HEX.lt2) }, align: j === 0 ? "left" : "center", valign: "middle" } }))),
      { x: MX, y: 4.2, w: 8.2, colW: [3.2, 1.8, 1.6, 1.6], rowH: 0.55, border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fontFace: THEME.bodyFontFace });
    tb(s, `Quantum kernel over MPI. Measured at 2 ranks: strong speedup, and weak-scaling efficiency ${pct(wk.efficiency)} × 2. Serial fraction f = ${pct(f)}; the 16 and 64 columns are projections from f, to be replaced by Babbage runs (Slurm script ready).`,
       { x: MX, y: 5.95, w: 8.2, h: 0.7, fontSize: 12.5, color: "52606D", italic: true });
    card(s, 9.2, 4.2, 3.55, 2.45, "serial card", C.text2);
    tb(s, "Where the serial part comes from", { x: 9.45, y: 4.35, w: 3.1, h: 0.4, fontSize: 14, bold: true, color: "F2B544" });
    tb(s, "Starting Python and loading the simulator on each rank, broadcasting data, gathering and checking the matrix on rank 0.", { x: 9.45, y: 4.8, w: 3.1, h: 1.7, fontSize: 13, color: "FFFFFF" });
  }
  s.addNotes("To judge a parallel program we use two laws. Amdahl's law fixes the problem size and adds ranks; the serial fraction caps the speedup. From our measurement the kernel's serial fraction is about four percent, which projects about ten times speedup on 16 ranks. Gustafson's law grows the problem with the ranks, which matches our real goal: more seeds, more findings, larger kernels in the same time. The 16 and 64 columns are projections; the Slurm script to measure them on the cluster is ready.");

  // ================================================================= 10–11. results charts
  pres.addSection({ title: "Results" });
  const labels = eff.n_pos.map(String);
  const chartSeries = (c) => [
    { name: "Logistic regression (8 features)", labels, values: c.lines.logreg.auprc },
    { name: "RBF-SVM (8 features)", labels, values: c.lines.svm_rbf.auprc },
    { name: "Quantum kernel SVM (8 qubits)", labels, values: c.lines.qsvm_z.auprc },
    { name: "Variational quantum (8 qubits)", labels, values: c.lines.vqc_z.auprc },
    { name: "Deep learning: transfer", labels, values: c.lines.dl_transfer.auprc },
    { name: "Deep learning: CNN from scratch", labels, values: c.lines.dl_cnn.auprc },
  ];
  const chartColors = [HEX.accent3, "7CA3F2", HEX.accent2, "F2B544", HEX.accent1, "5FB3C2"];
  const yRange = (c) => {
    const all = ["logreg", "svm_rbf", "qsvm_z", "vqc_z", "dl_transfer", "dl_cnn"].flatMap((m) => c.lines[m].auprc).concat([c.prev]);
    const lo = Math.max(0, Math.floor((Math.min(...all) - 0.01) * 50) / 50), hi = Math.ceil((Math.max(...all) + 0.01) * 50) / 50;
    return { lo, hi, step: hi - lo > 0.15 ? 0.05 : 0.02 };
  };
  const lineOpts = (c, title) => ({
    valAxisMinVal: yRange(c).lo, valAxisMaxVal: yRange(c).hi, valAxisMajorUnit: yRange(c).step,
    x: MX, y: 1.6, w: 8.3, h: 5.1, chartColors, lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7,
    showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: "374151",
    catAxisTitle: "positive training cases (+ 1,000 negatives)", showCatAxisTitle: true, catAxisTitleFontSize: 12, catAxisTitleColor: "52606D",
    valAxisTitle: "test AUPRC (higher is better)", showValAxisTitle: true, valAxisTitleFontSize: 12, valAxisTitleColor: "52606D",
    catAxisLabelColor: "52606D", valAxisLabelColor: "52606D", catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt",
    valAxisLabelFormatCode: "0.00", valGridLine: { color: "E5E7EB", size: 0.75 }, catGridLine: { style: "none" },
    showTitle: true, title, titleFontSize: 14, titleColor: "141B22", titleFontFace: "+mn-lt",
  });
  for (const [cname, c] of [["effusion", eff], ["pneumothorax", ptx]]) {
    s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
    const L = c.lines, last = c.n_pos.length - 1;
    const bestQ = Math.max(...["qsvm_z", "qsvm_zz", "vqc_z", "vqc_zz"].map((m) => Math.max(...L[m].auprc)));
    const title = cname === "effusion"
      ? "Effusion: quantum tracks classical ML; only a CNN with 500 positives pulls ahead"
      : "Pneumothorax: at 28 px every model sits barely above chance; quantum does not help";
    s.addText(title, { placeholder: "title" });
    s.addChart(pres.charts.LINE, chartSeries(c), lineOpts(c, `${cname[0].toUpperCase() + cname.slice(1)} · test AUPRC by number of positive training cases (mean of ${c.seeds} seeds; chance = ${f3(c.prev)})`));
    card(s, 9.2, 1.6, 3.55, 5.1, "takeaways " + cname);
    const tk = [
      ["Best quantum − best classical", `${c.best_q_minus_best_c.min >= 0 ? "+" : ""}${f3(c.best_q_minus_best_c.min)} to ${c.best_q_minus_best_c.max >= 0 ? "+" : ""}${f3(c.best_q_minus_best_c.max)}`, "AUPRC, over all 15 rarity × qubit cells"],
      ["At 500 positives", `${f3(L.qsvm_z.auprc[last])} vs ${f3(Math.max(L.logreg.auprc[last], L.svm_rbf.auprc[last], L.mlp.auprc[last]))}`, "quantum kernel vs best classical (8 features)"],
      ["Deep learning, 500 pos.", `${f3(L.dl_transfer.auprc[last])} / ${f3(L.dl_cnn.auprc[last])}`, "transfer / CNN from scratch"],
    ];
    tk.forEach(([h, v, sub], i) => {
      const y = 1.8 + i * 1.6;
      tb(s, h, { x: 9.45, y, w: 3.1, h: 0.35, fontSize: 13, bold: true, color: "52606D" });
      tb(s, v, { x: 9.45, y: y + 0.35, w: 3.1, h: 0.6, fontSize: 24, bold: true, color: C.text2, fontFace: THEME.headFontFace });
      tb(s, sub, { x: 9.45, y: y + 0.95, w: 3.1, h: 0.5, fontSize: 11.5, color: "52606D" });
    });
    s.addNotes(cname === "effusion"
      ? "Effusion is the readable finding at this resolution. Every line rises as we add positives. The quantum kernel SVM tracks the classical SVM closely from about 100 positives up, but across all 15 combinations of rarity and qubit count the best quantum model never beats the best classical model by more than a rounding error. Look at the deep-learning lines for the comparison you asked about."
      : "Pneumothorax is nearly invisible at 28 by 28 pixels: the sign is a thin line that the downsampling erases. All models sit close to the chance line. This is a limitation of the pilot data, not of the method, and it is why the full study uses MIMIC-CXR at full resolution.");
  }

  // ================================================================= 12. did quantum ever win
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Did quantum ever win? Paired comparisons on identical samples", { placeholder: "title" });
  const pe = eff.paired, pp = ptx.paired;
  const rowsT = [
    ["Quantum model vs …", "Effusion: better / worse / cells", "Pneumothorax: better / worse / cells"],
    ["Logistic regression", `${pe.logreg.better} / ${pe.logreg.worse} / ${pe.logreg.cells}`, `${pp.logreg.better} / ${pp.logreg.worse} / ${pp.logreg.cells}`],
    ["RBF-SVM", `${pe.svm_rbf.better} / ${pe.svm_rbf.worse} / ${pe.svm_rbf.cells}`, `${pp.svm_rbf.better} / ${pp.svm_rbf.worse} / ${pp.svm_rbf.cells}`],
    ["MLP", `${pe.mlp.better} / ${pe.mlp.worse} / ${pe.mlp.cells}`, `${pp.mlp.better} / ${pp.mlp.worse} / ${pp.mlp.cells}`],
    ["Deep learning: transfer", `${pe.dl_transfer.better} / ${pe.dl_transfer.worse} / ${pe.dl_transfer.cells}`, `${pp.dl_transfer.better} / ${pp.dl_transfer.worse} / ${pp.dl_transfer.cells}`],
    ["Deep learning: CNN", `${pe.dl_cnn.better} / ${pe.dl_cnn.worse} / ${pe.dl_cnn.cells}`, `${pp.dl_cnn.better} / ${pp.dl_cnn.worse} / ${pp.dl_cnn.cells}`],
  ];
  s.addTable(rowsT.map((r, i) => r.map((t, j) => ({ text: t, options: {
    bold: i === 0 || j === 0, fontSize: i === 0 ? 13 : 15, color: i === 0 ? "FFFFFF" : HEX.dk1,
    fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? "FFFFFF" : HEX.lt2) }, align: j === 0 ? "left" : "center", valign: "middle",
  } }))), { x: MX, y: 1.65, w: 7.9, colW: [2.9, 2.5, 2.5], rowH: 0.62, border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fontFace: THEME.bodyFontFace });
  tb(s, "“Better” / “worse” = the 95% bootstrap interval of the paired AUPRC difference lies entirely above / below zero. Cells = 4 quantum models × rarity levels × qubit sizes (deep learning: 8 qubits only). Quantum beats logistic regression on pneumothorax because every nonlinear model does there.",
     { x: MX, y: 5.5, w: 7.9, h: 0.95, fontSize: 12, color: "52606D", italic: true });
  card(s, 8.95, 1.65, 3.8, 4.65, "verdict card", C.text2);
  const CL = ["logreg", "svm_rbf", "mlp"], DLm = ["dl_transfer", "dl_cnn"];
  const sum = (ms, k) => ms.reduce((a, b) => a + pe[b][k] + pp[b][k], 0);
  const qWinNs = [...new Set([eff, ptx].flatMap((c) => Object.entries(c.dl_better_by_npos).filter(([, v]) => v > 0).map(([n]) => +n)))].sort((a, b) => a - b);
  const qLoseNs = [...new Set([eff, ptx].flatMap((c) => Object.entries(c.dl_worse_by_npos).filter(([, v]) => v > 0).map(([n]) => +n)))].sort((a, b) => a - b);
  const svmB = pe.svm_rbf.better + pp.svm_rbf.better, svmW = pe.svm_rbf.worse + pp.svm_rbf.worse, svmC = pe.svm_rbf.cells + pp.svm_rbf.cells;
  tb(s, "vs RBF-SVM, its classical twin", { x: 9.25, y: 1.85, w: 3.3, h: 0.35, fontSize: 14, bold: true, color: "CADCE6" });
  tb(s, `${svmB} of ${num(svmC)}`, { x: 9.25, y: 2.2, w: 3.3, h: 0.8, fontSize: 38, bold: true, color: "F2B544", fontFace: THEME.headFontFace });
  tb(s, `reliably better; ${svmW} reliably worse. One win in ${svmC} tests is what chance produces.`, { x: 9.25, y: 3.0, w: 3.3, h: 0.95, fontSize: 13.5, color: "FFFFFF" });
  tb(s, "vs deep learning", { x: 9.25, y: 4.1, w: 3.3, h: 0.35, fontSize: 14, bold: true, color: "CADCE6" });
  tb(s, `${sum(DLm, "better")} of ${num(sum(DLm, "cells"))}`, { x: 9.25, y: 4.45, w: 3.3, h: 0.8, fontSize: 38, bold: true, color: "F2B544", fontFace: THEME.headFontFace });
  tb(s, `better, all on effusion with ${qWinNs[0]}–${qWinNs[qWinNs.length - 1]} positives; ${sum(DLm, "worse")} worse.`, { x: 9.25, y: 5.25, w: 3.3, h: 0.95, fontSize: 13.5, color: "FFFFFF" });
  s.addNotes("Because every model saw the same sample, we compare them pair by pair and count where the difference is reliably positive or negative. Against the RBF-SVM, the classical model closest to a quantum kernel, quantum won once in 120 tests and lost 77 times. Against deep learning, quantum won a few comparisons on effusion when positives were scarce, because deep models need more data; but plain logistic regression beat deep learning there too, so that is not a quantum advantage. The 50 wins over logistic regression on pneumothorax only reflect that logistic regression is the weakest model for that finding.");

  // ================================================================= 12b. best shot for quantum (inserted)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Best shot for quantum: a small edge over its classical twin, below the bar", { placeholder: "title" });
  {
    const BS = D.bestshot, lab = { best_pca8: "PCA · 8 qubits", best_pls8: "PLS · 8 qubits", best_pls12: "PLS · 12 qubits" };
    const nm = { logreg: "Logistic reg.", svm_rbf: "RBF-SVM", mlp: "MLP", qsvm_z: "Quantum kernel", vqc_z: "Variational", pqk_z: "Projected kernel", vqc_reup_z: "Re-uploading" };
    const rows = [["Inputs", "Positives", "Best classical", "Best quantum", "Quantum − classical"]];
    for (const run of ["best_pca8", "best_pls8", "best_pls12"]) for (const r of BS.rows.filter((x) => x.run === run)) {
      const dlt = r.q - r.c;
      rows.push([r.n_pos === 25 ? lab[run] : "", String(r.n_pos), `${r.c.toFixed(3)}  ${nm[r.best_c]}`, `${r.q.toFixed(3)}  ${nm[r.best_q]}`, (Math.abs(dlt) < 0.0005 ? "0.000" : (dlt > 0 ? "+" : "") + dlt.toFixed(3))]);
    }
    s.addTable(rows.map((r, i) => r.map((t, j) => ({ text: t, options: {
      bold: i === 0 || j === 0 || (j === 4 && i > 0 && t.startsWith("+")), fontSize: 11.5, color: i === 0 ? "FFFFFF" : (j === 4 && t.startsWith("+") ? "B45309" : HEX.dk1),
      fill: { color: i === 0 ? HEX.dk2 : (Math.floor((i - 1) / 3) % 2 ? HEX.lt2 : "FFFFFF") }, align: j >= 1 ? "center" : "left", valign: "middle" } }))),
      { x: MX, y: 1.5, w: 8.3, colW: [1.75, 0.95, 1.85, 2.2, 1.55], rowH: 0.42, border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fontFace: THEME.bodyFontFace });
    tb(s, `Effusion, ${BS.seeds} seeds per cell, test AUPRC. PLS = label-aware components fitted on each training sample only (PCA ignores the labels).`,
       { x: MX, y: 6.05, w: 8.3, h: 0.45, fontSize: 12, color: "52606D", italic: true });
    card(s, 9.25, 1.5, 3.5, 4.95, "bestshot card", C.text2);
    tb(s, `${BS.better} of ${BS.cells}`, { x: 9.5, y: 1.7, w: 3.0, h: 0.8, fontSize: 38, bold: true, color: "F2B544", fontFace: THEME.headFontFace });
    tb(s, `comparisons where a quantum model beat the RBF-SVM reliably; all were the quantum kernel with label-aware inputs, by +${BS.better_lo.toFixed(3)} to +${BS.better_hi.toFixed(3)} AUPRC.`,
       { x: 9.5, y: 2.5, w: 3.0, h: 1.5, fontSize: 13, color: "FFFFFF" });
    tb(s, [
      { text: "Bar for “better”: +0.020. Not reached.", options: { bullet: true, breakLine: true } },
      { text: "Projected kernel and re-uploading circuit did worse.", options: { bullet: true, breakLine: true } },
      { text: "First positive signal worth testing on CheXpert with 20 seeds.", options: { bullet: true } },
    ], { x: 9.5, y: 4.1, w: 3.0, h: 2.2, fontSize: 13, color: "CADCE6", paraSpaceAfter: 6 });
  }
  s.addNotes("We then gave quantum its best chance with label-aware inputs, 12 qubits, a projected quantum kernel, and a data re-uploading circuit. The newer designs did worse. But with label-aware inputs the plain quantum kernel edged past its classical twin, the RBF-SVM, in 3 of 39 comparisons, by two to eight thousandths of AUPRC. That is reliable but tiny, well under the 0.02 we set as the bar, and only four seeds. It is the one signal worth testing properly on CheXpert.");

  // ================================================================= 12c. explainability
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Explainability: quantum and classical use the same evidence", { placeholder: "title" });
  s.addImage({ path: IMG("explain_maps_effusion.png"), x: MX, y: 1.45, w: 7.9, h: 7.9 * 1598 / 2346, objectName: "explain maps" });
  {
    const EX = D.explain;
    card(s, 8.85, 1.45, 3.9, 5.3, "explain card");
    tb(s, (EX.sim_svm).toFixed(2), { x: 9.1, y: 1.65, w: 3.4, h: 0.8, fontSize: 40, bold: true, color: C.accent2, fontFace: THEME.headFontFace });
    tb(s, "similarity between the quantum kernel's and the RBF-SVM's attribution maps (cosine, 1 = identical)", { x: 9.1, y: 2.45, w: 3.4, h: 0.9, fontSize: 13, bold: true });
    tb(s, [
      { text: "The pretrained DenseNet looks at the lung bases, where effusion collects.", options: { bullet: true, breakLine: true } },
      { text: "The CNN trained on few images sometimes looks at the image edge: a shortcut warning.", options: { bullet: true, breakLine: true } },
      { text: "On CheXpert we will score heatmaps against radiologists' pneumothorax masks (SIIM).", options: { bullet: true } },
    ], { x: 9.1, y: 3.5, w: 3.4, h: 3.1, fontSize: 13, paraSpaceAfter: 8 });
  }
  s.addNotes("To understand what the models actually use, we produced heatmaps. The first column is the X-ray; the next two are Grad-CAM maps from the deep networks; the last three show where the classical SVM and the two quantum models find their evidence, traced back through the DenseNet. The quantum and classical maps are almost identical, similarity 0.99: the quantum models are not seeing anything new. The small CNN sometimes focuses on the image border, a classic shortcut. With CheXpert we can check these maps against radiologists' outlines of the pneumothorax.");

  // ================================================================= 13. cost
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  const rtE = eff.runtime_n1500;
  s.addText(`The variational circuit costs ${Math.round(rtE.vqc_z / rtE.logreg)}× more than logistic regression, for no gain`, { placeholder: "title" });
  const rtOrder = [["logreg", "Logistic regression"], ["svm_rbf", "RBF-SVM"], ["qsvm_z", "Quantum kernel SVM"], ["mlp", "MLP"], ["dl_cnn", "DL: CNN from scratch"], ["vqc_z", "Variational quantum (Z)"], ["dl_transfer", "DL: transfer (1,024-d)"], ["vqc_zz", "Variational quantum (ZZ)"]]
    .filter(([m]) => rtE[m] !== undefined).sort((a, b) => rtE[a[0]] - rtE[b[0]]);
  const famColor = (m) => (m.startsWith("q") || m.startsWith("v") ? HEX.accent2 : m.startsWith("dl") ? HEX.accent1 : HEX.accent3);
  s.addChart(pres.charts.BAR, [{ name: "seconds per fit", labels: rtOrder.map((r) => r[1]), values: rtOrder.map((r) => rtE[r[0]]) }], {
    x: MX, y: 1.6, w: 8.0, h: 5.0, barDir: "bar", chartColors: rtOrder.map((r) => famColor(r[0])), invertedColors: rtOrder.map((r) => famColor(r[0])),
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0#\"s\"", dataLabelFontSize: 12, dataLabelColor: "374151", dataLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    catAxisLabelColor: "374151", catAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt", showLegend: false,
    showTitle: true, title: "Seconds per model on 1 CPU core (tune + calibrate + fit), 1,500 training X-rays, effusion", titleFontSize: 13, titleColor: "141B22", titleFontFace: "+mn-lt",
  });
  card(s, 9.0, 1.6, 3.75, 5.0, "cost card");
  [[HEX.accent3, "Classical ML"], [HEX.accent2, "Quantum ML"], [HEX.accent1, "Deep learning"]].forEach(([c, t], i) => {
    s.addShape(pres.shapes.OVAL, { x: 9.3, y: 1.9 + i * 0.45, w: 0.22, h: 0.22, fill: { color: c }, line: { color: c }, objectName: "legend dot " + t });
    tb(s, t, { x: 9.65, y: 1.83 + i * 0.45, w: 2.8, h: 0.35, fontSize: 14 });
  });
  tb(s, [
    { text: "The quantum kernel is cheap here only because exact simulation caches one state per image.", options: { bullet: true, breakLine: true } },
    { text: "On real hardware every kernel entry is a separate circuit run with many shots.", options: { bullet: true, breakLine: true } },
    { text: "Deep learning is slow too, but the CNN bought real accuracy on effusion at 500 positives.", options: { bullet: true } },
  ], { x: 9.3, y: 3.4, w: 3.25, h: 3.0, fontSize: 14, paraSpaceAfter: 8 });
  s.addNotes("Cost matters as much as accuracy. Logistic regression fits in a fraction of a second. The variational quantum classifier takes many seconds per fit even in exact simulation, and the quantum kernel looks cheap only because simulation lets us cache one quantum state per image. On real hardware each kernel entry needs its own circuit runs.");

  // ================================================================= 14. scaling
  pres.addSection({ title: "Scaling" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Scaling" });
  s.addText("Parallel scaling: near-2× on the quantum kernel, feature extraction and static sweep", { placeholder: "title" });
  const scOrder = D.scaling.slice().sort((a, b) => a.speedup - b.speedup);
  const short = (c) => c.replace("Quantum Gram matrix, MPI ranks (20,100 overlap circuits)", "Quantum kernel · MPI ranks")
    .replace("Quantum Gram matrix, joblib process pool", "Quantum kernel · process pool")
    .replace("DenseNet feature extraction, data-parallel ranks", "Feature extraction · ranks")
    .replace("DenseNet feature extraction, intra-op threads", "Feature extraction · threads")
    .replace("Experiment sweep, MPI static (scatter/gather, 12 tasks)", "Sweep · MPI scatter/gather")
    .replace("Experiment sweep, MPI dynamic (non-blocking master-worker)", "Sweep · MPI master–worker")
    .replace("PCA (threaded BLAS/LAPACK)", "PCA · BLAS threads");
  s.addChart(pres.charts.BAR, [{ name: "speedup on 2 workers", labels: scOrder.map((r) => short(r.component)), values: scOrder.map((r) => r.speedup) }], {
    x: MX, y: 1.6, w: 7.6, h: 5.0, barDir: "bar", chartColors: [HEX.dk2],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00\"×\"", dataLabelFontSize: 12, dataLabelColor: "374151", dataLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: 2.2, valAxisMajorUnit: 0.5, valAxisLabelColor: "52606D", valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt",
    valGridLine: { color: "E5E7EB", size: 0.75 }, catGridLine: { style: "none" },
    catAxisLabelColor: "374151", catAxisLabelFontSize: 12.5, catAxisLabelFontFace: "+mn-lt", showLegend: false,
    showTitle: true, title: "Measured speedup, 1 → 2 workers (ideal = 2.00×)", titleFontSize: 13, titleColor: "141B22", titleFontFace: "+mn-lt",
  });
  const kern = scRow("Quantum Gram matrix, MPI");
  const call = [
    [pct(kern.efficiency), "strong-scaling efficiency, quantum kernel over MPI"],
    [pct(wk.efficiency), "weak-scaling efficiency (work per rank fixed)"],
    [pct((ue.util + up.util) / 2), "rank utilization over the full 240-task sweeps (dynamic master–worker with prefetch)"],
    [pct(kern.amdahl_serial_fraction), `serial fraction (Amdahl) → max speedup ≈ ${Math.round(kern.amdahl_limit)}×`],
  ];
  call.forEach(([b, t], i) => {
    const y = 1.6 + i * 1.27;
    tb(s, b, { x: 8.6, y, w: 4.15, h: 0.62, fontSize: 30, bold: true, color: i === 3 ? C.accent2 : C.accent1, fontFace: THEME.headFontFace });
    tb(s, t, { x: 8.6, y: y + 0.62, w: 4.15, h: 0.55, fontSize: 13, color: "374151" });
  });
  s.addNotes("This is the parallel-processing core. Going from one to two workers, the quantum kernel over MPI, data-parallel feature extraction and the statically partitioned sweep all reach about twice the speed. The dynamic scheduler is slower on a small 12-task grid because a few large tasks finish unevenly, but over the full 240-task sweeps it kept both ranks busy about 95% of the time. PCA gains less because it takes only about a second. Weak scaling, doubling work along with workers, keeps time nearly flat. From the measured serial fraction, Amdahl's law projects how far this can go on the cluster; that is the next measurement on Babbage.");

  // ================================================================= 15. algorithm vs parallelism
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Scaling" });
  const it = Object.fromEntries(D.scaling_extra.items);
  const ordersW = ["zero", "one", "two", "three", "four", "five", "six"][Math.floor(Math.log10(it["Cached statevectors + BLAS overlap, 1 thread"] / it["PennyLane lightning.qubit, one circuit per entry, 1 rank"]))];
  s.addText(`Smarter simulation beat more processors by ${ordersW} orders of magnitude`, { placeholder: "title" });
  const oneCirc = it["PennyLane lightning.qubit, one circuit per entry, 1 rank"], twoCirc = it["same, 2 MPI ranks"], states1 = it["Cached statevectors + BLAS overlap, 1 thread"];
  const big3 = [
    [num(Math.round(oneCirc)), "kernel entries / s", "one circuit per pair, 1 rank (hardware-faithful)", HEX.accent4],
    [num(Math.round(twoCirc)), "kernel entries / s", "same, 2 MPI ranks", HEX.dk2],
    [(states1 / 1e6).toFixed(1) + " M", "kernel entries / s", "one cached statevector per image + matrix multiply, 1 thread", HEX.accent2],
  ];
  big3.forEach(([b, u, sub, c], i) => {
    const x = MX + i * 4.1;
    card(s, x, 1.7, 3.8, 2.8, "throughput card " + (i + 1));
    tb(s, b, { x: x + 0.3, y: 1.95, w: 3.3, h: 1.0, fontSize: 46, bold: true, color: c, fontFace: THEME.headFontFace });
    tb(s, u, { x: x + 0.3, y: 2.95, w: 3.3, h: 0.4, fontSize: 15, bold: true });
    tb(s, sub, { x: x + 0.3, y: 3.4, w: 3.3, h: 0.9, fontSize: 13, color: "52606D" });
  });
  tb(s, [
    { text: `Caching states is ${num(Math.round(states1 / oneCirc / 1000) * 1000)}× faster than one circuit per pair; adding ranks gives ${(twoCirc / oneCirc).toFixed(2)}×.`, options: { bold: true, breakLine: true } },
    { text: "Lesson for HPC: always measure speedup against the best serial algorithm. But the shortcut exists only in exact simulation: on real quantum hardware, or with noise, the circuit-per-pair path is the only option, and that is where MPI distribution is essential.", options: {} },
  ], { x: MX, y: 4.85, w: W - 2 * MX, h: 1.5, fontSize: 16, paraSpaceAfter: 8 });
  s.addNotes("A key parallel-computing lesson. Distributing the hardware-style kernel over MPI doubles throughput, as expected. But rethinking the algorithm, simulating each image's quantum state once and then using a matrix multiply, is tens of thousands of times faster. Parallel speedup should be judged against the best serial algorithm. The circuit-per-pair version still matters, because on real hardware it is the only option.");

  // ================================================================= 16. answer
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "SECTION_DARK", sectionTitle: "Conclusion" });
  s.addText("Answer: no quantum advantage in this pilot; deep learning won only with more data", { placeholder: "title" });
  const concl = [
    [fa.FaBalanceScale, "Accuracy", `Best quantum − best classical: ${f3(eff.best_q_minus_best_c.min)} to +${f3(Math.max(eff.best_q_minus_best_c.max, 0))} AUPRC (effusion). Never reliably above the best classical model; a CNN won effusion at 500 positives.`],
    [fa.FaClock, "Cost", `Variational circuit: ${Math.round(rtE.vqc_z)} s per fit vs ${rtE.logreg.toFixed(2)} s for logistic regression; a hardware kernel needs about a million circuit runs per training set.`],
    [fa.FaServer, "Parallel system", `${scRow("Quantum Gram matrix, MPI").speedup.toFixed(2)}× kernel speedup on 2 ranks, ${pct(wk.efficiency)} weak-scaling efficiency, ${pct((ue.util + up.util) / 2)} sweep utilization; Slurm scripts ready for the cluster.`],
    [fa.FaExclamationTriangle, "Limits", "28-pixel images (pneumothorax near chance), 2 findings, 8 seeds, 2 CPU cores. Not yet MIMIC-CXR or GPU."],
  ];
  for (let i = 0; i < concl.length; i++) {
    const x = MX + (i % 2) * 6.15, y = 1.95 + Math.floor(i / 2) * 2.15;
    await iconCircle(s, concl[i][0], x, y, 0.7, i === 3 ? HEX.accent4 : HEX.accent1, "conclusion " + (i + 1));
    tb(s, concl[i][1], { x: x + 0.95, y: y - 0.02, w: 4.9, h: 0.45, fontSize: 19, bold: true, color: "F2B544" });
    tb(s, concl[i][2], { x: x + 0.95, y: y + 0.45, w: 4.9, h: 1.4, fontSize: 15, color: "FFFFFF" });
  }
  tb(s, "Next: MIMIC-CXR at full resolution · 4 findings · 20+ seeds · Babbage cluster (multi-node MPI, multi-GPU) · noise and finite-shot quantum runs",
     { x: MX, y: 6.4, w: W - 2 * MX - 0.8, h: 0.5, fontSize: 13, color: "CADCE6", italic: true });
  s.addNotes("So the answer to tonight's question, for this pilot, is no: the quantum classifiers matched classical machine learning on the same features but never reliably beat the best classical model. Deep learning, in the form of a CNN trained on the images, was the clear winner for effusion once 500 positives were available. The quantum models also cost more compute. The parallel system works and scales well. The limits are real: low-resolution images, two findings, eight repeats, and a two-core machine. The next step is MIMIC-CXR at full resolution on the cluster, with more findings and repeats.");

  // ================================================================= 16b. next: CheXpert plan (inserted)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
  s.addText("Next: CheXpert, a supervised and explainable system that gives quantum its best shot", { placeholder: "title" });
  {
    const steps = [
      [fa.FaDatabase, HEX.dk2, "1 · Get the data", "Accept Stanford's agreement; MPI ranks stream ~35,000 chosen images out of the 471 GB zip (≈2 GB kept on Babbage)."],
      [fa.FaImages, HEX.accent1, "2 · Parallel image analysis", "MPI JPEG decode + resize, then one rank per GPU for DenseNet and SigLIP features (encoders not trained on CheXpert)."],
      [fa.FaAtom, HEX.accent2, "3 · Best shot for quantum", "Label-aware reduction instead of PCA, 12–16 qubits on GPU simulators, projected quantum kernels, data re-uploading circuits."],
      [fa.FaSearch, HEX.accent3, "4 · Explain the decisions", "Heatmaps of where each model looks, checked against radiologist pneumothorax masks (SIIM); which inputs drive quantum vs classical."],
      [fa.FaGlobeAmericas, "475569", "5 · Test elsewhere", "Train on CheXpert, test on NIH, MIMIC-CXR and VinDr-CXR; 4 findings, 20 seeds."],
    ];
    const bw = (W - 2 * MX - 4 * 0.2) / 5;
    for (let i = 0; i < steps.length; i++) {
      const x = MX + i * (bw + 0.2);
      card(s, x, 1.65, bw, 3.6, "plan " + i);
      await iconCircle(s, steps[i][0], x + 0.25, 1.85, 0.65, steps[i][1], "plan icon " + i);
      tb(s, steps[i][2], { x: x + 0.25, y: 2.65, w: bw - 0.45, h: 0.65, fontSize: 15, bold: true, color: C.text2 });
      tb(s, steps[i][3], { x: x + 0.25, y: 3.3, w: bw - 0.45, h: 1.9, fontSize: 12.5 });
      if (i < steps.length - 1) arrow(s, x + bw + 0.02, 3.45, x + bw + 0.18, 3.45, "plan arrow " + i);
    }
    card(s, MX, 5.5, W - 2 * MX, 1.05, "criterion band", C.text2);
    tb(s, [
      { text: "What counts as “quantum is better”  ", options: { bold: true, color: "F2B544" } },
      { text: "a paired AUPRC gain of at least 0.02 over the best classical and the best deep-learning model, confidence interval above zero, on at least one finding, and repeated on a second dataset.", options: { color: "FFFFFF" } },
    ], { x: MX + 0.3, y: 5.55, w: W - 2 * MX - 0.6, h: 0.95, fontSize: 14.5, valign: "middle" });
  }
  s.addNotes("The next phase moves to CheXpert at real resolution and gives quantum its best chance. Five steps: get the data onto the cluster; analyse the images in parallel; strengthen the quantum side with label-aware inputs, more qubits on GPU, and newer kernel and circuit designs; explain each model's decisions with heatmaps checked against radiologists' pneumothorax masks; and test on other hospitals' data. We also fix in advance what would count as quantum being better, so the answer can't be tuned after the fact.");

  // ================================================================= 17. references
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
  s.addText("Key references", { placeholder: "title" });
  const refs = [
    ["Havlíček et al. 2019, Supervised learning with quantum-enhanced feature spaces, Nature", "https://arxiv.org/abs/1804.11326"],
    ["Huang et al. 2021, Power of data in quantum machine learning, Nature Communications", "https://arxiv.org/abs/2011.01938"],
    ["Thanasilp et al. 2024, Exponential concentration in quantum kernel methods, Nature Communications", "https://arxiv.org/abs/2208.11060"],
    ["Bowles, Ahmed & Schuld 2024, Better than classical? Benchmarking quantum machine learning models", "https://arxiv.org/abs/2403.07059"],
    ["Chan et al. 2024, Hybrid quantum transfer learning for long-tailed chest X-ray classification", "https://arxiv.org/abs/2405.00156"],
    ["Wang et al. 2017, ChestX-ray8 (NIH ChestX-ray14), CVPR", "https://arxiv.org/abs/1705.02315"],
    ["Yang et al. 2023, MedMNIST v2, Scientific Data", "https://arxiv.org/abs/2110.14795"],
    ["Cohen et al. 2022, TorchXRayVision, MIDL", "https://arxiv.org/abs/2111.00595"],
    ["Johnson et al. 2019, MIMIC-CXR-JPG", "https://arxiv.org/abs/1901.07042"],
    ["Saito & Rehmsmeier 2015, Precision-recall vs ROC on imbalanced data, PLoS ONE", "https://doi.org/10.1371/journal.pone.0118432"],
    ["Gustafson 1988, Reevaluating Amdahl's law, Communications of the ACM", "https://doi.org/10.1145/42411.42415"],
  ];
  tb(s, refs.map(([t, u], k) => ({ text: t, options: { hyperlink: { url: u }, bullet: true, breakLine: k < refs.length - 1 } })),
     { x: MX, y: 1.55, w: W - 2 * MX, h: 5.2, fontSize: 14, paraSpaceAfter: 4, color: HEX.dk1 });
  s.addNotes("Each title links to the paper. Havlíček introduced the quantum kernel; Huang, Thanasilp and Bowles explain why quantum advantage is hard to get and how to benchmark it fairly; Chan is the closest chest X-ray study, which also found classical models ahead.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
