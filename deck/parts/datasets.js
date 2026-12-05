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
    bold: i === 0 || j === 0, fontSize: i === 0 ? 12 : 11.5, color: i === 0 ? "FFFFFF" : HEX.dk1,
    fill: { color: i === 0 ? HEX.dk2 : (i === 2 ? "E6F2F4" : (i % 2 ? "FFFFFF" : HEX.lt2)) }, valign: "middle",
  } }))), { x: MX, y: 1.5, w: W - 2 * MX, colW: [2.2, 2.05, 2.25, 2.55, 1.95, 1.13].map((v) => v * (W - 2 * MX) / 12.13), rowH: 0.56,
    border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fontFace: THEME.bodyFontFace });
  tb(s, "Most labels are mined from radiology reports, so they are noisy; radiologist-labeled sets (CheXpert validation, VinDr-CXR, SIIM masks) give a clean check.",
     { x: MX, y: 6.15, w: W - 2 * MX, h: 0.5, fontSize: 12.5, color: "52606D", italic: true });
  s.addNotes("These are the public, already-labeled chest X-ray datasets a supervised system can learn from. Our pilot used NIH ChestX-ray14. CheXpert, highlighted, is the next main dataset: 224,316 images with 14 labels, free after registration. MIMIC-CXR and PadChest let us test whether results hold at other hospitals. VinDr-CXR and the SIIM pneumothorax masks were labeled by radiologists, so they give a clean check, including whether a model's heatmap points at the actual pneumothorax.");

