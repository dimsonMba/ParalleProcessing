  // ================================================================= 12b. best shot for quantum (inserted)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Giving quantum its best shot: a small edge over its classical twin, far below the bar", { placeholder: "title" });
  {
    const BS = D.bestshot, lab = { best_pca8: "PCA · 8 qubits", best_pls8: "Label-aware (PLS) · 8 qubits", best_pls12: "Label-aware (PLS) · 12 qubits" };
    const nm = { logreg: "Logistic reg.", svm_rbf: "RBF-SVM", mlp: "MLP", qsvm_z: "Quantum kernel", vqc_z: "Variational", pqk_z: "Projected kernel", vqc_reup_z: "Re-uploading" };
    const rows = [["Inputs", "Positives", "Best classical", "Best quantum", "Quantum − classical"]];
    for (const run of ["best_pca8", "best_pls8", "best_pls12"]) for (const r of BS.rows.filter((x) => x.run === run)) {
      const dlt = r.q - r.c;
      rows.push([r.n_pos === 25 ? lab[run] : "", String(r.n_pos), `${r.c.toFixed(3)}  ${nm[r.best_c]}`, `${r.q.toFixed(3)}  ${nm[r.best_q]}`, (dlt >= 0 ? "+" : "") + dlt.toFixed(3)]);
    }
    s.addTable(rows.map((r, i) => r.map((t, j) => ({ text: t, options: {
      bold: i === 0 || j === 0 || (j === 4 && i > 0 && t.startsWith("+")), fontSize: i === 0 ? 12 : 12, color: i === 0 ? "FFFFFF" : (j === 4 && t.startsWith("+") ? "B45309" : HEX.dk1),
      fill: { color: i === 0 ? HEX.dk2 : (Math.floor((i - 1) / 3) % 2 ? HEX.lt2 : "FFFFFF") }, align: j >= 1 ? "center" : "left", valign: "middle" } }))),
      { x: MX, y: 1.5, w: 8.3, colW: [2.6, 1.0, 1.65, 1.65, 1.4], rowH: 0.44, border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fontFace: THEME.bodyFontFace });
    tb(s, `Effusion, ${BS.seeds} seeds per cell, test AUPRC. Label-aware inputs = PLS components fitted on each training sample only.`,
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
  s.addText("Explainability: quantum and classical models rely on the same evidence", { placeholder: "title" });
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

