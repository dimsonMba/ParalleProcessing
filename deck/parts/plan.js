  // ================================================================= 16b. next: CheXpert plan (inserted)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusion" });
  s.addText("Next: CheXpert, a supervised and explainable system that gives quantum its best shot", { placeholder: "title" });
  {
    const steps = [
      [fa.FaDatabase, HEX.dk2, "1 · Get the data", "Register at Stanford AIMI; CheXpert-v1.0-small (224,316 images, 14 labels) onto the Babbage cluster."],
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

