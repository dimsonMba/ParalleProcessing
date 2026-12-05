  // ================================================================= 7a. quantum encoding (inserted)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Data and methods" });
  s.addText("Quantum setup ①: each X-ray's 8 numbers become an 8-qubit state", { placeholder: "title" });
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
  s.addText("Quantum setup ②: the kernel SVM compares X-rays by state overlap", { placeholder: "title" });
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
  s.addText("Quantum setup ③: the variational classifier is a trainable circuit", { placeholder: "title" });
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

