  // ================================================================= 9b. MPI scheduler (inserted)
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Parallel design" });
  s.addText("Parallel ①: an MPI master–worker scheduler runs the experiment grid", { placeholder: "title" });
  {
    card(s, MX, 1.6, 3.1, 4.6, "master box", C.text2);
    tb(s, "Rank 0 · master", { x: MX + 0.25, y: 1.75, w: 2.7, h: 0.4, fontSize: 16, bold: true, color: "F2B544" });
    tb(s, "Task queue, largest first", { x: MX + 0.25, y: 2.2, w: 2.7, h: 0.35, fontSize: 12.5, color: "CADCE6" });
    ["effusion | 500 pos | seed 3 | 8 q", "effusion | 500 pos | seed 4 | 8 q", "effusion | 250 pos | seed 0 | 8 q", "…  240 tasks"].forEach((t, i) => {
      s.addShape(pres.shapes.RECTANGLE, { x: MX + 0.25, y: 2.6 + i * 0.5, w: 2.6, h: 0.4, fill: { color: i < 3 ? "1E3A4C" : HEX.dk2 }, line: { color: "3B5566" }, objectName: "queue " + i });
      tb(s, t, { x: MX + 0.35, y: 2.6 + i * 0.5, w: 2.45, h: 0.4, fontSize: 10.5, color: "FFFFFF", valign: "middle", fontFace: "Consolas" });
    });
    tb(s, "Also runs tasks itself when there are ≤ 4 ranks", { x: MX + 0.25, y: 4.75, w: 2.7, h: 0.7, fontSize: 12, color: "CADCE6", italic: true });
    for (let k = 0; k < 3; k++) {
      const y = 1.6 + k * 1.6;
      card(s, 6.0, y, 2.75, 1.35, "worker " + k);
      tb(s, `Rank ${k + 1} · worker`, { x: 6.2, y: y + 0.12, w: 2.4, h: 0.35, fontSize: 14, bold: true, color: C.text2 });
      tb(s, "runs 10 models per task, keeps 1 task buffered", { x: 6.2, y: y + 0.5, w: 2.4, h: 0.75, fontSize: 12 });
      arrow(s, 5.95, y + 0.4, 3.75, 2.2 + k * 0.5, "ready " + k);
      arrow(s, 3.75, 2.45 + k * 0.5, 5.95, y + 0.85, "task " + k);
      arrow(s, 8.8, y + 0.68, 9.25, y + 0.68, "write " + k);
      tb(s, `rank_${k + 1}.jsonl`, { x: 9.3, y: y + 0.52, w: 1.5, h: 0.32, fontSize: 11, color: "52606D", fontFace: "Consolas" });
    }
    tb(s, "READY →", { x: 4.2, y: 1.85, w: 1.2, h: 0.3, fontSize: 11, bold: true, color: "52606D" });
    tb(s, "← TASK / STOP", { x: 4.05, y: 3.55, w: 1.6, h: 0.3, fontSize: 11, bold: true, color: HEX.accent2 });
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
    tb(s, "row i →", { x: gx - 0.05, y: gy + N * cs + 0.08, w: 2, h: 0.3, fontSize: 11, color: "52606D" });
    ["rank 0: rows 0, 4, 8, …", "rank 1: rows 1, 5, 9, …", "rank 2: rows 2, 6, …", "rank 3: rows 3, 7, …"].forEach((t, k) => {
      s.addShape(pres.shapes.RECTANGLE, { x: gx, y: 6.25 + (k >= 2 ? 0.35 : 0), w: 0.22, h: 0.22, fill: { color: rc[k] }, line: { color: rc[k] }, objectName: "leg " + k });
    });
    tb(s, "rank 0 · rank 1 · rank 2 · rank 3 own every 4th row; grey = mirror (not computed)", { x: gx, y: 6.18, w: 4.4, h: 0.6, fontSize: 11.5, color: "52606D" });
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
    tb(s, "X-ray index 0 … N", { x: MX, y: 1.5, w: 2.4, h: 0.3, fontSize: 12, bold: true, color: "52606D" });
    for (let i = 0; i < 12; i++) s.addShape(pres.shapes.RECTANGLE, { x: MX + (i % 3) * 0.0 + 0.0, y: 1.85 + i * 0.36, w: 0.95, h: 0.33, fill: { color: cols[i % 3] }, line: { color: "FFFFFF" }, objectName: "idx " + i });
    for (let i = 0; i < 12; i++) tb(s, String(i), { x: MX, y: 1.85 + i * 0.36, w: 0.95, h: 0.33, fontSize: 10.5, color: "FFFFFF", bold: true, align: "center", valign: "middle" });
    tb(s, "strided shards: rank r takes images r, r+P, r+2P …", { x: MX + 1.05, y: 1.85, w: 1.6, h: 1.4, fontSize: 11.5, color: "52606D", italic: true });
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
    const pr = [["Ranks", "2 (measured)", "16", "64"], ["Amdahl speedup", kr.speedup.toFixed(2) + "×", am(16).toFixed(1) + "×", am(64).toFixed(1) + "×"], ["Gustafson scaled speedup", gu(2).toFixed(2) + "×", gu(16).toFixed(1) + "×", gu(64).toFixed(1) + "×"]];
    s.addTable(pr.map((r, i) => r.map((t, j) => ({ text: t, options: { bold: i === 0 || j === 0, fontSize: 14, color: i === 0 ? "FFFFFF" : HEX.dk1,
      fill: { color: i === 0 ? HEX.dk2 : (i % 2 ? "FFFFFF" : HEX.lt2) }, align: j === 0 ? "left" : "center", valign: "middle" } }))),
      { x: MX, y: 4.2, w: 8.2, colW: [3.2, 1.8, 1.6, 1.6], rowH: 0.55, border: { type: "solid", pt: 0.5, color: "D5DCE2" }, fontFace: THEME.bodyFontFace });
    tb(s, `Quantum kernel over MPI, serial fraction f = ${pct(f)} from the 2-rank measurement. The 16 and 64 columns are projections to be replaced by Babbage runs (Slurm script ready).`,
       { x: MX, y: 5.95, w: 8.2, h: 0.7, fontSize: 12.5, color: "52606D", italic: true });
    card(s, 9.2, 4.2, 3.55, 2.45, "serial card", C.text2);
    tb(s, "Where the serial part comes from", { x: 9.45, y: 4.35, w: 3.1, h: 0.4, fontSize: 14, bold: true, color: "F2B544" });
    tb(s, "Starting Python and loading the simulator on each rank, broadcasting data, gathering and checking the matrix on rank 0.", { x: 9.45, y: 4.8, w: 3.1, h: 1.7, fontSize: 13, color: "FFFFFF" });
  }
  s.addNotes("To judge a parallel program we use two laws. Amdahl's law fixes the problem size and adds ranks; the serial fraction caps the speedup. From our measurement the kernel's serial fraction is about four percent, which projects about ten times speedup on 16 ranks. Gustafson's law grows the problem with the ranks, which matches our real goal: more seeds, more findings, larger kernels in the same time. The 16 and 64 columns are projections; the Slurm script to measure them on the cluster is ready.");

