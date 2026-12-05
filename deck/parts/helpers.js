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
