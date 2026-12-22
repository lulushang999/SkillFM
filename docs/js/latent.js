/* Schematic of the latent space, shared by the stage and the trajectory explorer.
   Left: Gaussian noise at t = 1. Right: skill codes on the unit sphere at t = 0, grouped by
   ALFWorld task type. Positions are illustrative, drawn from a fixed seed; they are not a
   projection of real 2,560-dimensional codes. */
(function () {
  const W = 460, H = 326;
  const BALL = { x: 299, y: 166, r: 97 };
  const CLOUD = { x: 82, y: 186, s: 27 };
  const TYPES = [["Pick", -146], ["Pick two", -97], ["Heat", -47], ["Clean", 3], ["Cool", 49], ["Look", 97]];
  const HEAT = 2;
  const INK = "#16203A", MUTED = "#5A6377", VIOLET = "#5B43B8", SOFT = "#A598DE", TEAL = "#14786A";
  const rad = d => d * Math.PI / 180;
  const clamp = x => Math.max(0, Math.min(1, x));
  const lerp = (a, b, k) => a + (b - a) * k;
  const ease = k => k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;

  let seed = 20270401;
  const rnd = () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  const onRim = (deg, r = 1) => ({ x: BALL.x + BALL.r * r * Math.cos(rad(deg)), y: BALL.y + BALL.r * r * Math.sin(rad(deg)) });

  const cloud = Array.from({ length: 190 }, () => {
    const gx = gauss(), gy = gauss();
    return { x: CLOUD.x + gx * CLOUD.s, y: CLOUD.y + gy * CLOUD.s, fx: CLOUD.x + gx * 70, fy: CLOUD.y + gy * 70, r: 1.3 + rnd() * .9 };
  }).filter(p => p.x > 12 && p.x < 168 && p.y > 96 && p.y < 272);
  const codes = TYPES.map(([, a]) => Array.from({ length: 13 }, () => onRim(a + gauss() * 7)));
  const lines = [];
  TYPES.forEach(([, a], k) => {
    for (let i = 0; i < 8; i++) {
      const p = cloud[Math.floor(rnd() * cloud.length)], q = onRim(a + gauss() * 6);
      lines.push({ k, p, q, c1: { x: p.x + 92, y: p.y + (p.y - CLOUD.y) * .5 }, c2: { x: q.x - 74, y: lerp(q.y, p.y, .22) } });
    }
  });

  const y1 = { x: 66, y: 204 }, y0 = onRim(-47, .8), zHat = onRim(-47);
  const bend = { c1: { x: 150, y: 262 }, c2: { x: 262, y: 176 } };
  const bez = (a, b, c, d, k) => {
    const m = 1 - k;
    return { x: m * m * m * a.x + 3 * m * m * k * b.x + 3 * m * k * k * c.x + k * k * k * d.x,
             y: m * m * m * a.y + 3 * m * m * k * b.y + 3 * m * k * k * c.y + k * k * k * d.y };
  };

  class Latent {
    constructor(canvas) {
      this.cv = canvas; this.g = canvas.getContext("2d"); this.last = null;
      new ResizeObserver(() => { this.fit(); if (this.last) this.last(); }).observe(canvas.parentElement);
      this.fit();
    }
    fit() {
      const b = this.cv.parentElement.getBoundingClientRect(), d = Math.min(3, window.devicePixelRatio || 1);
      if (!b.width) return;
      this.cv.width = Math.round(b.width * d); this.cv.height = Math.round(b.height * d);
      const s = Math.min(b.width / W, b.height / H);
      this.s = s; this.m = [d * s, 0, 0, d * s, d * (b.width - W * s) / 2, d * (b.height - H * s) / 2];
      this.right = W + (b.width - W * s) / 2 / s;
    }
    begin() {
      const g = this.g;
      g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, this.cv.width, this.cv.height);
      if (this.m) g.setTransform(...this.m);
    }
    text(s, x, y, { color = MUTED, size = 13, weight = 500, align = "center", alpha = 1, style = "" } = {}) {
      const g = this.g; g.globalAlpha = alpha; g.fillStyle = color; g.textAlign = align;
      g.font = `${style} ${weight} ${Math.max(size, 12.5 / this.s)}px "Schibsted Grotesk", sans-serif`;
      g.fillText(s, x, y); g.globalAlpha = 1;
    }
    dot(p, r, color, alpha = 1) { const g = this.g; g.globalAlpha = alpha; g.fillStyle = color; g.beginPath(); g.arc(p.x, p.y, r, 0, 7); g.fill(); g.globalAlpha = 1; }
    ring(p, r, color, w = 1.6) { const g = this.g; g.strokeStyle = color; g.lineWidth = w; g.beginPath(); g.arc(p.x, p.y, r, 0, 7); g.stroke(); }
    ball(cond) {
      const g = this.g;
      g.fillStyle = "#FFFFFF"; g.beginPath(); g.arc(BALL.x, BALL.y, BALL.r, 0, 7); g.fill();
      g.strokeStyle = "#D9D3F1"; g.lineWidth = 1;
      for (const k of [.36, .78]) {
        g.beginPath(); g.ellipse(BALL.x, BALL.y, BALL.r, BALL.r * k, 0, 0, 7); g.stroke();
        g.beginPath(); g.ellipse(BALL.x, BALL.y, BALL.r * k, BALL.r, 0, 0, 7); g.stroke();
      }
      this.ring(BALL, BALL.r, "#BDB3E6", 1.4);
      codes.forEach((set, k) => {
        const hot = k === HEAT, a = hot ? 1 : lerp(1, .38, cond);
        set.forEach(p => this.dot(p, hot ? lerp(2.5, 3, cond) : 2.5, hot && cond > .02 ? VIOLET : SOFT, a));
        const L = onRim(TYPES[k][1], 1.17), c = Math.cos(rad(TYPES[k][1]));
        this.text(TYPES[k][0], L.x, L.y + 4, { align: c > .3 ? "left" : c < -.3 ? "right" : "center", color: hot && cond > .5 ? VIOLET : MUTED, weight: hot && cond > .5 ? 700 : 500, alpha: hot ? 1 : lerp(1, .6, cond) });
      });
    }
    noise(k) {
      cloud.forEach((p, i) => {
        const a = clamp(k * 1.7 - i / cloud.length * .7); if (!a) return;
        const e = 1 - Math.pow(1 - a, 3);
        this.dot({ x: lerp(p.fx, p.x, e), y: lerp(p.fy, p.y, e) }, p.r, "#7B849A", .62 * a);
      });
    }
    field(k, cond) {
      const g = this.g; if (k <= 0) return;
      lines.forEach(l => {
        const hot = l.k === HEAT;
        g.globalAlpha = k * (hot ? lerp(.3, .55, cond) : lerp(.3, .1, cond)); g.strokeStyle = hot ? VIOLET : SOFT; g.lineWidth = 1;
        g.beginPath(); g.moveTo(l.p.x, l.p.y); g.bezierCurveTo(l.c1.x, l.c1.y, l.c2.x, l.c2.y, l.q.x, l.q.y); g.stroke();
      });
      g.globalAlpha = 1;
    }
    curve(from, to, k, dash, color, width, alpha = 1) {
      const g = this.g; g.globalAlpha = alpha; g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.beginPath();
      for (let i = 0; i <= 60; i++) { const p = bez(from, bend.c1, bend.c2, to, k * i / 60); i ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y); }
      g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
    }
    arrow(a, b, color, width) {
      const g = this.g, L = Math.hypot(b.x - a.x, b.y - a.y); if (L < 6) return;
      const ux = (b.x - a.x) / L, uy = (b.y - a.y) / L, h = Math.min(11, L * .6);
      g.strokeStyle = g.fillStyle = color; g.lineWidth = width; g.lineCap = "round";
      g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x - ux * h, b.y - uy * h); g.stroke();
      g.beginPath(); g.moveTo(b.x, b.y); g.lineTo(b.x - ux * h - uy * 5, b.y - uy * h + ux * 5); g.lineTo(b.x - ux * h + uy * 5, b.y - uy * h - ux * 5); g.fill();
    }
    /* One-step generation. Every field of s is a progress value in [0, 1]. */
    step(s) {
      this.last = () => this.step(s); this.begin();
      this.ball(s.cond); this.field(s.field, s.cond); this.noise(s.noise);
      this.text("Gaussian noise", CLOUD.x, 290, { alpha: clamp(s.noise * 2) });
      this.text("t = 1", CLOUD.x, 308, { alpha: clamp(s.noise * 2) });
      this.text("Skill codes, t = 0", BALL.x, 310);
      if (s.pick > 0) {
        if (s.jump > 0) this.curve(y1, y0, 1, [3, 5], VIOLET, 1.4, .55 * clamp(s.jump * 3));
        const tip = { x: lerp(y1.x, y0.x, ease(s.jump)), y: lerp(y1.y, y0.y, ease(s.jump)) };
        if (s.jump > 0) this.arrow(y1, tip, VIOLET, 3);
        this.dot(y1, 5 * s.pick, INK); this.ring(y1, 5 + 5 * s.pick, INK, 1.4);
        if (s.snap > 0) {
          const e = ease(s.snap), z = { x: lerp(y0.x, zHat.x, e), y: lerp(y0.y, zHat.y, e) };
          if (s.link > 0) { const g = this.g; g.strokeStyle = TEAL; g.lineWidth = 2; g.beginPath(); g.moveTo(zHat.x, zHat.y); g.lineTo(lerp(zHat.x, this.right, s.link), zHat.y); g.stroke(); }
          this.dot(z, 9, "#FFFFFF"); this.dot(z, 6.5, TEAL);
        }
      }
    }
    /* Multi-step diagnostic path; t runs from 1 (noise) to 0 (skill code). */
    path(t, stops) {
      this.last = () => this.path(t, stops); this.begin();
      this.ball(1); this.field(1, 1); this.noise(1);
      this.text("Gaussian noise, t = 1", CLOUD.x + 10, 294); this.text("Skill codes, t = 0", BALL.x, 310);
      this.curve(y1, zHat, 1, [3, 5], VIOLET, 1.6, .6); this.curve(y1, zHat, 1 - t, [], VIOLET, 3);
      stops.forEach(v => { const p = bez(y1, bend.c1, bend.c2, zHat, 1 - v); this.dot(p, 5, "#FFFFFF"); this.ring(p, 4.2, VIOLET, 1.6); if (v >= t - 1e-6) this.dot(p, 4.2, VIOLET); });
      const p = bez(y1, bend.c1, bend.c2, zHat, 1 - t); this.dot(p, 11, "#FFFFFF"); this.dot(p, 8, t < .001 ? TEAL : INK);
    }
  }
  window.SkillFM = { Latent, clamp, lerp, ease };
})();
