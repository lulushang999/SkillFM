/* The generation stage. seek(t) draws the whole scene for time t (seconds), so the same code
   drives playback, the phase buttons, reduced motion, and the frame capture for the README GIF. */
(function () {
  const { Latent, clamp } = window.SkillFM;
  const TASK = "heat some egg and put it in diningtable.";
  /* Verbatim excerpts of the t = 0 decode in Figure 5 of the paper. */
  const SKILL = {
    when_to_use: "… requiring one egg to be hot and then placed in or on a diningtable; the required ALFWorld tool is microwave. …",
    high_level_guidance: "… That macro sets the target to hot and leaves it held. Keep the same target instance, carry it to a diningtable, and move it there. …",
    low_level_guidance: "… Use only microwave, not stove, stoveburner, oven, or toaster. … The state-change macro must precede this final move …"
  };
  const LEN = [1.9, 1.5, 2.6, 3.4, 3.0], HOLD = 1.8;
  const START = LEN.map((_, i) => LEN.slice(0, i).reduce((a, b) => a + b, 0));
  const END = START[4] + LEN[4], TOTAL = END + HOLD;

  const $ = id => document.getElementById(id);
  const root = $("demo"), latent = new Latent($("stage-canvas"));
  const task = $("stage-task"), eq = $("stage-eq"), play = $("stage-play");
  const phases = [...root.querySelectorAll(".phases button")], acts = [...root.querySelectorAll(".acts li")];
  const q = $("stage-q"), prefix = $("stage-prefix");
  const heights = [34, 62, 18, 88, 47, 71, 26, 95, 53, 38, 80, 22, 66, 44, 90, 30, 58, 74];
  q.innerHTML = heights.map(() => "<i></i>").join(""); prefix.innerHTML = "<i></i>".repeat(16);
  const fields = Object.entries(SKILL).map(([k, v]) => ({ words: v.split(" "), dd: $("stage-" + k), dt: $("stage-" + k).previousElementSibling }));
  const nWords = fields.reduce((n, f) => n + f.words.length, 0);

  let now = 0, playing = false, prev = 0, touched = false;
  const part = (t, i, a, b) => clamp((t - START[i] - a * LEN[i]) / ((b - a) * LEN[i]));

  function seek(t) {
    now = t;
    const typed = Math.round(part(t, 0, 0, .55) * TASK.length);
    task.textContent = TASK.slice(0, typed); task.classList.toggle("caret", typed < TASK.length);
    const enc = part(t, 0, .5, 1);
    [...q.children].forEach((b, i) => { b.style.height = 3 + clamp(enc * 1.8 - i / heights.length * .8) * heights[i] * .5 + "px"; });
    latent.step({
      noise: part(t, 1, 0, .8), pick: part(t, 1, .7, 1),
      field: part(t, 2, 0, .22), cond: part(t, 2, .12, .38), jump: part(t, 2, .36, .74), snap: part(t, 2, .82, 1),
      link: part(t, 3, 0, .1)
    });
    eq.style.opacity = part(t, 2, .3, .45);
    const pre = part(t, 3, .04, .2) * 16;
    [...prefix.children].forEach((b, i) => b.classList.toggle("on", i < pre));
    let left = Math.round(part(t, 3, .16, 1) * nWords);
    fields.forEach(f => {
      const n = Math.min(left, f.words.length); left -= n;
      f.dd.textContent = f.words.slice(0, n).join(" "); f.dt.style.opacity = f.dd.style.opacity = n ? 1 : 0;
    });
    const a = part(t, 4, .04, .95) * acts.length;
    acts.forEach((li, i) => li.classList.toggle("on", t >= START[4] && i < a));
    let cur = 0; START.forEach((s, i) => { if (t >= s) cur = i; });
    phases.forEach((b, i) => {
      b.style.setProperty("--p", clamp((t - START[i]) / LEN[i]));
      i === cur ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current");
    });
  }
  function frame(ts) {
    if (!playing) return;
    if (prev) { let t = now + Math.min(.1, (ts - prev) / 1000); if (t >= TOTAL) t = 0; seek(t); }
    prev = ts; requestAnimationFrame(frame);
  }
  function set(on) { if (on === playing) return; playing = on; prev = 0; play.textContent = on ? "Pause" : "Play"; if (on) requestAnimationFrame(frame); }
  play.addEventListener("click", () => { touched = true; if (!playing && now >= END) seek(0); set(!playing); });
  phases.forEach((b, i) => b.addEventListener("click", () => { touched = true; seek(START[i] + .001); set(true); }));

  const still = matchMedia("(prefers-reduced-motion: reduce)").matches || /[?&]still/.test(location.search);
  seek(still ? END : 0);
  if (!still) new IntersectionObserver(es => { if (!touched || playing) set(es[0].isIntersecting); }, { threshold: .25 }).observe(root.querySelector(".board"));
  document.fonts.ready.then(() => seek(now));
  window.SkillFM.stage = { seek, set, TOTAL, END, START };
})();
