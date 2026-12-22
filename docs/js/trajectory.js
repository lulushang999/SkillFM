/* Decoded skill along a flow trajectory: verbatim excerpts, verdicts and error marks from
   Figure 5 of the paper. [-text-] marks a procedural error, [+text+] a recovered constraint. */
(function () {
  const { Latent, ease, lerp } = window.SkillFM;
  const STEPS = [
    { t: 1.0, ok: false, verdict: "Repeated output, wrong heating recipe",
      w: "When the egg is cold and needs to be heated, use this skill.",
      h: "Heat the egg using a [-stove or microwave-] until it reaches the desired temperature …",
      l: "Locate the egg, place it on the [-stove or microwave-], set the heat level, wait for heating to complete …" },
    { t: 0.8, ok: true, verdict: "Valid structure, wrong tool",
      w: "When the egg is cold and the [-stove-] is off, heat the egg on the [-stove-].",
      h: "Heat the egg on the [-stove-] until it is hot, then place it on the dining table.",
      l: "Pick up the egg, go to the [-stove-], place the egg on the [-stove-], [-wait until the egg is hot-] …" },
    { t: 0.6, ok: true, verdict: "Correct tool, incomplete procedure",
      w: "Use when a heatable egg is visible and a diningtable receptacle is visible …",
      h: "Find an egg, heat it with the [+microwave+], then carry it to the diningtable. …",
      l: "Go to microwave. When the microwave is not in use, open it. … [-Wait for the egg to be heated.-] …" },
    { t: 0.4, ok: true, verdict: "Heat action, premature completion",
      w: "… requiring one egg to be hot and then placed in or on a diningtable; the required ALFWorld tool is microwave. …",
      h: "… That macro moves the egg into the hot state and [-automatically satisfies the goal’s placement requirement-]. [-No further movement or transformation is needed.-] …",
      l: "… STEP 4: ‘heat egg with microwave’ … follow it exactly as written and stop after step 4’s successful macro. …" },
    { t: 0.2, ok: true, verdict: "Heating and placement separated",
      w: "… requiring one egg to be hot and then placed in or on a diningtable; the required ALFWorld tool is microwave. …",
      h: "… That macro sets the target to hot and [+leaves it held+]. Keep the same target instance, carry it to a diningtable, and [+move it there+]. …",
      l: "… STEP 4: ‘[+heat egg 1 with microwave 1+]’ STEP 5: ‘go to diningtable 1’ STEP 6: ‘[+move egg 1 to diningtable 1+]’ …" },
    { t: 0.0, ok: true, verdict: "Required protocol retained",
      w: "… requiring one egg to be hot and then placed in or on a diningtable; the required ALFWorld tool is microwave. …",
      h: "… That macro sets the target to hot and [+leaves it held+]. Keep the same target instance, carry it to a diningtable, and [+move it there+]. …",
      l: "… Use only microwave, not stove, stoveburner, oven, or toaster. … [+The state-change macro must precede this final move+] even when the tool and destination have the same class. …" }
  ];
  const $ = id => document.getElementById(id);
  const mark = s => s.replace(/\[-(.+?)-\]/g, '<mark class="bad">$1</mark>').replace(/\[\+(.+?)\+\]/g, '<mark class="good">$1</mark>');
  const latent = new Latent($("traj-canvas")), slider = $("traj-t"), play = $("traj-play"), ticks = $("traj-ticks");
  const stops = STEPS.map(s => s.t);
  ticks.innerHTML = stops.map(t => `<button type="button" aria-label="t equals ${t.toFixed(1)}">${t.toFixed(1)}</button>`).join("");
  let shown = -1, raf = 0, pos = 1;

  function card(i) {
    if (i === shown) return; shown = i; const s = STEPS[i];
    $("traj-verdict").innerHTML = `${s.verdict}<small>Decoded at t = ${s.t.toFixed(1)}, ${s.ok ? "valid format" : "invalid format, output repeats and is cut off"}</small>`;
    $("traj-w").innerHTML = mark(s.w); $("traj-h").innerHTML = mark(s.h); $("traj-l").innerHTML = mark(s.l);
    [...ticks.children].forEach((b, k) => b.setAttribute("aria-pressed", k === i));
    slider.setAttribute("aria-valuetext", `t = ${s.t.toFixed(1)}. ${s.verdict}`);
  }
  function at(t) { pos = t; latent.path(t, stops); slider.value = 1 - t; card(Math.min(5, Math.floor((1 - t) * 5 + 1e-6))); }
  function go(to, ms, then) {
    cancelAnimationFrame(raf); const from = pos, t0 = performance.now();
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { at(to); then && setTimeout(then, 0); return; }
    (function f(n) { const k = Math.min(1, (n - t0) / ms); at(k === 1 ? to : lerp(from, to, ease(Math.max(0, k)))); k < 1 ? raf = requestAnimationFrame(f) : then && then(); })(t0);
  }
  let timer = 0; const stop = () => { clearTimeout(timer); timer = 0; cancelAnimationFrame(raf); play.textContent = "Play"; };
  function run() {
    play.textContent = "Pause"; if (pos < .001) at(1);
    const next = () => { const i = Math.min(5, shown + 1); if (pos < .001) return stop(); timer = setTimeout(() => go(stops[i], 700, next), 2300); };
    next();
  }
  play.addEventListener("click", () => timer ? stop() : run());
  [...ticks.children].forEach((b, i) => b.addEventListener("click", () => { stop(); go(stops[i], 500); }));
  slider.addEventListener("input", () => { stop(); at(1 - slider.value); });
  slider.addEventListener("change", () => go(stops[Math.round((1 - pos) * 5)], 200));
  at(1); document.fonts.ready.then(() => at(pos));
  window.SkillFM.traj = { at };
})();
