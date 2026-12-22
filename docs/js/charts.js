/* Result charts and tables. Every number is copied from the paper (arXiv 2609.39382 v1);
   the table it comes from is named beside it. */
(function () {
  const $ = id => document.getElementById(id);

  /* Table 1. [Pick, Look, Clean, Heat, Cool, Pick2, SR, Step] */
  const ALF = {
    seen: [["SkillFM", 97.1, 69.2, 85.2, 62.5, 68.0, 91.7, 82.1, 16.6], ["LatentSkill", 97.1, 92.3, 63.0, 43.8, 64.0, 75.0, 74.3, 28.4], ["SkillOS", 85.7, 56.4, 54.3, 43.8, 46.7, 62.5, 61.2, 18.9], ["SHINE", 88.6, 69.2, 59.3, 6.25, 36.0, 70.8, 59.3, 29.8], ["Full SFT", 82.9, 38.5, 70.4, 43.8, 24.0, 37.5, 53.6, 36.0], ["In-context skill", 85.7, 69.2, 70.4, 31.3, 12.0, 33.3, 52.9, 30.8], ["Vanilla", 82.9, 46.2, 18.5, 37.5, 32.0, 29.2, 43.6, 35.0]],
    unseen: [["SkillFM", 83.3, 88.9, 77.4, 87.0, 85.7, 88.2, 84.3, 15.8], ["LatentSkill", 91.7, 66.7, 64.5, 43.5, 81.0, 70.6, 69.4, 31.4], ["SHINE", 75.0, 72.2, 71.0, 43.5, 38.1, 64.7, 61.2, 32.1], ["In-context skill", 70.8, 61.1, 74.2, 43.5, 47.6, 23.5, 56.0, 29.7], ["Full SFT", 54.2, 50.0, 58.1, 43.5, 61.9, 35.3, 51.5, 37.2], ["Vanilla", 54.2, 55.6, 41.9, 47.8, 57.1, 23.5, 47.0, 34.9]]
  };
  /* Table 2. [NQ, TriviaQA, PopQA, HotpotQA, 2Wiki, MuSiQue, Bamboogle, micro average] */
  const QA = [["SkillFM", 38.8, 62.0, 41.4, 38.4, 43.2, 11.0, 44.8, 39.36], ["LatentSkill", 36.2, 57.6, 41.0, 39.6, 32.0, 9.8, 25.6, 35.62], ["RAG", 39.0, 64.0, 45.0, 32.4, 21.2, 6.8, 27.2, 34.43], ["Full SFT", 35.4, 58.0, 39.8, 38.4, 25.8, 10.2, 24.8, 34.21], ["SHINE", 34.6, 57.4, 35.6, 36.2, 29.4, 12.4, 30.4, 34.11], ["Shared LoRA", 35.4, 55.0, 40.6, 38.0, 27.2, 9.2, 22.4, 33.76], ["Per-skill LoRA", 32.8, 56.6, 39.0, 37.6, 24.0, 10.4, 16.8, 32.74], ["In-context skill", 27.2, 56.4, 33.0, 30.2, 39.8, 7.6, 38.4, 32.61], ["Few-shot", 34.6, 57.6, 39.4, 30.0, 25.8, 6.0, 17.6, 31.65], ["R1-Instruct", 27.0, 55.0, 31.6, 26.6, 33.6, 5.8, 34.4, 30.11], ["Vanilla", 25.2, 50.6, 35.2, 26.2, 26.8, 4.2, 28.8, 28.06], ["Text-to-LoRA", 32.8, 43.2, 25.2, 30.2, 30.4, 8.0, 12.8, 27.68], ["CoT", 19.2, 50.8, 20.0, 22.4, 26.2, 5.0, 37.6, 24.48]];
  /* Table 12. [SR, score] */
  const SHOP = [["Reflexion", 28.80, 58.10], ["SkillFM", 20.00, 55.35], ["ReAct", 19.50, 46.20], ["EvolveR", 17.60, 42.50], ["ExpeL", 11.20, 30.90], ["MemRL", 9.20, 29.50], ["SimpleMem", 8.59, 33.20], ["MemP", 6.40, 25.30], ["Mem0", 2.00, 23.90]];
  /* Figure 3. [without skill, with skill, difference in points] */
  const ACTORS = [["Mistral Small 4", 42.70, 86.13, 43.43], ["GPT-4o", 43.43, 83.21, 39.78], ["Llama-3.3-70B", 22.26, 56.93, 34.67], ["GPT-5.6-luna", 68.61, 90.15, 21.53]];
  /* Table 8. [embedding retrieval, SkillFM, difference in points] */
  const NOISE = [["ALFWorld unseen", 30.60, 77.61, 47.01], ["ALFWorld seen", 38.57, 74.29, 35.71], ["Multi-hop QA", 27.45, 31.82, 4.37], ["Single-hop QA", 42.20, 45.73, 3.53], ["WebShop", 15.20, 18.40, 3.20]];

  const ours = n => n === "SkillFM" ? ' class="ours"' : "";
  function bars(el, rows, max, digits) {
    if (el.children.length !== rows.length * 2) el.innerHTML = rows.map(() => "<dt></dt><dd><i style='width:0'></i><b></b></dd>").join("");
    rows.forEach(([name, v], i) => {
      const dt = el.children[2 * i], dd = el.children[2 * i + 1];
      dt.textContent = name; dt.className = dd.className = name === "SkillFM" ? "ours" : "";
      dd.firstChild.style.width = `calc((100% - 52px) * ${v / max})`; dd.lastChild.textContent = v.toFixed(digits);
    });
  }
  let metric = "sr";
  function alf() {
    const col = metric === "sr" ? 7 : 8, max = metric === "sr" ? 100 : 40;
    for (const k of ["seen", "unseen"]) {
      const rows = ALF[k].map(r => [r[0], r[col]]).sort((a, b) => metric === "sr" ? b[1] - a[1] : a[1] - b[1]);
      bars($("alf-" + k), rows, max, 1);
    }
    document.querySelectorAll("#alf-metric button").forEach(b => b.setAttribute("aria-pressed", b.dataset.m === metric));
  }
  document.querySelectorAll("#alf-metric button").forEach(b => b.addEventListener("click", () => { metric = b.dataset.m; alf(); }));

  /* Wide: name, dumbbell and difference share a row. Narrow: name and difference sit above the line. */
  function dumbbell(svg, rows) {
    const draw = () => {
      const w = svg.parentElement.clientWidth, tight = w < 440, L = tight ? 46 : 132, R = tight ? 52 : 112, row = tight ? 52 : 36;
      const h = rows.length * row + 26, x = v => L + v / 100 * (w - L - R);
      svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.setAttribute("height", h);
      let s = [0, 50, 100].map(v => `<line x1="${x(v)}" x2="${x(v)}" y1="4" y2="${h - 24}" stroke="#E6E9F0"/><text class="m" x="${x(v)}" y="${h - 6}" text-anchor="middle">${v}${v === 100 ? "%" : ""}</text>`).join("");
      rows.forEach(([n, a, b, d], i) => {
        const y = (tight ? 34 : 20) + i * row, ty = tight ? y - 18 : y + 5;
        s += `<text x="0" y="${ty}">${n}</text><line x1="${x(a)}" x2="${x(b)}" y1="${y}" y2="${y}" stroke="#CFC7EE" stroke-width="4"/>
          <circle cx="${x(a)}" cy="${y}" r="6" fill="#fff" stroke="#7B849A" stroke-width="2"/><circle cx="${x(b)}" cy="${y}" r="6.5" fill="#5B43B8" stroke="#fff" stroke-width="1.5"/>
          <text class="m" x="${x(a) - 11}" y="${y + 5}" text-anchor="end">${a.toFixed(2)}</text><text x="${x(b) + 11}" y="${y + 5}" class="g">${b.toFixed(2)}</text>
          <text x="${w}" y="${ty}" text-anchor="end">+${d.toFixed(2)}</text>`;
      });
      svg.innerHTML = s;
    };
    new ResizeObserver(draw).observe(svg.parentElement); draw();
  }

  const cell = v => `<td>${v}</td>`;
  function fill() {
    $("t-alf").innerHTML = ["seen", "unseen"].map(k => `<tr class="split"><td colspan="9">${k === "seen" ? "Seen split, 140 tasks" : "Unseen split, 134 tasks"}</td></tr>` + ALF[k].map(r => `<tr${ours(r[0])}>${r.map((v, i) => cell(i && v !== 6.25 ? v.toFixed(1) : v)).join("")}</tr>`).join("")).join("");
    $("t-qa").innerHTML = QA.map(r => `<tr${ours(r[0])}>${r.map((v, i) => cell(i === 8 ? v.toFixed(2) : i ? v.toFixed(1) : v)).join("")}</tr>`).join("");
    $("t-shop").innerHTML = SHOP.map(r => `<tr${ours(r[0])}>${r.map((v, i) => cell(i ? v.toFixed(2) : v)).join("")}</tr>`).join("");
  }
  alf(); bars($("qa-bars"), QA.map(r => [r[0], r[8]]), 45, 2); dumbbell($("actors"), ACTORS); dumbbell($("noise"), NOISE); fill();
})();
