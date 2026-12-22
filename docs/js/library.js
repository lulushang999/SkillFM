/* Browser for a sample of the released training skills (docs/data/skills.json). */
(function () {
  const $ = id => document.getElementById(id), list = $("lib-list"), tabs = [...document.querySelectorAll("#lib-tabs button")];
  const TYPE = { pick_and_place_simple: "Pick and place", pick_two_obj_and_place: "Pick two and place", pick_clean_then_place_in_recep: "Clean, then place", pick_heat_then_place_in_recep: "Heat, then place", pick_cool_then_place_in_recep: "Cool, then place", look_at_obj_in_light: "Look at in light", direct_retrieval: "Search and answer" };
  let data = null, domain = "alfworld";
  const el = (tag, text, cls) => { const n = document.createElement(tag); if (text != null) n.textContent = text; if (cls) n.className = cls; return n; };
  function show(i) {
    const s = data[domain][i], card = $("lib-card"), dl = el("dl", null, "fields");
    [...list.children].forEach((li, k) => li.firstChild.setAttribute("aria-pressed", k === i));
    for (const k of ["when_to_use", "high_level_guidance", "low_level_guidance"]) dl.append(el("dt", k), el("dd", s.skill[k]));
    card.replaceChildren(el("p", s.goal, "goal"), el("p", `${TYPE[s.type] || s.type.replace(/_/g, " ").replace(/^./, c => c.toUpperCase())}, ${s.id}`, "meta"), dl); card.scrollTop = 0;
  }
  function open(d) {
    domain = d; tabs.forEach(b => b.setAttribute("aria-pressed", b.dataset.d === d));
    list.replaceChildren(...data[d].map((s, i) => { const li = el("li"), b = el("button", s.goal); b.type = "button"; b.onclick = () => show(i); li.append(b); return li; }));
    list.scrollTop = 0; show(0);
  }
  tabs.forEach(b => b.addEventListener("click", () => data && open(b.dataset.d)));
  fetch("data/skills.json").then(r => r.json()).then(d => { data = d; open(domain); })
    .catch(() => { $("lib-card").textContent = "The sample could not be loaded. The full files are in data/skills on GitHub."; });

  $("copy").addEventListener("click", e => {
    navigator.clipboard.writeText($("bibtex").textContent).then(() => { e.target.textContent = "Copied"; setTimeout(() => e.target.textContent = "Copy", 1600); })
      .catch(() => { const r = document.createRange(); r.selectNodeContents($("bibtex")); getSelection().removeAllRanges(); getSelection().addRange(r); });
  });
})();
