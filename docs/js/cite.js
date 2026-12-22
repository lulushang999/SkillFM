/* Copy button for the BibTeX entry. */
(function () {
  const $ = id => document.getElementById(id);
  $("copy").addEventListener("click", e => {
    navigator.clipboard.writeText($("bibtex").textContent).then(() => { e.target.textContent = "Copied"; setTimeout(() => e.target.textContent = "Copy", 1600); })
      .catch(() => { const r = document.createRange(); r.selectNodeContents($("bibtex")); getSelection().removeAllRanges(); getSelection().addRange(r); });
  });
})();
