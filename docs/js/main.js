// The page is static; this only loads metadata produced by the Python refit.
fetch("./data/model-summary.json")
  .then((response) => { if (!response.ok) throw new Error("Model summary unavailable"); return response.json(); })
  .then((summary) => { document.documentElement.dataset.rocAuc = Number(summary.roc_auc).toFixed(3); })
  .catch(() => { document.documentElement.dataset.rocAuc = "unavailable"; });
