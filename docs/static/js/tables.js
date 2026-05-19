const rows = [
  {
    group: "Proprietary Models",
    model: "GPT-5.2",
    renderError: 1.65,
    renderErrorLabel: "1.65%",
    ar1: 10,
    ar5: 26,
    ew: 0.039,
    ec: 0.254,
    vi: 1.322,
    gpt5mini: 4.454,
    gpt52: 4.154,
    human: 3.076,
    category: "proprietary"
  },
  {
    group: "Proprietary Models",
    model: "Claude-Sonnet-4.5",
    renderError: 0.00,
    renderErrorLabel: "0.00%",
    ar1: 14,
    ar5: 32,
    ew: 0.034,
    ec: 0.097,
    vi: 1.319,
    gpt5mini: 4.538,
    gpt52: 4.121,
    human: 3.442,
    category: "proprietary"
  },
  {
    group: "Base Model",
    model: "Base Model (GLM-4.7-Flash)",
    renderError: 0.78,
    renderErrorLabel: "0.78%",
    ar1: 24,
    ar5: 36,
    ew: 0.059,
    ec: 0.126,
    vi: 1.545,
    gpt5mini: 4.654,
    gpt52: 3.988,
    human: 3.314,
    category: "base"
  },
  {
    group: "Agentic Reflection",
    model: "Base Model + DeepPresenter (heavy reflection)",
    renderError: 1.74,
    renderErrorLabel: "1.74%",
    ar1: 27,
    ar5: 41,
    ew: 0.070,
    ec: 0.212,
    vi: 2.170,
    gpt5mini: 4.396,
    gpt52: 3.875,
    human: 3.107,
    category: "agent"
  },
  {
    group: "RL with Model-Based Reward",
    model: "Base Model + Static GPT-5-nano Reward",
    renderError: 1.07,
    renderErrorLabel: "1.07%",
    ar1: 39,
    ar5: 55,
    ew: 0.084,
    ec: 0.146,
    vi: 1.921,
    gpt5mini: 4.117,
    gpt52: 3.920,
    human: null,
    category: "model-reward"
  },
  {
    group: "RL with Model-Based Reward",
    model: "Base Model + Static GPT-5-mini Reward",
    renderError: 0.87,
    renderErrorLabel: "0.87%",
    ar1: 51,
    ar5: 64,
    ew: 0.053,
    ec: 0.161,
    vi: 1.754,
    gpt5mini: 4.638,
    gpt52: 4.018,
    human: 3.308,
    category: "model-reward"
  },
  {
    group: "RL with Model-Based Reward",
    model: "Base Model + Visual GPT-5-nano Reward",
    renderError: 0.00,
    renderErrorLabel: "0.00%",
    ar1: 25,
    ar5: 37,
    ew: 0.100,
    ec: 0.167,
    vi: 1.914,
    gpt5mini: 4.234,
    gpt52: 3.932,
    human: null,
    category: "model-reward"
  },
  {
    group: "RL with Model-Based Reward",
    model: "Base Model + Visual GPT-5-mini Reward",
    renderError: 0.00,
    renderErrorLabel: "0.00%",
    ar1: 28,
    ar5: 45,
    ew: 0.049,
    ec: 0.106,
    vi: 1.472,
    gpt5mini: 4.754,
    gpt52: 4.033,
    human: 3.354,
    category: "model-reward"
  },
  {
    group: "RL with Verifiable Rewards (Ours)",
    model: "Base Model + Verifiable Rewards",
    renderError: 0.00,
    renderErrorLabel: "0.00%",
    ar1: 64,
    ar5: 75,
    ew: 0.032,
    ec: 0.087,
    vi: 1.071,
    gpt5mini: 4.729,
    gpt52: 4.042,
    human: 3.435,
    category: "verifiable"
  },
  {
    group: "RL with Verifiable Rewards (Ours)",
    model: "Base Model + Verifiable Rewards w/ GDPO",
    renderError: 0.00,
    renderErrorLabel: "0.00%",
    ar1: 76,
    ar5: 85,
    ew: 0.033,
    ec: 0.072,
    vi: 1.111,
    gpt5mini: 4.771,
    gpt52: 4.058,
    human: 3.561,
    highlight: true,
    category: "verifiable"
  }
];

const sortState = { key: "human", direction: "desc" };
const lowerIsBetter = new Set(["renderError", "ew", "ec", "vi"]);

function formatMetric(value, digits = 3) {
  if (value === null || value === undefined) return "-";
  return Number(value).toFixed(digits);
}

function valueFor(row, key) {
  const value = row[key];
  if (value === null || value === undefined) return null;
  return value;
}

function compareRows(a, b) {
  const { key, direction } = sortState;
  const av = valueFor(a, key);
  const bv = valueFor(b, key);

  if (av === null && bv === null) return 0;
  if (av === null) return 1;
  if (bv === null) return -1;

  if (typeof av === "string" || typeof bv === "string") {
    return direction === "asc"
      ? String(av).localeCompare(String(bv))
      : String(bv).localeCompare(String(av));
  }

  return direction === "asc" ? av - bv : bv - av;
}

function renderTable() {
  const tbody = document.querySelector("#leaderboard-table tbody");
  if (!tbody) return;

  tbody.innerHTML = "";

  [...rows].sort(compareRows).forEach((row) => {
    const tr = document.createElement("tr");
    tr.classList.add(`row-${row.category}`);
    if (row.highlight) tr.classList.add("highlight");

    const cells = [
      { value: row.group, className: "group-cell" },
      { value: row.model, className: "model-cell" },
      { value: row.renderErrorLabel, className: "numeric" },
      { value: `${row.ar1}%`, className: "numeric" },
      { value: `${row.ar5}%`, className: "numeric" },
      { value: formatMetric(row.ew), className: "numeric" },
      { value: formatMetric(row.ec), className: "numeric" },
      { value: formatMetric(row.vi), className: "numeric" },
      { value: formatMetric(row.gpt5mini), className: "numeric" },
      { value: formatMetric(row.gpt52), className: "numeric" },
      { value: formatMetric(row.human), className: "numeric" }
    ];

    cells.forEach(({ value, className }) => {
      const td = document.createElement("td");
      td.textContent = value;
      if (className) td.className = className;
      tr.appendChild(td);
    });

    tbody.appendChild(tr);
  });
}

function setupSorting() {
  document.querySelectorAll("#leaderboard-table th[data-key]").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.key;
      if (sortState.key === key) {
        sortState.direction = sortState.direction === "asc" ? "desc" : "asc";
      } else {
        sortState.key = key;
        sortState.direction = lowerIsBetter.has(key) ? "asc" : "desc";
      }

      document.querySelectorAll("#leaderboard-table th").forEach((header) => {
        header.classList.remove("sorted", "asc", "desc");
        header.removeAttribute("aria-sort");
      });

      th.classList.add("sorted", sortState.direction);
      th.setAttribute("aria-sort", sortState.direction === "asc" ? "ascending" : "descending");
      renderTable();
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  renderTable();
  setupSorting();
});
