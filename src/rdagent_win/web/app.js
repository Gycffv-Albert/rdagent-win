const state = {
  runs: [],
  currentRun: null,
  runData: null,
  factorSeries: null,
  pollTimer: null,
  activeJobId: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function fmt(value, digits = 4) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "NA";
  return number.toFixed(digits);
}

function fmtDateTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("zh-CN", { hour12: false });
}

function showToast(message, success = false) {
  const toast = $("toast");
  toast.textContent = message;
  toast.className = `toast ${success ? "success" : ""}`;
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => toast.classList.add("hidden"), 4500);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed: ${response.status}`);
  return data;
}

function renderRuns() {
  const container = $("runList");
  if (!state.runs.length) {
    container.innerHTML = '<div class="empty-state" style="min-height:100px">暂无运行记录</div>';
    return;
  }
  container.innerHTML = state.runs
    .map((run) => {
      const active = run.id === state.currentRun ? "active" : "";
      return `
        <button class="run-item ${active}" data-run-id="${escapeHtml(run.id)}" type="button">
          <strong>${escapeHtml(run.id)}</strong>
          <span>${run.count} 个候选 · ${run.accepted} 个通过</span>
          <span>最佳 ${escapeHtml(run.best_name)} · 得分 ${fmt(run.best_score, 3)}</span>
          <span>${escapeHtml(fmtDateTime(run.modified))}</span>
        </button>`;
    })
    .join("");
  container.querySelectorAll("[data-run-id]").forEach((button) => {
    button.addEventListener("click", () => selectRun(button.dataset.runId));
  });
}

async function loadRuns(selectFirst = false) {
  try {
    const data = await api("/api/runs");
    state.runs = data.runs || [];
    renderRuns();
    if (selectFirst && !state.currentRun && state.runs.length) {
      await selectRun(state.runs[0].id);
    }
  } catch (error) {
    showToast(error.message);
  }
}

async function selectRun(runId) {
  state.currentRun = runId;
  renderRuns();
  try {
    const [runData, series] = await Promise.all([
      api(`/api/runs/${encodeURIComponent(runId)}`),
      api(`/api/runs/${encodeURIComponent(runId)}/factor`),
    ]);
    state.runData = runData;
    state.factorSeries = series;
    renderRun();
  } catch (error) {
    showToast(error.message);
  }
}

function renderRun() {
  const data = state.runData;
  if (!data) return;
  const rows = data.results || [];
  const best = rows[0] || {};
  const config = data.config || {};
  const agent = config.agent || {};
  const accepted = rows.filter((row) => String(row.accepted).toLowerCase() === "true").length;
  $("runTitle").textContent = data.id;
  $("runMeta").textContent = [
    config.start && config.end ? `${config.start} → ${config.end}` : "",
    config.instruments ? `${config.instruments} 个标的` : "",
    agent.rounds ? `${agent.rounds} 轮 × ${agent.batch_size} 候选` : "",
    config.data_source ? `数据：${config.data_source}` : "",
  ].filter(Boolean).join("  ·  ");
  renderKpis(rows, accepted, best, config);
  renderScoreBars(rows);
  renderIcChart(rows);
  renderEquityChart(state.factorSeries);
  renderTable();
  $("summaryText").textContent = data.summary || "暂无研究简报";
}

function renderKpis(rows, accepted, best, config) {
  const cards = [
    { label: "候选因子", value: rows.length, sub: `${accepted} 个通过训练/验证筛选` },
    { label: "最佳因子", value: best.name || "NA", sub: best.oriented_formula || best.formula || "" },
    { label: "最佳得分", value: fmt(best.score, 4), sub: `验证 IC ${fmt(best.valid_ic)}` },
    { label: "测试集 IC", value: fmt(best.test_ic), sub: `验证 ICIR ${fmt(best.valid_icir_ann, 2)}` },
  ];
  $("kpiGrid").innerHTML = cards
    .map(
      (card) => `
      <article class="kpi">
        <span class="kpi-label">${escapeHtml(card.label)}</span>
        <strong class="kpi-value">${escapeHtml(card.value)}</strong>
        <span class="kpi-sub" title="${escapeHtml(card.sub)}">${escapeHtml(card.sub)}</span>
      </article>`
    )
    .join("");
}

function renderScoreBars(rows) {
  const top = rows.slice(0, 10);
  const container = $("scoreBars");
  if (!top.length) {
    container.className = "bar-chart empty-state";
    container.textContent = "暂无数据";
    return;
  }
  container.className = "bar-chart";
  const maxScore = Math.max(...top.map((row) => Math.abs(Number(row.score) || 0)), 0.0001);
  container.innerHTML = top
    .map((row) => {
      const score = Number(row.score) || 0;
      const width = Math.max(4, (Math.abs(score) / maxScore) * 100);
      const color = score < 0 ? "background:linear-gradient(90deg,#ff6b7a,#ff9aa4)" : "";
      return `
        <div class="bar-row">
          <span class="bar-name" title="${escapeHtml(row.name)}">${escapeHtml(row.name)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${width}%;${color}"></div></div>
          <span class="bar-value">${fmt(score, 3)}</span>
        </div>`;
    })
    .join("");
}

function renderIcChart(rows) {
  const top = rows.slice(0, 7);
  const container = $("icChart");
  if (!top.length) {
    container.className = "ic-chart empty-state";
    container.textContent = "暂无数据";
    return;
  }
  container.className = "ic-chart";
  const maxAbs = Math.max(
    ...top.flatMap((row) => [row.train_ic, row.valid_ic, row.test_ic].map((value) => Math.abs(Number(value) || 0))),
    0.0001
  );
  container.innerHTML = top
    .map((row) => {
      const bars = [
        ["train", "训练", row.train_ic],
        ["valid", "验证", row.valid_ic],
        ["test", "测试", row.test_ic],
      ]
        .map(([klass, label, value]) => {
          const number = Number(value) || 0;
          const width = Math.max(2, (Math.abs(number) / maxAbs) * 100);
          return `
            <div class="ic-line" title="${label} IC ${fmt(number)}">
              <div class="ic-track"><div class="ic-fill ${klass}" style="width:${width}%;opacity:${number < 0 ? .45 : 1}"></div></div>
              <span class="ic-value">${fmt(number, 3)}</span>
            </div>`;
        })
        .join("");
      return `<div class="ic-row"><span class="ic-name">${escapeHtml(row.name)}</span><div class="ic-bars">${bars}</div></div>`;
    })
    .join("");
}

function renderEquityChart(series) {
  const container = $("equityChart");
  const values = series?.return_cumulative || [];
  const dates = series?.dates || [];
  if (!values.length || values.length !== dates.length) {
    container.className = "line-chart empty-state";
    container.textContent = "暂无最佳因子序列";
    $("seriesLegend").innerHTML = "";
    return;
  }
  container.className = "line-chart";
  const width = 1000;
  const height = 280;
  const padding = { left: 54, right: 18, top: 18, bottom: 34 };
  const min = Math.min(...values, 0);
  const max = Math.max(...values, 0);
  const span = Math.max(max - min, 1e-9);
  const x = (index) => padding.left + (index / Math.max(values.length - 1, 1)) * (width - padding.left - padding.right);
  const y = (value) => padding.top + ((max - value) / span) * (height - padding.top - padding.bottom);
  const path = values.map((value, index) => `${index === 0 ? "M" : "L"} ${x(index).toFixed(2)} ${y(value).toFixed(2)}`).join(" ");
  const area = `${path} L ${x(values.length - 1).toFixed(2)} ${y(0).toFixed(2)} L ${x(0).toFixed(2)} ${y(0).toFixed(2)} Z`;
  const grids = Array.from({ length: 5 }, (_, i) => {
    const value = max - (span * i) / 4;
    return `
      <line x1="${padding.left}" y1="${y(value)}" x2="${width - padding.right}" y2="${y(value)}" stroke="rgba(148,163,184,.12)" stroke-width="1"/>
      <text x="${padding.left - 8}" y="${y(value) + 4}" text-anchor="end" fill="#7f91ad" font-size="10">${fmt(value, 3)}</text>`;
  }).join("");
  const labelIndexes = [0, Math.floor((dates.length - 1) / 2), dates.length - 1];
  const labels = labelIndexes
    .map((index) => `<text x="${x(index)}" y="${height - 9}" text-anchor="${index === 0 ? "start" : index === dates.length - 1 ? "end" : "middle"}" fill="#7f91ad" font-size="10">${escapeHtml(dates[index])}</text>`)
    .join("");
  const last = values[values.length - 1];
  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="long short cumulative return">
      <defs>
        <linearGradient id="areaGradient" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#24d6a5" stop-opacity=".28"/>
          <stop offset="100%" stop-color="#24d6a5" stop-opacity="0"/>
        </linearGradient>
      </defs>
      ${grids}
      <path d="${area}" fill="url(#areaGradient)"/>
      <path d="${path}" fill="none" stroke="#24d6a5" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
      <circle cx="${x(values.length - 1)}" cy="${y(last)}" r="4" fill="#8ff7dc" stroke="#0b1020" stroke-width="2"/>
      ${labels}
    </svg>`;
  $("seriesLegend").innerHTML = `<span>累计多头收益 ${fmt(last, 4)}</span><span style="color:#58a6ff">共 ${values.length} 个交易日</span>`;
}

function renderTable() {
  const rows = state.runData?.results || [];
  const query = $("tableSearch").value.trim().toLowerCase();
  const filtered = rows.filter((row) => {
    const text = [row.name, row.family, row.formula, row.oriented_formula].join(" ").toLowerCase();
    return !query || text.includes(query);
  });
  $("factorTableBody").innerHTML = filtered
    .map((row, index) => {
      const accepted = String(row.accepted).toLowerCase() === "true";
      return `
        <tr title="${escapeHtml(row.formula)}">
          <td>${index + 1}</td>
          <td><span class="factor-name">${escapeHtml(row.name)}</span></td>
          <td><span class="family-tag">${escapeHtml(row.family)}</span></td>
          <td>${String(row.neutralized).toLowerCase() === "true" ? "是" : "否"}</td>
          <td>${row.duplicate_of ? `重复:${escapeHtml(row.duplicate_of)}` : "唯一"}</td>
          <td>${Number(row.direction) < 0 ? "反向" : "正向"}</td>
          <td>${fmt(row.train_ic)}</td>
          <td>${fmt(row.valid_ic)}</td>
          <td>${fmt(row.test_ic)}</td>
          <td>${fmt(row.valid_gross_return_annual, 2)}</td>
          <td>${fmt(row.valid_cost_annual, 2)}</td>
          <td>${fmt(row.valid_net_return_annual, 2)}</td>
          <td>${fmt(row.valid_turnover, 2)}</td>
          <td>${fmt(row.score, 4)}</td>
          <td><span class="badge ${accepted ? "accepted" : "rejected"}">${accepted ? "通过" : "未通过"}</span></td>
        </tr>`;
    })
    .join("");
  if (!filtered.length) {
    $("factorTableBody").innerHTML = '<tr><td colspan="15" style="text-align:center;color:#8ea0bd">没有匹配的因子</td></tr>';
  }
}

function updateFormVisibility() {
  const mine = $("mode").value === "mine";
  $("dataField").classList.toggle("hidden", !mine);
  $("providerField").classList.toggle("hidden", !$("useLlm").checked);
  $("apiKeyField").classList.toggle("hidden", !$("useLlm").checked);
}

async function launchExperiment(event) {
  event.preventDefault();
  const payload = {
    mode: $("mode").value,
    generator: $("generator").value,
    data: $("dataPath").value.trim(),
    rounds: Number($("rounds").value),
    batch_size: Number($("batchSize").value),
    fee_rate: Number($("feeRate").value),
    exit_mode: $("exitMode").value,
    llm: $("useLlm").checked,
    provider: $("provider").value,
    api_key: $("apiKey").value.trim(),
    neutralize: $("neutralize").checked,
  };
  $("launchBtn").disabled = true;
  $("launchBtn").textContent = "启动中...";
  try {
    const data = await api("/api/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.activeJobId = data.job.id;
    $("apiKey").value = "";
    renderJob(data.job);
    pollJob();
  } catch (error) {
    showToast(error.message);
    $("launchBtn").disabled = false;
    $("launchBtn").textContent = "启动实验";
  }
}

function renderJob(job) {
  const status = $("jobStatus");
  status.className = `job-status ${job.status}`;
  status.textContent = `${job.status === "running" ? "运行中" : job.status === "completed" ? "已完成" : "失败"} · ${job.message || ""}`;
}

async function pollJob() {
  window.clearTimeout(state.pollTimer);
  if (!state.activeJobId) return;
  try {
    const data = await api("/api/jobs");
    const job = (data.jobs || []).find((item) => item.id === state.activeJobId);
    if (!job) return;
    renderJob(job);
    if (job.status === "completed") {
      $("launchBtn").disabled = false;
      $("launchBtn").textContent = "启动实验";
      state.activeJobId = null;
      showToast("实验完成，正在载入结果。", true);
      await loadRuns(false);
      if (job.run_id) await selectRun(job.run_id);
      return;
    }
    if (job.status === "failed") {
      $("launchBtn").disabled = false;
      $("launchBtn").textContent = "启动实验";
      state.activeJobId = null;
      showToast(`实验失败：${job.message}`);
      return;
    }
    state.pollTimer = window.setTimeout(pollJob, 2500);
  } catch (error) {
    state.pollTimer = window.setTimeout(pollJob, 5000);
  }
}

function bindEvents() {
  $("mode").addEventListener("change", updateFormVisibility);
  $("useLlm").addEventListener("change", updateFormVisibility);
  $("launchForm").addEventListener("submit", launchExperiment);
  $("refreshRuns").addEventListener("click", () => loadRuns(false));
  $("reloadRun").addEventListener("click", () => state.currentRun && selectRun(state.currentRun));
  $("tableSearch").addEventListener("input", renderTable);
}

async function init() {
  bindEvents();
  updateFormVisibility();
  await loadRuns(true);
}

init();
