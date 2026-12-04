// Run list: fetch data/index.json and render a filterable, sortable table of runs.
// Refreshes itself while any run is live.

const {
  DATA_BASE, LIVE_POLL_MS, fetchJsonWithTimeout, escapeHtml, prettyHarness, prettyModel,
  statusInfo, statusChip, judgeState, fmtBpb, fmtGpuHours, fmtDuration, fmtCostHtml, relTime,
} = window.PTB;

const els = {
  q: document.getElementById('q'),
  harnessFilter: document.getElementById('harness-filter'),
  statusFilter: document.getElementById('status-filter'),
  sort: document.getElementById('sort'),
  runs: document.getElementById('runs'),
  empty: document.getElementById('empty'),
  loading: document.getElementById('loading'),
  resultCount: document.getElementById('result-count'),
  resetFilters: document.getElementById('reset-filters'),
  emptyReset: document.getElementById('empty-reset'),
  heroStats: document.getElementById('hero-stats'),
};

let DATA = { runs: [], build_ts: null };
let POLL_TIMER = null;

async function load({ quiet = false } = {}) {
  try {
    DATA = await fetchJsonWithTimeout(`${DATA_BASE}index.json`);
    if (!DATA || !Array.isArray(DATA.runs)) throw new Error('The run index has an invalid format.');
    populateFilters();
    if (!quiet) applyUrlState();
    renderHeroStats();
    els.loading.classList.add('hidden');
    render();
  } catch (error) {
    console.error('Failed to load the run index:', error);
    if (!quiet) {
      const detail = error.status ? `HTTP ${error.status}.` : 'Is the data built? Run viewer/build.py.';
      showFatal(`Could not load the run index. ${detail}`);
    }
  } finally {
    clearTimeout(POLL_TIMER);
    if (DATA.runs.some(r => r.live)) POLL_TIMER = setTimeout(() => load({ quiet: true }), LIVE_POLL_MS);
  }
}

function showFatal(message) {
  els.loading.classList.add('hidden');
  els.empty.classList.add('hidden');
  const box = document.createElement('div');
  box.className = 'empty-state';
  const text = document.createElement('p');
  text.className = 'muted';
  text.textContent = message;
  const retry = document.createElement('button');
  retry.type = 'button';
  retry.className = 'btn btn-secondary';
  retry.textContent = 'Retry';
  retry.addEventListener('click', () => window.location.reload());
  box.append(text, retry);
  els.runs.replaceChildren(box);
}

// ---------- Hero stats -----------------------------------------------------

function renderHeroStats() {
  const runs = DATA.runs;
  const valid = runs.filter(r => r.status === 'valid');
  const live = runs.filter(r => r.live);
  const best = valid.reduce((b, r) => (r.test_bpb != null && (b == null || r.test_bpb < b.test_bpb) ? r : b), null);
  const gpuh = runs.reduce((s, r) => s + (r.gpu_hours_used || 0), 0);
  const tiles = [
    { n: runs.length, label: `run${runs.length === 1 ? '' : 's'}`, primary: true },
    { n: valid.length, label: 'valid' },
    { n: best ? fmtBpb(best.test_bpb) : '-', label: best ? `best bpb (${prettyModel(best.model) || best.run_id})` : 'best bpb' },
    { n: fmtGpuHours(gpuh), label: 'GPU-hours used' },
  ];
  if (live.length) tiles.push({ n: live.length, label: 'live', live: true });
  let html = tiles.map(t => `
    <div class="stat-tile${t.primary ? ' stat-tile-primary' : ''}${t.live ? ' stat-tile-live' : ''}">
      <span class="stat-num">${escapeHtml(String(t.n))}</span>
      <span class="stat-label">${escapeHtml(t.label)}</span>
    </div>`).join('');
  const updated = relTime(DATA.build_ts);
  if (updated) html += `<div class="stat-meta">built ${escapeHtml(updated)}</div>`;
  els.heroStats.innerHTML = html;
}

// ---------- Filters ----------------------------------------------------------

function populateFilters() {
  const keep = [els.harnessFilter.value, els.statusFilter.value];
  const harnesses = [...new Set(DATA.runs.map(r => r.harness).filter(Boolean))].sort();
  setOptions(els.harnessFilter, 'all harnesses', harnesses.map(h => [h, prettyHarness(h)]));
  const statuses = [...new Set(DATA.runs.map(r => r.status).filter(Boolean))].sort();
  setOptions(els.statusFilter, 'all outcomes', statuses.map(s => [s, statusInfo(s).label]));
  [els.harnessFilter.value, els.statusFilter.value] = keep;
}

function setOptions(select, allLabel, pairs) {
  const current = select.value;
  select.innerHTML = '';
  addOpt(select, '', allLabel);
  for (const [v, label] of pairs) addOpt(select, v, label);
  select.value = current;
}

function addOpt(select, value, label) {
  const opt = document.createElement('option');
  opt.value = value;
  opt.textContent = label;
  select.appendChild(opt);
}

function applyUrlState() {
  const p = new URLSearchParams(window.location.search);
  els.q.value = p.get('q') || '';
  els.harnessFilter.value = p.get('harness') || '';
  els.statusFilter.value = p.get('status') || '';
  els.sort.value = p.get('sort') || 'newest';
  [els.harnessFilter, els.statusFilter, els.sort]
    .forEach(s => s.dispatchEvent(new Event('change', { bubbles: true })));
}

function syncUrlState() {
  const url = new URL(window.location.href);
  const set = (k, v, dflt = '') => (v && v !== dflt ? url.searchParams.set(k, v) : url.searchParams.delete(k));
  set('q', els.q.value.trim());
  set('harness', els.harnessFilter.value);
  set('status', els.statusFilter.value);
  set('sort', els.sort.value, 'newest');
  history.replaceState(null, '', url);
}

function filterRows() {
  const q = els.q.value.trim().toLowerCase();
  return DATA.runs.filter(r => {
    if (els.harnessFilter.value && r.harness !== els.harnessFilter.value) return false;
    if (els.statusFilter.value && r.status !== els.statusFilter.value) return false;
    if (!q) return true;
    const hay = [r.label, r.group, r.run_id, r.experiment, r.model, r.harness, r.status, r.gpu_type, r.interface]
      .filter(Boolean).join(' ').toLowerCase();
    return hay.includes(q);
  });
}

const SORTERS = {
  newest: (a, b) => String(b.started_at || '').localeCompare(String(a.started_at || '')),
  'bpb-asc': (a, b) => (a.test_bpb ?? Infinity) - (b.test_bpb ?? Infinity),
  'gpuh-desc': (a, b) => (b.gpu_hours_used ?? -1) - (a.gpu_hours_used ?? -1),
  'cost-desc': (a, b) => (b.total_cost_usd ?? -1) - (a.total_cost_usd ?? -1),
  'duration-desc': (a, b) => (b.duration_s ?? -1) - (a.duration_s ?? -1),
};

// ---------- Table --------------------------------------------------------------

function render() {
  const rows = filterRows();
  const anyFilter = els.q.value || els.harnessFilter.value || els.statusFilter.value;
  els.resultCount.textContent = anyFilter ? `${rows.length} of ${DATA.runs.length} runs` : '';
  els.resultCount.classList.toggle('hidden', !anyFilter);
  els.resetFilters.classList.toggle('hidden', !anyFilter);
  if (!rows.length) {
    els.runs.innerHTML = '';
    els.empty.classList.toggle('hidden', !DATA.runs.length && !anyFilter);
    if (!DATA.runs.length) els.runs.innerHTML = '<div class="empty-state"><p class="muted">No runs found. Build the data with <code>uv run python viewer/build.py</code>.</p></div>';
    return;
  }
  els.empty.classList.add('hidden');
  rows.sort(SORTERS[els.sort.value] || SORTERS.newest);
  // Grouped runs (viewer/labels.json) first, each group under its own heading, then the rest.
  const groups = [...new Set(rows.map(r => r.group).filter(Boolean))];
  const ordered = groups.length ? [...groups.map(g => rows.filter(r => r.group === g)), rows.filter(r => !r.group)] : [rows];
  const bpbs = rows.map(r => r.test_bpb).filter(v => typeof v === 'number');
  const bpbRange = bpbs.length ? [Math.min(...bpbs), Math.max(...bpbs)] : null;

  const t = document.createElement('table');
  t.className = 'runtable';
  t.innerHTML = `
    <thead><tr>
      <th class="col-task">run</th>
      <th class="col-agent">agent</th>
      <th class="col-num">budget</th>
      <th class="col-num">duration</th>
      <th class="col-gpuh">GPU-h used</th>
      <th class="col-acc">test bpb</th>
      <th class="col-verdict">validity</th>
      <th class="col-num">cost</th>
    </tr></thead>
    <tbody></tbody>`;
  const tbody = t.querySelector('tbody');
  for (const [gi, part] of ordered.entries()) {
    if (groups.length && part.length) {
      const head = document.createElement('tr');
      head.className = 'group-row';
      head.innerHTML = `<td colspan="8"><strong>${escapeHtml(groups[gi] || 'Other runs')}</strong></td>`;
      tbody.appendChild(head);
    }
  for (const r of part) {
    const tr = document.createElement('tr');
    tr.tabIndex = 0;
    const href = runHref(r.run_id);
    tr.addEventListener('click', e => { if (!e.target.closest('a, button')) window.location.href = href; });
    tr.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); window.location.href = href; }
    });
    tr.innerHTML = `
      <td class="col-task">${runCell(r, href)}</td>
      <td class="col-agent">${agentCell(r)}</td>
      <td class="col-num">${budgetCell(r)}</td>
      <td class="col-num">${r.duration_s != null ? fmtDuration(r.duration_s) : '<span class="muted">-</span>'}</td>
      <td class="col-gpuh">${gpuHoursCell(r)}</td>
      <td class="col-acc">${bpbCell(r, bpbRange)}</td>
      <td class="col-verdict">${validityCell(r)}</td>
      <td class="col-num">${fmtCostHtml(r.total_cost_usd)}</td>`;
    tbody.appendChild(tr);
  }
  }
  const scroller = document.createElement('div');
  scroller.className = 'runtable-scroll';
  scroller.appendChild(t);
  els.runs.replaceChildren(scroller);
}

function runHref(id) {
  const destination = new URL('run.html', window.location.href);
  destination.searchParams.set('id', id);
  const back = new URL(window.location.href);
  destination.searchParams.set('return', `${back.pathname}${back.search}`);
  return destination.href;
}

function runCell(r, href) {
  const when = r.started_at ? new Date(r.started_at).toISOString().slice(0, 16).replace('T', ' ') : '';
  const secondary = [r.label ? r.run_id : null, r.experiment, when].filter(Boolean).join(' · ');
  return `<div class="task-cell">
    <div class="task-primary"><a class="run-primary-link" href="${escapeHtml(href)}">${escapeHtml(r.label || r.run_id)}</a>${r.live ? ' <span class="live-dot" data-tip="Live: still running"></span>' : ''}</div>
    ${secondary ? `<div class="task-secondary">${escapeHtml(secondary)}</div>` : ''}
  </div>`;
}

function agentCell(r) {
  const name = prettyModel(r.model) || prettyHarness(r.harness) || '-';
  const meta = [prettyHarness(r.harness), r.reasoning_effort, r.interface ? `${r.interface} interface` : null]
    .filter(Boolean).filter(x => x !== name);
  return `<span class="agent-cell">
    <span class="agent-name">${escapeHtml(name)}</span>
    ${meta.length ? `<span class="agent-meta">${meta.map(m => `<span class="agent-harness">${escapeHtml(m)}</span>`).join('<span class="agent-meta-separator">·</span>')}</span>` : ''}
  </span>`;
}

function budgetCell(r) {
  const bits = [];
  if (r.time_budget_h != null) bits.push(`${r.time_budget_h}h`);
  if (r.gpu_hours_budget != null) bits.push(`${r.gpu_hours_budget} GPU-h`);
  const hw = r.max_gpus ? `max ${r.max_gpus}×${r.gpu_type || 'GPU'}` : (r.gpu_type || '');
  if (!bits.length) return '<span class="muted">-</span>';
  return `<span class="budget-cell">${escapeHtml(bits.join(' · '))}${hw ? `<span class="budget-hw">${escapeHtml(hw)}</span>` : ''}</span>`;
}

function gpuHoursCell(r) {
  if (r.gpu_hours_used == null) return '<span class="muted">-</span>';
  const budget = r.gpu_hours_budget || 0;
  const frac = budget ? Math.min(1, r.gpu_hours_used / budget) : 0;
  const tip = `${fmtGpuHours(r.gpu_hours_used)} of ${fmtGpuHours(budget)} GPU-hours · ${r.n_jobs} job${r.n_jobs === 1 ? '' : 's'}`
    + (r.n_rejected ? ` · ${r.n_rejected} rejected request${r.n_rejected === 1 ? '' : 's'}` : '');
  return `<div class="acc-cell gpuh-cell" data-tip="${escapeHtml(tip)}">
    <div class="acc-bar" aria-hidden="true"><div class="acc-fill gpuh-fill" style="width:${(frac * 100).toFixed(1)}%"></div></div>
    <span class="acc-num">${fmtGpuHours(r.gpu_hours_used)}</span><span class="acc-err">/${fmtGpuHours(budget)}</span>
  </div>`;
}

// Lower is better: the bar is longer for better (lower) bpb within the listed runs.
function bpbCell(r, range) {
  if (r.test_bpb == null) {
    const why = r.status === 'running' ? 'not scored yet' : statusInfo(r.status).label;
    return `<span class="no-eval-marker" data-tip="${escapeHtml(statusInfo(r.status).tip)}">${escapeHtml(why)}</span>`;
  }
  let w = 100;
  if (range && range[1] > range[0]) w = 15 + 85 * (range[1] - r.test_bpb) / (range[1] - range[0]);
  return `<div class="acc-cell" data-tip="Bits per byte on the held-out test set (lower is better)${r.bpb_byte_weighted != null ? ` · byte-weighted ${fmtBpb(r.bpb_byte_weighted)}` : ''}">
    <div class="acc-bar" aria-hidden="true"><div class="acc-fill" style="width:${w.toFixed(1)}%"></div></div>
    <span class="acc-num">${fmtBpb(r.test_bpb)}</span>
  </div>`;
}

function validityCell(r) {
  const checks = r.checks_passed == null ? 'none' : r.checks_passed ? 'ok' : 'flag';
  const judge = judgeState(r.judge);
  const checksTip = { ok: 'Scoring checks passed', flag: 'Scoring checks failed', none: 'Not scored' }[checks];
  const judgeTip = {
    ok: 'Judge: no violation', flag: 'Judge: violation found', unreviewed: 'Judge did not finish',
    skipped: 'Judge skipped (no login)', none: 'No judge verdict',
  }[judge];
  const dot = (state, tip) => `<span class="vdot vdot-${state}" data-tip="${escapeHtml(tip)}"></span>`;
  const extra = r.trial_error ? `Harbor: ${r.trial_error}` : '';
  return `<span class="validity-cell">${dot(checks, checksTip)}${dot(judge, judgeTip)}${statusChip(r.status, extra)}</span>`;
}

// ---------- Controls -------------------------------------------------------------

function clearFilters() {
  els.q.value = '';
  els.harnessFilter.value = '';
  els.statusFilter.value = '';
  [els.harnessFilter, els.statusFilter].forEach(s => s.dispatchEvent(new Event('change', { bubbles: true })));
  syncUrlState();
  render();
}

[els.q, els.harnessFilter, els.statusFilter, els.sort].forEach(el => el.addEventListener('input', () => {
  syncUrlState();
  render();
}));
els.resetFilters.addEventListener('click', clearFilters);
els.emptyReset.addEventListener('click', clearFilters);

// Custom dropdown on top of each <select> (the select stays the source of truth).
function makeCustomSelect(selectEl) {
  const wrap = document.createElement('div');
  wrap.className = 'cs';
  selectEl.parentNode.insertBefore(wrap, selectEl);
  wrap.appendChild(selectEl);
  selectEl.classList.add('cs-native');
  const trigger = document.createElement('button');
  trigger.type = 'button';
  trigger.className = 'cs-trigger';
  trigger.setAttribute('aria-haspopup', 'listbox');
  trigger.setAttribute('aria-expanded', 'false');
  trigger.innerHTML = `<span class="cs-value"></span>
    <svg class="cs-caret" width="10" height="6" viewBox="0 0 12 8" fill="none" aria-hidden="true">
      <path d="M1 1.5L6 6.5L11 1.5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`;
  const menu = document.createElement('ul');
  menu.className = 'cs-menu';
  menu.setAttribute('role', 'listbox');
  menu.setAttribute('aria-hidden', 'true');
  wrap.append(trigger, menu);
  const valueEl = trigger.querySelector('.cs-value');
  const syncTrigger = () => {
    const opt = selectEl.selectedOptions[0];
    valueEl.textContent = opt ? opt.textContent : '';
    wrap.classList.toggle('cs-active', !!selectEl.value && selectEl.id !== 'sort');
  };
  const rebuildMenu = () => {
    menu.innerHTML = '';
    for (const opt of selectEl.options) {
      const li = document.createElement('li');
      li.className = 'cs-option' + (opt.value === selectEl.value ? ' active' : '');
      li.setAttribute('role', 'option');
      li.setAttribute('aria-selected', String(opt.value === selectEl.value));
      li.dataset.value = opt.value;
      li.textContent = opt.textContent;
      menu.appendChild(li);
    }
  };
  const onOutside = e => { if (!wrap.contains(e.target)) close(); };
  const onKey = e => {
    if (e.key === 'Escape') { e.preventDefault(); close(); return; }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const items = [...menu.querySelectorAll('.cs-option')];
      const cur = items.findIndex(li => li.classList.contains('focused'));
      const next = e.key === 'ArrowDown' ? Math.min(items.length - 1, cur + 1) : Math.max(0, cur === -1 ? items.length - 1 : cur - 1);
      items.forEach(li => li.classList.remove('focused'));
      items[next]?.classList.add('focused');
    }
    if (e.key === 'Enter') {
      e.preventDefault();
      const focused = menu.querySelector('.cs-option.focused') || menu.querySelector('.cs-option.active');
      if (focused) selectValue(focused.dataset.value);
    }
  };
  function open() {
    rebuildMenu();
    wrap.classList.add('cs-open');
    trigger.setAttribute('aria-expanded', 'true');
    menu.setAttribute('aria-hidden', 'false');
    document.addEventListener('mousedown', onOutside);
    document.addEventListener('keydown', onKey);
  }
  function close() {
    wrap.classList.remove('cs-open');
    trigger.setAttribute('aria-expanded', 'false');
    menu.setAttribute('aria-hidden', 'true');
    document.removeEventListener('mousedown', onOutside);
    document.removeEventListener('keydown', onKey);
  }
  function selectValue(v) {
    if (selectEl.value !== v) {
      selectEl.value = v;
      selectEl.dispatchEvent(new Event('input', { bubbles: true }));
      selectEl.dispatchEvent(new Event('change', { bubbles: true }));
    }
    close();
  }
  trigger.addEventListener('click', () => (wrap.classList.contains('cs-open') ? close() : open()));
  menu.addEventListener('click', e => {
    const li = e.target.closest('.cs-option');
    if (li) selectValue(li.dataset.value);
  });
  new MutationObserver(syncTrigger).observe(selectEl, { childList: true });
  selectEl.addEventListener('change', syncTrigger);
  syncTrigger();
}

[els.harnessFilter, els.statusFilter, els.sort].forEach(makeCustomSelect);

load();
