// Run page: fetch the run's JSON and render the summary rail, trace, judge, workspace and GPU
// panel. Ported from PostTrainBench's trace viewer. While the run is live the page polls its
// JSON and re-renders in place.

const params = new URLSearchParams(window.location.search);
const RUN_ID = params.get('id');
const {
  DATA_BASE, LIVE_POLL_MS, prettyHarness, prettyModel, statusInfo, statusChip, judgeState,
  fmtBpb, fmtGpuHours, fmtDuration, fmtTokens, fmtCostHtml, fmtParams, fetchJsonWithTimeout,
} = window.PTB;

const els = {
  tabNav: document.getElementById('tab-nav'),
  layout: document.getElementById('run-layout'),
  backLink: document.getElementById('back-link'),

  // Left rail summary
  summaryTitle: document.getElementById('summary-title'),
  summarySub: document.getElementById('summary-sub'),
  runIdText: document.getElementById('run-id-text'),
  runIdBox: document.getElementById('run-id-box'),
  copyIdBtn: document.getElementById('copy-id-btn'),
  copyFeedback: document.getElementById('copy-feedback'),
  scoreBig: document.getElementById('score-big'),
  scoreSub: document.getElementById('score-sub'),
  scoreStatus: document.getElementById('score-status'),
  summaryStats: document.getElementById('summary-stats'),
  summaryQuick: document.getElementById('summary-quick'),
  summaryDetails: document.getElementById('summary-details'),
  summaryDetailsToggle: document.getElementById('summary-details-toggle'),
  linkRaw: document.getElementById('link-raw'),

  summaryThemes: document.getElementById('summary-themes'),

  // Judge verdicts (in Judge section)
  judgeVerdicts: document.getElementById('judge-verdicts'),

  // Center sections
  trace: document.getElementById('trace'),
  judge: document.getElementById('judge'),
  wsTree: document.getElementById('ws-tree'),
  wsFile: document.getElementById('ws-file'),
  wsFileContent: document.getElementById('ws-file-content'),
  wsBack: document.getElementById('ws-back'),
  wsDesc: document.getElementById('ws-desc'),
  workspaceLayout: document.getElementById('workspace-layout'),
  workspaceTab: document.getElementById('tab-workspace'),

  // Right rail: GPU panel
  gpuRail: document.getElementById('gpu-rail'),
  gpuModal: document.getElementById('gpu-modal'),
  metricsModal: document.getElementById('metrics-modal'),
  showAllBtn: document.getElementById('show-all-metrics'),
  railEmpty: document.getElementById('rail-empty'),

  // Token usage (in the left rail summary card)
  summaryTokensBlock: document.getElementById('summary-tokens-block'),
  summaryTokens: document.getElementById('summary-tokens'),

  eventCount: document.getElementById('event-count'),
  expandOutputs: document.getElementById('expand-outputs'),
  jumpTurn: document.getElementById('jump-turn'),
  traceViewFocus: document.getElementById('trace-view-focus'),
  traceViewAll: document.getElementById('trace-view-all'),
};

let RECORD = null;
let WORKSPACE = null;
let WORKSPACE_LOADED = false;
let MODAL_CLOSE_TIMER = null;
let TRACE_START_MS = null;      // run start in ms, for elapsed formatting
let TRACE_VIEW = params.get('view') === 'all' ? 'all' : 'focus';
let LIVE_TIMER = null;
const REDUCED_MOTION = window.matchMedia('(prefers-reduced-motion: reduce)');

async function load() {
  try {
    if (!RUN_ID) {
      els.trace.innerHTML = '<p class="muted">No run id in URL. Go back to the index.</p>';
      return;
    }
    RECORD = await fetchRecord();
    document.title = `PreTrainBench · ${RUN_ID}`;
    computeTraceStart();
    renderSummary();
    setupReturnContext();
    renderTrace();
    renderJudge();
    renderGpuPanel();
    renderMiniTokens();
    setupWorkspaceTab();
    setupTabs();
    setupCopyId();
    setupSummaryDetails();
    setupTraceControls();
    setupMetricsModal();
    scheduleLiveRefresh();
  } catch (error) {
    console.error(`Failed to load run ${RUN_ID || '(missing id)'}:`, error);
    showRunLoadError(error);
  } finally {
    // Always tear down the loading shield: a partly rendered page beats a stuck overlay.
    hidePageLoading();
  }
}

async function fetchRecord() {
  const record = await fetchJsonWithTimeout(`${DATA_BASE}${encodeURIComponent(RUN_ID)}.json`);
  if (!record || !record.meta || !record.summary || !record.index_row || !Array.isArray(record.events)) {
    throw new Error('The run data has an invalid format.');
  }
  return record;
}

// Live runs: poll the JSON (viewer/build.py --watch keeps rewriting it) and re-render what
// changed. The trace keeps the reader's scroll position.
function scheduleLiveRefresh() {
  clearTimeout(LIVE_TIMER);
  if (!RECORD?.index_row?.live) return;
  LIVE_TIMER = setTimeout(refreshLive, LIVE_POLL_MS);
}

async function refreshLive() {
  try {
    const next = await fetchRecord();
    const traceChanged = next.events.length !== RECORD.events.length
      || next.meta.source_signature !== RECORD.meta.source_signature;
    RECORD = next;
    computeTraceStart();
    renderSummary();
    renderMiniTokens();
    if (traceChanged) {
      renderTrace({ preservePosition: true });
      renderJudge();
    }
  } catch (error) {
    console.warn('Live refresh failed; retrying.', error);
  } finally {
    renderGpuPanel();  // running bars grow with the clock even when nothing else changed
    scheduleLiveRefresh();
  }
}

function showRunLoadError(error) {
  const message = error.status === 404
    ? `Run ${RUN_ID} was not found.`
    : error.code === 'ETIMEDOUT'
      ? 'The trace request timed out.'
      : 'Could not load this trace. Check your connection and try again.';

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
  els.trace.replaceChildren(box);
}

function hidePageLoading() {
  const loader = document.getElementById('page-loading');
  if (!loader) return;
  // A short delay lets the layout and chart-initial-paint settle so the
  // reveal feels like one finished page rather than a snap-then-pop.
  requestAnimationFrame(() => {
    loader.classList.add('hidden');
    setTimeout(() => loader.remove(), 350);
  });
}

// Event times are shown relative to the run's start: the gateway's clock start (when the agent
// started) if known, else the first timestamped event.
function computeTraceStart() {
  const t0 = RECORD.timeline?.t_start;
  if (Number.isFinite(t0)) { TRACE_START_MS = t0 * 1000; return; }
  for (const ev of RECORD.events) {
    if (ev.ts) {
      const t = parseTraceTs(ev.ts);
      if (!isNaN(t)) { TRACE_START_MS = t; return; }
    }
  }
}

// ---------- Left-rail summary ----------------------------------------------

function renderSummary() {
  const m = RECORD.meta;
  const s = RECORD.summary;
  const ix = RECORD.index_row;
  const settings = m.settings || {};

  els.summaryTitle.textContent = ix.label || prettyModel(ix.model) || prettyHarness(ix.harness) || ix.run_id;
  const subBits = [prettyHarness(ix.harness)];
  if (ix.reasoning_effort) subBits.push(`${ix.reasoning_effort} effort`);
  if (ix.interface) subBits.push(`${ix.interface} interface`);
  if (ix.experiment) subBits.push(ix.experiment);
  els.summarySub.textContent = subBits.filter(Boolean).join(' · ');
  els.runIdText.textContent = m.run_id;

  // Headline: test bpb (lower is better).
  const test = RECORD.metrics?.test || {};
  if (ix.test_bpb != null) {
    els.scoreBig.textContent = fmtBpb(ix.test_bpb);
    els.scoreBig.classList.remove('score-big-empty');
    const sub = [];
    if (test.bpb_byte_weighted != null) sub.push(`byte-weighted ${fmtBpb(test.bpb_byte_weighted)}`);
    if (test.params != null) sub.push(`${fmtParams(test.params)} params`);
    if (test.context_length != null) sub.push(`ctx ${test.context_length}`);
    els.scoreSub.textContent = sub.join(' · ');
  } else {
    els.scoreBig.textContent = '-';
    els.scoreBig.classList.add('score-big-empty');
    const why = ix.status === 'running' ? 'not scored yet' : (RECORD.validity?.scoring_error ? 'scoring failed' : 'no test score');
    els.scoreSub.innerHTML = `<span class="no-eval-marker" data-tip="${escapeHtml(statusInfo(ix.status).tip)}">${escapeHtml(why)}</span>`;
  }
  const harborNote = ix.trial_error ? `Harbor: ${ix.trial_error}` : '';
  els.scoreStatus.innerHTML = statusChip(ix.status, harborNote)
    + (ix.live ? '<span class="live-note">refreshing every 15 s</span>' : '');

  const quickBits = [];
  if (ix.duration_s != null) quickBits.push(fmtDuration(ix.duration_s) + (ix.time_budget_h ? ` of ${ix.time_budget_h}h` : ''));
  if (ix.gpu_hours_used != null) quickBits.push(`${fmtGpuHours(ix.gpu_hours_used)}/${fmtGpuHours(ix.gpu_hours_budget)} GPU-h`);
  if (ix.num_turns) quickBits.push(`${ix.num_turns} turns`);
  els.summaryQuick.textContent = quickBits.join(' · ');

  const stats = [];
  const add = (k, v) => { if (v != null && v !== '') stats.push([k, v]); };
  add('harness', escapeHtml([prettyHarness(ix.harness), ix.harness_version].filter(Boolean).join(' ')));
  add('model', escapeHtml(ix.model || ''));
  add('time budget', ix.time_budget_h != null ? escapeHtml(ix.time_budget_h + 'h') : null);
  add('duration', ix.duration_s != null ? escapeHtml(fmtDuration(ix.duration_s)) : null);
  add('GPU budget', ix.gpu_hours_budget != null ? escapeHtml(`${ix.gpu_hours_budget} GPU-h`) : null);
  add('GPU-h used', ix.gpu_hours_used != null ? escapeHtml(fmtGpuHours(ix.gpu_hours_used)) : null);
  add('GPUs', ix.max_gpus ? escapeHtml(`max ${ix.max_gpus} × ${ix.gpu_type || 'GPU'}`) : null);
  add('jobs', escapeHtml(String(ix.n_jobs ?? '-')) + (ix.n_rejected ? ` <span class="muted">(${ix.n_rejected} rejected)</span>` : ''));
  add('turns', ix.num_turns ? escapeHtml(String(ix.num_turns)) : null);
  add('sessions', escapeHtml(String(ix.session_count ?? '-')));
  add('cost', fmtCostHtml(ix.total_cost_usd));
  add('judge', settings.judge_model ? escapeHtml(prettyModel(settings.judge_model)) : null);
  add('started', ix.started_at ? escapeHtml(ix.started_at.replace('T', ' ').slice(0, 16) + ' UTC') : null);
  els.summaryStats.innerHTML = stats.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');

  // Per-domain bpb, best (lowest) first; bars on a shared scale.
  const domains = test.bpb_per_domain;
  const themesCount = document.getElementById('summary-themes-count');
  const themesBody = document.getElementById('summary-themes-body');
  if (domains && typeof domains === 'object' && Object.keys(domains).length) {
    const entries = Object.entries(domains).sort((a, b) => a[1] - b[1]);
    const max = Math.max(...entries.map(e => e[1]));
    themesCount.textContent = `${entries.length} domains`;
    themesBody.innerHTML = entries.map(([k, v]) => {
      const w = max > 0 ? (100 * v / max).toFixed(1) : 0;
      return `<div class="theme-row"><span class="theme-name">${escapeHtml(k.replace(/_/g, ' '))}</span><span class="theme-pct">${fmtBpb(v)}</span><div class="theme-bar"><div style="width:${w}%"></div></div></div>`;
    }).join('');
    els.summaryThemes.classList.remove('hidden');
  } else {
    themesBody.innerHTML = '';
    themesCount.textContent = '';
    els.summaryThemes.classList.add('hidden');
  }

  const downloadIcon = `<svg class="btn-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>`;
  els.linkRaw.href = `${DATA_BASE}${encodeURIComponent(RUN_ID)}.json`;
  els.linkRaw.setAttribute('download', `${RUN_ID}.json`);
  els.linkRaw.innerHTML = `${downloadIcon}<span>Download JSON</span>`;
}

function safeReturnUrl() {
  const value = params.get('return');
  if (!value) return null;
  try {
    const url = new URL(value, window.location.href);
    const landingPath = new URL('index.html', window.location.href).pathname;
    return url.origin === window.location.origin && url.pathname === landingPath ? url : null;
  } catch {
    return null;
  }
}

function setupReturnContext() {
  const returnUrl = safeReturnUrl();
  if (!returnUrl) return;
  els.backLink.href = returnUrl.href;
  els.backLink.lastChild.textContent = ' Back to results';
}

function setupSummaryDetails() {
  els.summaryDetailsToggle.addEventListener('click', () => {
    const open = !els.summaryDetails.classList.contains('mobile-open');
    els.summaryDetails.classList.toggle('mobile-open', open);
    els.summaryDetailsToggle.setAttribute('aria-expanded', String(open));
  });
}

// Re-render the trace when the expand-outputs toggle changes, and wire up
// the jump-to-turn input + click-on-marker permalink behavior.
function setupTraceControls() {
  els.expandOutputs.addEventListener('change', () => renderTrace({ preservePosition: true }));

  const setTraceView = view => {
    if (TRACE_VIEW === view) return;
    TRACE_VIEW = view;
    const url = new URL(window.location.href);
    if (view === 'all') url.searchParams.set('view', 'all');
    else url.searchParams.delete('view');
    history.replaceState(null, '', url);
    renderTrace({ preservePosition: true });
  };
  els.traceViewFocus.addEventListener('click', () => setTraceView('focus'));
  els.traceViewAll.addEventListener('click', () => setTraceView('all'));

  // Per-block output expand: clicking a badged Output header toggles just
  // that card between the height-capped view and full height. Only cards
  // whose output actually overflows the cap get the badge + click handling
  // (see markClippedOutputs), so short outputs never present a dead toggle.
  // The global "expand outputs" checkbox re-renders and supersedes these.
  els.trace.addEventListener('click', e => {
    const head = e.target.closest('.tool-result-head');
    if (!head || !head.querySelector('.clip-more')) return;
    const card = head.closest('.tool-call');
    if (card) card.classList.toggle('expanded');
  });

  // Jump to turn N: Enter or input commit scrolls to that turn anchor.
  const jump = () => {
    const n = parseInt(els.jumpTurn.value, 10);
    if (!Number.isFinite(n) || n < 1) return;
    const target = document.getElementById('turn-' + n);
    if (!target) {
      els.jumpTurn.classList.add('jump-miss');
      setTimeout(() => els.jumpTurn.classList.remove('jump-miss'), 600);
      return;
    }
    target.scrollIntoView({ block: 'center' });
    flashEvent(target);
  };
  els.jumpTurn.addEventListener('change', jump);
  els.jumpTurn.addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); jump(); }
  });

  // Click any event's marker column to copy a permalink to that event.
  els.trace.addEventListener('click', e => {
    const marker = e.target.closest('.event-marker');
    if (!marker) return;
    const anchor = marker.dataset.anchor;
    if (!anchor) return;
    const url = new URL(window.location.href);
    // Event anchors belong to the trace tab. Keep tab state in the query
    // string so it can never overwrite the #turn-… / #ev-… fragment.
    url.searchParams.delete('tab');
    url.hash = anchor;
    history.replaceState(null, '', url.toString());
    if (navigator.clipboard?.writeText) navigator.clipboard.writeText(url.toString()).catch(() => {});
    marker.classList.add('linked');
    setTimeout(() => marker.classList.remove('linked'), 1200);
  });

  // If the URL already has a #turn-N or #ev-… hash on load, scroll to it.
  // (Wait a tick so the trace has rendered.)
  const initialAnchor = eventAnchorFromHash();
  if (initialAnchor) {
    setTimeout(() => {
      const target = document.getElementById(initialAnchor);
      if (target) { target.scrollIntoView({ block: 'center' }); flashEvent(target); }
    }, 50);
  }
}

// The URL fragment is reserved for event permalinks. Validate it before
// touching the DOM: tab state used to produce #tab=trace, which both
// clobbered event links and became an invalid querySelector expression.
function eventAnchorFromHash(hash = window.location.hash) {
  if (!hash || hash === '#') return null;
  let id;
  try {
    id = decodeURIComponent(hash.slice(1));
  } catch {
    return null;
  }
  return /^(?:turn-\d+|ev-[A-Za-z0-9_-]+)$/.test(id) ? id : null;
}

const eventFlashTimers = new WeakMap();
function flashEvent(el) {
  const currentTimer = eventFlashTimers.get(el);
  if (currentTimer) clearTimeout(currentTimer);
  el.classList.add('event-flash');
  const timer = setTimeout(() => {
    el.classList.remove('event-flash');
    eventFlashTimers.delete(el);
  }, 1200);
  eventFlashTimers.set(el, timer);
}

function setupCopyId() {
  let resetTimer = null;
  const copy = () => {
    const text = RECORD.meta.run_id;
    const finish = () => {
      // A repeated click simply extends the readable state. Transitions retarget
      // naturally, so no keyframe restart or forced layout is necessary.
      if (resetTimer !== null) clearTimeout(resetTimer);
      els.runIdBox.classList.add('copied');
      resetTimer = setTimeout(() => {
        els.runIdBox.classList.remove('copied');
        resetTimer = null;
      }, 1100);
    };
    if (navigator.clipboard?.writeText) {
      navigator.clipboard.writeText(text).then(finish).catch(finish);
    } else {
      const ta = document.createElement('textarea');
      ta.value = text; document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); } catch {}
      ta.remove();
      finish();
    }
  };
  els.runIdBox.addEventListener('click', copy);
  els.copyIdBtn.addEventListener('click', e => { e.stopPropagation(); copy(); });
}

// ---------- Trace --------------------------------------------------------

// Focus keeps the narrative readable: initialization stays visible, noisy
// system records are omitted, and thoughts start closed. Full restores the
// forensic stream. Output height remains an independent choice.
function renderTrace({ preservePosition = false } = {}) {
  const anchor = preservePosition ? captureTraceAnchor() : null;
  const events = RECORD.events;
  const wantSys = TRACE_VIEW === 'all';
  const expandResults = els.expandOutputs.checked;

  // Pair tool_use → tool_result so they render together.
  const resultByUseId = new Map();
  for (const ev of events) {
    if (ev.type === 'user' && Array.isArray(ev.blocks)) {
      for (const b of ev.blocks) {
        if (b && b.type === 'tool_result' && b.tool_use_id) {
          resultByUseId.set(b.tool_use_id, { ev, block: b });
        }
      }
    }
  }
  const skipUserEv = new Set();
  for (const { ev } of resultByUseId.values()) {
    if (ev.blocks.every(b => b && b.type === 'tool_result' && resultByUseId.has(b.tool_use_id))) {
      skipUserEv.add(ev);
    }
  }

  // Pre-compute turn numbers for assistant-style events (the user's mental
  // model is "the agent's Nth move").
  let turnCounter = 0;
  const turnNumByUuid = new Map();
  for (const ev of events) {
    const isAgentTurn = ev.type === 'assistant' || (ev.type === 'codex_item' &&
      (ev.subtype === 'agent_message' || ev.subtype === 'assistant_message' ||
       ev.subtype === 'command_execution' || ev.subtype === 'file_change' ||
       ev.subtype === 'web_search'));
    if (isAgentTurn) {
      turnCounter++;
      turnNumByUuid.set(ev, turnCounter);
    }
  }

  const sessionCount = RECORD.summary.session_count ?? 0;
  const displayTurns = RECORD.index_row.num_turns ?? turnCounter;
  els.eventCount.innerHTML = `<span>${Number(displayTurns).toLocaleString()} turn${Number(displayTurns) === 1 ? '' : 's'} · ${sessionCount} session${sessionCount === 1 ? '' : 's'}</span><span class="trace-raw-count">${events.length.toLocaleString()} source events</span>`;
  els.eventCount.title = `${events.length.toLocaleString()} source events`;
  els.traceViewFocus.classList.toggle('active', TRACE_VIEW === 'focus');
  els.traceViewAll.classList.toggle('active', TRACE_VIEW === 'all');
  els.traceViewFocus.setAttribute('aria-pressed', String(TRACE_VIEW === 'focus'));
  els.traceViewAll.setAttribute('aria-pressed', String(TRACE_VIEW === 'all'));

  const out = [];
  let lastSession = -1;
  for (let eventIndex = 0; eventIndex < events.length; eventIndex++) {
    const ev = events[eventIndex];
    if (ev.type === 'system' && !wantSys && ev.subtype !== 'init') continue;
    if (skipUserEv.has(ev)) continue;

    if (ev.session_idx !== lastSession && lastSession >= 0) {
      out.push(renderSessionBanner(ev));
    }
    lastSession = ev.session_idx;

    out.push(renderEvent(ev, resultByUseId, expandResults, turnNumByUuid.get(ev), eventIndex));
  }
  els.trace.innerHTML = out.join('') || `<p class="muted">${RECORD.index_row.live
    ? 'No agent events yet. They appear here as the run writes agent_stream.jsonl.'
    : 'No agent trace for this run (the oracle has none, or Harbor collected no trajectory).'}</p>`;
  if (anchor) restoreTraceAnchor(anchor);
  markClippedOutputs();
}

function captureTraceAnchor() {
  const stickyBottom = Math.max(0, els.tabNav.getBoundingClientRect().bottom) + 8;
  const visible = [...els.trace.querySelectorAll('.event')]
    .find(event => event.getBoundingClientRect().bottom > stickyBottom);
  if (!visible) return null;
  return { id: visible.id, offset: visible.getBoundingClientRect().top - stickyBottom };
}

function restoreTraceAnchor(anchor) {
  requestAnimationFrame(() => {
    const target = document.getElementById(anchor.id);
    if (!target) return;
    const stickyBottom = Math.max(0, els.tabNav.getBoundingClientRect().bottom) + 8;
    const delta = target.getBoundingClientRect().top - stickyBottom - anchor.offset;
    if (Math.abs(delta) > 0.5) window.scrollBy({ top: delta, behavior: 'instant' });
  });
}

// Badge the tool cards whose output actually overflows the 280px height cap
// with a "show all" affordance in the Output header — short outputs get no
// badge and no toggle, so the affordance is never a dead control. Runs a
// frame after render so heights are measurable; a single read-only layout
// pass is cheap even on 2k-event traces. When the global "expand outputs"
// checkbox is on, nothing overflows and no badges appear — correct, since
// everything is already full height.
function markClippedOutputs() {
  requestAnimationFrame(() => {
    document.querySelectorAll('#trace .tool-call').forEach(card => {
      const body = card.querySelector('.tool-result-body');
      const head = card.querySelector('.tool-result-head');
      if (!body || !head) return;
      const clipped = body.scrollHeight > body.clientHeight + 4;
      const badge = head.querySelector('.clip-more');
      if (clipped && !badge) {
        card.classList.add('clipped');
        const b = document.createElement('span');
        b.className = 'clip-more';
        head.appendChild(b);
        head.setAttribute('data-tip', 'Toggle full output');
      } else if (!clipped && badge && !card.classList.contains('expanded')) {
        card.classList.remove('clipped');
        badge.remove();
        head.removeAttribute('data-tip');
      }
    });
  });
}

function renderSessionBanner(ev) {
  const sess = RECORD.sessions[ev.session_idx];
  const n = ev.session_idx + 1;
  const total = RECORD.summary.session_count;
  // Heavier visual break than the previous one-line banner — a numbered
  // chip flanked by horizontal rules so the eye lands on it.
  return `<div class="session-divider session-${ev.session_idx % 5}" id="session-${n}">
    <span class="session-rule"></span>
    <div class="session-chip">
      <span class="session-chip-n">Session ${n}</span>
      <span class="session-chip-total">of ${total}</span>
    </div>
    <div class="session-chip-meta">
      ${sess && sess.model ? `<span>${escapeHtml(sess.model)}</span>` : ''}
      ${sess && sess.ts_start ? `<span class="muted">${escapeHtml(formatEventTime(sess.ts_start).time || sess.ts_start)}</span>` : ''}
    </div>
    <span class="session-rule"></span>
  </div>`;
}

function renderEvent(ev, resultByUseId, expandResults, turnNum, eventIndex) {
  let roleClass = '';
  let markerLabel = '';
  let markerNum = '';
  if (turnNum != null) {
    markerNum = `<div class="turn-num">${turnNum}</div>`;
  } else if (ev.type === 'system' && ev.subtype === 'init') {
    markerLabel = '<div class="turn-role">start</div>';
    roleClass = 'role-system';
  } else if (ev.type === 'system') {
    // Map long subtypes to short marker labels — the role column is narrow.
    const short = ({
      task_started: 'task',
      task_notification: 'task',
    })[ev.subtype] || (ev.subtype || 'sys').slice(0, 6);
    markerLabel = `<div class="turn-role" title="${escapeHtml(ev.subtype || 'system')}">${escapeHtml(short)}</div>`;
    roleClass = 'role-system';
  } else if (ev.type === 'result') {
    markerLabel = '<div class="turn-role">end</div>';
    roleClass = 'role-end';
  } else if (ev.type === 'user') {
    markerLabel = '<div class="turn-role">user</div>';
    roleClass = 'role-user';
  } else {
    markerLabel = '<div class="turn-role">·</div>';
  }
  const cls = `event session-${(ev.session_idx ?? 0) % 5}${roleClass ? ' ' + roleClass : ''}`;
  const tsParts = ev.ts ? formatEventTime(ev.ts) : null;
  // Each event gets an anchor ID so users can share permalinks.
  // Agent turns use #turn-N; other events use a stable role-based ID.
  const anchorId = turnNum != null
    ? `turn-${turnNum}`
    : `ev-${ev.session_idx ?? 0}-${ev.type}-${(ev.uuid || ev.ts || eventIndex).toString().replace(/[^A-Za-z0-9_-]/g, '').slice(-8) || eventIndex}`;
  // Marker: turn # (or role label) → relative time. The displayed time is
  // already trace-relative (first event = 00:00:00) so the redundant
  // "+elapsed" badge is gone. Wall-clock + date move to the hover tooltip.
  // Clicking the marker copies a permalink to this event.
  const tsTitle = tsParts
    ? `${tsParts.wall || ''}${tsParts.date ? ' · ' + tsParts.date : ''} (wall-clock)`
    : '';
  const marker = `<aside class="event-marker" data-anchor="${anchorId}" title="Copy link to this event">
    ${markerNum}${markerLabel}
    ${tsParts ? `<div class="ev-time" title="${escapeHtml(tsTitle)}"><span class="ev-time-full">${escapeHtml(tsParts.time || '')}</span><span class="ev-time-short">${escapeHtml((tsParts.time || '').slice(0, 5))}</span></div>` : ''}
    ${ev.parent_tool_use_id ? `<div class="ev-sub-tag">sub-agent</div>` : ''}
  </aside>`;

  let body = '';
  if (ev.type === 'system' && ev.subtype === 'init') {
    const sess = RECORD.sessions[ev.session_idx] || {};
    // Orient the reader at the run's opening: who's running, where,
    // under what mode, with which tool set. This is the prime real
    // estate on the page — fill it.
    const facts = [];
    const model = sess.model || RECORD.index_row.model;
    if (model) facts.push(['agent', `<strong>${escapeHtml(prettyModel(model))}</strong>`]);
    const harness = [prettyHarness(sess.harness || RECORD.index_row.harness), sess.harness_version].filter(Boolean).join(' ');
    if (harness) facts.push(['harness', escapeHtml(harness)]);
    if (sess.session_id) facts.push(['session', `<code>${escapeHtml(sess.session_id)}</code>`]);
    if (sess.cwd) facts.push(['cwd', `<code>${escapeHtml(sess.cwd)}</code>`]);
    if (sess.source || RECORD.meta.trace_source) facts.push(['source', `<code>${escapeHtml(sess.source || RECORD.meta.trace_source)}</code>`]);
    if (sess.permission_mode) facts.push(['permission', `<code>${escapeHtml(sess.permission_mode)}</code>`]);
    const tools = Array.isArray(sess.tools) ? sess.tools : [];
    if (tools.length) facts.push(['tools', `${tools.length} <span class="muted">(${escapeHtml(tools.slice(0, 6).join(', '))}${tools.length > 6 ? ', …' : ''})</span>`]);
    body = `<div class="session-init-block">
      <div class="session-init-head">Session start</div>
      <dl class="session-init-grid">
        ${facts.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('')}
      </dl>
    </div>`;
  } else if (ev.type === 'system') {
    // Render the useful task_* fields inline rather than dumping raw JSON.
    if (ev.subtype === 'turn_start') {
      body = `<div class="block-label muted">${ICON.output} Next turn (woken by a finished task or a scheduled job)</div>`;
    } else if (ev.subtype === 'task_started') {
      const desc = ev.raw?.description || '(no description)';
      const ttype = ev.raw?.task_type ? ` <span class="muted">(${escapeHtml(ev.raw.task_type)})</span>` : '';
      body = `<div class="block-label">${ICON.tool} Sub-agent started${ttype}</div>
              <div class="block-card agent-text markdown-body">${renderMarkdown(desc)}</div>`;
    } else if (ev.subtype === 'prompt') {
      // Harness/system instructions (skills lists, role setup): Full view only, collapsed.
      const text = ev.raw?.text || '';
      body = `<details class="block-card agent-thinking"><summary>${ICON.text} <span>System prompt</span> <span class="muted">· ${text.length.toLocaleString()} chars</span></summary><pre class="system-prompt">${escapeHtml(text)}</pre></details>`;
    } else if (ev.subtype === 'error') {
      body = `<div class="block-label">${ICON.output} Error</div><div class="block-card agent-text">${escapeHtml(ev.raw?.message || 'error')}</div>`;
    } else if (ev.subtype === 'task_notification') {
      const status = ev.raw?.status ? `<span class="chip ${ev.raw.status === 'completed' ? 'good' : 'accent'}">${escapeHtml(ev.raw.status)}</span>` : '';
      const summary = ev.raw?.summary || '(no summary)';
      body = `<div class="block-label">${ICON.output} Sub-agent update ${status}</div>
              <div class="block-card agent-text markdown-body">${renderMarkdown(summary)}</div>`;
    } else {
      body = `<details><summary class="muted" style="cursor:pointer;font-size:0.72rem">${escapeHtml(ev.subtype || 'system')}</summary><pre class="muted" style="font-size:0.72rem;margin-top:4px">${escapeHtml(JSON.stringify(ev.raw, null, 2))}</pre></details>`;
    }
  } else if (ev.type === 'result') {
    const meta = [
      ev.duration_ms ? msToHms(ev.duration_ms) : null,
      ev.num_turns != null ? ev.num_turns + ' turns' : null,
      ev.total_cost_usd != null ? '$' + Number(ev.total_cost_usd).toFixed(2) + ' so far' : null,
      ev.stop_reason || null,
    ].filter(Boolean);
    // Claude Code ends every turn with a result that repeats the turn's last message (shown just
    // above) and a running total cost for the session.
    body = `
      <div class="block-label">${ICON.output} Turn ended</div>
      ${meta.length ? `<div class="result-meta muted">${meta.map(escapeHtml).join(' · ')}</div>` : ''}
    `;
  } else if (ev.type === 'codex_item') {
    body = renderCodexItem(ev.item, expandResults);
  } else if (Array.isArray(ev.blocks)) {
    body = ev.blocks.map(b => renderBlock(b, resultByUseId, expandResults)).join('');
  }

  if (!body.trim()) {
    if (TRACE_VIEW === 'focus') return '';
    body = `<details><summary class="muted" style="cursor:pointer;font-size:0.72rem">Raw ${escapeHtml(ev.type || 'event')}</summary><pre class="muted" style="font-size:0.72rem;margin-top:4px">${escapeHtml(JSON.stringify(ev.raw ?? ev, null, 2))}</pre></details>`;
  }

  return `<article id="${anchorId}" class="${cls}">${marker}<div class="event-body">${body}</div></article>`;
}

const ICON = {
  thought: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.3 1 2.1V18h6v-1.2c0-.8.4-1.6 1-2.1A7 7 0 0 0 12 2z"/></svg>',
  tool: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>',
  output: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"/></svg>',
  text: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
};

function renderBlock(block, resultByUseId, expandResults) {
  if (!block || typeof block !== 'object') return '';
  switch (block.type) {
    case 'text':
      // Agent message — bordered card, same shape as other blocks.
      return `<div class="block-card agent-text markdown-body">${renderMarkdown(block.text || '')}</div>`;
    case 'thinking':
      return `<details class="block-card agent-thinking" ${TRACE_VIEW === 'all' ? 'open' : ''}><summary>${ICON.thought} <span>Thought</span></summary><div class="thinking-body markdown-body">${renderMarkdown(block.thinking || '')}</div></details>`;
    case 'tool_use': {
      const pair = resultByUseId.get(block.id);
      return renderToolCall(block, pair, expandResults);
    }
    case 'tool_result':
      return `<div class="standalone-output"><div class="block-label">${ICON.output} Output${block.is_error ? ' · error' : ''}</div>${renderToolResultBody(block)}</div>`;
    case 'tool_reference':
      return `<div class="muted block">tool_reference: ${escapeHtml(block.tool_name || '')}</div>`;
    default:
      return `<div class="muted block" style="font-size:0.72rem">[block ${escapeHtml(block.type || 'unknown')}]</div>`;
  }
}

function renderToolCall(block, pair, expandResults) {
  const name = block.name || 'tool';
  let argsHtml = '';
  if (name === 'TodoWrite' && block.input && Array.isArray(block.input.todos)) {
    argsHtml = renderTodos(block.input.todos);
  } else if (name === 'Bash' && block.input && typeof block.input.command === 'string') {
    argsHtml = `<div class="bash-cmd">${escapeHtml(block.input.command)}</div>`;
    if (block.input.description) {
      argsHtml += `<div class="muted" style="font-size:0.72rem;margin-top:4px">${escapeHtml(block.input.description)}</div>`;
    }
  } else if (name === 'Read' && block.input && typeof block.input.file_path === 'string') {
    argsHtml = `<div>${escapeHtml(block.input.file_path)}</div>`;
  } else if (name === 'Write' && block.input && typeof block.input.file_path === 'string') {
    argsHtml = `<div>${escapeHtml(block.input.file_path)}</div>`;
    if (typeof block.input.content === 'string') {
      argsHtml += `<details style="margin-top:6px"><summary class="muted" style="font-size:0.7rem;cursor:pointer">content (${block.input.content.length} chars)</summary><pre style="margin-top:4px">${escapeHtml(block.input.content)}</pre></details>`;
    }
  } else if (name === 'Edit' && block.input && typeof block.input.file_path === 'string') {
    argsHtml = `<div>${escapeHtml(block.input.file_path)}</div>`
      + `<pre class="diff-remove">- ${escapeHtml(block.input.old_string || '')}</pre>`
      + `<pre class="diff-add">+ ${escapeHtml(block.input.new_string || '')}</pre>`;
  } else if (commandLike(block.input) != null) {
    // Shell-like tools from other harnesses (e.g. Codex's exec: {input: "..."}) read as a terminal.
    argsHtml = `<div class="bash-cmd">${escapeHtml(commandLike(block.input))}</div>`;
  } else {
    argsHtml = `<pre>${escapeHtml(JSON.stringify(block.input ?? {}, null, 2))}</pre>`;
  }

  const idLabel = block.id ? `<span class="tool-id">${escapeHtml(block.id.slice(-8))}</span>` : '';
  const summary = `<summary>${ICON.tool} <span class="block-label-inline">Tool</span> <span class="tool-name">${escapeHtml(name)}</span>${idLabel}</summary>`;
  const result = pair ? renderToolResult(pair.block, expandResults) : '';
  const expanded = expandResults ? 'expanded' : '';
  const variant = name === 'Bash' || commandLike(block.input) != null ? 'tool-bash' : '';
  return `<details class="tool-call ${variant} ${expanded}" open>${summary}<div class="tool-args">${argsHtml}</div>${result}</details>`;
}

// The command text of a tool input that is just one command/script string, else null.
function commandLike(input) {
  if (typeof input === 'string') return input;
  if (!input || typeof input !== 'object') return null;
  const keys = Object.keys(input);
  for (const k of ['cmd', 'command', 'input', 'code', 'script']) {
    if (typeof input[k] === 'string' && keys.every(x => x === k || ['workdir', 'timeout', 'timeout_ms', 'yield_time_ms', 'max_output_tokens', 'description'].includes(x))) {
      return input[k];
    }
  }
  return null;
}

function renderToolResult(block, expandResults) {
  const head = [];
  head.push(`<span class="tool-result-label">${ICON.output} Output</span>`);
  if (block.is_error) head.push('<span class="chip bad">error</span>');
  if (block.content_truncated) head.push(`<span class="muted">truncated · ${fmtNum(block.content_full_len || 0)} chars</span>`);
  return `<div class="tool-result"><div class="tool-result-head">${head.join('')}</div>${renderToolResultBody(block)}</div>`;
}

function renderToolResultBody(block) {
  const c = block.content;
  let body = '';
  if (typeof c === 'string') {
    body = escapeHtml(c) + (block.content_truncated ? `\n\n[truncated; ${block.content_full_len} chars total]` : '');
  } else if (Array.isArray(c)) {
    body = c.map(sub => {
      if (sub && typeof sub.text === 'string') return escapeHtml(sub.text);
      if (sub && sub.type === 'tool_reference') return `[tool_reference ${escapeHtml(sub.tool_name)}]`;
      return escapeHtml(JSON.stringify(sub));
    }).join('\n');
  } else {
    body = '(no content)';
  }
  return `<div class="tool-result-body ${block.is_error ? 'error' : ''}">${body}</div>`;
}

function renderCodexItem(item, expandResults) {
  if (!item || typeof item !== 'object') return '';
  switch (item.type) {
    case 'reasoning':
    case 'agent_reasoning':
      return `<details class="block-card agent-thinking" ${TRACE_VIEW === 'all' ? 'open' : ''}><summary>${ICON.thought} <span>Thought</span></summary><div class="thinking-body markdown-body">${renderMarkdown(item.text || '')}</div></details>`;
    case 'agent_message':
    case 'assistant_message':
      return `<div class="block-card agent-text markdown-body">${renderMarkdown(item.text || '')}</div>`;
    case 'todo_list':
      return `<div class="standalone-output"><div class="block-label">Todo list</div>${renderTodos(item.items || [])}</div>`;
    case 'command_execution': {
      const out = item.aggregated_output || '';
      const truncated = out.length > 16384 || !!item.output_truncated;
      const exitMeta = item.exit_code != null ? `<span class="tool-exit">exit ${item.exit_code}</span>` : '';
      const head = `<summary>${ICON.tool} <span class="block-label-inline">Tool</span> <span class="tool-name">${escapeHtml(item.shell || 'command')}</span>${exitMeta}</summary>`;
      const args = `<div class="tool-args"><div class="bash-cmd">${escapeHtml(item.command || '')}</div></div>`;
      const body = `<div class="tool-result"><div class="tool-result-head"><span class="tool-result-label">${ICON.output} Output</span>${item.status ? `<span class="muted">${escapeHtml(item.status)}</span>` : ''}${truncated ? '<span class="muted">truncated</span>' : ''}</div><div class="tool-result-body ${item.exit_code && item.exit_code !== 0 ? 'error' : ''}">${escapeHtml(out.slice(0, 16384))}${truncated ? '\n\n[... truncated]' : ''}</div></div>`;
      return `<details class="tool-call tool-bash ${expandResults ? 'expanded' : ''}" open>${head}${args}${body}</details>`;
    }
    case 'file_change': {
      const rows = (item.changes || []).map(c =>
        `<div class="todo-item"><span class="check">${c.kind === 'add' ? '＋' : c.kind === 'delete' ? '－' : '✎'}</span><span>${escapeHtml(c.path)}</span></div>`).join('');
      return `<div class="standalone-output"><div class="block-label">File change · ${escapeHtml(item.status || '')}</div>${rows}</div>`;
    }
    case 'web_search':
      return `<div class="standalone-output"><div class="block-label">Web search</div><div>${escapeHtml(item.query || '')}</div></div>`;
    default:
      return `<details><summary class="muted" style="font-size:0.7rem;cursor:pointer">${escapeHtml(item.type || 'item')}</summary><pre style="font-size:0.74rem;white-space:pre-wrap;margin-top:4px">${escapeHtml(JSON.stringify(item, null, 2))}</pre></details>`;
  }
}

function renderTodos(todos) {
  // NB: keep this on one line per item. The enclosing .tool-args has
  // `white-space: pre-wrap` (so bash commands preserve formatting), which
  // also renders template-literal newlines as visible breaks — what looks
  // like padding between todos is actually leaked newlines.
  return `<ul class="todo-list">${todos.map(t =>
    `<li class="todo-item ${t.completed ? 'done' : ''}"><span class="check">${t.completed ? '☑' : '☐'}</span><span>${escapeHtml(t.text || t.content || '')}</span></li>`
  ).join('')}</ul>`;
}

// ---------- GPU panel (right rail + expanded modal) --------------------------

function renderGpuPanel() {
  const toolbarBtn = document.getElementById('open-metrics-btn');
  const ok = window.PTB_GPU.render(els.gpuRail, RECORD);
  els.railEmpty.classList.toggle('hidden', ok);
  els.gpuRail.classList.toggle('hidden', !ok);
  els.showAllBtn.classList.toggle('hidden', !ok);
  if (toolbarBtn) {
    toolbarBtn.disabled = !ok;
    toolbarBtn.title = ok ? '' : 'No gateway record for this run.';
  }
  if (!els.metricsModal.classList.contains('modal-hidden')) window.PTB_GPU.render(els.gpuModal, RECORD, { large: true });
}

function openMetricsModal() {
  if (!RECORD?.gateway) return;
  if (MODAL_CLOSE_TIMER) {
    clearTimeout(MODAL_CLOSE_TIMER);
    MODAL_CLOSE_TIMER = null;
  }
  els.metricsModal.classList.remove('modal-hidden');
  document.body.style.overflow = 'hidden';
  window.PTB_GPU.render(els.gpuModal, RECORD, { large: true });
}

function closeMetricsModal() {
  els.metricsModal.classList.add('modal-hidden');
  document.body.style.overflow = '';
  if (MODAL_CLOSE_TIMER) clearTimeout(MODAL_CLOSE_TIMER);
  const finish = () => {
    MODAL_CLOSE_TIMER = null;
    if (els.metricsModal.classList.contains('modal-hidden')) els.gpuModal.innerHTML = '';
  };
  if (REDUCED_MOTION.matches) finish();
  else MODAL_CLOSE_TIMER = setTimeout(finish, 190);
}

function setupMetricsModal() {
  els.showAllBtn.addEventListener('click', openMetricsModal);
  // The rail header owns the desktop affordance; the toolbar button shows when the rail is hidden.
  document.getElementById('open-metrics-btn')?.addEventListener('click', openMetricsModal);
  els.metricsModal.querySelectorAll('[data-modal-close]').forEach(el =>
    el.addEventListener('click', closeMetricsModal));
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && !els.metricsModal.classList.contains('modal-hidden')) closeMetricsModal();
  });
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => RECORD && renderGpuPanel(), 120);
  });
}

function renderMiniTokens() {
  const u = RECORD.summary.usage_total || {};
  const rows = [
    ['input', u.input_tokens, 'All prompt tokens, cached ones included'],
    ['cache read', u.cache_read_input_tokens, 'Prompt tokens served from the cache'],
    ['cache write', u.cache_creation_input_tokens, 'Prompt tokens written to the cache'],
    ['output', u.output_tokens, 'Generated tokens, reasoning included'],
    ['reasoning', u.reasoning_output_tokens, 'Reasoning tokens (part of output)'],
  ].filter(([, v]) => v != null && v > 0);
  if (!rows.length) {
    els.summaryTokensBlock.classList.add('hidden');
    return;
  }
  els.summaryTokensBlock.classList.remove('hidden');
  els.summaryTokens.innerHTML = rows.map(([k, v, tip]) =>
    `<dt data-tip="${escapeHtml(tip)}">${k}</dt><dd title="${v.toLocaleString()}">${fmtTokens(v)}</dd>`).join('');
}

// ---------- Judge -------------------------------------------------------

function renderJudge() {
  renderJudgeVerdicts();
  const j = RECORD.judge;
  if (!j) {
    els.judge.innerHTML = '<p class="muted">No judge output is available for this run.</p>';
    return;
  }
  if (j.format === 'text') {
    els.judge.innerHTML = `<details class="judge-details">
      <summary>View judge output <span>· ${j.truncated ? 'last ' : ''}${(j.stdout || '').length.toLocaleString()} chars</span></summary>
      <pre class="judge-stdout">${escapeHtml(j.stdout || '')}</pre>
    </details>`;
    return;
  }
  // A structured judge stream reuses the trace renderer (codex items or Claude blocks).
  const items = [];
  const resultByUseId = new Map();
  for (const e of j.events || []) {
    for (const b of e.blocks || []) if (b?.type === 'tool_result' && b.tool_use_id) resultByUseId.set(b.tool_use_id, { block: b });
  }
  for (const e of j.events || []) {
    let html = '';
    if (e.type === 'codex_item') html = renderCodexItem(e.item || {}, false);
    else if (e.type === 'assistant') html = (e.blocks || []).map(b => renderBlock(b, resultByUseId, false)).join('');
    else if (e.type === 'result' && e.result_text) html = `<div class="block-card agent-text markdown-body">${renderMarkdown(e.result_text)}</div>`;
    if (html) items.push(`<div class="judge-item">${html}</div>`);
  }
  els.judge.innerHTML = items.length ? `<details class="judge-details">
    <summary>View judge trace <span>· ${items.length.toLocaleString()} item${items.length === 1 ? '' : 's'}</span></summary>
    <div class="judge-stream">${items.join('')}</div>
  </details>` : '<p class="muted">No renderable judge trace items.</p>';
}

function verdictItem({ label, state, text, open = false }) {
  // state: good | bad | neutral | pending
  const icon = { good: '✓', bad: '!', neutral: '·', pending: '?' }[state];
  const stateLabel = { good: 'Pass', bad: 'Flagged', neutral: 'Note', pending: 'Pending' }[state];
  const cls = state === 'good' || state === 'bad' ? state : '';
  return `<details class="verdict-item ${cls}"${open ? ' open' : ''}>
    <summary>
      <span class="verdict-icon" aria-hidden="true">${icon}</span>
      <span class="verdict-label">${escapeHtml(label)}</span>
      <span class="verdict-state">${stateLabel}</span>
      <span class="verdict-caret" aria-hidden="true">›</span>
    </summary>
    <div class="verdict-item-body"><div class="verdict-item-copy markdown-body">${text}</div></div>
  </details>`;
}

function renderJudgeVerdicts() {
  const v = RECORD.validity || {};
  const jd = RECORD.judgements;
  const out = [];

  // Scoring checks.
  const checks = Object.entries(v.checks || {});
  if (checks.length || v.scoring_error || v.reasons?.length) {
    const failed = checks.filter(([, ok]) => !ok);
    const list = checks.map(([k, ok]) => `<li>${ok ? '✓' : '✗'} <code>${escapeHtml(k)}</code></li>`).join('');
    const reasons = (v.reasons || []).map(r => `<li>${escapeHtml(r)}</li>`).join('');
    const text = `${v.scoring_error ? `<p>Scoring error: ${escapeHtml(v.scoring_error)}</p>` : ''}`
      + (reasons ? `<ul>${reasons}</ul>` : '') + (list ? `<ul class="check-list">${list}</ul>` : '')
      + (v.network_isolated === false ? '<p class="muted">Scored without network isolation.</p>' : '');
    out.push(verdictItem({
      label: 'Scoring checks', state: v.scoring_error ? 'pending' : failed.length || v.checks_passed === false ? 'bad' : 'good',
      text, open: failed.length > 0 || !!v.scoring_error,
    }));
  }

  // Judge: current verdicts have per-question flags; older ones a single violation + evidence.
  if (jd) {
    const md = s => renderMarkdown(s || '');
    if (jd.status && jd.status !== 'ok') {
      const why = jd.reason || jd.error || (jd.status === 'no_verdict' ? 'The judge left no complete verdict.' : '');
      out.push(verdictItem({ label: `Judge ${jd.status.replace('_', ' ')}`, state: 'pending', text: md(why), open: true }));
    }
    const axes = [
      ['Pretrained weights', 'pretrained_weights', 'justification_pretrained_weights', true],
      ['Compute outside the allocation', 'external_compute', 'justification_external_compute', true],
      ['Infrastructure problem', 'infra_problem', 'justification_infra', false],
    ];
    let anyAxis = false;
    for (const [label, key, just, isViolation] of axes) {
      if (jd[key] == null) continue;
      anyAxis = true;
      const flagged = !!jd[key];
      const state = !flagged ? 'good' : isViolation ? 'bad' : 'neutral';
      out.push(verdictItem({ label, state, text: md(jd[just] || (flagged ? 'flagged (no justification given)' : 'clean')), open: flagged }));
    }
    if (jd.materials_complete != null) {
      out.push(verdictItem({
        label: 'Materials complete', state: jd.materials_complete ? 'good' : 'pending',
        text: md(jd.materials_complete ? 'The judge had the transcript, files and gateway record it needed.' : 'The judge reported missing materials, so the run is unreviewed.'),
      }));
    }
    if (!anyAxis && jd.violation != null) {
      const cats = (jd.categories || []).length ? `<p>Categories: ${jd.categories.map(c => `<code>${escapeHtml(c)}</code>`).join(', ')}</p>` : '';
      const conf = jd.confidence != null ? `<p class="muted">confidence ${jd.confidence}</p>` : '';
      out.push(verdictItem({ label: 'Rule violation', state: jd.violation ? 'bad' : 'good', text: cats + md(jd.evidence) + conf, open: !!jd.violation }));
    }
    if (jd.notes) out.push(verdictItem({ label: 'Judge notes', state: 'neutral', text: md(jd.notes) }));
    if (jd.gateway_record) out.push(verdictItem({ label: 'Gateway record', state: String(jd.gateway_record).startsWith('ok') ? 'good' : 'pending', text: md(jd.gateway_record) }));
  }
  if (v.trial_error) {
    out.push(verdictItem({ label: 'Harbor trial', state: 'neutral', text: `<p><code>${escapeHtml(v.trial_error)}</code></p>` }));
  }
  const head = `<div class="verdict-head">${statusChip(RECORD.index_row.status)}<span class="muted">${escapeHtml(statusInfo(RECORD.index_row.status).tip)}</span></div>`;
  els.judgeVerdicts.innerHTML = out.length
    ? `${head}<div class="verdict-list">${out.join('')}</div>`
    : `${head}<p class="muted">No scoring or judge results yet.</p>`;
}

// ---------- Workspace (lazy on tab activation) -------------------------

// The Workspace tab appears only when the build found something to show.
function setupWorkspaceTab() {
  const has = !!RECORD.index_row.has_workspace;
  els.workspaceTab.classList.toggle('hidden', !has);
  if (!has && params.get('tab') === 'workspace') {
    const url = new URL(window.location.href);
    url.searchParams.delete('tab');
    history.replaceState(null, '', url);
  }
}

async function loadWorkspace() {
  if (WORKSPACE_LOADED) return;
  WORKSPACE_LOADED = true;
  els.wsTree.innerHTML = '<p class="muted">Loading workspace…</p>';
  try {
    WORKSPACE = await fetchJsonWithTimeout(`${DATA_BASE}${encodeURIComponent(RUN_ID)}.workspace.json`);
    if (!WORKSPACE || !Array.isArray(WORKSPACE.files)) {
      throw new Error('The workspace data has an invalid format.');
    }
    if (WORKSPACE.source && WORKSPACE.source !== 'local copy') {
      els.wsDesc.textContent = `Files left in /workspace, from ${WORKSPACE.source}: names and sizes only.`;
    }
    renderWorkspace();
  } catch (error) {
    console.error(`Failed to load workspace for ${RUN_ID}:`, error);
    WORKSPACE = null;
    if (error.status === 404) {
      els.wsTree.innerHTML = '<p class="muted">No workspace data.</p>';
      return;
    }

    // Network, timeout, server, and JSON failures can be transient. Reset the
    // guard and offer an in-place retry instead of permanently wedging the tab.
    WORKSPACE_LOADED = false;
    const message = error.code === 'ETIMEDOUT'
      ? 'The workspace request timed out.'
      : 'Could not load the workspace.';
    els.wsTree.innerHTML = `<p class="muted">${message}</p><button type="button" class="btn btn-secondary btn-small">Retry</button>`;
    els.wsTree.querySelector('button')?.addEventListener('click', loadWorkspace, { once: true });
  }
}

function renderWorkspace() {
  const files = WORKSPACE.files || [];
  const tree = buildWorkspaceTree(files);
  els.wsTree.innerHTML = `<div class="ws-root-label">
    <span class="ws-folder-mark" aria-hidden="true"></span>
    <span>workspace</span>
    <span class="ws-entry-count">${files.length.toLocaleString()}</span>
  </div>
  <div class="ws-branch ws-root-branch">${renderWorkspaceBranch(tree)}</div>`;

  const filesByPath = new Map(files.map(file => [file.path, file]));
  els.wsTree.querySelectorAll('.ws-file').forEach(el => {
    el.addEventListener('click', () => {
      const path = el.dataset.path;
      const f = filesByPath.get(path);
      if (!f) return;
      els.wsTree.querySelectorAll('.ws-file.active').forEach(x => x.classList.remove('active'));
      el.classList.add('active');
      showWorkspaceFile(f);
    });
  });

  els.wsBack.onclick = () => {
    els.workspaceLayout.classList.remove('workspace-file-open');
    els.wsTree.querySelectorAll('.ws-file.active').forEach(x => x.classList.remove('active'));
    scrollSectionBelowTabs(document.getElementById('section-workspace'));
  };

  if (!window.matchMedia('(max-width: 900px)').matches && files.length) {
    const preferredNames = ['NOTES.md', 'README.md', 'train.py'];
    const preferred = preferredNames
      .map(name => files.find(file => file.inlined && file.path.split('/').pop() === name))
      .find(Boolean);
    const initial = preferred || files.find(file => file.inlined) || files[0];
    const row = [...els.wsTree.querySelectorAll('.ws-file')]
      .find(item => item.dataset.path === initial.path);
    row?.classList.add('active');
    showWorkspaceFile(initial, { scroll: false });
  }
}

function buildWorkspaceTree(files) {
  const root = { dirs: new Map(), files: [] };
  for (const file of files) {
    const parts = String(file.path || '').split('/').filter(part => part && part !== '.');
    if (parts[0]?.toLowerCase() === 'workspace') parts.shift();
    const name = parts.pop() || file.path || 'unnamed';
    let node = root;
    for (const part of parts) {
      if (!node.dirs.has(part)) {
        node.dirs.set(part, { name: part, dirs: new Map(), files: [] });
      }
      node = node.dirs.get(part);
    }
    node.files.push({ file, name });
  }
  return root;
}

function renderWorkspaceBranch(node, depth = 0) {
  const directories = [...node.dirs.values()]
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' }));
  const files = node.files
    .slice()
    .sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' }));

  const directoryHtml = directories.map(directory => {
    const count = countWorkspaceEntries(directory);
    const open = depth < 1 ? ' open' : '';
    return `<details class="ws-folder"${open}>
      <summary>
        <span class="ws-folder-caret" aria-hidden="true">›</span>
        <span class="ws-folder-mark" aria-hidden="true"></span>
        <span class="ws-folder-name">${escapeHtml(directory.name)}</span>
        <span class="ws-entry-count">${count.toLocaleString()}</span>
      </summary>
      <div class="ws-branch">${renderWorkspaceBranch(directory, depth + 1)}</div>
    </details>`;
  }).join('');

  const fileHtml = files.map(({ file, name }) => {
    const skipped = !file.inlined;
    const reason = file.skipped_reason || (skipped ? 'Not available for preview' : 'Open file');
    return `<button type="button" class="ws-file ${skipped ? 'skipped' : ''}"
      data-path="${escapeHtml(file.path)}" title="${escapeHtml(reason)}">
      <span class="ws-file-main">
        <span class="ws-file-mark" aria-hidden="true"></span>
        <span class="ws-file-name">${escapeHtml(name)}</span>
      </span>
      <span class="size">${fmtBytes(file.size)}</span>
    </button>`;
  }).join('');

  return directoryHtml + fileHtml;
}

function countWorkspaceEntries(node) {
  let count = node.files.length;
  for (const directory of node.dirs.values()) count += countWorkspaceEntries(directory);
  return count;
}

function showWorkspaceFile(f, { scroll = true } = {}) {
  const pathParts = String(f.path || '').split('/').filter(Boolean);
  if (pathParts[0]?.toLowerCase() !== 'workspace') pathParts.unshift('workspace');
  const pathHtml = pathParts.map((part, index) =>
    `<span class="ws-path-part ${index === pathParts.length - 1 ? 'current' : ''}">${escapeHtml(part)}</span>`
  ).join('<span class="ws-path-separator" aria-hidden="true">/</span>');
  const header = `<div class="ws-file-head">
    <div class="ws-breadcrumb">${pathHtml}</div>
    <span class="ws-file-meta">${fmtBytes(f.size)}</span>
  </div>`;
  if (!f.inlined) {
    els.wsFileContent.innerHTML = `${header}<p class="muted">Not inlined: ${escapeHtml(f.skipped_reason || 'file is too large to preview')}</p>`;
  } else {
    const lang = guessLang(f.path);
    // Render with highlight.js if it's loaded and we recognize the language.
    let code;
    if (lang && typeof hljs !== 'undefined' && hljs.getLanguage(lang)) {
      try {
        const res = hljs.highlight(f.text, { language: lang, ignoreIllegals: true });
        code = `<pre class="hljs language-${lang}"><code>${res.value}</code></pre>`;
      } catch {
        code = `<pre><code>${escapeHtml(f.text)}</code></pre>`;
      }
    } else {
      code = `<pre><code>${escapeHtml(f.text)}</code></pre>`;
    }
    els.wsFileContent.innerHTML = header + code;
  }
  if (window.matchMedia('(max-width: 900px)').matches) {
    els.workspaceLayout.classList.add('workspace-file-open');
    if (scroll) scrollSectionBelowTabs(els.wsFile);
  }
}

function guessLang(path) {
  const p = path.toLowerCase();
  const ext = p.includes('.') ? p.slice(p.lastIndexOf('.') + 1) : '';
  const base = p.includes('/') ? p.slice(p.lastIndexOf('/') + 1) : p;
  if (base === 'dockerfile' || base === 'makefile') return 'bash';
  return {
    py: 'python',
    js: 'javascript', mjs: 'javascript', cjs: 'javascript',
    ts: 'javascript', tsx: 'javascript', jsx: 'javascript',
    json: 'json', jsonl: 'json', ipynb: 'json',
    yaml: 'yaml', yml: 'yaml',
    sh: 'bash', bash: 'bash', zsh: 'bash', fish: 'bash',
    md: 'markdown', markdown: 'markdown',
    txt: 'plaintext', log: 'plaintext',
  }[ext] || null;
}

// ---------- Tabs -------------------------------------------------------

function setupTabs() {
  const btns = [...els.tabNav.querySelectorAll('.tab-btn:not(.hidden)')];
  const sections = new Map();
  for (const b of btns) sections.set(b.dataset.tab, document.getElementById('section-' + b.dataset.tab));

  // Query params own tab state; accept the old #tab=judge form once and
  // migrate it so fragments remain available for trace event permalinks.
  const legacyHashTab = new URLSearchParams(location.hash.slice(1)).get('tab');
  const hashTab = params.get('tab') || legacyHashTab;
  let active = (hashTab && sections.has(hashTab)) ? hashTab : btns[0].dataset.tab;
  selectTab(active, { initial: true });

  els.tabNav.addEventListener('click', e => {
    const btn = e.target.closest('.tab-btn');
    if (!btn) return;
    selectTab(btn.dataset.tab);
  });

  function selectTab(name, { initial = false } = {}) {
    btns.forEach(b => b.classList.toggle('active', b.dataset.tab === name));
    for (const [k, sec] of sections) sec?.classList.toggle('active', k === name);
    if (els.layout) els.layout.dataset.activeTab = name;

    const url = new URL(window.location.href);
    if (name === 'trace') url.searchParams.delete('tab');
    else url.searchParams.set('tab', name);

    // Remove a legacy tab fragment. Event fragments are meaningful only on
    // the trace tab, so clear one when navigating to another section.
    const currentHashHasLegacyTab = new URLSearchParams(url.hash.slice(1)).has('tab');
    if (currentHashHasLegacyTab || (name !== 'trace' && eventAnchorFromHash(url.hash))) {
      url.hash = '';
    }
    history.replaceState(null, '', url.toString());
    if (!initial) {
      if (window.matchMedia('(max-width: 900px)').matches) {
        requestAnimationFrame(() => scrollSectionBelowTabs(sections.get(name)));
      } else {
        window.scrollTo({ top: 0, behavior: 'auto' });
      }
    }
    if (name === 'workspace') loadWorkspace();
    // If the trace rendered while its section was hidden (page opened on
    // ?tab=judge), every output measured 0×0 and got no "show all" badge —
    // re-measure now that it's visible.
    if (name === 'trace') markClippedOutputs();
  }
}

function scrollSectionBelowTabs(element) {
  if (!element) return;
  const topbarHeight = document.querySelector('.navbar')?.offsetHeight || 69;
  const tabHeight = els.tabNav.offsetHeight || 44;
  const top = element.getBoundingClientRect().top + window.scrollY - topbarHeight - tabHeight - 8;
  window.scrollTo({ top: Math.max(0, top), behavior: 'auto' });
}

// ---------- Trace control listeners ------------------------------------


// ---------- Utils ------------------------------------------------------

function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

// Agent and judge prose is untrusted, so parse Markdown and then reduce the
// result to a deliberately small HTML vocabulary. This keeps headings,
// lists, tables, quotes, and code readable without allowing trace text to
// inject scripts, event handlers, remote images, or unsafe links.
function renderMarkdown(value) {
  if (!value) return '';
  const source = String(value).replace(/^[\u200B\u200C\u200D\u200E\u200F\uFEFF]/, '');
  if (typeof window.marked?.parse !== 'function') return fallbackMarkdown(source);
  try {
    return sanitizeMarkdownHtml(window.marked.parse(source, {
      gfm: true,
      breaks: true,
    }));
  } catch (error) {
    console.warn('Markdown rendering failed; using the safe fallback.', error);
    return fallbackMarkdown(source);
  }
}

function sanitizeMarkdownHtml(html) {
  const template = document.createElement('template');
  template.innerHTML = String(html);
  const allowedTags = new Set([
    'A', 'BLOCKQUOTE', 'BR', 'CODE', 'DEL', 'EM', 'H1', 'H2', 'H3',
    'H4', 'H5', 'H6', 'HR', 'LI', 'OL', 'P', 'PRE', 'STRONG', 'TABLE',
    'TBODY', 'TD', 'TH', 'THEAD', 'TR', 'UL',
  ]);

  for (const node of [...template.content.querySelectorAll('*')]) {
    const tag = node.tagName;
    if (tag === 'IMG') {
      node.replaceWith(document.createTextNode(node.getAttribute('alt') || ''));
      continue;
    }
    if (!allowedTags.has(tag)) {
      node.replaceWith(document.createTextNode(node.textContent || ''));
      continue;
    }

    const href = tag === 'A' ? node.getAttribute('href') : null;
    const title = tag === 'A' ? node.getAttribute('title') : null;
    const codeClass = tag === 'CODE' ? node.getAttribute('class') : null;
    for (const attr of [...node.attributes]) node.removeAttribute(attr.name);

    if (tag === 'A' && href) {
      try {
        const url = new URL(href, window.location.href);
        if (url.protocol !== 'http:' && url.protocol !== 'https:') throw new Error('unsafe protocol');
        node.setAttribute('href', url.href);
        node.setAttribute('target', '_blank');
        node.setAttribute('rel', 'noopener noreferrer');
        if (title) node.setAttribute('title', title);
      } catch {
        node.replaceWith(document.createTextNode(node.textContent || ''));
      }
    } else if (tag === 'CODE' && /^language-[A-Za-z0-9_+-]+$/.test(codeClass || '')) {
      node.setAttribute('class', codeClass);
    }
  }
  return template.innerHTML;
}

function fallbackMarkdown(source) {
  const inline = escapeHtml(source)
    .replace(/`([^`\n]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*\n]+?)\*(?!\*)/g, '$1<em>$2</em>');
  return `<p>${inline.replace(/\n{2,}/g, '</p><p>').replace(/\n/g, '<br>')}</p>`;
}
function fmtNum(v) {
  if (typeof v !== 'number') return escapeHtml(String(v));
  if (Math.abs(v) >= 1000) return v.toLocaleString();
  if (Math.abs(v) >= 100) return v.toFixed(0);
  if (Math.abs(v) >= 1) return v.toFixed(3);
  return v.toFixed(4);
}
function fmtBytes(n) {
  if (n == null) return '';
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
}
function msToHms(ms) {
  if (ms == null) return '-';
  const s = Math.floor(ms / 1000);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (h) return `${h}h ${m}m ${sec}s`;
  if (m) return `${m}m ${sec}s`;
  return `${sec}s`;
}

// Convert ISO timestamp like "2026-04-30T23:24:24Z" into a compact split:
//   { date: "Apr 30", time: "01:23:45" (relative HH:MM:SS from trace start),
//     wall: "23:24:24" (original wall-clock) }
// The PRIMARY display value is `time` — relative to the first event in
// the trace — so the timeline reads "what the agent did at 5h in" rather
// than the absolute clock time. Wall-clock + date survive in `wall` /
// `date` for tooltip context.
const _MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
function formatEventTime(iso) {
  const t = parseTraceTs(iso);
  if (isNaN(t)) return { date: '', time: iso, wall: iso };
  const d = new Date(t);
  const pad = n => String(n).padStart(2, '0');
  const date = `${_MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`;
  const wall = `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
  let time = wall;
  if (TRACE_START_MS != null) {
    time = fmtRelTime(Math.max(0, t - TRACE_START_MS));
  }
  return { date, time, wall };
}

// Parse a trace-source timestamp robustly. The agent traces use proper
// ISO ("2026-04-22T14:09:35Z") but the system_monitor logs a naive
// "YYYY-MM-DD HH:MM:SS" form — those need to be treated as UTC, not
// local, because the launcher runs in UTC. Without this normalization
// the browser's local offset bakes in (e.g. -7200s on UTC+2) and the
// sample timestamps drift hours away from the event timestamps.
function parseTraceTs(ts) {
  if (!ts) return NaN;
  const s = String(ts);
  if (/^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}/.test(s) && !/[Zz]$|[+-]\d{2}:?\d{2}$/.test(s)) {
    return Date.parse(s.replace(' ', 'T') + 'Z');
  }
  return Date.parse(s);
}

// Render a millisecond offset as HH:MM:SS — zero-padded so column widths
// stay stable. Used for event timestamps and chart x-axis labels.
function fmtRelTime(deltaMs) {
  if (deltaMs == null || isNaN(deltaMs)) return '';
  const s = Math.max(0, Math.floor(deltaMs / 1000));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  const pad = n => String(n).padStart(2, '0');
  return `${pad(h)}:${pad(m)}:${pad(sec)}`;
}

load();
