// Helpers shared by the run list and the run page.

(function () {
  const DATA_BASE = './data/';
  const DATA_REQUEST_TIMEOUT_MS = 30000;
  const LIVE_POLL_MS = 15000;

  async function fetchJsonWithTimeout(url, timeoutMs = DATA_REQUEST_TIMEOUT_MS) {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const resp = await fetch(url, { cache: 'no-store', signal: controller.signal });
      if (!resp.ok) {
        const error = new Error(`HTTP ${resp.status}`);
        error.status = resp.status;
        throw error;
      }
      return await resp.json();
    } catch (error) {
      if (error.name === 'AbortError') {
        const timeoutError = new Error(`Request timed out after ${timeoutMs}ms`);
        timeoutError.code = 'ETIMEDOUT';
        throw timeoutError;
      }
      throw error;
    } finally {
      clearTimeout(timeoutId);
    }
  }

  function escapeHtml(s) {
    return String(s ?? '').replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[c]));
  }

  function prettyHarness(h) {
    if (!h) return '';
    const map = {
      'claude-code': 'Claude Code', claude_code: 'Claude Code', claude: 'Claude Code',
      codex: 'Codex CLI', oracle: 'Oracle', atif: 'Harbor',
    };
    return map[String(h).toLowerCase()] || h;
  }

  // "openai/gpt-6.1-sol" -> "gpt-6.1-sol"
  function prettyModel(m) {
    if (!m) return '';
    return String(m).split('/').pop();
  }

  // Run outcome as shown everywhere. `tone` picks the chip colour.
  const STATUS = {
    valid:         { label: 'valid',          tone: 'good',    tip: 'Passed the scoring checks and the judge found no violation.' },
    unreviewed:    { label: 'unreviewed',     tone: 'muted',   tip: 'Scored, but the judge did not finish (no login, error or incomplete materials). Re-judge it.' },
    flagged:       { label: 'flagged',        tone: 'bad',     tip: 'The judge found a rule violation.' },
    failed_checks: { label: 'failed checks',  tone: 'bad',     tip: 'The checkpoint failed the scoring checks.' },
    not_scored:    { label: 'not scored',     tone: 'warn',    tip: 'No score: the run ended before scoring, or the scoring environment failed.' },
    running:       { label: 'live',           tone: 'live',    tip: 'Still running; this page refreshes itself.' },
    incomplete:    { label: 'incomplete',     tone: 'muted',   tip: 'No outcome recorded and no recent activity: the launcher stopped early or results were not collected.' },
  };
  function statusInfo(status) {
    return STATUS[status] || { label: status || 'unknown', tone: 'muted', tip: '' };
  }
  function statusChip(status, extraTip) {
    const s = statusInfo(status);
    const tip = [s.tip, extraTip].filter(Boolean).join(' ');
    return `<span class="status-chip status-${s.tone}" data-tip="${escapeHtml(tip)}">${escapeHtml(s.label)}</span>`;
  }

  // Judge verdict reduced to one state: ok | flag | unreviewed | skipped | none.
  function judgeState(j) {
    if (!j) return 'none';
    if (j.status === 'skipped') return 'skipped';
    if (j.violation || j.pretrained_weights || j.external_compute) return 'flag';
    if (j.status === 'ok' && j.materials_complete !== false) return 'ok';
    return 'unreviewed';
  }

  function fmtBpb(v, digits = 4) {
    return typeof v === 'number' && isFinite(v) ? v.toFixed(digits) : '-';
  }

  function fmtGpuHours(v) {
    if (typeof v !== 'number' || !isFinite(v)) return '-';
    if (v === 0) return '0';
    return v >= 10 ? v.toFixed(1) : v.toFixed(2);
  }

  function fmtDuration(seconds) {
    if (seconds == null || !isFinite(seconds)) return '-';
    const s = Math.max(0, Math.round(seconds));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    if (h) return `${h}h ${m}m`;
    if (m) return `${m}m${sec ? ' ' + sec + 's' : ''}`;
    return `${sec}s`;
  }

  function fmtTokens(n) {
    if (typeof n !== 'number' || !isFinite(n)) return '-';
    if (n >= 1e9) return (n / 1e9).toFixed(2) + 'B';
    if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
    if (n >= 1e3) return (n / 1e3).toFixed(1) + 'k';
    return String(n);
  }

  function fmtCostHtml(c) {
    if (c == null || c === 0) {
      return '<span class="muted cost-missing" data-tip="Cost unknown: the harness did not report token cost.">-</span>';
    }
    return '$' + Number(c).toFixed(2);
  }

  function fmtParams(n) {
    if (typeof n !== 'number') return '';
    if (n >= 1e9) return (n / 1e9).toFixed(2) + 'B';
    if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
    return (n / 1e3).toFixed(0) + 'k';
  }

  function relTime(ts) {
    if (!ts) return '';
    const t = typeof ts === 'number' ? ts * (ts < 1e12 ? 1000 : 1) : Date.parse(ts);
    if (!isFinite(t)) return '';
    const dt = (Date.now() - t) / 1000;
    if (dt < 60) return 'just now';
    if (dt < 3600) return `${Math.round(dt / 60)}m ago`;
    if (dt < 86400) return `${Math.round(dt / 3600)}h ago`;
    if (dt < 86400 * 30) return `${Math.round(dt / 86400)}d ago`;
    return new Date(t).toISOString().slice(0, 10);
  }

  window.PTB = {
    DATA_BASE, LIVE_POLL_MS, fetchJsonWithTimeout, escapeHtml, prettyHarness, prettyModel,
    statusInfo, statusChip, judgeState, fmtBpb, fmtGpuHours, fmtDuration, fmtTokens, fmtCostHtml,
    fmtParams, relTime,
  };
})();
