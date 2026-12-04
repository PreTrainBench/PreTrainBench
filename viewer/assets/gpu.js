// GPU panel for the run page: a swimlane of the gateway's GPU jobs over wall-clock time and a
// GPU-hours-spent line under it. Plain SVG, no chart library.
//
// Swimlane: x = time since the run started; each job is a bar whose height is its GPU count,
// stacked under the run's max_gpus cap (dashed line) by first-fit slot packing over the time
// the job held its GPUs against the cap (from admission to its end). Bars are shaded by mean
// GPU utilisation when gpu_metrics exist, outlined red when the job failed, errored or timed
// out; requests the gateway rejected are small marks above the cap.

(function () {
  const { escapeHtml, fmtGpuHours, fmtDuration } = window.PTB;
  const WAIT_LEAD_IN_S = 120;  // show the wait before a job started only above this

  function domain(record, nowS) {
    const gw = record.gateway || {};
    const tl = record.timeline || {};
    const jobs = gw.jobs || [];
    const live = !!record.index_row?.live;
    let t0 = tl.t_start ?? gw.run?.started_at;
    const firstJob = Math.min(...jobs.map(j => j.submitted_at).filter(Number.isFinite));
    if (!Number.isFinite(t0)) t0 = Number.isFinite(firstJob) ? firstJob : nowS;
    if (Number.isFinite(firstJob)) t0 = Math.min(t0, firstJob);
    const ends = [tl.deadline, tl.t_end, live ? nowS : null,
      ...jobs.map(j => j.ended_at ?? j.started_at ?? j.submitted_at)].filter(Number.isFinite);
    let t1 = ends.length ? Math.max(...ends) : t0 + 3600;
    if (t1 - t0 < 60) t1 = t0 + 60;
    return { t0, t1, live };
  }

  // Each job's drawn interval and its slot offset (first fit over the GPU rows).
  function packJobs(jobs, t1Open) {
    const items = jobs.map(j => {
      const start = j.started_at ?? null;
      const held0 = j.submitted_at ?? start;
      const end = j.ended_at ?? (start != null || j.status === 'PENDING' ? t1Open : held0);
      return { job: j, held0, start, end, g: Math.max(1, j.total_gpus || 1) };
    }).filter(it => Number.isFinite(it.held0));
    items.sort((a, b) => a.held0 - b.held0 || a.job.job_id - b.job.job_id);
    const rows = [];  // rows[r] = list of [a, b) intervals already placed
    const free = (r, a, b) => !(rows[r] || []).some(([x, y]) => a < y && x < b);
    let maxRow = 0;
    for (const it of items) {
      const a = it.held0, b = Math.max(it.end, it.held0 + 1);
      let off = 0;
      for (;;) {
        let ok = true;
        for (let r = off; r < off + it.g; r++) if (!free(r, a, b)) { ok = false; break; }
        if (ok) break;
        off++;
      }
      for (let r = off; r < off + it.g; r++) (rows[r] = rows[r] || []).push([a, b]);
      it.row = off;
      maxRow = Math.max(maxRow, off + it.g);
    }
    return { items, maxRow };
  }

  function niceStep(span, maxTicks) {
    const steps = [300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400];
    return steps.find(s => span / s <= maxTicks) || steps[steps.length - 1];
  }

  function fmtOffset(s, step) {
    const h = Math.floor(s / 3600), m = Math.round((s % 3600) / 60);
    if (step >= 3600 && m === 0) return `${h}h`;
    return `${h}:${String(m).padStart(2, '0')}`;
  }

  function tickAnchor(s, xx, right) {
    return s === 0 ? 'start' : xx > right - 14 ? 'end' : 'middle';
  }

  function jobTip(it, util, live) {
    const j = it.job;
    const lines = [`job ${j.job_id} · ${j.name || ''}`];
    const shape = `${j.total_gpus} GPU${j.total_gpus === 1 ? '' : 's'}` + (j.nodes > 1 ? ` (${j.nodes} nodes × ${j.gpus})` : '');
    const ran = j.started_at != null ? fmtDuration((j.ended_at ?? it.end) - j.started_at) : 'never started';
    lines.push(`${shape} · ${ran}`);
    lines.push(`${j.status}${j.returncode != null ? ` (rc ${j.returncode})` : ''}: ${j.end_reason || ''}`);
    if (j.charged_gpu_hours != null && j.ended_at != null) lines.push(`${fmtGpuHours(j.charged_gpu_hours)} GPU-h charged`);
    else if (j.started_at != null && live) lines.push(`${fmtGpuHours(j.total_gpus * (j.rate || 1) * (it.end - j.started_at) / 3600)} GPU-h so far`);
    if (j.started_at != null && j.submitted_at != null && j.started_at - j.submitted_at > WAIT_LEAD_IN_S) {
      lines.push(`waited ${fmtDuration(j.started_at - j.submitted_at)} to start`);
    }
    if (util?.mean_util_pct != null) lines.push(`mean GPU util ${Math.round(util.mean_util_pct)}%`);
    if (util?.max_mem_used_mib != null) lines.push(`peak GPU memory ${(util.max_mem_used_mib / 1024).toFixed(1)} GiB`);
    if (j.flags?.length) lines.push(`flags: ${j.flags.join(', ')}`);
    if (j.command) lines.push(`$ ${j.command.length > 140 ? j.command.slice(0, 137) + '…' : j.command}`);
    return lines.join('\n');
  }

  function swimlaneSvg(record, width, large, nowS) {
    const gw = record.gateway;
    const { t0, t1, live } = domain(record, nowS);
    const cap = gw.run?.max_gpus || null;
    const { items, maxRow } = packJobs(gw.jobs || [], live ? nowS : t1);
    const rejections = gw.rejections || [];
    const rowsShown = Math.max(cap || 0, maxRow, 1);
    const plotH = large ? Math.min(320, Math.max(120, rowsShown * 24)) : Math.min(140, Math.max(64, rowsShown * 16));
    const rowH = plotH / rowsShown;
    const padL = 24, padR = 10, padT = rejections.length ? 16 : 10, axisH = 18;
    const plotW = Math.max(60, width - padL - padR);
    const bottom = padT + plotH;
    const H = bottom + axisH;
    const x = t => padL + ((t - t0) / (t1 - t0)) * plotW;
    const yRow = r => bottom - r * rowH;
    const util = record.gpu_metrics?.by_job || null;
    const out = [];

    out.push(`<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" class="gpu-plot-bg"/>`);
    // Time axis.
    const step = niceStep(t1 - t0, large ? 9 : 4);
    for (let s = 0; s <= t1 - t0 + 1; s += step) {
      const xx = x(t0 + s);
      out.push(`<line x1="${xx}" x2="${xx}" y1="${padT}" y2="${bottom}" class="gpu-grid"/>`);
      out.push(`<text x="${xx}" y="${H - 4}" class="gpu-tick" text-anchor="${tickAnchor(s, xx, padL + plotW)}">${fmtOffset(s, step)}</text>`);
    }
    // Wall-clock deadline and, if earlier, the agent's exit; "now" while live.
    const tl = record.timeline || {};
    if (Number.isFinite(tl.t_end) && Number.isFinite(tl.deadline) && tl.t_end < tl.deadline - 60 && !live) {
      out.push(`<line x1="${x(tl.t_end)}" x2="${x(tl.t_end)}" y1="${padT}" y2="${bottom}" class="gpu-marker" data-tip="agent exited at ${fmtOffset(tl.t_end - t0, 60)}"/>`);
    }
    if (live) {
      out.push(`<line x1="${x(nowS)}" x2="${x(nowS)}" y1="${padT - 4}" y2="${bottom}" class="gpu-now" data-tip="now"/>`);
    }

    for (const it of items) {
      const j = it.job;
      const yTop = yRow(it.row + it.g), h = it.g * rowH;
      const u = util ? util[String(j.job_id)] : null;
      const tip = escapeHtml(jobTip(it, u, live));
      if (j.started_at != null && j.submitted_at != null && j.started_at - j.submitted_at > WAIT_LEAD_IN_S) {
        const xa = x(j.submitted_at), xb = x(j.started_at);
        out.push(`<rect x="${xa}" y="${yTop + 0.5}" width="${Math.max(1, xb - xa)}" height="${Math.max(1, h - 1)}" class="gpu-wait" data-tip="${tip}"/>`);
      }
      if (j.started_at == null && j.ended_at == null) {  // admitted, still waiting for its machines
        const xa = x(j.submitted_at), xb = Math.max(x(it.end), xa + 2.5);
        out.push(`<rect x="${xa}" y="${yTop + 0.5}" width="${xb - xa}" height="${Math.max(1, h - 1)}" class="gpu-wait" data-tip="${tip}"/>`);
        continue;
      }
      const s = j.started_at ?? j.submitted_at;
      const xa = x(s), xb = Math.max(x(it.end), xa + 2.5);
      let style = '';
      if (util) {
        const pct = u?.mean_util_pct;
        style = pct != null ? ` style="fill-opacity:${(0.15 + 0.8 * Math.min(100, Math.max(0, pct)) / 100).toFixed(2)}"` : '';
      }
      const cls = ['gpu-job', util && u?.mean_util_pct != null ? 'gpu-job-util' : 'gpu-job-plain',
        j.failed ? 'gpu-job-failed' : '', j.ended_at == null ? 'gpu-job-open' : ''].filter(Boolean).join(' ');
      const gap = xb - xa > 4 ? 0.6 : 0;  // keeps back-to-back jobs apart
      out.push(`<rect x="${xa + gap}" y="${yTop + 0.5}" width="${xb - xa - 2 * gap}" height="${Math.max(1, h - 1)}" rx="1.5" class="${cls}"${style} data-tip="${tip}"/>`);
      if (j.nodes > 1 && j.gpus) {
        for (let k = 1; k < j.nodes; k++) {
          const yy = yRow(it.row + k * j.gpus);
          out.push(`<line x1="${xa + 1}" x2="${xb - 1}" y1="${yy}" y2="${yy}" class="gpu-node-div"/>`);
        }
      }
      if (large && xb - xa > 46 && h >= 12) {
        out.push(`<text x="${xa + 4}" y="${yTop + Math.min(h / 2 + 4, 14)}" class="gpu-job-label">${escapeHtml(String(j.name || j.job_id).slice(0, Math.floor((xb - xa - 8) / 6.5)))}</text>`);
      }
    }

    // Cap line and its label; y labels.
    if (cap) {
      const yc = yRow(cap);
      out.push(`<line x1="${padL}" x2="${padL + plotW}" y1="${yc}" y2="${yc}" class="gpu-cap"/>`);
      out.push(`<text x="${padL - 4}" y="${yc + 3.5}" class="gpu-tick" text-anchor="end">${cap}</text>`);
    }
    out.push(`<text x="${padL - 4}" y="${bottom}" class="gpu-tick" text-anchor="end">0</text>`);
    for (const r of rejections) {
      if (!Number.isFinite(r.t)) continue;
      const xx = x(r.t), yy = (cap ? yRow(cap) : padT) - 3;
      const tip = escapeHtml(`rejected at ${fmtOffset(r.t - t0, 60)}: ${r.total_gpus} GPU${r.total_gpus === 1 ? '' : 's'}`
        + `${r.timeout_s ? ` × ${fmtDuration(r.timeout_s)}` : ''}${r.name ? ` (${r.name})` : ''}\n${r.reason || ''}`);
      out.push(`<path d="M${xx - 3.5},${yy - 6} L${xx + 3.5},${yy - 6} L${xx},${yy} Z" class="gpu-reject" data-tip="${tip}"/>`);
    }
    return { svg: `<svg class="gpu-swimlane" width="${width}" height="${H}" viewBox="0 0 ${width} ${H}" role="img" aria-label="GPU jobs over time">${out.join('')}</svg>`, t0, t1, padL, padR, plotW };
  }

  // GPU-hours used: the gateway's settled figure, plus running jobs' time so far while live (at
  // each job's rate, in runs that offer several GPU types).
  function usedGpuHours(record, nowS) {
    const gw = record.gateway;
    if (gw.has_report || !record.index_row?.live) return gw.used_gpu_hours ?? 0;
    return (gw.jobs || []).reduce((acc, j) => acc + (j.ended_at != null ? (j.charged_gpu_hours || 0)
      : j.started_at != null ? (j.total_gpus || 1) * (j.rate || 1) * Math.max(0, nowS - j.started_at) / 3600 : 0), 0);
  }

  function gpuHoursSvg(record, width, large, nowS, frame) {
    const gw = record.gateway;
    const { t0, t1, padL, plotW } = frame;
    const live = !!record.index_row?.live;
    const budget = gw.budget_gpu_hours || 0;
    const jobs = (gw.jobs || []).filter(j => j.started_at != null).map(j => ({
      s: j.started_at, e: j.ended_at ?? (live ? nowS : t1), g: (j.total_gpus || 1) * (j.rate || 1),
    }));
    const pts = [...new Set([t0, t1, ...jobs.flatMap(j => [j.s, j.e])])].filter(t => t >= t0 && t <= t1).sort((a, b) => a - b);
    const used = t => jobs.reduce((acc, j) => acc + j.g * Math.max(0, Math.min(t, j.e) - j.s) / 3600, 0);
    const series = pts.filter(t => !live || t <= nowS).map(t => [t, used(t)]);
    const total = usedGpuHours(record, nowS);
    const yMax = Math.max(budget, total, ...series.map(p => p[1]), 0.01) * 1.12;
    const plotH = large ? 130 : 62, padT = 12, axisH = large ? 18 : 6;
    const H = padT + plotH + axisH, bottom = padT + plotH;
    const x = t => padL + ((t - t0) / (t1 - t0)) * plotW;
    const y = v => bottom - (v / yMax) * plotH;
    const out = [`<rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" class="gpu-plot-bg"/>`];
    if (budget) {
      out.push(`<line x1="${padL}" x2="${padL + plotW}" y1="${y(budget)}" y2="${y(budget)}" class="gpu-budget"/>`);
      out.push(`<text x="${padL + plotW}" y="${y(budget) - 3}" class="gpu-tick" text-anchor="end">budget ${fmtGpuHours(budget)}</text>`);
    }
    out.push(`<text x="${padL - 4}" y="${bottom}" class="gpu-tick" text-anchor="end">0</text>`);
    if (series.length > 1) {
      const line = series.map(([t, v]) => `${x(t).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
      const last = series[series.length - 1];
      out.push(`<polygon points="${x(series[0][0]).toFixed(1)},${bottom} ${line} ${x(last[0]).toFixed(1)},${bottom}" class="gpu-used-area"/>`);
      out.push(`<polyline points="${line}" class="gpu-used-line"/>`);
      out.push(`<circle cx="${x(last[0])}" cy="${y(last[1])}" r="2.5" class="gpu-used-dot" data-tip="${escapeHtml(`${fmtGpuHours(total)} of ${fmtGpuHours(budget)} GPU-hours used`)}"/>`);
    }
    if (large) {
      const step = niceStep(t1 - t0, 9);
      for (let s = 0; s <= t1 - t0 + 1; s += step) {
        out.push(`<text x="${x(t0 + s)}" y="${H - 4}" class="gpu-tick" text-anchor="${tickAnchor(s, x(t0 + s), padL + plotW)}">${fmtOffset(s, step)}</text>`);
      }
    }
    return `<svg class="gpu-hours" width="${width}" height="${H}" viewBox="0 0 ${width} ${H}" role="img" aria-label="GPU-hours used over time">${out.join('')}</svg>`;
  }

  function jobTable(record) {
    const gw = record.gateway;
    const t0 = domain(record, Date.now() / 1000).t0;
    const util = record.gpu_metrics?.by_job || {};
    const rows = (gw.jobs || []).map(j => {
      const wait = j.started_at != null && j.submitted_at != null ? j.started_at - j.submitted_at : null;
      const dur = j.started_at != null ? (j.ended_at ?? Date.now() / 1000) - j.started_at : null;
      const u = util[String(j.job_id)];
      return `<tr class="${j.failed ? 'gpu-row-failed' : ''}">
        <td>${j.job_id}</td><td>${escapeHtml(j.name || '')}</td>
        <td class="num">${j.total_gpus}${j.nodes > 1 ? ` <span class="muted">(${j.nodes}×${j.gpus})</span>` : ''}</td>
        <td class="num">${j.submitted_at != null ? fmtOffset(j.submitted_at - t0, 60) : '-'}</td>
        <td class="num">${wait != null && wait > 1 ? fmtDuration(wait) : '-'}</td>
        <td class="num">${dur != null ? fmtDuration(dur) : '-'}</td>
        <td class="num">${j.ended_at != null ? fmtGpuHours(j.charged_gpu_hours) : '-'}</td>
        <td class="num">${u?.mean_util_pct != null ? Math.round(u.mean_util_pct) + '%' : '-'}</td>
        <td>${escapeHtml(j.status || '')}</td>
        <td class="gpu-reason">${escapeHtml(j.end_reason || '')}</td>
      </tr>`;
    }).join('');
    const rej = (gw.rejections || []).map(r => `<li><span class="muted">${fmtOffset(r.t - t0, 60)}</span> ${r.total_gpus} GPU${r.total_gpus === 1 ? '' : 's'}${r.name ? ` (${escapeHtml(r.name)})` : ''}: ${escapeHtml(r.reason || '')}</li>`).join('');
    return `<div class="gpu-table-wrap"><table class="gpu-table">
      <thead><tr><th>job</th><th>name</th><th class="num">GPUs</th><th class="num">submitted</th><th class="num">wait</th><th class="num">ran</th><th class="num">GPU-h</th><th class="num">util</th><th>status</th><th>end</th></tr></thead>
      <tbody>${rows || '<tr><td colspan="10" class="muted">No jobs.</td></tr>'}</tbody></table></div>
      ${rej ? `<div class="gpu-rejections"><div class="summary-label">Rejected requests</div><ul>${rej}</ul></div>` : ''}`;
  }

  function render(container, record, { large = false } = {}) {
    const gw = record.gateway;
    if (!gw) { container.innerHTML = ''; return false; }
    const nowS = Date.now() / 1000;
    const cs = getComputedStyle(container);
    const inner = container.clientWidth - parseFloat(cs.paddingLeft || 0) - parseFloat(cs.paddingRight || 0);
    const width = Math.max(220, Math.floor(inner || (large ? 900 : 300)));
    const jobs = gw.jobs || [];
    const lane = swimlaneSvg(record, width, large, nowS);
    const hasUtil = !!record.gpu_metrics;
    const failed = jobs.filter(j => j.failed).length;
    const facts = [
      `${jobs.length} job${jobs.length === 1 ? '' : 's'}`,
      `${fmtGpuHours(usedGpuHours(record, nowS))} / ${fmtGpuHours(gw.budget_gpu_hours)} GPU-h${record.index_row?.live && !gw.has_report ? ' so far' : ''}`,
    ];
    if (failed) facts.push(`<span class="gpu-fact-bad">${failed} failed</span>`);
    if ((gw.rejections || []).length) facts.push(`${gw.rejections.length} rejected`);
    const gpuType = gw.run?.gpu_type ? String(gw.run.gpu_type).replace(/!$/, '') : '';
    const legend = [
      `height = GPUs${gpuType ? ' (' + escapeHtml(gpuType) + ')' : ''}`,
      gw.run?.max_gpus ? '<span class="lg-cap"></span>max at once' : '',
      hasUtil ? '<span class="lg-util"></span>shade = mean util' : '',
      jobs.some(j => j.failed) ? '<span class="lg-failed"></span>failed' : '',
      (gw.rejections || []).length ? '<span class="lg-reject"></span>rejected' : '',
    ].filter(Boolean).join(' · ');
    container.innerHTML = `
      <div class="gpu-facts">${facts.join(' · ')}</div>
      ${lane.svg}
      <div class="gpu-legend">${legend}</div>
      <div class="gpu-subtitle">GPU-hours spent vs budget</div>
      ${gpuHoursSvg(record, width, large, nowS, lane)}
      ${large ? jobTable(record) : ''}`;
    return true;
  }

  window.PTB_GPU = { render, packJobs, domain };
})();
