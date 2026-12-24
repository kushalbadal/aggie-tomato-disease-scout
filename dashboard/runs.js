// Scout Runs & Reports — standalone page.
// Backend endpoints:
//   GET  /api/runs                          → list runs
//   POST /api/runs/<id>/<mode>?force=0|1    → run/regenerate report
//   GET  /dashboard/<page>?run=<id>         → open report
//   DELETE /api/runs/<id>                   → delete whole run
//   DELETE /api/runs/<id>/<mode>            → delete single report

const REPORT_MODES = [
  { mode: 'pre_detector',   label: 'Pre-detector',   page: 'pre_report.html',
    color: '#82d268', bg: 'rgba(130,210,104,.20)', border: 'rgba(130,210,104,.40)' },
  { mode: 'full_diagnosis', label: 'Full diagnosis', page: 'full_report.html',
    color: '#ff9f6b', bg: 'rgba(255,159,107,.20)', border: 'rgba(255,159,107,.40)' },
];

async function refreshRunsList() {
  const list = document.getElementById('runsList');
  if (!list) return;
  list.innerHTML = '<div style="color:var(--ink-dim)">Loading runs…</div>';
  try {
    const r = await fetch('/api/runs');
    const data = await r.json();
    const runs = data.runs || [];
    if (!runs.length) {
      list.innerHTML = '<div style="color:var(--ink-dim)">'
        + 'No scout runs yet. Connect Aggie and run a scout, then refresh.</div>';
      return;
    }
    list.innerHTML = '';
    runs.forEach(run => {
      const dt = new Date(run.mtime * 1000);
      const when = dt.toLocaleString();
      const row = document.createElement('div');
      row.style.cssText = 'display:flex;gap:8px;align-items:center;'
                       + 'padding:10px;background:rgba(0,0,0,.30);'
                       + 'border-radius:4px;border:1px solid rgba(255,255,255,.06);'
                       + 'flex-wrap:wrap';
      const thumb = run.sample_frame
        ? `<img src="${run.sample_frame}" style="width:56px;height:42px;`
          + 'object-fit:cover;border-radius:2px;flex-shrink:0">'
        : '<div style="width:56px;height:42px;background:rgba(255,255,255,.05);'
          + 'border-radius:2px;flex-shrink:0"></div>';
      const metaCol = `
        ${thumb}
        <div style="flex:1;min-width:180px">
          <div style="color:var(--ink);font-weight:600">${run.run_id}</div>
          <div style="color:var(--ink-dim);font-size:10px">
            ${run.scan_count} scans · ${run.frame_count} frames · ${when}
          </div>
        </div>`;
      const btnsCol = REPORT_MODES.map(m => {
        const has = run[`has_${m.mode}`];
        return has ? `
          <div style="display:flex;gap:4px;flex-shrink:0;align-items:center">
            <button class="history-btn"
                    style="background:${m.bg};color:${m.color};
                           border-color:${m.border}"
                    data-action="view" data-run-id="${run.run_id}"
                    data-mode="${m.mode}" data-page="${m.page}">
              View ${m.label}
            </button>
            <button class="history-btn"
                    style="font-size:10px;padding:4px 6px"
                    data-action="rerun" data-run-id="${run.run_id}"
                    data-mode="${m.mode}" data-page="${m.page}">
              Do again
            </button>
            <button class="history-btn"
                    title="Delete this ${m.label} report"
                    style="font-size:11px;padding:4px 8px;
                           background:rgba(255,80,90,.16);color:#ff7058;
                           border-color:rgba(255,80,90,.40)"
                    data-action="delete-report" data-run-id="${run.run_id}"
                    data-mode="${m.mode}">
              ×
            </button>
          </div>` : `
          <div style="display:flex;gap:4px;flex-shrink:0;align-items:center">
            <button class="history-btn"
                    style="background:${m.bg};color:${m.color};
                           border-color:${m.border}"
                    data-action="run" data-run-id="${run.run_id}"
                    data-mode="${m.mode}" data-page="${m.page}">
              Run ${m.label}
            </button>
          </div>`;
      }).join('');
      const runDeleteCol = `
        <button class="history-btn"
                title="Delete this entire scout run (all frames + cached reports)"
                style="font-size:12px;padding:6px 10px;
                       background:rgba(255,80,90,.20);color:#ff7058;
                       border-color:rgba(255,80,90,.50);
                       margin-left:6px;flex-shrink:0"
                data-action="delete-run" data-run-id="${run.run_id}">
          Delete run
        </button>`;
      row.innerHTML = metaCol + btnsCol + runDeleteCol;
      list.appendChild(row);
    });
    list.querySelectorAll('button[data-action]').forEach(btn => {
      btn.addEventListener('click', () => handleRunAction(btn));
    });
  } catch (e) {
    list.innerHTML = `<div style="color:#ff7058">error: ${e.message}</div>`;
  }
}

function _openReport(page, runId) {
  window.open(`/dashboard/${page}?run=${encodeURIComponent(runId)}`, '_blank');
}

async function handleRunAction(btn) {
  const { action, runId, mode, page } = btn.dataset;
  if (action === 'view') {
    _openReport(page, runId);
    return;
  }
  if (action === 'delete-run') {
    const ok = window.confirm(
      `Are you sure you want to delete the scout run "${runId}"?\n\n` +
      'This will PERMANENTLY delete all captured frames + cached reports for this run.\n' +
      'This cannot be undone.');
    if (!ok) return;
    const out = document.getElementById('runsResult');
    if (out) {
      out.style.display = 'block';
      out.innerHTML = `<div style="color:var(--ink-dim)">deleting run <b>${runId}</b>…</div>`;
    }
    try {
      const r = await fetch(`/api/runs/${encodeURIComponent(runId)}`,
                            { method: 'DELETE' });
      const data = await r.json();
      if (data.status !== 'ok') {
        if (out) out.innerHTML = `<span style="color:#ff7058">delete failed: ${data.error || 'unknown'}</span>`;
        return;
      }
      if (out) out.innerHTML = `<span style="color:var(--accent)">deleted run <b>${runId}</b></span>`;
      refreshRunsList();
    } catch (e) {
      if (out) out.innerHTML = `<span style="color:#ff7058">network error: ${e.message}</span>`;
    }
    return;
  }
  if (action === 'delete-report') {
    const modeName = mode.replace('_', ' ');
    const ok = window.confirm(
      `Are you sure you want to delete the "${modeName}" report for run "${runId}"?\n\n` +
      'The frames will be kept; only the cached report is removed. ' +
      'You can re-run it later from this panel.');
    if (!ok) return;
    const out = document.getElementById('runsResult');
    if (out) {
      out.style.display = 'block';
      out.innerHTML = `<div style="color:var(--ink-dim)">deleting ${modeName} for <b>${runId}</b>…</div>`;
    }
    try {
      const r = await fetch(
        `/api/runs/${encodeURIComponent(runId)}/${mode}`,
        { method: 'DELETE' });
      const data = await r.json();
      if (data.status !== 'ok') {
        if (out) out.innerHTML = `<span style="color:#ff7058">delete failed: ${data.error || 'unknown'}</span>`;
        return;
      }
      if (out) out.innerHTML = `<span style="color:var(--accent)">deleted ${modeName} for <b>${runId}</b></span>`;
      refreshRunsList();
    } catch (e) {
      if (out) out.innerHTML = `<span style="color:#ff7058">network error: ${e.message}</span>`;
    }
    return;
  }
  if (action === 'rerun') {
    const ok = window.confirm(
      `Re-run ${mode.replace('_', ' ')} on ${runId}?\n\n` +
      'This will REPLACE the existing report. Continue?');
    if (!ok) return;
  }
  // run or rerun
  const force = action === 'rerun' ? '1' : '0';
  const out = document.getElementById('runsResult');
  if (out) {
    out.style.display = 'block';
    out.innerHTML = `<div style="color:var(--ink-dim)">running <b>${mode}</b> on <b>${runId}</b>… `
      + `(this may take a while for full diagnosis)</div>`;
  }
  const origLabel = btn.textContent;
  btn.disabled = true; btn.textContent = '…';
  try {
    const r = await fetch(
      `/api/runs/${encodeURIComponent(runId)}/${mode}?force=${force}`,
      { method: 'POST' });
    const data = await r.json();
    btn.disabled = false; btn.textContent = origLabel;
    if (data.status !== 'ok') {
      if (out) out.innerHTML = `<span style="color:#ff7058">${data.error || 'error'}</span>`;
      return;
    }
    if (out) {
      out.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center">
          <div>
            <b style="color:var(--accent)">Done</b> — ${mode.replace('_', ' ')} on
            <b>${runId}</b>: ${data.scan_count} scans in ${data.elapsed_s}s
          </div>
          <button class="history-btn" id="openReportBtn"
                  style="background:rgba(212,255,58,.25);color:var(--accent);
                         border-color:rgba(212,255,58,.50)">
            Open report ↗
          </button>
        </div>`;
      const openBtn = document.getElementById('openReportBtn');
      if (openBtn) openBtn.addEventListener('click', () => _openReport(page, runId));
    }
    refreshRunsList();
  } catch (e) {
    btn.disabled = false; btn.textContent = origLabel;
    if (out) out.innerHTML = `<span style="color:#ff7058">network error: ${e.message}</span>`;
  }
}

document.getElementById('runsRefreshBtn')
  ?.addEventListener('click', refreshRunsList);
window.addEventListener('load', () => { setTimeout(refreshRunsList, 200); });
