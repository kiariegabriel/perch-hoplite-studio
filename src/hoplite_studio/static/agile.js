/* Perch Hoplite Studio — Agile modelling tab.
 *
 * Loaded after app.js and uses its helpers ($, el, api, makeCombo, ...).
 * Results are labelled with the SAME review panel as the Review tab: app.js
 * moves that panel into #agile-review-slot and calls the agile* hooks below.
 */
'use strict';

const ag = {
  target: null,          // {label, display_name}
  query: null,           // {query_id, duration_s, window_s} for an uploaded clip
  segmentQuery: null,    // {recording_id, start_s, end_s, filename} from "Find similar"
  results: [],
  desc: '',
  view: localStorage.getItem('hs.agileView') || 'list',
  classifiers: [],
  checked: new Set(),
  jobTimer: null,
};
const gridAudio = new Audio();
let gridPlaying = null;

const agTargetCombo = makeCombo({
  placeholder: 'Type a species or sound…',
  onchange: (v) => {
    ag.target = v;
    for (const n of document.querySelectorAll('.ag-target-name')) n.textContent = v ? v.display_name : '';
    if (v) { ag.checked.add(v.label); loadLabelSummary(); }
    refreshQueryDistribution();  // the "labelled yes" average depends on it
  },
});
$('ag-target-combo').replaceWith(agTargetCombo.node);

function annotator() { return $('annotator').value.trim(); }
function agReady() { return !!(state.status && state.status.db_path && state.status.studio_ready); }

// ============================================================== hooks ==
// Called by app.js.

function agileOnStatus(s) {
  // Another database: start the tab afresh. The example clip's window length,
  // the results and the sound list belong to the previous database's model.
  const switched = ag.dbPath !== undefined && s.db_path !== ag.dbPath;
  if (switched) agileReset();
  const firstStatus = ag.dbPath === undefined;
  ag.dbPath = s.db_path || null;
  const ready = !!(s.db_path && s.studio_ready);
  $('agile-need-db').hidden = ready;
  for (const id of ['agile-query-card', 'agile-train-card']) $(id).hidden = !ready;
  if (!ready) { $('agile-results-card').hidden = true; return; }
  // Saved results come back after a page reload, not after switching databases.
  if (firstStatus && !ag.results.length) restoreAgile(s.db_path);
  if (state.tab === 'agile') { loadLabelSummary(); loadClassifiers(); }
}

function agileReset() {
  ag.query = null;
  ag.segmentQuery = null;
  $('ag-file-name').textContent = 'no file chosen';
  $('ag-file-name').title = '';
  $('ag-clip').hidden = true;
  const clipAudio = $('ag-clip-audio');
  clipAudio.pause();
  clipAudio.removeAttribute('src');
  $('ag-full-spec').removeAttribute('src');
  clearTimeout(windowTimer);
  $('ag-clip-spec').removeAttribute('src');
  const winAudio = $('ag-window-audio');
  winAudio.pause();
  winAudio.removeAttribute('src');
  $('ag-segment-desc').textContent = 'use the 🔍 Find similar button while labelling a segment';
  const audioRadio = document.querySelector('input[name=ag-src][value=audio]');
  if (audioRadio) audioRadio.checked = true;
  syncSource();
  ag.results = [];
  ag.desc = '';
  ag.checked.clear();
  state.agileQueue = null;
  if (state.queue && state.queue.kind === 'agile') state.queue = null;
  $('agile-results-card').hidden = true;
  $('review-view').hidden = true;
  gridAudio.pause();
  renderList();
  renderGrid();
  agTargetCombo.set(null);
  tgt.dist = null; tgt.key = null; tgt.userSet = false;
  $('ag-hist').replaceChildren();
  showMsg($('ag-search-msg'), '');
}

function agileOnTabShown() {
  state.queue = state.agileQueue;
  if (!agReady()) return;
  loadLabelSummary();
  loadClassifiers();
  applyView();
}

function agileTitle(i) {
  const r = ag.results[i];
  return `Result ${i + 1} of ${ag.results.length} · score ${r.score.toFixed(2)}`;
}

function agileOnShow(i) {
  for (const li of $('ag-list').children) li.classList.toggle('current', Number(li.dataset.i) === i);
  const li = $('ag-list').children[i];
  if (li) li.scrollIntoView({ block: 'nearest' });
}

function agileOnSaved(i, answer, detailed) {
  const r = ag.results[i];
  if (!r) return;
  r.answer = answer;
  r.detailed = !!detailed;
  updateResultViews(i);
  refreshLabelSummarySoon();
}

// The training table counts every saved answer: refresh it after labelling
// (debounced, so a fast run of saves causes one request).
let summaryTimer = null;
function refreshLabelSummarySoon() {
  clearTimeout(summaryTimer);
  summaryTimer = setTimeout(loadLabelSummary, 600);
}

function agileSave() {
  if (!state.status) return;
  localStorage.setItem(mkey('hs.agile'), JSON.stringify({
    dbPath: state.status.db_path, target: ag.target, results: ag.results, desc: ag.desc,
    index: state.agileQueue ? state.agileQueue.index : 0,
  }));
}

function agileFindSimilar(seg, target) {
  ag.segmentQuery = seg;
  $('ag-src-segment-radio').checked = true;
  syncSource();
  $('ag-segment-desc').textContent = `${seg.filename} · ${fmtClock(seg.start_s)}–${fmtClock(seg.end_s)}`;
  refreshQueryDistribution();
  if (target && !ag.target) agTargetCombo.set(target);
  $('agile-query-card').scrollIntoView({ behavior: 'smooth' });
  if (ag.target) runSearch();
  else showMsg($('ag-search-msg'), 'Choose what you are looking for, then press Search.', 'error');
}

function restoreAgile(dbPath) {
  let saved;
  try { saved = JSON.parse(localStorage.getItem(mkey('hs.agile')) || 'null'); } catch (_) { saved = null; }
  if (!saved || saved.dbPath !== dbPath || !saved.results || !saved.results.length) return;
  if (saved.target) agTargetCombo.set(saved.target);
  setResults(saved.results, saved.desc, saved.index || 0, false);
}

// ============================================================ query card ==

function syncSource() {
  const src = document.querySelector('input[name=ag-src]:checked').value;
  $('ag-src-audio').hidden = src !== 'audio';
}
for (const r of document.querySelectorAll('input[name=ag-src]')) r.addEventListener('change', syncSource);

// ---- example clip: whole-clip view + slider-selected window (like Perch) ----

const MAX_FULL_VIEW_S = 600;  // whole-clip view/player covers at most 10 minutes

function fullViewLen() { return ag.query ? Math.min(ag.query.duration_s, MAX_FULL_VIEW_S) : 0; }
function maxStart() { return ag.query ? Math.max(0, fullViewLen() - ag.query.window_s) : 0; }

function drawTimeAxis(axisEl, startS, lenS) {
  // ~8-12 labels: pick a "nice" step.
  const steps = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300];
  const step = steps.find((s) => lenS / s <= 12) || 600;
  const labels = [];
  for (let t = Math.ceil(startS / step) * step; t <= startS + lenS + 1e-6; t += step) {
    const pos = (100 * (t - startS)) / lenS;
    labels.push(el('span', { style: `left:${pos}%`, class: pos > 97 ? 'end' : (pos < 3 ? 'start' : ''),
      text: lenS > 120 ? fmtClock(t).replace(/\.0$/, '') : `${+t.toFixed(1)} s` }));
  }
  axisEl.replaceChildren(...labels);
}

// An example clip, chosen on this computer (used where it is) or uploaded.
$('ag-choose-file').addEventListener('click', () => {
  openFolderBrowser(null, 'Choose an example clip', {
    files: true,
    start: localStorage.getItem(mkey('hs.queryDir')) || '',
    onPick: async (path, folder) => {
      localStorage.setItem(mkey('hs.queryDir'), folder);
      showMsg($('ag-search-msg'), 'Opening the clip…');
      try {
        useQueryClip(await (await api('/api/agile/query_file', { method: 'POST', body: { path } })).json());
      } catch (e) { showMsg($('ag-search-msg'), e.message, 'error'); }
    },
  });
});

$('ag-file').addEventListener('change', async () => {
  const f = $('ag-file').files[0];
  if (!f) return;
  showMsg($('ag-search-msg'), `Uploading ${f.name}…`);
  try {
    const res = await api(`/api/agile/query_audio?filename=${encodeURIComponent(f.name)}`,
      { method: 'POST', body: f, headers: { 'Content-Type': 'application/octet-stream' } });
    useQueryClip(await res.json());
  } catch (e) { showMsg($('ag-search-msg'), e.message, 'error'); }
});

function useQueryClip(info) {
  ag.query = info;
  $('ag-file-name').textContent = info.path;
  $('ag-file-name').title = info.path;
  $('ag-clip').hidden = false;
  $('ag-window-len').textContent = ag.query.window_s;
  const len = fullViewLen();
  $('ag-slider').max = maxStart();
  $('ag-clip-info').textContent = `Clip length ${ag.query.duration_s.toFixed(1)} s` +
    (ag.query.duration_s > MAX_FULL_VIEW_S ? ' (only the first 10 minutes are shown)' : '');
  $('ag-clip-audio').src = `/api/agile/query_audio/${ag.query.query_id}/audio?start_s=0&end_s=${len}`;
  loadSpectrogramInto($('ag-full-spec'), $('ag-full-ticks'),
    `/api/agile/query_audio/${ag.query.query_id}/spectrogram?start_s=0&end_s=${len}&width_px=1200&height_px=260`);
  drawTimeAxis($('ag-full-axis'), 0, len);
  setClipStart(0);
  refreshQueryDistribution();
  showMsg($('ag-search-msg'), 'Move the slider (or click the whole-clip picture) so the window covers the sound.');
}

function clipStart() {
  const v = parseTime($('ag-start').value);
  return v === null || Number.isNaN(v) ? NaN : v;
}

let windowTimer = null;
function setClipStart(s, { fromBox = false } = {}) {
  if (!ag.query) return;
  s = Math.max(0, Math.min(Number(s) || 0, maxStart()));
  s = Math.round(s * 100) / 100;
  $('ag-slider').value = s;
  if (!fromBox) $('ag-start').value = s;
  const len = fullViewLen();
  const w = ag.query.window_s;
  $('ag-win-box').style.left = `${(100 * s) / len}%`;
  $('ag-win-box').style.width = `${(100 * Math.min(w, len - s)) / len}%`;
  $('ag-win-range').textContent = `(${s.toFixed(2)}–${(s + w).toFixed(2)} s)`;
  // The window's spectrogram and audio are fetched once the slider settles.
  clearTimeout(windowTimer);
  const q = ag.query;
  windowTimer = setTimeout(() => {
    if (ag.query !== q) return;   // another clip, or the database was switched
    const max = $('spec-max').value;
    loadSpectrogramInto($('ag-clip-spec'), $('ag-win-ticks'),
      `/api/agile/query_audio/${q.query_id}/spectrogram?start_s=${s}&end_s=${s + w}&width_px=760&height_px=300` +
      (max ? `&max_freq_hz=${max}` : ''));
    drawTimeAxis($('ag-win-axis'), s, w);
    $('ag-window-audio').src = `/api/agile/query_audio/${q.query_id}/audio?start_s=${s}&end_s=${s + w}`;
  }, 200);
}

$('ag-slider').addEventListener('input', () => setClipStart($('ag-slider').value));
$('ag-start').addEventListener('input', () => {
  const v = clipStart();
  if (!Number.isNaN(v)) setClipStart(v, { fromBox: true });
});
$('ag-start').addEventListener('change', () => setClipStart(clipStart()));
$('ag-full-wrap').addEventListener('click', (e) => {
  if (!ag.query) return;
  const rect = $('ag-full-wrap').getBoundingClientRect();
  const t = ((e.clientX - rect.left) / rect.width) * fullViewLen();
  setClipStart(t - ag.query.window_s / 2);  // centre the window where clicked
});
$('ag-clip-audio').addEventListener('timeupdate', () => {
  const len = fullViewLen();
  if (len) $('ag-full-playhead').style.left = `${(100 * $('ag-clip-audio').currentTime) / len}%`;
});

$('ag-search').addEventListener('click', runSearch);

// The search query from the form; throws a user-facing Error if incomplete.
function buildQuery() {
  const src = document.querySelector('input[name=ag-src]:checked').value;
  if (src === 'audio') {
    if (!ag.query) throw new Error('Upload an example clip first.');
    const s = clipStart();
    if (Number.isNaN(s) || s < 0) throw new Error('The start time must be a number of seconds.');
    return { kind: 'audio', query_id: ag.query.query_id, start_s: s };
  }
  if (src === 'centroid') {
    if (!ag.target) throw new Error('First choose what you are looking for (the species or sound).');
    return { kind: 'centroid', label: ag.target.label };
  }
  if (!ag.segmentQuery) throw new Error('No segment chosen yet. While labelling, press 🔍 Find similar.');
  return { kind: 'segment', ...ag.segmentQuery };
}

// ============================================= score histogram (shared) ==

// Draws a histogram of scores (dist from /api/agile/score_distribution) with
// a red target line, a green dashed "best match" line and, for classifier
// logits, a dashed 50% line at 0. Clicking the chart calls onPick(value).
function drawHistogram(box, dist, target, onPick) {
  const W = 760, H = 90, padB = 16;
  const edges = dist.edges;
  let lo = Math.min(edges[0], dist.top ?? edges[0]);
  let hi = Math.max(edges[edges.length - 1], dist.top ?? lo);
  if (dist.kind === 'logit') { lo = Math.min(lo, -1); hi = Math.max(hi, 1); }
  const pad = (hi - lo) * 0.03 || 1;
  lo -= pad; hi += pad;
  const x = (v) => ((v - lo) / (hi - lo)) * W;
  const maxC = Math.max(...dist.counts.map((c) => Math.sqrt(c)), 1);
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('preserveAspectRatio', 'none');
  const add = (tag, attrs, text) => {
    const n = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    svg.append(n);
    return n;
  };
  dist.counts.forEach((c, i) => {
    const h = (Math.sqrt(c) / maxC) * (H - padB - 4);  // sqrt so rare high scores stay visible
    add('rect', { class: 'bar', x: x(edges[i]), width: Math.max(x(edges[i + 1]) - x(edges[i]) - 0.5, 0.5),
                  y: H - padB - h, height: h });
  });
  if (dist.kind === 'logit' && lo < 0 && hi > 0) add('line', { class: 'half', x1: x(0), x2: x(0), y1: 0, y2: H - padB });
  if (dist.top !== null && dist.top !== undefined) {
    add('line', { class: 'best', x1: x(dist.top), x2: x(dist.top), y1: 0, y2: H - padB });
    const bestLbl = dist.kind === 'logit' ? 'highest in whole database' : 'best match in whole database';
    add('text', { class: 'lbl', x: Math.max(Math.min(x(dist.top) + 3, W - 125), 0), y: 10 }, bestLbl);
  }
  if (target !== null && !Number.isNaN(target)) {
    add('line', { class: 'target', x1: x(target), x2: x(target), y1: 0, y2: H - padB });
  }
  const step = (hi - lo) / 6;
  for (let i = 0; i <= 6; i++) {
    const v = lo + i * step;
    add('text', { class: 'lbl', x: Math.min(Math.max(x(v) - 8, 0), W - 24), y: H - 3 }, v.toFixed(1));
  }
  box.replaceChildren(svg);
  box.onclick = (e) => {
    const r = box.getBoundingClientRect();
    onPick(Math.round((lo + ((e.clientX - r.left) / r.width) * (hi - lo)) * 100) / 100);
  };
  return { lo, hi };
}

// Share of the random sample scoring at or above v (approximate, from bins).
function fractionAbove(dist, v) {
  let above = 0;
  dist.counts.forEach((c, i) => {
    const a = dist.edges[i], b = dist.edges[i + 1];
    if (a >= v) above += c;
    else if (b > v) above += c * (b - v) / (b - a);
  });
  return above / Math.max(dist.n, 1);
}

// ------------------------------------------------- target sampling (query) --

const tgt = { dist: null, key: null, userSet: false, timer: null };
function searchMode() { return document.querySelector('input[name=ag-mode]:checked').value; }

for (const r of document.querySelectorAll('input[name=ag-mode]')) {
  r.addEventListener('change', () => {
    $('ag-target-box').hidden = searchMode() !== 'target';
    if (searchMode() === 'target') refreshQueryDistribution();
  });
}

function refreshQueryDistribution() {
  if (searchMode() !== 'target') return;
  clearTimeout(tgt.timer);
  tgt.timer = setTimeout(async () => {
    let query;
    try { query = buildQuery(); } catch (e) {
      $('ag-hist').replaceChildren(el('div', { class: 'hint', text: e.message }));
      return;
    }
    const key = JSON.stringify(query);
    if (key === tgt.key && tgt.dist) return;
    if (key !== tgt.key) tgt.userSet = false;  // scores differ per query: start from the default
    $('ag-target-hint').textContent = 'Scoring a random sample…';
    try {
      const d = await (await api('/api/agile/score_distribution', { method: 'POST', body: { query } })).json();
      if (JSON.stringify(buildQuery()) !== key) return;  // query changed meanwhile
      tgt.dist = d; tgt.key = key;
      if (!tgt.userSet) {
        // Default: between "unusually similar random segment" and the best match.
        setTarget(Math.round(((d.percentiles['99'] + (d.top ?? d.max)) / 2) * 100) / 100, false);
      } else {
        setTarget(parseTime($('ag-target-score').value), true);
      }
    } catch (e) { $('ag-target-hint').textContent = e.message; }
  }, 300);
}

function setTarget(v, byUser = true) {
  if (v === null || Number.isNaN(v) || !tgt.dist) return;
  tgt.userSet = tgt.userSet || byUser;
  $('ag-target-score').value = v;
  const { lo, hi } = drawHistogram($('ag-hist'), tgt.dist, v, (p) => setTarget(p));
  const sl = $('ag-target-slider');
  sl.min = lo.toFixed(2); sl.max = hi.toFixed(2); sl.value = v;
  const pct = fractionAbove(tgt.dist, v) * 100;
  $('ag-target-hint').textContent = pct < 0.1
    ? 'More similar than all of the random sample: likely matches, but not the very best.'
    : `About ${pct < 1 ? pct.toFixed(1) : Math.round(pct)}% of random segments score this high or higher.`;
}
$('ag-target-slider').addEventListener('input', () => setTarget(Number($('ag-target-slider').value)));
$('ag-target-score').addEventListener('change', () => setTarget(parseTime($('ag-target-score').value)));
// The chart depends on the query: refresh it when the query changes.
for (const r of document.querySelectorAll('input[name=ag-src]')) r.addEventListener('change', refreshQueryDistribution);
$('ag-slider').addEventListener('change', refreshQueryDistribution);
$('ag-start').addEventListener('change', refreshQueryDistribution);

async function runSearch() {
  const msg = $('ag-search-msg');
  await agTargetCombo.settle();  // finish a pick that is still in progress
  if (!ag.target) {
    if (agTargetCombo.text()) showMsg(msg, 'Pick what you are looking for from the suggestions.', 'error');
    else showMsg(msg, 'First choose what you are looking for (the species or sound).', 'error');
    return;
  }
  const src = document.querySelector('input[name=ag-src]:checked').value;
  let query;
  try { query = buildQuery(); } catch (e) { showMsg(msg, e.message, 'error'); return; }
  let targetScore = null;
  if (searchMode() === 'target') {
    targetScore = parseTime($('ag-target-score').value);
    if (targetScore === null || Number.isNaN(targetScore)) {
      showMsg(msg, 'Choose a target similarity on the chart (or type a number).', 'error');
      return;
    }
  }
  const slow = src === 'audio' && !(state.status && state.status.model_loaded);
  showMsg(msg, slow ? 'Searching… the first search with a clip loads the model, which can take ~20 s.' : 'Searching…');
  $('ag-search').disabled = true;
  try {
    const r = await (await api('/api/agile/search', { method: 'POST', body: {
      query, target_label: ag.target.label, annotator: annotator(),
      n: Number($('ag-n').value) || 50, thorough: $('ag-thorough').checked,
      hide_labelled: $('ag-hide').checked && !!annotator(), target_score: targetScore } })).json();
    if (state.status) state.status.model_loaded = state.status.model_loaded || (src === 'audio');
    const hidden = r.hidden_already_labelled ? ` (${r.hidden_already_labelled} you already answered are hidden)` : '';
    showMsg(msg, r.results.length ? '' : 'Nothing found.', r.results.length ? '' : 'error');
    if (r.results.length) setResults(r.results, `Similar to ${r.query}${hidden}`, 0, true);
    if (r.results.length && targetScore !== null) {
      showMsg(msg, 'These are the segments whose similarity is closest to the target, listed most similar first (as in the notebook).');
    }
  } catch (e) { showMsg(msg, e.message, 'error'); }
  finally { $('ag-search').disabled = false; }
}

// ========================================================== results card ==

function setResults(results, desc, index = 0, open = true) {
  if (!confirmLeave()) return;
  state.dirty = false;
  ag.results = results;
  ag.desc = desc;
  state.agileQueue = { kind: 'agile', dbPath: state.status.db_path, target: ag.target,
                       segments: ag.results, index, done: {} };
  if (state.tab === 'agile') state.queue = state.agileQueue;
  $('ag-results-desc').textContent = desc;
  $('agile-results-card').hidden = false;
  renderList();
  renderGrid();
  agileSave();
  if (open && state.tab === 'agile') {
    applyView();
    $('agile-results-card').scrollIntoView({ behavior: 'smooth' });
  }
}

function applyView() {
  const list = ag.view === 'list';
  $('ag-view-list').setAttribute('aria-pressed', list);
  $('ag-view-grid').setAttribute('aria-pressed', !list);
  $('ag-list-view').hidden = !list;
  $('ag-grid-view').hidden = list;
  const panel = $('review-view');
  if (list && ag.results.length && state.tab === 'agile') {
    panel.hidden = false;
    state.queue = state.agileQueue;
    loadSegment(state.agileQueue.index);
  } else {
    panel.hidden = true;
    audioEl.pause();
  }
  updateProgress();
}

$('ag-view-list').addEventListener('click', () => { setView('list'); });
$('ag-view-grid').addEventListener('click', () => { setView('grid'); });
function setView(v) {
  if (v === ag.view) return;
  if (!confirmLeave()) return;
  state.dirty = false;
  ag.view = v;
  localStorage.setItem('hs.agileView', v);
  if (v === 'grid') refreshStatuses();
  applyView();
}

const MARK = { yes: '✓', no: '✗', unsure: '?' };

function resultWhere(r) {
  return `${r.filename.split('/').pop()} · ${fmtClock(r.start_s)}`;
}

function renderList() {
  const ol = $('ag-list');
  ol.replaceChildren(...ag.results.map((r, i) => listItem(r, i)));
}

function listItem(r, i) {
  const li = el('li', { 'data-i': i, title: `${r.filename} ${fmtClock(r.start_s)}–${fmtClock(r.end_s)}` },
    el('span', { class: `mark ${r.answer || ''}`, text: MARK[r.answer] || '' }),
    el('span', { class: 'small', text: `${i + 1}` }),
    el('span', { class: 'score', text: r.score.toFixed(2) }),
    el('span', { class: 'fname', text: resultWhere(r) }));
  li.addEventListener('click', () => {
    if (state.agileQueue.index === i && !$('review-view').hidden) return;
    if (confirmLeave()) { state.dirty = false; loadSegment(i); }
  });
  if (state.agileQueue && state.agileQueue.index === i) li.classList.add('current');
  return li;
}

function specThumbUrl(r) {
  const max = $('spec-max').value;
  return `/api/spectrogram?recording_id=${r.recording_id}&start_s=${r.start_s}&end_s=${r.end_s}` +
    `&context_s=0&width_px=400&height_px=120` + (max ? `&max_freq_hz=${max}` : '');
}

function renderGrid() {
  for (const n of document.querySelectorAll('.ag-target-name')) n.textContent = ag.target ? ag.target.display_name : '';
  $('ag-grid').replaceChildren(...ag.results.map((r, i) => gridCard(r, i)));
}

function gridCard(r, i) {
  const card = el('div', { class: `gcard${r.answer ? ' answered-' + r.answer : ''}`, 'data-i': i });
  const play = el('button', { class: 'icon', title: 'Play', text: '▶' });
  play.addEventListener('click', () => playCard(i, card, play));
  const btns = el('div', { class: 'gbtns' }, ...['yes', 'no', 'unsure'].map((a) => {
    const b = el('button', { 'data-answer': a, class: r.answer === a ? 'selected' : '',
      text: { yes: 'Yes', no: 'No', unsure: 'Unsure' }[a] });
    b.addEventListener('click', () => quickAnswer(i, a));
    return b;
  }));
  const details = el('button', { class: 'link', text: '⋯ Details' });
  details.addEventListener('click', () => {
    state.agileQueue.index = i;
    setView('list');
  });
  const notes = [];
  if (r.detailed) notes.push('has details');
  if (r.reviewed_by_others) notes.push('others answered');
  card.append(
    el('div', { class: 'ghead' }, play, el('strong', { text: `#${i + 1}` }),
      el('span', { class: 'card-score', text: r.score.toFixed(2) }),
      el('span', { class: 'fname', text: resultWhere(r), title: r.filename })),
    el('img', { src: specThumbUrl(r), loading: 'lazy', alt: '' }),
    btns,
    el('div', { class: 'gfoot' }, el('span', { text: notes.join(' · ') }), details));
  return card;
}

async function playCard(i, card, btn) {
  if (gridPlaying === card && !gridAudio.paused) {
    gridAudio.pause();
    return;
  }
  for (const c of document.querySelectorAll('.gcard.playing')) c.classList.remove('playing');
  for (const b of document.querySelectorAll('.gcard .ghead button')) b.textContent = '▶';
  gridPlaying = card;
  card.classList.add('playing');
  btn.textContent = '❚❚';
  try {
    const clip = await fetchClip(ag.results[i]);
    gridAudio.src = clip.url;
    gridAudio.playbackRate = Number($('speed').value);
    await gridAudio.play();
  } catch (e) { showMsg($('ag-search-msg'), e.message, 'error'); }
  const done = () => { card.classList.remove('playing'); btn.textContent = '▶'; };
  gridAudio.onended = done;
  gridAudio.onpause = done;
}

async function quickAnswer(i, answer) {
  if (!annotator()) {
    $('annotator').classList.add('missing');
    $('annotator').focus();
    showMsg($('ag-search-msg'), 'Please type your name (top right) before answering.', 'error');
    return;
  }
  const r = ag.results[i];
  try {
    await api('/api/review/quick', { method: 'POST', body: {
      recording_id: r.recording_id, start_s: r.start_s, end_s: r.end_s,
      annotator: annotator(), label: ag.target.label, answer } });
    r.answer = answer;
    updateResultViews(i);
    agileSave();
    refreshLabelSummarySoon();
  } catch (e) { showMsg($('ag-search-msg'), e.message, 'error'); }
}

function updateResultViews(i) {
  const r = ag.results[i];
  const li = $('ag-list').children[i];
  if (li) li.replaceWith(listItem(r, i));
  const card = $('ag-grid').children[i];
  if (card) card.replaceWith(gridCard(r, i));
  updateProgress();
}

function updateProgress() {
  const n = ag.results.length;
  const counts = { yes: 0, no: 0, unsure: 0 };
  for (const r of ag.results) if (r.answer) counts[r.answer]++;
  const done = counts.yes + counts.no + counts.unsure;
  $('ag-progress').textContent = n ? `${done} of ${n} answered — ${counts.yes} yes, ${counts.no} no, ${counts.unsure} unsure` : '';
}

async function refreshStatuses() {
  if (!ag.results.length || !ag.target) return;
  try {
    const st = await (await api('/api/agile/statuses', { method: 'POST', body: {
      label: ag.target.label, annotator: annotator(),
      segments: ag.results.map((r) => ({ recording_id: r.recording_id, start_s: r.start_s, end_s: r.end_s })) } })).json();
    st.forEach((s, i) => Object.assign(ag.results[i], s));
    renderList();
    renderGrid();
    updateProgress();
  } catch (_) { /* not critical */ }
}

// ============================================================ train card ==

async function loadLabelSummary() {
  if (!agReady()) return;
  const params = `min_call_overlap_s=${parseTime($('ag-overlap').value) || 0.5}&use_exhaustive=${$('ag-exhaustive').checked}`;
  let rows;
  try { rows = await (await api(`/api/agile/label_summary?${params}`)).json(); } catch (_) { return; }
  const tbody = $('ag-labels');
  const shown = rows.filter((r) => r.positive + r.negative + r.exhaustive_negative > 0 || ag.checked.has(r.label));
  if (!shown.length) {
    tbody.replaceChildren(el('tr', {}, el('td', { colspan: 6, class: 'hint',
      text: 'No Yes/No answers yet. Search and label some results first.' })));
    return;
  }
  tbody.replaceChildren(...shown.map((r) => {
    const cb = el('input', { type: 'checkbox' });
    cb.checked = ag.checked.has(r.label);
    cb.addEventListener('change', () => { if (cb.checked) ag.checked.add(r.label); else ag.checked.delete(r.label); });
    const weak = r.positive === 0 || r.negative + r.exhaustive_negative === 0;
    return el('tr', { class: weak ? 'low' : '' },
      el('td', {}, cb), el('td', { text: r.display_name }),
      el('td', { class: 'num', text: r.positive }), el('td', { class: 'num', text: r.negative }),
      el('td', { class: 'num', text: r.exhaustive_negative }),
      el('td', { class: 'num', text: r.recordings_with_positive }));
  }));
}
for (const id of ['ag-overlap', 'ag-exhaustive']) $(id).addEventListener('change', loadLabelSummary);

$('ag-train').addEventListener('click', () => trainClassifier(false));

async function trainClassifier(overwrite) {
  const labels = [...ag.checked];
  const msg = $('ag-train-msg');
  if (!labels.length) { showMsg(msg, 'Tick at least one species or sound to train.', 'error'); return; }
  showMsg(msg, 'Training… this usually takes a few seconds.');
  $('ag-train').disabled = true;
  try {
    const rep = await (await api('/api/agile/train', { method: 'POST', body: {
      labels, name: $('ag-clf-name').value.trim(), overwrite,
      min_call_overlap_s: parseTime($('ag-overlap').value) || 0.5,
      use_exhaustive_negatives: $('ag-exhaustive').checked,
      num_steps: Number($('ag-steps').value) || 128 } })).json();
    showMsg(msg, `Saved as "${rep.id}"${overwrite ? ' (replaced the previous one)' : ''}.`, 'ok');
    renderReport(rep);
    await loadClassifiers(rep.id);
  } catch (e) {
    if (e.status === 409 && !overwrite) {
      $('ag-train').disabled = false;
      const name = $('ag-clf-name').value.trim() || 'this name';
      if (confirm(`A classifier called "${name}" already exists.\n\nReplace it with the new one?\n` +
                  '(Cancel to keep it; then type a different name to save both.)')) {
        return trainClassifier(true);
      }
      showMsg(msg, 'Not trained. Type a different name to keep both classifiers.', 'error');
      $('ag-clf-name').focus();
      return;
    }
    showMsg(msg, e.message, 'error');
  } finally { $('ag-train').disabled = false; }
}

function fmtMetric(v) { return v === null || v === undefined ? '–' : v.toFixed(2); }

function renderReport(rep) {
  const box = $('ag-train-report');
  const head = el('tr', {}, ...['Species / sound', 'Test: yes', 'Test: no', 'Ranking (ROC-AUC)',
    'Precision', 'Recall'].map((h, i) => el('th', { text: h, class: i ? 'num' : '' })));
  const rows = rep.labels.map((l) => {
    const m = rep.metrics[l] || {};
    const name = (rep.display_names && rep.display_names[l]) || l;
    const tr = el('tr', {}, el('td', { text: name }), el('td', { class: 'num', text: m.n_pos ?? 0 }),
      el('td', { class: 'num', text: m.n_neg ?? 0 }), el('td', { class: 'num', text: fmtMetric(m.roc_auc) }),
      el('td', { class: 'num', text: fmtMetric(m.precision) }), el('td', { class: 'num', text: fmtMetric(m.recall) }));
    const warns = (rep.warnings && rep.warnings[l]) || [];
    return [tr, ...warns.map((w) => el('tr', {}, el('td', { colspan: 6, class: 'warn', text: `⚠ ${name}: ${w}` })))];
  }).flat();
  box.replaceChildren(el('div', { class: 'report' },
    el('p', { class: 'explain', text:
      `Tested on ${rep.n_eval_windows} labelled segments from ${rep.eval_recordings} recordings that were kept out of training ` +
      `(${rep.n_train_windows} segments used for training). Ranking 1.00 = every "yes" scores above every "no"; 0.50 = guessing. ` +
      'Precision = of the segments it calls "yes", how many really are. Recall = of the real "yes" segments, how many it finds.' }),
    el('table', { class: 'labels-table' }, el('thead', {}, head), el('tbody', {}, ...rows))));
}

async function loadClassifiers(selectId) {
  if (!agReady()) return;
  try { ag.classifiers = await (await api('/api/agile/classifiers')).json(); } catch (_) { return; }
  const sel = $('ag-clf');
  const prev = selectId || sel.value;
  sel.replaceChildren(...(ag.classifiers.length ? ag.classifiers.map((c) => el('option', { value: c.id,
    text: `${c.name} — ${(c.trained_at || '').slice(0, 16).replace('T', ' ')}` }))
    : [el('option', { value: '', text: 'none trained yet' })]));
  if (prev && ag.classifiers.some((c) => c.id === prev)) sel.value = prev;
  fillClassifierLabels();
  refreshCsvName();
  loadRuns();
}
$('ag-clf').addEventListener('change', fillClassifierLabels);

function fillClassifierLabels() {
  const c = ag.classifiers.find((x) => x.id === $('ag-clf').value);
  const sel = $('ag-clf-label');
  sel.replaceChildren(...(c ? c.labels.map((l) => el('option', { value: l,
    text: (c.display_names && c.display_names[l]) || l })) : []));
  if (c && ag.target && c.labels.includes(ag.target.label)) sel.value = ag.target.label;
  refreshClassifierDistribution();
}

async function reviewWithClassifier(mode) {
  const cid = $('ag-clf').value;
  const label = $('ag-clf-label').value;
  const msg = $('ag-clf-msg');
  if (!cid || !label) { showMsg(msg, 'Train a classifier first.', 'error'); return; }
  const logit = parseTime($('ag-logit').value);
  if (mode === 'target' && (logit === null || Number.isNaN(logit))) {
    showMsg(msg, 'The logit must be a number (0 = 50% sure).', 'error'); return;
  }
  const sample = Number($('ag-sample').value) || null;
  showMsg(msg, sample ? `Scoring a random ${sample.toLocaleString()} segments…` : 'Scoring every segment…');
  try {
    const r = await (await api('/api/agile/classifier_search', { method: 'POST', body: {
      classifier_id: cid, label, mode, target_logit: logit ?? 0, sample_size: sample,
      n: Number($('ag-n').value) || 50,
      annotator: annotator(), hide_labelled: $('ag-hide').checked && !!annotator() } })).json();
    showMsg(msg, r.results.length ? '' : 'Nothing found.');
    const c = ag.classifiers.find((x) => x.id === cid);
    agTargetCombo.set({ label, display_name: (c && c.display_names && c.display_names[label]) || label });
    const hidden = r.hidden_already_labelled ? ` (${r.hidden_already_labelled} you already answered are hidden)` : '';
    if (r.results.length) setResults(r.results, `Classifier: ${r.query}${hidden}`, 0, true);
  } catch (e) { showMsg(msg, e.message, 'error'); }
}
$('ag-review-top').addEventListener('click', () => reviewWithClassifier('top'));
$('ag-review-border').addEventListener('click', () => reviewWithClassifier('target'));

const clfDist = { dist: null, key: null };
async function refreshClassifierDistribution() {
  const cid = $('ag-clf').value, label = $('ag-clf-label').value;
  if (!cid || !label) { $('ag-clf-hist-box').hidden = true; return; }
  const key = `${cid}|${label}`;
  if (key !== clfDist.key) {
    try {
      clfDist.dist = await (await api('/api/agile/score_distribution', { method: 'POST',
        body: { classifier_id: cid, label } })).json();
      clfDist.key = key;
    } catch (_) { $('ag-clf-hist-box').hidden = true; return; }
  }
  $('ag-clf-hist-box').hidden = false;
  drawHistogram($('ag-clf-hist'), clfDist.dist, parseTime($('ag-logit').value), (v) => {
    $('ag-logit').value = v;
    refreshClassifierDistribution();
  });
}
$('ag-clf-label').addEventListener('change', refreshClassifierDistribution);
$('ag-logit').addEventListener('input', refreshClassifierDistribution);

// ---- run on all audio → CSV ----

const csvName = { edited: false, timer: null };

// Keep the suggested file name in step with the classifier and threshold,
// unless the user has typed their own name.
function refreshCsvName() {
  if (csvName.edited) return;
  clearTimeout(csvName.timer);
  csvName.timer = setTimeout(async () => {
    const cid = $('ag-clf').value;
    const thr = parseTime($('ag-threshold').value);
    if (!cid || thr === null || Number.isNaN(thr)) return;
    try {
      const r = await (await api(`/api/agile/inference_default_name?classifier_id=${encodeURIComponent(cid)}&threshold=${thr}`)).json();
      if (!csvName.edited) $('ag-csv-name').value = r.filename;
    } catch (_) { /* ignore */ }
  }, 200);
}
$('ag-csv-name').addEventListener('input', () => { csvName.edited = $('ag-csv-name').value.trim() !== ''; });
$('ag-threshold').addEventListener('input', refreshCsvName);
$('ag-clf').addEventListener('change', refreshCsvName);

$('ag-infer').addEventListener('click', () => runInference(false));

async function runInference(overwrite) {
  const cid = $('ag-clf').value;
  const msg = $('ag-infer-msg');
  if (!cid) { showMsg(msg, 'Train a classifier first.', 'error'); return; }
  const threshold = parseTime($('ag-threshold').value);
  if (threshold === null || Number.isNaN(threshold)) { showMsg(msg, 'Threshold must be a number (0 = 50%).', 'error'); return; }
  const filename = $('ag-csv-name').value.trim() || null;
  try {
    const job = await (await api('/api/agile/inference', { method: 'POST',
      body: { classifier_id: cid, threshold, filename, overwrite } })).json();
    showMsg(msg, '');
    watchJob(job.id);
  } catch (e) {
    if (e.status === 409 && !overwrite) {
      if (confirm(`${e.message}\n\nReplace it?`)) return runInference(true);
      showMsg(msg, 'Not run. Change the file name to keep both.', 'error');
      $('ag-csv-name').focus();
      return;
    }
    showMsg(msg, e.message, 'error');
  }
}

async function loadRuns() {
  if (!agReady()) return;
  let runs;
  try { runs = await (await api('/api/agile/inference_runs')).json(); } catch (_) { return; }
  const box = $('ag-runs');
  if (!runs.length) { box.replaceChildren(); return; }
  const head = el('tr', {}, ...['File', 'Classifier', 'Threshold', 'Detections', 'Made', ''].map((h, i) =>
    el('th', { text: h, class: i === 2 || i === 3 ? 'num' : '' })));
  const rows = runs.slice(0, 15).map((r) => {
    const det = r.detections ? Object.values(r.detections).reduce((x, y) => x + y, 0) : null;
    const copy = el('button', { class: 'link', text: 'Copy path', title: r.path });
    copy.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(r.path); copy.textContent = 'Copied ✓'; }
      catch (_) { prompt('Copy this path:', r.path); }
    });
    return el('tr', {},
      el('td', { class: 'mono small', text: r.filename }),
      el('td', { text: r.classifier_id || '–' }),
      el('td', { class: 'num', text: r.threshold ?? '–' }),
      el('td', { class: 'num', text: det === null ? '–' : det.toLocaleString() }),
      el('td', { class: 'small', text: (r.created_at || '').replace('T', ' ').slice(0, 16) }),
      el('td', {}, el('a', { href: `/api/agile/inference_file/${encodeURIComponent(r.filename)}`, text: 'Download' }),
        el('span', { text: ' · ' }), copy));
  });
  box.replaceChildren(el('div', { class: 'hint', text: 'Earlier runs (newest first):' }),
    el('table', { class: 'labels-table' }, el('thead', {}, head), el('tbody', {}, ...rows)));
}

function watchJob(id) {
  clearInterval(ag.jobTimer);
  $('ag-job').hidden = false;
  $('ag-job-cancel').onclick = () => api(`/api/jobs/${id}/cancel`, { method: 'POST' }).catch(() => {});
  const poll = async () => {
    let job;
    try { job = await (await api(`/api/jobs/${id}`)).json(); } catch (e) {
      clearInterval(ag.jobTimer); showMsg($('ag-infer-msg'), e.message, 'error'); $('ag-job').hidden = true; return;
    }
    $('ag-job-bar').style.width = `${Math.round(job.progress * 100)}%`;
    $('ag-job-msg').textContent = job.message ? `${job.message} (${job.elapsed_s} s)` : 'Starting…';
    if (job.status === 'running') return;
    clearInterval(ag.jobTimer);
    $('ag-job').hidden = true;
    const msg = $('ag-infer-msg');
    loadRuns();
    csvName.edited = false;   // suggest a fresh name for the next run
    refreshCsvName();
    if (job.status === 'done') {
      const res = job.result;
      const counts = Object.entries(res.detections).map(([l, n]) => `${l}: ${n.toLocaleString()}`).join(', ');
      msg.className = 'msg ok';
      msg.replaceChildren(
        el('span', { text: `Done: scored ${res.windows_scored.toLocaleString()} segments in ${job.elapsed_s} s. Detections — ${counts}. ` }),
        el('a', { href: `/api/agile/inference_file/${encodeURIComponent(res.filename)}`, text: 'Download CSV' }),
        el('div', { class: 'hint mono small', text: res.path }));
    } else if (job.status === 'cancelled') {
      showMsg(msg, 'Stopped.');
    } else {
      showMsg(msg, `Failed: ${job.error}`, 'error');
    }
  };
  ag.jobTimer = setInterval(poll, 1000);
  poll();
}

syncSource();
