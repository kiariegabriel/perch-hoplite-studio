/* Perch Hoplite Studio — labelling screen.
 *
 * Times shown to annotators are seconds from the start of the SEGMENT (0–5).
 * The server converts them to recording time before saving.
 */
'use strict';

// ---------------------------------------------------------------- helpers --
const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) node.setAttribute(k, v);
  }
  for (const c of children) if (c) node.append(c);
  return node;
}

async function api(path, options = {}) {
  const opts = { ...options };
  // Plain objects are sent as JSON; files/blobs (audio uploads) as they are.
  if (opts.body && typeof opts.body !== 'string' && !(opts.body instanceof Blob)) {
    opts.body = JSON.stringify(opts.body);
    opts.headers = { 'Content-Type': 'application/json' };
  }
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `Something went wrong (${res.status}).`;
    try {
      const j = await res.json();
      if (typeof j.detail === 'string') msg = j.detail;
      else if (Array.isArray(j.detail)) msg = 'Please check the form: ' + j.detail.map((d) => d.msg).join('; ');
    } catch (_) { /* not JSON */ }
    const err = new Error(msg);
    err.status = res.status;  // e.g. 409 = "already exists", for callers to handle
    throw err;
  }
  return res;
}

function showMsg(node, text, kind = '') {
  node.textContent = text || '';
  node.className = 'msg' + (kind ? ' ' + kind : '');
}

function fmtClock(s) {
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return `${String(m).padStart(2, '0')}:${r.toFixed(1).padStart(4, '0')}`;
}

function parseTime(text) {
  const t = String(text ?? '').trim().replace(',', '.');
  if (t === '') return null;
  const v = Number(t);
  return Number.isFinite(v) ? v : NaN;
}

const round2 = (v) => Math.round(v * 100) / 100;
const segKey = (s) => `${s.recording_id}:${s.start_s}:${s.end_s}`;

// ------------------------------------------------------------------ state --
const state = {
  status: null,
  tab: null,          // set at start-up: last used tab, else Agile (DB open) or Embed
  queue: null,        // the queue the review panel is showing (labelQueue or agileQueue)
  labelQueue: null,   // {kind:'label', dbPath, target, segments:[], index, done:{}}
  agileQueue: null,   // {kind:'agile', ...} built by agile.js from search results
  labelReviewing: false,
  seg: null,          // current segment info from /api/segment
  clip: null,         // {url, start, end} relative to segment start
  answer: null,       // 'yes' | 'no' | 'unsure' | null
  activeRow: null,    // the .entry element S/E keys act on
  dirty: false,
  stopAt: null,       // segment-relative time to stop playback ("Play call")
  audioCache: new Map(),
};

const audioEl = $('audio');

// ---------------------------------------------------------- annotator name --
const annotatorInput = $('annotator');
annotatorInput.value = localStorage.getItem('hs.annotator') || '';
annotatorInput.addEventListener('input', () => {
  localStorage.setItem('hs.annotator', annotatorInput.value.trim());
  annotatorInput.classList.toggle('missing', !annotatorInput.value.trim());
});

// ============================================================== SETUP VIEW ==

// ------------------------------------------------- database toolbar --

// Browser storage is per web address, and a local Studio and one reached
// through an SSH tunnel are both http://localhost:8765. Memory that holds
// paths or work in progress is therefore kept per machine (id from
// /api/machine.js); preferences such as your name stay shared.
const MACHINE = window.STUDIO_MACHINE || 'default';
function mkey(k) { return `${k}@${MACHINE}`; }

async function migrateMachineStorage() {
  // Once per machine: keep older shared memory only where its database is here.
  if (localStorage.getItem(mkey('hs.migrated'))) return;
  const read = (k) => { try { return JSON.parse(localStorage.getItem(k)); } catch (_) { return localStorage.getItem(k); } };
  const recent = Array.isArray(read('hs.recentDbs')) ? read('hs.recentDbs') : [];
  const lastDb = localStorage.getItem('hs.lastDb');
  const queue = read('hs.queue'); const agileState = read('hs.agile');
  const paths = [...new Set([...recent, lastDb, queue && queue.dbPath, agileState && agileState.dbPath].filter(Boolean))];
  let here = new Set();
  if (paths.length) {
    try {
      here = new Set((await (await api('/api/fs/existing_databases', { method: 'POST', body: { paths } })).json()).existing);
    } catch (_) { return; }   // try again next time
  }
  const kept = recent.filter((p) => here.has(p));
  if (kept.length) localStorage.setItem(mkey('hs.recentDbs'), JSON.stringify(kept));
  if (lastDb && here.has(lastDb)) localStorage.setItem(mkey('hs.lastDb'), lastDb);
  if (queue && here.has(queue.dbPath)) localStorage.setItem(mkey('hs.queue'), JSON.stringify(queue));
  if (agileState && here.has(agileState.dbPath)) localStorage.setItem(mkey('hs.agile'), JSON.stringify(agileState));
  localStorage.setItem(mkey('hs.migrated'), '1');
}

const RECENT_KEY = mkey('hs.recentDbs');
const recentDbs = () => { try { return JSON.parse(localStorage.getItem(RECENT_KEY)) || []; } catch (_) { return []; } };
function rememberDb(path) {
  localStorage.setItem(RECENT_KEY, JSON.stringify([path, ...recentDbs().filter((p) => p !== path)].slice(0, 6)));
}
const dbName = (path) => path.split('/').filter(Boolean).pop();

function setDbSummary(s) {
  const ready = !!(s.db_path && s.studio_ready);
  $('db-toolbar').hidden = !ready;
  // The full "open a database" card is only needed when none is ready,
  // or when asked for from the database menu.
  $('db-card').hidden = ready;
  $('db-full').hidden = false;
  $('db-full-close-row').hidden = !ready;
  if (!ready) return;
  rememberDb(s.db_path);
  $('db-summary-name').textContent = dbName(s.db_path);
  $('dbt-menu-btn').title = s.db_path;
  $('dbt-path').textContent = s.db_path;
  $('db-summary-stats').textContent =
    `${s.n_recordings.toLocaleString()} recordings · ${s.n_windows.toLocaleString()} segments · ` +
    `${s.db_labels.length} labels in use`;
  $('dbt-species-n').textContent = s.label_list_size;
}

function setToolbarCollapsed(on) {
  $('db-toolbar').classList.toggle('collapsed', on);
  $('dbt-collapse').textContent = on ? '▾' : '▴';
  $('dbt-collapse').title = on ? 'Show the database bar' : 'Minimise this bar';
  localStorage.setItem('hs.toolbarCollapsed', on ? '1' : '');
}
setToolbarCollapsed(!!localStorage.getItem('hs.toolbarCollapsed'));
$('dbt-collapse').addEventListener('click', () => setToolbarCollapsed(!$('db-toolbar').classList.contains('collapsed')));

function closeDbMenu() { $('dbt-menu').hidden = true; $('dbt-menu-btn').setAttribute('aria-expanded', 'false'); }
$('dbt-menu-btn').addEventListener('click', (e) => {
  e.stopPropagation();
  if (!$('dbt-menu').hidden) { closeDbMenu(); return; }
  const current = state.status && state.status.db_path;
  const others = recentDbs().filter((p) => p !== current).slice(0, 5);
  $('dbt-recent').replaceChildren(...(others.length ? others.map((p) => el('button', {
    class: 'recent', role: 'menuitem', title: p, text: `🗄 ${dbName(p)}`,
    onclick: () => { closeDbMenu(); openDbPath(p); } }))
    : [el('div', { class: 'hint small', style: 'padding:2px 8px', text: 'None yet' })]));
  $('dbt-menu').hidden = false;
  $('dbt-menu-btn').setAttribute('aria-expanded', 'true');
});
document.addEventListener('click', (e) => { if (!$('dbt-menu').hidden && !$('dbt-menu').contains(e.target)) closeDbMenu(); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDbMenu(); });
$('dbt-copy').addEventListener('click', async () => {
  const path = state.status.db_path;
  try { await navigator.clipboard.writeText(path); $('dbt-copy').textContent = '✓ Copied'; }
  catch (_) { prompt('Folder path:', path); }
  setTimeout(() => { $('dbt-copy').textContent = '📋 Copy folder path'; }, 1500);
});
$('dbt-details').addEventListener('click', () => {
  closeDbMenu();
  $('db-card').hidden = false;
  $('db-card').scrollIntoView({ behavior: 'smooth', block: 'start' });
});
$('db-full-close').addEventListener('click', () => { $('db-card').hidden = true; });
$('dbt-open-other').addEventListener('click', () => {
  closeDbMenu();
  // Straight to the folder browser; choosing a folder opens it.
  openFolderBrowser('db-path', 'Choose a database folder', { start: state.status.db_path });
  openAfterBrowse = true;
});
let openAfterBrowse = false;
$('fs-cancel').addEventListener('click', () => { openAfterBrowse = false; });
$('db-path').addEventListener('change', () => {
  if (openAfterBrowse) { openAfterBrowse = false; $('open-db').click(); }
});

async function openDbPath(path) {
  $('db-path').value = path;
  $('open-db').click();
}

async function refreshStatus(status) {
  state.status = status || await (await api('/api/status')).json();
  const s = state.status;
  const box = $('db-status');
  box.replaceChildren();
  $('migrate-box').hidden = true;
  $('queue-card').hidden = true;
  $('audio-settings').hidden = true;
  setDbSummary(s);
  if (typeof agileOnStatus === 'function') agileOnStatus(s);
  if (!s.db_path) {
    box.textContent = 'No database open.';
    return;
  }
  $('db-path').value = s.db_path;
  localStorage.setItem(mkey('hs.lastDb'), s.db_path);
  if (!s.studio_ready) {
    box.textContent = `Opened ${s.db_path}`;
    $('migrate-box').hidden = false;
    return;
  }
  box.append(
    el('span', { text: `✓ ${s.n_recordings.toLocaleString()} recordings, ` +
      `${s.n_windows.toLocaleString()} segments, ${s.db_labels.length} labels in use. ` +
      `Species list: ${s.label_list_size} entries ` }),
    el('span', { class: 'mono small', text: `(${s.label_list_path})` }),
  );
  if (s.labels_error) box.append(el('div', { class: 'msg error', text: s.labels_error }));
  if (s.labels_added && s.labels_added.length) {
    box.append(el('div', { class: 'hint', text:
      `Added to the species list because they were already used in this database: ${
        s.labels_added.map((l) => (s.db_labels.find((d) => d.label === l) || { display_name: l }).display_name).join(', ')}` }));
  }
  // Audio settings
  $('audio-settings').hidden = false;
  const ul = $('audio-bases');
  ul.replaceChildren(...(s.audio_base_paths.length ? s.audio_base_paths : ['(none recorded)'])
    .map((p) => el('li', { text: p })));
  $('audio-root').value = s.audio_root || '';
  // Queue options
  const sel = $('q-label');
  sel.replaceChildren(...s.db_labels.map((l) =>
    el('option', { value: l.label, text: `${l.display_name}  (${l.positive} yes / ${l.total} total)` })));
  if (!s.db_labels.length) sel.append(el('option', { value: '', text: 'No labels yet — use Random segments' }));
  const dep = $('q-deployment');
  dep.replaceChildren(el('option', { value: '', text: 'all deployments' }),
    ...s.deployments.map((d) => el('option', { value: d, text: d })));
  $('queue-card').hidden = false;
  const saved = loadQueue();
  $('resume').hidden = !(saved && saved.dbPath === s.db_path && saved.segments.length);
  if (!$('resume').hidden) {
    const left = saved.segments.length - Object.keys(saved.done).length;
    $('resume').textContent = `Resume where I stopped (${left} left)`;
  }
}

$('open-db').addEventListener('click', async () => {
  const path = $('db-path').value.trim();
  if (!path) return;
  showMsg($('db-status'), 'Opening…');
  try {
    await refreshStatus(await (await api('/api/open', { method: 'POST', body: { path } })).json());
  } catch (e) { $('db-card').hidden = false; showMsg($('db-status'), e.message, 'error'); }
});
$('db-path').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('open-db').click(); });

$('migrate').addEventListener('click', async () => {
  if (!confirm('Prepare this database for Perch Hoplite Studio?\n\nExisting labels are kept. ' +
               'Make a backup first if this is your only copy.')) return;
  try {
    const r = await (await api('/api/migrate', { method: 'POST' })).json();
    await refreshStatus(r);
    alert('Done.\n\n' + r.report);
  } catch (e) { showMsg($('db-status'), e.message, 'error'); }
});

$('save-audio-root').addEventListener('click', async () => {
  try {
    await refreshStatus(await (await api('/api/settings', {
      method: 'POST', body: { audio_root: $('audio-root').value } })).json());
    $('audio-settings').open = true;
  } catch (e) { alert(e.message); }
});

for (const r of document.querySelectorAll('input[name=source]')) {
  r.addEventListener('change', () => {
    const src = document.querySelector('input[name=source]:checked').value;
    $('src-existing').hidden = src !== 'existing_labels';
    $('src-random').hidden = src !== 'random';
  });
}

const queueTargetCombo = makeCombo({ placeholder: 'type a species name (optional)' });
$('q-target-combo').replaceWith(queueTargetCombo.node);

$('start').addEventListener('click', async () => {
  const src = document.querySelector('input[name=source]:checked').value;
  const body = { source: src };
  let target = null;
  if (src === 'existing_labels') {
    body.label = $('q-label').value;
    body.include_negatives = $('q-negatives').checked;
    body.only_without_times = $('q-untimed').checked;
    const l = state.status.db_labels.find((x) => x.label === body.label);
    if (l) target = { label: l.label, display_name: l.display_name };
  } else {
    body.n = Number($('q-n').value) || 50;
    body.deployment = $('q-deployment').value || null;
    if (queueTargetCombo.text() && !queueTargetCombo.value()) {
      showMsg($('queue-msg'), 'Pick the species from the suggestions, or clear the box.', 'error');
      return;
    }
    target = queueTargetCombo.value();
  }
  showMsg($('queue-msg'), 'Finding segments…');
  try {
    const { segments } = await (await api('/api/queue', { method: 'POST', body })).json();
    if (!segments.length) { showMsg($('queue-msg'), 'No segments match. Try other options.', 'error'); return; }
    showMsg($('queue-msg'), '');
    state.labelQueue = { kind: 'label', dbPath: state.status.db_path, target, segments, index: 0, done: {} };
    state.queue = state.labelQueue;
    saveQueue();
    enterReview();
  } catch (e) { showMsg($('queue-msg'), e.message, 'error'); }
});

$('resume').addEventListener('click', () => {
  state.labelQueue = { kind: 'label', ...loadQueue() };
  state.queue = state.labelQueue;
  const firstOpen = state.queue.segments.findIndex((s) => !state.queue.done[segKey(s)]);
  if (firstOpen >= 0) state.queue.index = firstOpen;
  enterReview();
});

function saveQueue() {
  if (!state.queue) return;
  if (state.queue.kind === 'agile') { agileSave(); return; }
  localStorage.setItem(mkey('hs.queue'), JSON.stringify(state.queue));
}
function loadQueue() {
  try { return JSON.parse(localStorage.getItem(mkey('hs.queue'))); } catch (_) { return null; }
}

// ============================================================= REVIEW VIEW ==

function enterReview() {
  state.labelReviewing = true;
  $('setup-view').hidden = true;
  $('review-view').hidden = false;
  $('back').hidden = false;
  loadSegment(state.queue.index);
}

$('back').addEventListener('click', () => {
  if (!confirmLeave()) return;
  audioEl.pause();
  state.labelReviewing = false;
  state.dirty = false;
  $('review-view').hidden = true;
  $('setup-view').hidden = false;
  refreshStatus();
});

function confirmLeave() {
  return !state.dirty || confirm('You have unsaved changes on this segment. Leave without saving?');
}

async function loadSegment(index) {
  const q = state.queue;
  q.index = Math.max(0, Math.min(index, q.segments.length - 1));
  saveQueue();
  const s = q.segments[q.index];
  audioEl.pause();
  showMsg($('save-msg'), '');
  showMsg($('audio-msg'), '');

  // Header
  const nDone = Object.keys(q.done).length;
  $('seg-count').textContent = q.kind === 'agile'
    ? agileTitle(q.index) : `Segment ${q.index + 1} of ${q.segments.length}`;
  if (q.kind === 'agile') agileOnShow(q.index);
  $('seg-where').textContent =
    `${s.filename} · ${fmtClock(s.start_s)}–${fmtClock(s.end_s)}${s.deployment ? ' · ' + s.deployment : ''}`;
  $('progress-bar').style.width = `${(100 * nDone) / q.segments.length}%`;
  $('seg-saved').textContent = q.done[segKey(s)] ? '✓ saved' : `${nDone} saved`;

  // Existing rows for this segment
  let info;
  try {
    info = await (await api(`/api/segment?recording_id=${s.recording_id}&start_s=${s.start_s}&end_s=${s.end_s}`)).json();
  } catch (e) { showMsg($('save-msg'), e.message, 'error'); return; }
  state.seg = { ...s, ...info };
  buildForm(info.rows);
  await loadAudio();
  prefetchNext();
}

// ------------------------------------------------------------------ form --

function segLen() { return state.seg.end_s - state.seg.start_s; }

function buildForm(rows) {
  const me = annotatorInput.value.trim().toLowerCase();
  const target = state.queue.target;
  const mine = rows.filter((r) => r.annotator.toLowerCase() === me);
  const theirs = rows.filter((r) => r.annotator.toLowerCase() !== me);

  $('target-card').hidden = !target;
  if (target) $('target-name').textContent = target.display_name;
  $('calls').replaceChildren();
  $('others').replaceChildren();
  state.activeRow = null;
  fillForm(mine);
  showOtherAnnotators(theirs);

  const needContext = mine.some((r) => r.start !== null && (r.start < 0 || r.end > segLen()));
  if (needContext && !$('context').checked) $('context').checked = true;
  state.dirty = false;
  drawBands();
}

function fillForm(rows) {
  const target = state.queue.target;
  $('calls').replaceChildren();
  $('others').replaceChildren();
  const tRows = target ? rows.filter((r) => r.label === target.label) : [];
  const oRows = target ? rows.filter((r) => r.label !== target.label) : rows;
  setAnswer(tRows.length ? tRows[0].answer : null, false);
  for (const r of tRows) if (r.start !== null) addCallRow(r.start, r.end);
  if (target && !$('calls').children.length) addCallRow();
  for (const r of oRows) addOtherRow(r);
  $('exhaustive').checked = rows.some((r) => r.exhaustive);
  $('seg-note').value = (rows.find((r) => r.segment_note) || {}).segment_note || '';
  const first = $('calls').querySelector('.entry') || $('others').querySelector('.entry');
  if (first) setActive(first);
  drawBands();
}

function showOtherAnnotators(rows) {
  const box = $('others-reviews');
  box.replaceChildren();
  box.hidden = !rows.length;
  if (!rows.length) return;
  const byName = new Map();
  for (const r of rows) {
    if (!byName.has(r.annotator)) byName.set(r.annotator, []);
    byName.get(r.annotator).push(r);
  }
  for (const [name, rs] of byName) {
    const items = rs.map((r) => {
      const t = r.start !== null ? ` ${r.start}–${r.end} s` : ' (whole segment)';
      return el('li', { text: `${r.display_name}: ${r.answer}${t}${r.note ? ' — ' + r.note : ''}` });
    });
    box.append(
      el('div', {}, el('strong', { text: `Labelled earlier by ${name}` }),
        el('button', { class: 'link', text: 'Copy into my form', onclick: () => {
          fillForm(rs); markDirty(); } })),
      el('ul', {}, ...items));
  }
}

function setAnswer(answer, dirty = true) {
  state.answer = answer;
  for (const b of document.querySelectorAll('.answer')) {
    b.classList.toggle('selected', b.dataset.answer === answer);
    b.setAttribute('aria-checked', b.dataset.answer === answer);
  }
  $('calls-box').hidden = !(answer === 'yes' || answer === 'unsure');
  if (dirty) markDirty();
  drawBands();
}
for (const b of document.querySelectorAll('.answer')) {
  b.addEventListener('click', () => setAnswer(state.answer === b.dataset.answer ? null : b.dataset.answer));
}

function timeInput(value) {
  return el('input', { type: 'text', inputmode: 'decimal', class: 'time',
    value: value ?? '', placeholder: '–', autocomplete: 'off' });
}

function makeTimeControls(row, start, end) {
  const sIn = timeInput(start);
  const eIn = timeInput(end);
  row._start = sIn;
  row._end = eIn;
  const mark = (input) => () => { setActive(row); input.value = round2(currentRel()); markDirty(); validateRow(row); };
  for (const i of [sIn, eIn]) i.addEventListener('input', () => { markDirty(); validateRow(row); });
  return [
    el('span', { text: 'Start' }), sIn,
    el('button', { class: 'icon', title: 'Set start to the current playback time (S)', onclick: mark(sIn), text: '⏱ now' }),
    el('span', { text: 'End' }), eIn,
    el('button', { class: 'icon', title: 'Set end to the current playback time (E)', onclick: mark(eIn), text: '⏱ now' }),
    el('button', { class: 'icon', title: 'Play just this part', text: '▶ Play', onclick: () => playRange(row) }),
    el('button', { class: 'icon', title: 'The sound fills the whole segment (repeated or continuous calling): set start and end to the segment edges (W)',
      text: '⟷ Whole segment', onclick: () => fillWholeSegment(row) }),
  ];
}

// Start = 0 and end = segment length, for a sound that calls repeatedly or
// continuously through the whole segment.
function fillWholeSegment(row) {
  setActive(row);
  row._start.value = 0;
  row._end.value = round2(segLen());
  validateRow(row);
  markDirty();
}

function addCallRow(start = null, end = null) {
  const row = el('div', { class: 'entry target-row' });
  row.append(el('span', { class: 'swatch' }), ...makeTimeControls(row, start, end),
    el('button', { class: 'icon', title: 'Remove', text: '✕', onclick: () => removeRow(row) }));
  wireActive(row);
  $('calls').append(row);
  return row;
}
$('add-call').addEventListener('click', () => { setActive(addCallRow()); markDirty(); });

function addOtherRow(r = {}) {
  const row = el('div', { class: 'entry other-row' });
  const combo = makeCombo({
    placeholder: 'Species or sound…',
    initial: r.label ? { label: r.label, display_name: r.display_name } : null,
    onchange: () => { markDirty(); drawBands(); },
  });
  row._combo = combo;
  row._note = el('input', { type: 'text', class: 'note', placeholder: 'note (optional)', value: r.note || '' });
  row._note.addEventListener('input', markDirty);
  row.append(el('span', { class: 'swatch' }), combo.node, ...makeTimeControls(row, r.start, r.end), row._note,
    el('button', { class: 'icon', title: 'Remove', text: '✕', onclick: () => removeRow(row) }));
  wireActive(row);
  $('others').append(row);
  return row;
}
$('add-other').addEventListener('click', () => {
  const row = addOtherRow();
  setActive(row);
  row._combo.focus();
  markDirty();
});

function removeRow(row) {
  row.remove();
  // Keep S/E working: highlight another row if the removed one was highlighted.
  if (state.activeRow === row) setActive(document.querySelector('.entry'));
  markDirty();
}

function wireActive(row) {
  row.addEventListener('focusin', () => setActive(row));
  row.addEventListener('mousedown', () => setActive(row));
}

function setActive(row) {
  if (state.activeRow) state.activeRow.classList.remove('active');
  state.activeRow = row;
  if (row) row.classList.add('active');
  drawBands();
}

function markDirty() { state.dirty = true; drawBands(); }

function rowTimes(row) {
  return { start: parseTime(row._start.value), end: parseTime(row._end.value) };
}

function validateRow(row) {
  const { start, end } = rowTimes(row);
  const lo = clipLo(), hi = clipHi();
  const bad = (v) => Number.isNaN(v) || (v !== null && (v < lo - 1e-6 || v > hi + 1e-6));
  row._start.classList.toggle('invalid', bad(start) || (start !== null && end !== null && end <= start));
  row._end.classList.toggle('invalid', bad(end) || (start !== null && end !== null && end <= start));
}

function clipLo() { return $('context').checked ? -1 : 0; }
function clipHi() { return segLen() + ($('context').checked ? 1 : 0); }

// ----------------------------------------------------- species combobox --

function makeCombo({ placeholder = '', initial = null, onchange = null } = {}) {
  let chosen = initial;  // {label, display_name}
  let results = [];
  let resultsFor = null;  // the query text `results` belong to
  let total = 0;          // list size (empty box: to say how many are not shown)
  let hl = -1;
  let timer = null;
  let pending = null;     // in-flight search promise
  let picking = null;     // in-flight Enter-to-pick
  const input = el('input', { type: 'text', placeholder, autocomplete: 'off', value: initial ? initial.display_name : '' });
  const list = el('ul', { class: 'suggestions', role: 'listbox', hidden: true });
  const node = el('div', { class: 'combo' }, input, list);

  const close = () => { list.hidden = true; hl = -1; };
  const addNew = () => { close(); openAddSound(input.value.trim(), (entry) => pick(entry)); };
  const pick = (r) => {
    chosen = r ? { label: r.label, display_name: r.display_name } : null;
    input.value = r ? r.display_name : '';
    input.classList.remove('invalid');
    close();
    if (onchange) onchange(chosen);
  };
  const render = () => {
    list.replaceChildren();
    const browsing = resultsFor === '';   // empty box: used-in-this-database first
    if (!results.length && !browsing) {
      list.append(el('li', { class: 'none', text: 'Not in the species list. Check the spelling, or add it:' }));
    }
    let hlNode = null;
    results.forEach((r, i) => {
      if (browsing && (i === 0 || r.used !== results[i - 1].used)) {
        list.append(el('li', { class: 'group', text: r.used ? 'Used in this database' : 'Other sounds' }));
      }
      const li = el('li', { class: i === hl ? 'hl' : '', role: 'option' },
        el('span', { text: r.display_name }),
        r.scientific_name ? el('span', { class: 'sci', text: r.scientific_name }) : null,
        el('span', { class: 'cat', text: r.category }));
      li.addEventListener('mousedown', (e) => { e.preventDefault(); pick(r); });
      if (i === hl) hlNode = li;
      list.append(li);
    });
    if (browsing && total > results.length) {
      list.append(el('li', { class: 'none', text: `Type to search all ${total} sounds…` }));
    }
    const typed = input.value.trim();
    if (typed && typeof openAddSound === 'function') {
      const add = el('li', { class: 'add-new', text: `＋ Add “${typed}” as a new sound…` });
      add.addEventListener('mousedown', (e) => { e.preventDefault(); addNew(); });
      list.append(add);
    }
    list.hidden = false;
    if (hlNode) hlNode.scrollIntoView({ block: 'nearest' });
  };
  // Fetches suggestions for the CURRENT text. Responses for older text are
  // dropped, so a slow reply can never overwrite newer results.
  const search = () => {
    const q = input.value;
    clearTimeout(timer);
    pending = (async () => {
      try {
        // Empty box: show more (up to 50), the database's own sounds first.
        const res = await api(`/api/labels/search?q=${encodeURIComponent(q)}${q.trim() ? '' : '&limit=50'}`);
        const r = await res.json();
        if (input.value !== q) return;  // user kept typing; a newer search is coming
        total = Number(res.headers.get('X-Total')) || r.length;
        results = r;
        resultsFor = q;
        hl = results.length ? 0 : -1;
        if (document.activeElement === input) render();
      } catch (_) { /* ignore transient errors while typing */ }
    })();
    return pending;
  };
  input.addEventListener('input', () => {
    if (chosen && input.value !== chosen.display_name) { chosen = null; if (onchange) onchange(null); }
    resultsFor = null;  // what's on screen is now stale
    close();
    clearTimeout(timer);
    timer = setTimeout(search, 120);
  });
  input.addEventListener('focus', () => { if (!chosen) search(); });
  input.addEventListener('keydown', async (e) => {
    if (e.key === 'Enter') {
      if (chosen && input.value === chosen.display_name) return;  // let Enter save
      e.preventDefault();
      e.stopPropagation();
      // Never pick from stale results: wait for the ones matching the text.
      picking = (async () => {
        if (resultsFor !== input.value) await search();
        if (resultsFor === input.value && results.length) pick(results[Math.max(hl, 0)]);
        else if (resultsFor === input.value && input.value.trim() && typeof openAddSound === 'function') addNew();
      })();
      await picking;
      picking = null;
      return;
    }
    if (e.key === 'ArrowDown' && list.hidden) { search(); return; }
    if (list.hidden) return;
    if (e.key === 'ArrowDown') { hl = Math.min(hl + 1, results.length - 1); render(); e.preventDefault(); }
    else if (e.key === 'ArrowUp') { hl = Math.max(hl - 1, 0); render(); e.preventDefault(); }
    else if (e.key === 'Escape') { close(); e.stopPropagation(); }
  });
  input.addEventListener('blur', () => {
    setTimeout(close, 100);
    if (chosen || !input.value.trim()) { input.classList.remove('invalid'); return; }
    const exact = resultsFor === input.value &&
      results.find((r) => r.display_name.toLowerCase() === input.value.trim().toLowerCase());
    if (exact) pick(exact); else input.classList.add('invalid');
  });

  return {
    node,
    value: () => chosen,
    text: () => input.value.trim(),
    focus: () => input.focus(),
    set: (r) => pick(r),  // r = {label, display_name} or null
    // Resolves to the chosen entry once any pick in progress has finished;
    // a name typed in full (e.g. "Wind") is accepted even without Enter.
    settle: async () => {
      if (picking) await picking;
      if (!chosen && input.value.trim()) {
        if (resultsFor !== input.value) await search();
        const exact = results.find((r) => r.display_name.toLowerCase() === input.value.trim().toLowerCase());
        if (exact) pick(exact);
      }
      return chosen;
    },
  };
}

// ------------------------------------------------------------- audio --

function audioParams(s) {
  const ctx = $('context').checked ? 1 : 0;
  return `recording_id=${s.recording_id}&start_s=${s.start_s}&end_s=${s.end_s}&context_s=${ctx}`;
}

async function fetchClip(s) {
  const key = `${segKey(s)}|${audioParams(s)}|${$('boost').checked}`;
  if (state.audioCache.has(key)) return state.audioCache.get(key);
  const p = (async () => {
    const res = await api(`/api/audio?${audioParams(s)}&boost=${$('boost').checked}`);
    return { url: URL.createObjectURL(await res.blob()),
             start: Number(res.headers.get('X-Clip-Start')),
             end: Number(res.headers.get('X-Clip-End')),
             sampleRate: Number(res.headers.get('X-Sample-Rate')) };
  })();
  state.audioCache.set(key, p);
  p.catch(() => state.audioCache.delete(key));
  // Keep the cache small.
  while (state.audioCache.size > 6) {
    const [oldKey, oldP] = state.audioCache.entries().next().value;
    state.audioCache.delete(oldKey);
    oldP.then((c) => URL.revokeObjectURL(c.url)).catch(() => {});
  }
  return p;
}

async function loadAudio() {
  const s = state.seg;
  try {
    state.clip = await fetchClip(s);
  } catch (e) {
    state.clip = null;
    audioEl.removeAttribute('src');
    showMsg($('audio-msg'), e.message, 'error');
    drawTimeline();
    return;
  }
  audioEl.src = state.clip.url;
  audioEl.playbackRate = Number($('speed').value);
  audioEl.loop = $('loop').checked;
  drawTimeline();
  updateSpecVisibility();
}

function prefetchNext() {
  const q = state.queue;
  const next = q.segments[q.index + 1];
  if (next) fetchClip(next).catch(() => {});
}

// Fetches a spectrogram PNG into <img>, and draws its frequency labels
// (from the X-Freq-Ticks header) into ticksEl. Only the newest request for
// a given image may update it, so quick changes never show a stale picture.
async function loadSpectrogramInto(img, ticksEl, url) {
  const seq = (img._seq || 0) + 1;
  img._seq = seq;
  try {
    const res = await api(url);
    const blob = await res.blob();
    if (img._seq !== seq) return;
    if (img._url) URL.revokeObjectURL(img._url);
    img._url = URL.createObjectURL(blob);
    img.src = img._url;
    const ticks = JSON.parse(res.headers.get('X-Freq-Ticks') || '[]');
    if (ticksEl) {
      ticksEl.replaceChildren(...ticks.map(([hz, frac]) => el('span', {
        style: `bottom:${(frac * 100).toFixed(2)}%`, text: `${hz}` })),  // Hz, as Perch labels them
        el('span', { class: 'unit', text: 'Hz' }));
    }
  } catch (e) {
    if (img._seq === seq) showMsg($('audio-msg'), `Spectrogram: ${e.message}`, 'error');
  }
}

function loadSpectrogram() {
  if (!state.seg) return;
  const max = $('spec-max').value;
  $('spec-wrap').hidden = false;
  $('spec-opts').hidden = false;
  loadSpectrogramInto($('spec'), $('spec-ticks'),
    `/api/spectrogram?${audioParams(state.seg)}&height_px=340` + (max ? `&max_freq_hz=${max}` : ''));
}

function updateSpecVisibility() {
  const on = $('show-spec').checked;
  localStorage.setItem('hs.spec', JSON.stringify({ on, max: $('spec-max').value }));
  if (on) loadSpectrogram();
  else { $('spec-wrap').hidden = true; $('spec-opts').hidden = true; }
}

// Restore the annotator's spectrogram preferences.
(() => {
  try {
    const p = JSON.parse(localStorage.getItem('hs.spec') || '{}');
    // Shown by default (like the grid and Perch); a saved choice wins.
    $('show-spec').checked = p.on === undefined ? true : !!p.on;
    if (p.max !== undefined) $('spec-max').value = p.max;
  } catch (_) { /* ignore */ }
})();

// Segment-relative time of the playhead.
function currentRel() { return state.clip ? state.clip.start + audioEl.currentTime : 0; }

function togglePlay() {
  if (!state.clip) return;
  state.stopAt = null;
  if (audioEl.paused) audioEl.play(); else audioEl.pause();
}

function playRange(row) {
  const { start, end } = rowTimes(row);
  if (start === null || Number.isNaN(start)) { audioEl.currentTime = 0; togglePlay(); return; }
  audioEl.currentTime = Math.max(0, start - state.clip.start);
  state.stopAt = (end !== null && !Number.isNaN(end)) ? end : null;
  audioEl.play();
}

$('play').addEventListener('click', togglePlay);
audioEl.addEventListener('play', () => { $('play').textContent = '❚❚ Pause'; tick(); });
audioEl.addEventListener('pause', () => { $('play').textContent = '▶ Play'; });
audioEl.addEventListener('ended', () => { $('play').textContent = '▶ Play'; drawPlayhead(); });
$('loop').addEventListener('change', () => { audioEl.loop = $('loop').checked; });
$('speed').addEventListener('change', () => { audioEl.playbackRate = Number($('speed').value); });
$('boost').addEventListener('change', loadAudio);
$('context').addEventListener('change', () => {
  for (const r of document.querySelectorAll('.entry')) validateRow(r);
  loadAudio();
});
for (const id of ['show-spec', 'spec-max']) $(id).addEventListener('change', updateSpecVisibility);

function tick() {
  drawPlayhead();
  if (state.stopAt !== null && currentRel() >= state.stopAt) {
    audioEl.pause();
    state.stopAt = null;
  }
  if (!audioEl.paused) requestAnimationFrame(tick);
}

// ---------------------------------------------------------- timeline --

function xOf(t) {  // segment-relative time -> % across the clip
  const c = state.clip || { start: 0, end: segLen() };
  return (100 * (t - c.start)) / (c.end - c.start);
}

function drawTimeline() {
  const bar = $('bar');
  bar.replaceChildren();
  const c = state.clip || { start: 0, end: segLen() };
  if (c.start < 0) bar.append(el('div', { class: 'context', style: `left:0;width:${xOf(0)}%` }));
  if (c.end > segLen()) bar.append(el('div', { class: 'context', style: `left:${xOf(segLen())}%;right:0` }));
  for (let t = Math.ceil(c.start); t <= Math.floor(c.end); t++) {
    bar.append(el('div', { class: 'tick', style: `left:${xOf(t)}%` }, el('span', { text: `${t}` })));
  }
  drawBands();
  drawPlayhead();
}

function drawBands() {
  const box = $('bands');
  const marks = $('marks');
  if (!box || !state.seg) return;
  box.replaceChildren();
  marks.replaceChildren();
  const showCalls = state.answer === 'yes' || state.answer === 'unsure';
  for (const row of document.querySelectorAll('.entry')) {
    const isTarget = row.classList.contains('target-row');
    if (isTarget && !showCalls) continue;
    const { start, end } = rowTimes(row);
    const kind = isTarget ? 'target' : 'other';
    const active = row === state.activeRow;
    // Dashed lines for whichever times the active row already has.
    if (active) {
      for (const t of [start, end]) {
        if (t !== null && !Number.isNaN(t)) marks.append(el('div', { class: `mark ${kind}`, style: `left:${xOf(t)}%` }));
      }
    }
    if (start === null || end === null || Number.isNaN(start) || Number.isNaN(end) || end <= start) continue;
    const name = isTarget ? state.queue.target.display_name : ((row._combo && row._combo.value()) || {}).display_name || '';
    box.append(el('div', {
      class: `band ${kind}${active ? ' active' : ''}`,
      style: `left:${xOf(start)}%;width:${xOf(end) - xOf(start)}%`, title: name }));
  }
}

function drawPlayhead() {
  $('playhead').style.left = `${Math.max(0, Math.min(100, xOf(currentRel())))}%`;
  $('clock').textContent = currentRel().toFixed(2);
}

$('viz').addEventListener('click', (e) => {
  if (!state.clip) return;
  const rect = $('viz').getBoundingClientRect();
  const frac = (e.clientX - rect.left) / rect.width;
  audioEl.currentTime = Math.max(0, frac * (state.clip.end - state.clip.start));
  state.stopAt = null;
  drawPlayhead();
});

// ----------------------------------------------------------- saving --

function collectForm() {
  const s = state.seg;
  const target = state.queue.target;
  const body = {
    recording_id: s.recording_id, start_s: s.start_s, end_s: s.end_s,
    annotator: annotatorInput.value.trim(),
    exhaustive: $('exhaustive').checked,
    note: $('seg-note').value.trim() || null,
    context_s: $('context').checked ? 1 : 0,
    others: [],
  };
  // Remember what was being searched for (Agile modelling results only).
  if (state.queue.kind === 'agile' && target) body.query_label = target.label;
  const num = (v) => (Number.isNaN(v) ? undefined : v);  // NaN -> let server complain
  if (target) {
    body.target = { label: target.label, answer: state.answer, calls: [] };
    for (const row of $('calls').querySelectorAll('.entry')) {
      const { start, end } = rowTimes(row);
      if (Number.isNaN(start) || Number.isNaN(end)) throw new Error('A call time is not a number.');
      body.target.calls.push({ start: num(start), end: num(end) });
    }
  }
  for (const row of $('others').querySelectorAll('.entry')) {
    const { start, end } = rowTimes(row);
    if (Number.isNaN(start) || Number.isNaN(end)) throw new Error('A time is not a number.');
    const chosen = row._combo.value();
    if (!chosen && row._combo.text()) {
      throw new Error(`"${row._combo.text()}" is not in the species list. Pick a suggestion from the list.`);
    }
    body.others.push({ label: chosen ? chosen.label : '', start, end, note: row._note.value.trim() || null });
  }
  return body;
}

async function save() {
  if (!annotatorInput.value.trim()) {
    annotatorInput.classList.add('missing');
    annotatorInput.focus();
    showMsg($('save-msg'), 'Please type your name (top right) before saving.', 'error');
    return;
  }
  let body;
  try { body = collectForm(); } catch (e) { showMsg($('save-msg'), e.message, 'error'); return; }
  try {
    await api('/api/review', { method: 'POST', body });
  } catch (e) { showMsg($('save-msg'), e.message, 'error'); return; }
  const q = state.queue;
  q.done[segKey(q.segments[q.index])] = true;
  state.dirty = false;
  if (q.kind === 'agile') {
    agileOnSaved(q.index, body.target ? body.target.answer : null,
                 body.others.length > 0 || (body.target && body.target.calls.some((c) => c.start !== undefined && c.start !== null)));
  }
  saveQueue();
  if (q.index < q.segments.length - 1) {
    loadSegment(q.index + 1);
  } else {
    showMsg($('save-msg'), `Saved. That was the last segment — ${Object.keys(q.done).length} saved in this queue.`, 'ok');
    $('progress-bar').style.width = `${(100 * Object.keys(q.done).length) / q.segments.length}%`;
  }
}

$('save').addEventListener('click', save);
$('skip').addEventListener('click', () => { if (confirmLeave()) loadSegment(state.queue.index + 1); });
$('prev').addEventListener('click', () => { if (confirmLeave()) loadSegment(state.queue.index - 1); });
for (const id of ['exhaustive', 'seg-note']) $(id).addEventListener('input', markDirty);

// --------------------------------------------------------- keyboard --

document.addEventListener('keydown', (e) => {
  if ($('review-view').hidden || $('review-view').offsetParent === null) return;
  const typing = ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName) && e.target.type !== 'checkbox';
  if (typing) {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); save(); }
    return;
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (e.key === ' ') { e.preventDefault(); togglePlay(); }
  else if (e.key === 'Enter') { e.preventDefault(); save(); }
  else if (state.queue.target && (k === 'y' || k === 'n' || k === 'u')) {
    setAnswer({ y: 'yes', n: 'no', u: 'unsure' }[k]);
  } else if (k === 'w' && state.activeRow) {
    fillWholeSegment(state.activeRow);
  } else if ((k === 's' || k === 'e') && state.activeRow) {
    const input = k === 's' ? state.activeRow._start : state.activeRow._end;
    input.value = round2(currentRel());
    validateRow(state.activeRow);
    markDirty();
  }
});

window.addEventListener('beforeunload', (e) => {
  if (state.dirty) { e.preventDefault(); e.returnValue = ''; }
});

// --------------------------------------------------------------- tabs --

function showTab(name) {
  if (name === state.tab) return;
  if (!confirmLeave()) return;
  audioEl.pause();
  state.dirty = false;
  state.tab = name;
  for (const b of document.querySelectorAll('.tab[data-tab]')) {
    const on = b.dataset.tab === name;
    b.classList.toggle('active', on);
    b.setAttribute('aria-selected', on);
  }
  for (const t of ['label', 'agile', 'embed']) $(`tab-${t}`).hidden = name !== t;
  localStorage.setItem('hs.tab', name);
  const panel = $('review-view');
  if (name === 'label') {
    $('label-review-slot').append(panel);
    state.queue = state.labelQueue;
    $('back').hidden = false;
    panel.hidden = !state.labelReviewing;
    if (state.labelReviewing && state.queue) loadSegment(state.queue.index);
  } else if (name === 'agile') {
    $('agile-review-slot').append(panel);
    $('back').hidden = true;
    agileOnTabShown();
  } else {
    panel.hidden = true;
    embedOnTabShown();
  }
}
for (const b of document.querySelectorAll('.tab[data-tab]')) {
  b.addEventListener('click', () => showTab(b.dataset.tab));
}

$('find-similar').addEventListener('click', () => {
  if (!state.seg) return;
  const s = { recording_id: state.seg.recording_id, start_s: state.seg.start_s, end_s: state.seg.end_s,
              filename: state.seg.filename };
  const target = state.queue && state.queue.target;
  if (state.tab !== 'agile') showTab('agile');
  if (state.tab === 'agile') agileFindSimilar(s, target);
});

// -------------------------------------------------------------- start --
(async () => {
  annotatorInput.classList.toggle('missing', !annotatorInput.value.trim());
  try {
    await migrateMachineStorage();
    await refreshStatus();
    if (!state.status.db_path && localStorage.getItem(mkey('hs.lastDb'))) {
      $('db-path').value = localStorage.getItem(mkey('hs.lastDb'));
    }
  } catch (e) { showMsg($('db-status'), e.message, 'error'); }
  // First tab: the one used last time; otherwise Agile modelling if a
  // database is ready, or Embed audio to make one.
  const saved = localStorage.getItem('hs.tab');
  const ready = state.status && state.status.db_path && state.status.studio_ready;
  showTab(['label', 'agile', 'embed'].includes(saved) ? saved : (ready ? 'agile' : 'embed'));
})();
