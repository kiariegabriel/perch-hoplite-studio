/* Perch Hoplite Studio — Embed audio tab and the shared folder browser.
 * Loaded after app.js (uses $, el, api, showMsg, showTab, refreshStatus).
 */
'use strict';

// ======================================================== folder browser ==

const fsState = { target: null, path: null, seq: 0, files: false, onPick: null };

// Folder mode: "Use this folder" fills the input targetId.
// File mode (opts.files): audio files are listed too; clicking one calls
// opts.onPick(path) and closes the browser.
async function openFolderBrowser(targetId, title, opts = {}) {
  fsState.target = targetId;
  fsState.files = !!opts.files;
  fsState.onPick = opts.onPick || null;
  $('fs-title').textContent = title || 'Choose a folder';
  $('fs-choose').hidden = fsState.files;
  $('fs-modal').hidden = false;
  const start = opts.start ?? (targetId ? $(targetId).value.trim() : '');
  try { await fsNavigate(start); } catch (_) { await fsNavigate(''); }
}

async function fsNavigate(path) {
  const seq = ++fsState.seq;  // only the latest navigation may update the view
  let r;
  try {
    r = await (await api(`/api/fs/list?path=${encodeURIComponent(path)}&files=${fsState.files}`)).json();
    if (seq !== fsState.seq) return;
  } catch (e) {
    if (seq !== fsState.seq) return;
    // A typed path that doesn't exist yet (e.g. a new DB folder): show its parent.
    const parent = path.replace(/\/+$/, '').split('/').slice(0, -1).join('/');
    if (path && parent !== path) return fsNavigate(parent);
    throw e;
  }
  fsState.path = r.path;
  $('fs-path').value = r.path;
  $('fs-up').disabled = !r.parent;
  $('fs-up').onclick = () => r.parent && fsNavigate(r.parent);
  $('fs-shortcuts').replaceChildren(...r.shortcuts.map((p) =>
    el('button', { class: 'link', text: p === r.shortcuts[0] ? '🏠 Home' : `📁 ${p}`, onclick: () => fsNavigate(p) })));
  const items = r.dirs.map((d) => {
    const li = el('li', { title: d.path }, el('span', { text: `📁 ${d.name}` }),
      d.is_db ? el('span', { class: 'badge', text: 'database' }) : null);
    li.addEventListener('click', () => fsNavigate(d.path));
    return li;
  });
  if (fsState.files) {
    for (const f of r.files || []) {
      const li = el('li', { title: f.path, class: 'file' }, el('span', { text: `🎵 ${f.name}` }));
      li.addEventListener('click', () => {
        $('fs-modal').hidden = true;
        if (fsState.onPick) fsState.onPick(f.path, r.path);
      });
      items.push(li);
    }
  }
  $('fs-list').replaceChildren(...(items.length ? items
    : [el('li', { class: 'hint', text: fsState.files ? '(no subfolders or audio files)' : '(no subfolders)' })]));
  $('fs-info').textContent = [
    r.is_db ? 'This folder is a Hoplite database.' : '',
    fsState.files ? 'Click an audio file to use it.' :
      (r.n_audio_files ? `${r.n_audio_files.toLocaleString()} audio file(s) directly in this folder.` : ''),
  ].filter(Boolean).join(' ');
}

$('fs-go').addEventListener('click', () => fsNavigate($('fs-path').value).catch((e) => alert(e.message)));
$('fs-path').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('fs-go').click(); });
$('fs-cancel').addEventListener('click', () => { $('fs-modal').hidden = true; });
$('fs-choose').addEventListener('click', () => {
  const input = $(fsState.target);
  input.value = fsState.path;
  $('fs-modal').hidden = true;
  input.dispatchEvent(new Event('change'));
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !$('fs-modal').hidden) $('fs-modal').hidden = true;
});
for (const b of document.querySelectorAll('.browse')) {
  b.addEventListener('click', () => openFolderBrowser(b.dataset.target, b.dataset.title));
}

// ============================================================ embed tab ==

const em = { models: null, scan: null, checkOk: false, jobTimer: null, jobId: null, running: false,
             // Fields the user typed or chose this session; others are re-suggested
             // for each new folder (restored values from last time are suggestions).
             userSet: { dataset: false, db: false } };
const EM_FIELDS = ['em-base', 'em-glob', 'em-db', 'em-dataset', 'em-shard', 'em-dt'];

function emSaveForm() {
  const v = {};
  for (const id of EM_FIELDS) v[id] = $(id).value;
  v.useDt = $('em-use-dt').checked;
  v.model = emModel();
  localStorage.setItem(mkey('hs.embedForm'), JSON.stringify(v));
}

function emRestoreForm() {
  let v;
  try { v = JSON.parse(localStorage.getItem(mkey('hs.embedForm')) || 'null'); } catch (_) { v = null; }
  if (!v) return;
  for (const id of EM_FIELDS) if (v[id] !== undefined) $(id).value = v[id];
  $('em-use-dt').checked = !!v.useDt;
  if (v.model) { const r = document.querySelector(`input[name=em-model][value="${v.model}"]`); if (r) r.checked = true; }
}

function emModel() {
  const r = document.querySelector('input[name=em-model]:checked');
  return r ? r.value : 'perch_v2';
}

async function embedOnTabShown() {
  if (!em.models) {
    try { em.models = await (await api('/api/embed/models')).json(); } catch (e) {
      showMsg($('em-scan-msg'), e.message, 'error'); return;
    }
    $('em-models').replaceChildren(...em.models.models.map((m, i) => {
      const r = el('input', { type: 'radio', name: 'em-model', value: m.key });
      if (i === 0) r.checked = true;
      r.addEventListener('change', () => { emSaveForm(); emCheck(); emBanner(); });
      return el('label', { class: 'model-choice' }, r,
        el('span', {}, el('strong', { text: m.name }), el('span', { class: 'hint', text: m.about })));
    }));
    emRestoreForm();
    emBanner();
  }
  // Re-attach to a job that is still running (e.g. after reloading the page).
  try {
    const jobs = await (await api('/api/jobs?kind=embed')).json();
    const running = jobs.find((j) => j.status === 'running');
    if (running) emWatch(running.id);
  } catch (_) { /* ignore */ }
}

function emBanner() {
  const g = $('em-gpu');
  const model = emModel();
  if (model === 'birdnet_v3.0') {
    const m = em.models;
    const dl = m.birdnet_v3_downloaded ? '' :
      ' The first run downloads the model (345 MB) from Zenodo; after that it works offline.';
    if (m.has_gpu && m.onnx_gpu) {
      g.className = 'card gpu-banner ok';
      g.textContent = `✓ GPU found: ${m.gpus.join(', ')}. BirdNET 3.0 will run on it.` + dl;
    } else if (m.has_gpu) {
      g.className = 'card gpu-banner warn';
      g.textContent = '⚠ This computer has a GPU, but the GPU build of onnxruntime (which BirdNET 3.0 ' +
        'needs) is not installed, so BirdNET 3.0 will run on the CPU. Run "hoplite-studio update" to install it.' + dl;
    } else {
      g.className = 'card gpu-banner warn';
      g.textContent = 'ℹ No GPU found: BirdNET 3.0 will run on the CPU. That works, but large datasets take a while.' + dl;
    }
  } else if (model.startsWith('birdnet')) {
    g.className = 'card gpu-banner warn';
    g.textContent = 'ℹ BirdNET runs on the CPU (TensorFlow Lite), even on a computer with a GPU. ' +
      'Expect it to be slower than Perch v2 on a GPU.';
  } else if (em.models.has_gpu) {
    g.className = 'card gpu-banner ok';
    g.textContent = `✓ GPU found: ${em.models.gpus.join(', ')}. Embedding will be fast (roughly 100–200× faster than real time).`;
  } else {
    g.className = 'card gpu-banner warn';
    g.textContent = '⚠ No GPU found on this computer. Embedding will work, but slowly (it can take about as long as the ' +
      'audio itself). For large datasets, use a computer or Azure VM with a GPU, then copy the database folder here.';
  }
}

function parentOf(p) { return p.replace(/\/+$/, '').split('/').slice(0, -1).join('/') || '/'; }

async function emScan() {
  const base = $('em-base').value.trim();
  if (!base) { showMsg($('em-scan-msg'), 'Choose the folder with your recordings first.', 'error'); return; }
  showMsg($('em-scan-msg'), 'Looking at the files…');
  $('em-scan-result').hidden = true;
  em.scan = null;
  try {
    const s = await (await api('/api/embed/scan', { method: 'POST', body: {
      base_path: base, file_glob: $('em-glob').value.trim() || null,
      shard_len_s: Number($('em-shard').value) || 60 } })).json();
    em.scan = s;
    $('em-base').value = s.base_path;   // normalised by the server (e.g. ~ expanded)
    $('em-glob').value = s.all_audio ? '' : s.file_glob;   // empty box = all audio files
    if (!em.userSet.dataset || !$('em-dataset').value.trim()) $('em-dataset').value = s.default_dataset_name;
    if (!em.userSet.db || !$('em-db').value.trim()) {
      $('em-db').value = `${parentOf(s.base_path)}/${$('em-dataset').value.trim()}_db`;
    }
    // Dates in file names: follow what THIS folder's names contain.
    $('em-use-dt').checked = !!s.datetime_format;
    if (s.datetime_format) $('em-dt').value = s.datetime_format;
    showMsg($('em-scan-msg'), '');
    emRenderScan(s);
    emSaveForm();
    emCheck();
  } catch (e) { showMsg($('em-scan-msg'), e.message, 'error'); }
}
$('em-scan').addEventListener('click', emScan);
$('em-base').addEventListener('change', () => { $('em-glob').value = ''; emScan(); });
$('em-glob').addEventListener('keydown', (e) => { if (e.key === 'Enter') emScan(); });

function emRenderScan(s) {
  const approx = s.estimated ? 'about ' : '';
  const rates = Object.entries(s.sample_rates).map(([r, n]) => `${(Number(r) / 1000).toFixed(1)} kHz (${n})`).join(', ');
  const deps = Object.entries(s.deployments);
  const box = $('em-scan-result');
  box.replaceChildren(...[
    el('p', {}, el('strong', { text: `${s.n_files.toLocaleString()} files` }),
      el('span', { text: ` · ${approx}${s.total_hours.toLocaleString()} hours of audio · ${approx}${s.n_chunks.toLocaleString()} chunks · ${rates}` })),
    el('p', { class: 'hint', text: `Deployments (one per first-level folder): ${s.n_deployments}` +
      (s.n_deployments > deps.length ? ` (showing ${deps.length})` : '') }),
    el('table', {}, el('tbody', {}, ...deps.slice(0, 12).map(([d, n]) =>
      el('tr', {}, el('td', { text: d }), el('td', { class: 'hint', text: `${n} files` }))))),
    el('div', { class: 'hint small' }, el('span', { text: 'Examples:' }),
      el('ul', { class: 'mono' }, ...s.examples.slice(0, 3).map((x) => el('li', { text: x })))),
    el('p', { class: 'small', text: (s.all_audio ? 'All audio files in all subfolders: ' : `Files matching ${s.file_glob}: `)
      + Object.entries(s.file_types).map(([t, n]) => `${n.toLocaleString()} ${t}`).join(' · ') }),
    s.n_skipped ? el('p', { class: 'hint small', text:
      `Not audio, or a type Studio cannot read, so left out: ${s.n_skipped.toLocaleString()} file(s) (`
      + Object.entries(s.skipped_types).map(([t, n]) => `${n.toLocaleString()} ${t}`).join(', ')
      + '). Convert any recordings among them (e.g. .m4a) to .wav or .flac to include them. Hidden files (names starting with ".") are always left out.' }) : null,
    s.n_same_name_groups ? el('p', { class: 'warn', text:
      `⚠ ${s.n_same_name_groups} recording(s) exist in more than one type, e.g. ${s.same_name_groups[0].join(' and ')}. `
      + 'Both copies would be embedded, so searches would show each sound twice. Move or delete one copy, or type a pattern in "Which files" (e.g. **/*.flac).' }) : null,
    s.datetime_format ? el('p', { class: 'small', text:
      `✓ Recording dates/times can be read from the file names (${Math.round(s.datetime_match * 100)}% match ${s.datetime_format}).` }) : null,
    s.n_unreadable_probed ? el('p', { class: 'warn', text:
      `⚠ ${s.n_unreadable_probed} file(s) could not be read and will be skipped, e.g. ${s.unreadable.slice(0, 3).join(', ')}` }) : null,
  ].filter(Boolean));  // replaceChildren would print "null" for skipped parts
  box.hidden = false;
}

let checkTimer = null;
let checkSeq = 0;   // only the newest check may update the message
function emCheck() {
  clearTimeout(checkTimer);
  const seq = ++checkSeq;
  checkTimer = setTimeout(async () => {
    const db = $('em-db').value.trim();
    const ds = $('em-dataset').value.trim();
    em.checkOk = false;
    if (!db || !ds) { showMsg($('em-check-msg'), ''); return; }
    if (em.running) { showMsg($('em-check-msg'), 'Embedding is running; settings are checked again when it finishes.'); return; }
    try {
      const r = await (await api('/api/embed/check', { method: 'POST', body: {
        db_path: db, model_key: emModel(), dataset_name: ds,
        base_path: (em.scan && em.scan.base_path) || $('em-base').value.trim() || null } })).json();
      if (seq !== checkSeq) return;   // the form changed while this was checked
      em.checkOk = true;
      showMsg($('em-check-msg'), (r.status === 'new' ? '✓ ' : r.warn ? '⚠ ' : 'ℹ ') + r.message,
              r.status === 'new' ? 'ok' : r.warn ? 'warn' : '');
    } catch (e) { if (seq === checkSeq) showMsg($('em-check-msg'), e.message, 'error'); }
  }, 300);
}
for (const [id, key] of [['em-db', 'db'], ['em-dataset', 'dataset']]) {
  $(id).addEventListener('input', () => { em.userSet[key] = true; emSaveForm(); emCheck(); });
  $(id).addEventListener('change', () => { em.userSet[key] = true; emSaveForm(); emCheck(); });
}
for (const id of ['em-shard', 'em-dt', 'em-use-dt']) $(id).addEventListener('change', emSaveForm);

$('em-start').addEventListener('click', async () => {
  const msg = $('em-start-msg');
  // The scan must match what is in the boxes now (the user may have edited them).
  if (!em.scan || em.scan.base_path !== $('em-base').value.trim()
      || (em.scan.all_audio ? '' : em.scan.file_glob) !== $('em-glob').value.trim()) {
    showMsg(msg, 'Press "Check files" first (step 1).', 'error');
    return;
  }
  const ds = $('em-dataset').value.trim();
  if (!/^[A-Za-z0-9_-]+$/.test(ds)) { showMsg(msg, 'Dataset name: use letters, digits, "-" and "_" only (no spaces).', 'error'); return; }
  if (!em.checkOk) { showMsg(msg, 'Fix the database folder first (see the message in step 3).', 'error'); return; }
  const body = {
    base_path: em.scan.base_path, file_glob: em.scan.file_glob, dataset_name: ds,
    model_key: emModel(), db_path: $('em-db').value.trim(), shard_len_s: Number($('em-shard').value) || 60,
    datetime_format: $('em-use-dt').checked ? ($('em-dt').value.trim() || null) : null,
    n_chunks: em.scan.n_chunks,
  };
  try {
    const job = await (await api('/api/embed/start', { method: 'POST', body })).json();
    showMsg(msg, '');
    emWatch(job.id);
  } catch (e) { showMsg(msg, e.message, 'error'); }
});

function fmtDuration(s) {
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}

function emWatch(id) {
  em.jobId = id;
  em.running = true;
  clearInterval(em.jobTimer);
  $('em-job-card').hidden = false;
  $('em-job-result').replaceChildren();
  $('em-stop').hidden = false;
  $('em-stop').disabled = false;   // a new job always starts with a working Stop
  $('em-start').disabled = true;
  $('em-stop').onclick = async () => {
    $('em-stop').disabled = true;
    $('em-job-msg').textContent = 'Stopping after the current batch…';
    try { await api(`/api/jobs/${id}/cancel`, { method: 'POST' }); } catch (_) {
      $('em-stop').disabled = false;   // the request did not get through: let the user try again
    }
  };
  let failures = 0;
  const poll = async () => {
    let job;
    try { job = await (await api(`/api/jobs/${id}`)).json(); failures = 0; } catch (e) {
      // One failed check (Studio busy saving, a network hiccup) must not end
      // the watching: the job keeps running and the buttons would stay stuck.
      failures += 1;
      if (failures < 30) { $('em-job-msg').textContent = `No answer from Studio; trying again… (${e.message})`; return; }
      clearInterval(em.jobTimer); em.running = false;
      $('em-job-msg').textContent = `Lost contact with Studio (${e.message}). Reload the page to see the job again.`;
      $('em-start').disabled = false; $('em-stop').disabled = false;
      return;
    }
    $('em-job-desc').textContent = job.description;
    $('em-job-bar').style.width = `${Math.round(job.progress * 100)}%`;
    $('em-job-pct').textContent = `${Math.round(job.progress * 100)}% · ${fmtDuration(job.elapsed_s)}`;
    if (job.status === 'running') {
      // The server says whether a stop was asked for (also after a reload).
      $('em-stop').disabled = !!job.cancel_requested;
      $('em-job-msg').textContent = job.cancel_requested
        ? `Stopping: finishing the audio already being read, then saving (can take a minute or two on a slow drive)… ${job.message || ''}`
        : (job.message || 'Starting… (loading the model can take a minute)');
      return;
    }
    clearInterval(em.jobTimer);
    em.running = false;
    $('em-start').disabled = false;
    $('em-stop').hidden = true;
    $('em-stop').disabled = false;
    emCheck();
    emShowResult(job);
  };
  em.jobTimer = setInterval(poll, 1000);
  poll();
}

function emShowResult(job) {
  const box = $('em-job-result');
  if (job.status === 'failed') {
    $('em-job-msg').textContent = '';
    box.replaceChildren(el('p', { class: 'msg error', text: `Embedding failed: ${job.error}` }));
    return;
  }
  const r = job.result;
  $('em-job-msg').textContent = r.stopped ? job.message : `✓ Finished in ${fmtDuration(r.elapsed_s)}.`;
  const parts = [
    el('p', { text: `${r.windows_in_db.toLocaleString()} segments in the database · ${r.chunks_embedded.toLocaleString()} chunks embedded` +
      (r.device ? ` · on the ${r.device}` + (r.device_note ? ` (${r.device_note})` : '') : '') +
      (r.chunks_skipped ? ` · ${r.chunks_skipped.toLocaleString()} were already done` : '') }),
  ];
  if (r.n_files_without_date) {
    parts.push(el('p', { class: 'hint', text:
      `${r.n_files_without_date} file(s) have no date in their name; they were embedded without a recording date.` }));
  }
  if (r.n_files_without_embeddings) {
    parts.push(el('details', {}, el('summary', { class: 'warn',
      text: `⚠ ${r.n_files_without_embeddings} file(s) produced no embeddings (unreadable, empty or shorter than 1 s)` }),
      el('ul', { class: 'mono small' }, ...r.files_without_embeddings.map((f) => el('li', { text: f })))));
  }
  if (r.n_errors) {
    parts.push(el('details', {}, el('summary', { class: 'warn', text: `⚠ ${r.n_errors} chunk(s) could not be read` }),
      el('ul', { class: 'mono small' }, ...r.errors.map(([w, e]) => el('li', { text: `${w}: ${e}` })))));
  }
  if (!r.stopped) {
    const open = el('button', { class: 'primary', text: 'Open this database for agile modelling' });
    open.addEventListener('click', async () => {
      try {
        await refreshStatus(await (await api('/api/open', { method: 'POST', body: { path: r.db_path } })).json());
        showTab('agile');
        window.scrollTo({ top: 0, behavior: 'smooth' });
      } catch (e) { alert(e.message); }
    });
    parts.push(el('div', { class: 'row' }, open));
  }
  box.replaceChildren(...parts);
}
