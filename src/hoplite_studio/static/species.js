/* Perch Hoplite Studio — the species list: "Add a new sound" and loading a
 * list from a file. Loaded after app.js and uses its helpers ($, el, api,
 * refreshStatus, state). */

const sp = { onAdded: null, timer: null, seq: 0, guide: null, src: null, previewSeq: 0 };

// ------------------------------------------------------ add a new sound --

async function spGuide() {
  if (!sp.guide) sp.guide = await (await api('/api/labels/guidelines')).json();
  return sp.guide;
}
const spKind = () => document.querySelector('input[name="sound-kind"]:checked').value;
const spBody = () => ({
  kind: spKind(), common_name: $('sound-common').value, scientific_name: $('sound-sci').value,
  category: $('sound-cat').value, aliases: $('sound-aliases').value,
});

// Opens the form. `typed` is what was typed in the search box; `onAdded`
// receives the new (or chosen existing) entry {label, display_name, ...}.
async function openAddSound(typed = '', onAdded = null) {
  sp.onAdded = onAdded;
  try {
    const g = await spGuide();
    $('sound-guide-list').replaceChildren(...g.guidelines.map((t) => el('li', { text: t })));
  } catch (_) { /* guidelines are optional */ }
  const looksSci = /^[A-Z][a-z-]+ [a-z-]+$/.test(typed);   // "Crocuta crocuta"
  $('sound-common').value = looksSci ? '' : typed;
  $('sound-sci').value = looksSci ? typed : '';
  $('sound-aliases').value = '';
  document.querySelector('input[name="sound-kind"][value="species"]').checked = true;
  spKindChanged();
  $('sound-modal').hidden = false;
  (typed && !looksSci ? $('sound-sci') : $('sound-common')).focus();
}

function spKindChanged() {
  const species = spKind() === 'species';
  $('sound-sci-label').textContent = species ? 'Scientific name (required)' : 'Scientific name (optional)';
  $('sound-cat').value = species ? 'biophony' : 'other';
  spCheckSoon();
}

function spCheckSoon() {
  clearTimeout(sp.timer);
  sp.timer = setTimeout(spCheck, 200);
}

async function spCheck() {
  const seq = ++sp.seq;
  const body = spBody();
  if (!body.common_name.trim() && !body.scientific_name.trim()) {
    spRender({ label: '', ok: false, errors: [], similar: [] });
    return;
  }
  try {
    const r = await (await api('/api/labels/check', { method: 'POST', body })).json();
    if (seq === sp.seq) spRender(r);   // drop replies for older text
  } catch (e) {
    if (seq === sp.seq) spRender({ label: '', ok: false, errors: [e.message], similar: [] });
  }
}

function spRender(r) {
  $('sound-id').textContent = r.label || '—';
  $('sound-errors').hidden = !r.errors.length;
  $('sound-errors').replaceChildren(...r.errors.map((t) => el('div', { text: t })));
  $('sound-add').disabled = !r.ok;
  const box = $('sound-similar');
  box.replaceChildren();
  if (!r.similar.length) return;
  box.append(
    el('div', { class: 'hint', text: 'Already in your list. Did you mean one of these?' }),
    el('ul', { class: 'similar' }, ...r.similar.map((s) => el('li', {},
      el('strong', { text: s.display_name }),
      s.scientific_name ? el('em', { class: 'sci', text: s.scientific_name }) : null,
      el('span', { class: 'hint small', text: `· ${s.reason}` }),
      el('button', { class: 'link', text: 'Use this', onclick: () => spDone(s) })))));
}

function spDone(entry) {
  $('sound-modal').hidden = true;
  if (sp.onAdded) sp.onAdded(entry);
  sp.onAdded = null;
}

async function spAdd() {
  if ($('sound-add').disabled) return;
  $('sound-add').disabled = true;
  try {
    const r = await (await api('/api/labels/add', { method: 'POST', body: spBody() })).json();
    spDone(r.entry);
    refreshStatus().then(spListInfo);
  } catch (e) {
    $('sound-errors').hidden = false;
    $('sound-errors').replaceChildren(el('div', { text: e.message }));
  }
}

for (const id of ['sound-common', 'sound-sci', 'sound-aliases']) $(id).addEventListener('input', spCheckSoon);
$('sound-cat').addEventListener('change', spCheckSoon);
document.querySelectorAll('input[name="sound-kind"]').forEach((r) => r.addEventListener('change', spKindChanged));
$('sound-cancel').addEventListener('click', () => { $('sound-modal').hidden = true; });
$('sound-add').addEventListener('click', spAdd);
$('sound-modal').addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { $('sound-modal').hidden = true; e.stopPropagation(); }
  if (e.key === 'Enter' && e.target.tagName === 'INPUT') { e.preventDefault(); e.stopPropagation(); spAdd(); }
});

// -------------------------------------------------- the species list --

function spListInfo() {
  const s = state.status || {};
  $('list-info').textContent = s.label_list_path ? `${s.label_list_size} entries · ${s.label_list_path}` : '';
}

function openSpeciesList() {
  sp.src = null;
  $('list-preview').replaceChildren();
  $('list-apply').hidden = true;
  spListInfo();
  $('list-modal').hidden = false;
}

const names = (es) => el('ul', {}, ...es.map((e) => el('li', {
  text: e.scientific_name ? `${e.display_name} (${e.scientific_name})` : e.display_name })));

async function spPreview(apply) {
  if (!sp.src) return;
  const seq = ++sp.previewSeq;
  const q = sp.src.builtin ? `builtin=${sp.src.builtin}` : `filename=${encodeURIComponent(sp.src.name)}`;
  const opts = { method: 'POST' };
  if (sp.src.file) opts.body = sp.src.file;
  const box = $('list-preview');
  $('list-apply').hidden = true;
  box.replaceChildren(el('div', { class: 'hint', text: apply ? 'Adding…' : 'Reading the list…' }));
  let r;
  try {
    r = await (await api(`/api/labels/import?${q}&apply=${apply}`, opts)).json();
  } catch (e) {
    if (seq === sp.previewSeq) box.replaceChildren(el('div', { class: 'msg error', text: e.message }));
    return;
  }
  if (seq !== sp.previewSeq) return;
  box.replaceChildren();
  const more = (n, shown) => (n > shown ? ` (first ${shown} shown)` : '');
  if (r.applied) {
    box.append(el('div', { class: 'msg ok', text:
      `✓ Added ${r.n_add} new and updated ${r.n_update} existing entries. ` +
      `The list now has ${r.label_list_size} entries.` }));
    sp.src = null;
    refreshStatus().then(spListInfo);
    return;
  }
  box.append(el('p', { text:
    `From ${sp.src.name}: ${r.n_add} new · ${r.n_update} already in the list, to be updated with names from this list · ` +
    `${r.n_same} already in the list · ${r.n_skipped} skipped · ` +
    `${r.n_problems} ${r.n_problems === 1 ? 'line' : 'lines'} not understood.` }));
  if (r.n_add) box.append(el('h4', { text: `New${more(r.n_add, r.add.length)}` }), names(r.add));
  if (r.n_update) box.append(el('h4', { text: `Existing entries that get names from this list${more(r.n_update, r.update.length)}` }),
    el('ul', {}, ...r.update.map((e) => el('li', { text: `${e.display_name}${e.scientific_name ? ` (${e.scientific_name})` : ''}` +
      `${e.aliases && e.aliases.length ? ` · other names: ${e.aliases.join('; ')}` : ''}` }))));
  if (r.n_skipped) box.append(el('h4', { text: 'Skipped (check these)' }),
    el('ul', {}, ...r.skipped.map((e) => el('li', { text: `${e.display_name}${e.scientific_name ? ` (${e.scientific_name})` : ''}: ${e.reason}` }))));
  if (r.n_problems) box.append(el('h4', { text: 'Lines not understood' }),
    el('ul', {}, ...r.problems.map((t) => el('li', { text: t }))));
  const n = r.n_add + r.n_update;
  $('list-apply').hidden = !n;
  $('list-apply').textContent = `Add to list (${n})`;
}

$('db-species').addEventListener('click', openSpeciesList);
$('list-close').addEventListener('click', () => { $('list-modal').hidden = true; });
$('list-add-sound').addEventListener('click', () => openAddSound('', () => spListInfo()));
$('list-file-btn').addEventListener('click', () => $('list-file').click());
$('list-file').addEventListener('change', () => {
  const f = $('list-file').files[0];
  $('list-file').value = '';   // so choosing the same file again still triggers
  if (!f) return;
  sp.src = { file: f, name: f.name };
  spPreview(false);
});
$('list-example').addEventListener('click', () => {
  sp.src = { builtin: 'example_kenya', name: 'the example list (Kenya)' };
  spPreview(false);
});
$('list-apply').addEventListener('click', () => spPreview(true));
$('list-modal').addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && $('sound-modal').hidden) $('list-modal').hidden = true;
});
