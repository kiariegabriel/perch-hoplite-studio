/* Perch Hoplite Studio — clearing labels in bulk (with backup + undo), and
 * removing an unused entry from the species list. Loaded after app.js and
 * species.js; uses $, el, api, makeCombo, refreshStatus, spListInfo. */

const clr = { preview: null, seq: 0 };

const checked = (id) => [...$(id).querySelectorAll('input:checked')].map((i) => i.value);
const allChecked = (id) => $(id).querySelectorAll('input:not(:checked)').length === 0;

// Everything ticked means "no filter" (null), so classes added later are included too.
function clrSelection() {
  return {
    labels: allChecked('clear-classes') ? null : checked('clear-classes'),
    annotators: allChecked('clear-annotators') ? null : checked('clear-annotators'),
    answers: allChecked('clear-answers') ? null : checked('clear-answers'),
    with_segments: $('clear-with-segments').checked,
  };
}

async function openClearLabels() {
  $('clear-modal').hidden = false;
  $('clear-msg').textContent = '';
  $('clear-msg').className = 'msg';
  await clrLoadOptions();
}

async function clrLoadOptions() {
  const o = await (await api('/api/labels/clear/options')).json();
  // Start with nothing ticked for classes, so nothing is selected by accident.
  $('clear-classes').replaceChildren(...(o.classes.length ? o.classes.map((c) => el('label', {},
    el('input', { type: 'checkbox', value: c.label }), el('span', { text: c.display_name }),
    el('span', { class: 'n', text: c.total.toLocaleString() })))
    : [el('span', { class: 'hint', text: 'No labels in this database.' })]));
  $('clear-annotators').replaceChildren(...o.annotators.map((a) => el('label', {},
    el('input', { type: 'checkbox', value: a.name, checked: true }), el('span', { text: a.name }),
    el('span', { class: 'n', text: a.total.toLocaleString() }))));
  clrRenderBackups(o.backups);
  clrPreviewSoon();
}

function clrRenderBackups(backups) {
  $('clear-backups').replaceChildren(...(backups.length ? backups.map((b) => el('li', {},
    el('span', { text: (b.created_at || '').replace('T', ' ') }),
    el('span', { text: `${b.n_rows} labels · ${b.description || ''}` }),
    el('button', { text: 'Undo', onclick: () => clrUndo(b) })))
    : [el('li', { class: 'hint', text: 'Nothing to undo.' })]));
}

let clrTimer = null;
function clrPreviewSoon() {
  clearTimeout(clrTimer);
  clrTimer = setTimeout(clrPreview, 150);
}

async function clrPreview() {
  const seq = ++clr.seq;
  clr.preview = null;
  $('clear-confirm-row').hidden = true;
  $('clear-confirm').value = '';
  $('clear-go').disabled = true;
  const sel = clrSelection();
  const box = $('clear-preview');
  if ((sel.labels && !sel.labels.length) || (sel.annotators && !sel.annotators.length) ||
      (sel.answers && !sel.answers.length)) {
    box.replaceChildren(el('p', { class: 'hint', text: 'Tick at least one class, annotator and answer.' }));
    return;
  }
  let p;
  try {
    p = await (await api('/api/labels/clear/preview', { method: 'POST', body: sel })).json();
  } catch (e) {
    if (seq === clr.seq) box.replaceChildren(el('div', { class: 'msg error', text: e.message }));
    return;
  }
  if (seq !== clr.seq) return;   // the ticks changed while this was loading
  clr.preview = { sel, ...p };
  if (!p.n_rows) {
    box.replaceChildren(el('p', { class: 'hint', text: 'No labels match.' }));
    return;
  }
  const n = (v) => (v || 0).toLocaleString();
  box.replaceChildren(...[
    el('p', {}, el('strong', { text: `This deletes ${n(p.n_rows)} labels on ${n(p.n_segments)} segments` }),
      el('span', { class: 'hint', text: ` (${p.description})` })),
    el('table', {},
      el('tr', {}, ...['Class', 'yes', 'no', 'unsure', 'total'].map((h) => el('th', { text: h }))),
      ...p.classes.map((c) => el('tr', {}, el('td', { text: c.display_name }),
        ...['yes', 'no', 'unsure', 'total'].map((k) => el('td', { text: n(c[k]) }))))),
    p.other_classes_also_cleared.length ? el('div', { class: 'warn', text:
      `Also deleted, because they were saved in the same reviews: ${p.other_classes_also_cleared.join(', ')}.` }) : null,
    p.n_unflagged ? el('div', { class: 'warn', text:
      `${n(p.n_unflagged_segments)} segments were marked "I've labelled everything". Their remaining labels ` +
      'lose that mark; otherwise training would treat the cleared class as absent there. Undo restores it.' }) : null,
  ].filter(Boolean));
  $('clear-confirm-label').textContent = `To confirm, type ${p.confirm_phrase}:`;
  $('clear-confirm').placeholder = p.confirm_phrase;
  $('clear-go').textContent = `Delete ${n(p.n_rows)} labels`;
  $('clear-confirm-row').hidden = false;
}

function clrConfirmOk() {
  return !!clr.preview && $('clear-confirm').value.trim().toLowerCase() === clr.preview.confirm_phrase.toLowerCase();
}

async function clrGo() {
  if (!clrConfirmOk()) return;
  const p = clr.preview;
  $('clear-go').disabled = true;
  try {
    const r = await (await api('/api/labels/clear', { method: 'POST', body: {
      ...p.sel, expected_rows: p.n_rows, confirm: $('clear-confirm').value } })).json();
    $('clear-msg').className = 'msg ok';
    $('clear-msg').textContent = `✓ Deleted ${r.n_rows.toLocaleString()} labels. Backup: ${r.backup}`;
    await clrLoadOptions();
    clrAfterChange();
  } catch (e) {
    $('clear-msg').className = 'msg error';
    $('clear-msg').textContent = e.message;
    clrPreviewSoon();
  }
}

async function clrUndo(b) {
  if (!confirm(`Put back the ${b.n_rows} labels cleared on ${(b.created_at || '').replace('T', ' ')}?`)) return;
  try {
    const r = await (await api('/api/labels/clear/undo', { method: 'POST', body: { file: b.file } })).json();
    $('clear-msg').className = 'msg ok';
    $('clear-msg').textContent = `✓ Restored ${r.restored.toLocaleString()} labels.`;
    await clrLoadOptions();
    clrAfterChange();
  } catch (e) {
    $('clear-msg').className = 'msg error';
    $('clear-msg').textContent = e.message;
  }
}

// Label counts shown elsewhere (database bar, training table) are now stale.
function clrAfterChange() {
  refreshStatus();
  if (typeof refreshLabelSummarySoon === 'function') refreshLabelSummarySoon();
}

$('db-clear').addEventListener('click', openClearLabels);
$('clear-close').addEventListener('click', () => { $('clear-modal').hidden = true; });
$('clear-modal').addEventListener('keydown', (e) => { if (e.key === 'Escape') $('clear-modal').hidden = true; });
for (const id of ['clear-classes', 'clear-annotators', 'clear-answers']) {
  $(id).addEventListener('change', clrPreviewSoon);
}
$('clear-with-segments').addEventListener('change', clrPreviewSoon);
document.querySelectorAll('#clear-modal [data-all], #clear-modal [data-none]').forEach((b) =>
  b.addEventListener('click', () => {
    const on = b.hasAttribute('data-all');
    $(b.dataset.all || b.dataset.none).querySelectorAll('input').forEach((i) => { i.checked = on; });
    clrPreviewSoon();
  }));
$('clear-confirm').addEventListener('input', () => { $('clear-go').disabled = !clrConfirmOk(); });
$('clear-confirm').addEventListener('keydown', (e) => { if (e.key === 'Enter') clrGo(); });
$('clear-go').addEventListener('click', clrGo);

// ------------------------------------------- remove from species list --

const removeCombo = makeCombo({ placeholder: 'type the entry to remove' });
$('list-remove-combo').replaceWith(removeCombo.node);
$('list-remove').addEventListener('click', async () => {
  const msg = $('list-remove-msg');
  const e = await removeCombo.settle();
  if (!e) { msg.className = 'msg error'; msg.textContent = 'Pick an entry from the list first.'; return; }
  if (!confirm(`Remove "${e.display_name}" from the species list?`)) return;
  try {
    await api('/api/labels/remove', { method: 'POST', body: { label: e.label } });
    msg.className = 'msg ok';
    msg.textContent = `✓ Removed "${e.display_name}".`;
    removeCombo.set(null);
    refreshStatus().then(spListInfo);
  } catch (err) {
    msg.className = 'msg error';
    msg.textContent = err.message;
  }
});
