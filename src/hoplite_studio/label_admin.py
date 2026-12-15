"""Clearing labels in bulk, with a backup that can be restored ("Undo").

A clear selects annotation rows by class, annotator and answer. Optionally it
also takes every other row saved in the same reviews (same segment_id).

Two safety rules:
* Before anything is deleted, the rows are written to
  <db>/label_backups/<time>_cleared.json (restorable) and a readable .csv.
* A segment marked "I've labelled everything" that loses only SOME of its
  rows has the flag removed. Otherwise training would read the cleared class
  as absent there. The backup records these rows so Undo puts the flag back.
"""

from __future__ import annotations

import base64
import csv
import dataclasses
import datetime as dt
import json
import pathlib
from typing import Any, Callable

from perch_hoplite.db import sqlite_usearch_impl

BACKUP_DIR = 'label_backups'
ANSWERS = {'no': 0, 'yes': 1, 'unsure': 2}
ANSWER_NAMES = {v: k for k, v in ANSWERS.items()}


class ClearError(ValueError):
  """A user-facing problem (message shown as-is)."""


@dataclasses.dataclass
class Selection:
  labels: list[str] | None = None       # None = every class
  annotators: list[str] | None = None   # None = everyone
  answers: list[str] | None = None      # subset of ANSWERS; None = all
  with_segments: bool = False           # also the other sounds saved with them

  def describe(self, display: Callable[[str], str]) -> str:
    parts = [', '.join(display(l) for l in self.labels) if self.labels else 'all classes']
    if self.annotators:
      parts.append('by ' + ', '.join(self.annotators))
    if self.answers:
      parts.append('answered ' + '/'.join(self.answers))
    if self.with_segments:
      parts.append('plus other sounds saved with them')
    return ' · '.join(parts)


def _cursor(db: Any):
  return db._get_cursor()  # pylint: disable=protected-access


def _matching_ids(db: Any, sel: Selection) -> list[int]:
  where, params = [], []
  for col, values in (('label', sel.labels), ('provenance', sel.annotators)):
    if values is not None:
      if not values:
        return []
      where.append(f'{col} IN ({",".join("?" * len(values))})')
      params += list(values)
  if sel.answers is not None:
    bad = set(sel.answers) - set(ANSWERS)
    if bad:
      raise ClearError(f'Unknown answer: {", ".join(sorted(bad))}.')
    if not sel.answers:
      return []
    where.append(f'label_type IN ({",".join("?" * len(sel.answers))})')
    params += [ANSWERS[a] for a in sel.answers]
  sql = 'SELECT id FROM annotations' + (' WHERE ' + ' AND '.join(where) if where else '')
  c = _cursor(db)
  c.execute(sql, params)
  ids = [r[0] for r in c.fetchall()]
  if sel.with_segments and ids:
    c.execute(f'SELECT DISTINCT segment_id FROM annotations WHERE id IN ({_marks(ids)}) '
              'AND segment_id IS NOT NULL', ids)
    segs = [r[0] for r in c.fetchall()]
    if segs:
      c.execute(f'SELECT id FROM annotations WHERE segment_id IN ({_marks(segs)})', segs)
      ids = sorted(set(ids) | {r[0] for r in c.fetchall()})
  return ids


def _marks(values) -> str:
  return ','.join('?' * len(values))


def _rows(db: Any, ids: list[int]) -> list[dict[str, Any]]:
  if not ids:
    return []
  c = _cursor(db)
  out = []
  for i in range(0, len(ids), 900):   # SQLite parameter limit
    chunk = ids[i:i + 900]
    c.execute(f'SELECT * FROM annotations WHERE id IN ({_marks(chunk)})', chunk)
    cols = [d[0] for d in c.description]
    out += [dict(zip(cols, r)) for r in c.fetchall()]
  return out


def _flagged_survivors(db: Any, rows: list[dict[str, Any]]) -> list[int]:
  """Rows NOT being deleted that share an exhaustive review with deleted ones."""
  segs = sorted({r['segment_id'] for r in rows if r.get('segment_id') and r.get('exhaustive')})
  if not segs:
    return []
  gone = {r['id'] for r in rows}
  c = _cursor(db)
  c.execute(f'SELECT id FROM annotations WHERE segment_id IN ({_marks(segs)}) AND exhaustive = 1', segs)
  return [r[0] for r in c.fetchall() if r[0] not in gone]


def _offsets(v) -> tuple[float, ...] | None:
  try:
    if isinstance(v, bytes):
      v = sqlite_usearch_impl.convert_float_list(v)
    return tuple(round(float(x), 3) for x in v) if v is not None else None
  except Exception:  # pylint: disable=broad-except
    return None


def preview(db: Any, sel: Selection, display: Callable[[str], str]) -> dict[str, Any]:
  ids = _matching_ids(db, sel)
  rows = _rows(db, ids)
  by: dict[tuple[str, int], int] = {}
  for r in rows:
    by[(r['label'], r['label_type'])] = by.get((r['label'], r['label_type']), 0) + 1
  per_class: dict[str, dict[str, Any]] = {}
  for (label, t), n in sorted(by.items()):
    d = per_class.setdefault(label, {'label': label, 'display_name': display(label), 'total': 0})
    d[ANSWER_NAMES.get(t, str(t))] = n
    d['total'] += n
  chosen = set(sel.labels or [])
  extra = [d for l, d in per_class.items() if sel.labels and l not in chosen]
  n_segments = len({r.get('segment_id') or (r['recording_id'], _offsets(r.get('segment_offsets'))) for r in rows})
  survivors = _flagged_survivors(db, rows)
  if sel.labels and len(sel.labels) == 1 and not sel.with_segments:
    phrase = display(sel.labels[0])
  else:
    phrase = 'DELETE ALL' if not sel.labels and not sel.annotators and not sel.answers else 'DELETE'
  return {
      'n_rows': len(rows), 'n_segments': n_segments,
      'classes': sorted(per_class.values(), key=lambda d: -d['total']),
      'other_classes_also_cleared': [d['display_name'] for d in extra],
      'n_unflagged': len(survivors),
      'n_unflagged_segments': len({r['segment_id'] for r in _rows(db, survivors)}),
      'confirm_phrase': phrase,
      'description': sel.describe(display),
  }


def _jsonable(v):
  if isinstance(v, bytes):
    return {'__b64__': base64.b64encode(v).decode()}
  if hasattr(v, 'tolist'):          # numpy arrays (FLOAT_LIST columns)
    v = v.tolist()
  if isinstance(v, (list, tuple)):
    return {'__floats__': [float(x) for x in v]}
  return v


def _from_json(v):
  if isinstance(v, dict) and '__b64__' in v:
    return base64.b64decode(v['__b64__'])
  if isinstance(v, dict) and '__floats__' in v:   # stored exactly as Hoplite does
    return sqlite_usearch_impl.adapt_float_list(v['__floats__'])
  return v


def clear(db: Any, db_dir: pathlib.Path, sel: Selection, display: Callable[[str], str],
          expected_rows: int, confirm: str) -> dict[str, Any]:
  """Backs up, then deletes. `expected_rows`/`confirm` must match the preview,
  so nothing saved after the preview is deleted by surprise."""
  pre = preview(db, sel, display)
  if confirm.strip().lower() != pre['confirm_phrase'].lower():
    raise ClearError(f'To confirm, type: {pre["confirm_phrase"]}')
  if pre['n_rows'] != expected_rows:
    raise ClearError(f'The labels changed since the preview ({pre["n_rows"]} now match, '
                     f'not {expected_rows}). Preview again.')
  if not pre['n_rows']:
    raise ClearError('No labels match, so nothing was cleared.')
  rows = _rows(db, _matching_ids(db, sel))
  survivors = _flagged_survivors(db, rows)
  now = dt.datetime.now()
  folder = pathlib.Path(db_dir) / BACKUP_DIR
  folder.mkdir(exist_ok=True)
  stem = folder / f'{now:%Y-%m-%d_%H%M%S}_cleared'
  backup = {'created_at': now.isoformat(timespec='seconds'), 'description': pre['description'],
            'n_rows': len(rows), 'unflagged_ids': survivors,
            'rows': [{k: _jsonable(v) for k, v in r.items()} for r in rows]}
  stem.with_suffix('.json').write_text(json.dumps(backup), encoding='utf-8')
  with open(stem.with_suffix('.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['recording_id', 'start_s', 'end_s', 'label', 'answer', 'annotator',
                'note', 'segment_note', 'annotated_at', 'query_label'])
    for r in rows:
      o = _offsets(r.get('offsets')) or ('', '')
      w.writerow([r['recording_id'], o[0], o[1], r['label'], ANSWER_NAMES.get(r['label_type'], r['label_type']),
                  r.get('provenance'), r.get('note'), r.get('segment_note'), r.get('annotated_at'),
                  r.get('query_label')])
  c = _cursor(db)
  try:
    ids = [r['id'] for r in rows]
    for i in range(0, len(ids), 900):
      chunk = ids[i:i + 900]
      c.execute(f'DELETE FROM annotations WHERE id IN ({_marks(chunk)})', chunk)
    for i in range(0, len(survivors), 900):
      chunk = survivors[i:i + 900]
      c.execute(f'UPDATE annotations SET exhaustive = 0 WHERE id IN ({_marks(chunk)})', chunk)
  except Exception:
    db.rollback()
    raise
  db.commit()
  return {**pre, 'backup': str(stem.with_suffix('.json'))}


def list_backups(db_dir: pathlib.Path) -> list[dict[str, Any]]:
  """Clears that can still be undone, newest first."""
  folder = pathlib.Path(db_dir) / BACKUP_DIR
  out = []
  for p in sorted(folder.glob('*_cleared.json'), reverse=True):
    try:
      meta = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError):
      continue
    out.append({'file': p.name, 'created_at': meta.get('created_at'),
                'description': meta.get('description'), 'n_rows': meta.get('n_rows')})
  return out


def undo(db: Any, db_dir: pathlib.Path, file: str) -> int:
  """Puts back the rows from a backup and the "labelled everything" flags it
  removed. Returns rows restored. The backup is renamed *_restored.json."""
  p = pathlib.Path(db_dir) / BACKUP_DIR / pathlib.Path(file).name
  if not p.name.endswith('_cleared.json') or not p.is_file():
    raise ClearError('That backup was not found (it may have been restored already).')
  data = json.loads(p.read_text(encoding='utf-8'))
  c = _cursor(db)
  c.execute('PRAGMA table_info(annotations)')
  have = {r[1] for r in c.fetchall()}
  n = 0
  try:
    for r in data['rows']:
      cols = [k for k in r if k != 'id' and k in have]   # fresh ids: never clash
      c.execute(f'INSERT INTO annotations ({",".join(cols)}) VALUES ({_marks(cols)})',
                [_from_json(r[k]) for k in cols])
      n += 1
    ids = data.get('unflagged_ids') or []
    for i in range(0, len(ids), 900):
      chunk = ids[i:i + 900]
      c.execute(f'UPDATE annotations SET exhaustive = 1 WHERE id IN ({_marks(chunk)})', chunk)
  except Exception:
    db.rollback()
    raise
  db.commit()
  p.rename(p.with_name(p.name.replace('_cleared.json', '_restored.json')))
  return n
