"""Export every label in a database to a CSV that opens in Excel / R / pandas."""

from __future__ import annotations

import csv
import io
from typing import Any

from perch_hoplite.db import datatypes

from hoplite_studio import labels as labels_lib
from hoplite_studio import schema

COLUMNS = (
    'filename', 'deployment', 'recording_datetime',
    'segment_start_s', 'segment_end_s',
    'label', 'common_name', 'scientific_name', 'category',
    'answer', 'call_start_s', 'call_end_s', 'whole_segment',
    'labelled_everything', 'note', 'segment_note',
    'annotator', 'annotated_at', 'segment_id',
)
_ANSWER = {datatypes.LabelType.POSITIVE: 'yes', datatypes.LabelType.NEGATIVE: 'no',
           datatypes.LabelType.UNCERTAIN: 'unsure'}


def _num(x: float) -> str:
  return f'{x:.3f}'.rstrip('0').rstrip('.')


def label_rows(db: Any, label_list: labels_lib.LabelList | None = None) -> list[dict[str, str]]:
  """One dict per annotation, sorted by file, time, label. Times are seconds
  from the start of the recording (call times blank for whole-segment answers)."""
  label_list = label_list or labels_lib.LabelList()
  recs: dict[int, Any] = {}
  deps: dict[int, str] = {}
  rows = []
  for a in db.get_all_annotations():
    rec = recs.get(a.recording_id)
    if rec is None:
      rec = recs[a.recording_id] = db.get_recording(a.recording_id)
      if rec.deployment_id is not None and rec.deployment_id not in deps:
        deps[rec.deployment_id] = db.get_deployment(rec.deployment_id).name
    seg = getattr(a, 'segment_offsets', None) or a.offsets
    is_call = getattr(a, 'extent', None) == schema.EXTENT_CALL
    entry = label_list.get(a.label)
    rows.append({
        'filename': rec.filename,
        'deployment': deps.get(rec.deployment_id, ''),
        'recording_datetime': rec.datetime.isoformat() if rec.datetime else '',
        'segment_start_s': _num(float(seg[0])),
        'segment_end_s': _num(float(seg[1])),
        'label': a.label,
        'common_name': entry.display_name if entry else labels_lib.display_from_label_id(a.label),
        'scientific_name': entry.scientific_name if entry else '',
        'category': entry.category if entry else '',
        'answer': _ANSWER.get(datatypes.LabelType(a.label_type), str(a.label_type)),
        'call_start_s': _num(float(a.offsets[0])) if is_call else '',
        'call_end_s': _num(float(a.offsets[1])) if is_call else '',
        'whole_segment': 'no' if is_call else 'yes',
        'labelled_everything': 'yes' if getattr(a, 'exhaustive', 0) else 'no',
        'note': getattr(a, 'note', None) or '',
        'segment_note': getattr(a, 'segment_note', None) or '',
        'annotator': a.provenance,
        'annotated_at': getattr(a, 'annotated_at', None) or '',
        'segment_id': getattr(a, 'segment_id', None) or '',
    })
  rows.sort(key=lambda r: (r['filename'], float(r['segment_start_s']), r['label'],
                           float(r['call_start_s'] or 0)))
  return rows


def to_csv(rows: list[dict[str, str]]) -> str:
  buf = io.StringIO()
  w = csv.DictWriter(buf, fieldnames=COLUMNS)
  w.writeheader()
  w.writerows(rows)
  # A byte-order mark so Excel reads the text as UTF-8 (names with accents).
  return '﻿' + buf.getvalue()
