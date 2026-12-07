"""Review queues: which segments an annotator works through, in what order.

Sources available now (search results from the agile tab come in step 3):
  * existing_labels: segments that already carry a label, e.g. to add exact
    call times to old whole-window labels ("refine boundaries").
  * random: random embedding windows, optionally from one deployment, for
    exhaustive surveys or collecting negatives.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Iterable

import numpy as np
from ml_collections import config_dict
from perch_hoplite.db import datatypes

from hoplite_studio import schema

LabelType = datatypes.LabelType
MAX_QUEUE = 2000


@dataclasses.dataclass(frozen=True)
class Segment:
  recording_id: int
  start_s: float
  end_s: float

  def key(self) -> tuple[int, float, float]:
    return (self.recording_id, round(self.start_s, 3), round(self.end_s, 3))


def describe(db: Any, segments: Iterable[Segment]) -> list[dict[str, Any]]:
  """Adds filename/deployment so the GUI can show where a segment is from."""
  rec_cache: dict[int, Any] = {}
  dep_cache: dict[int, str] = {}
  out = []
  for s in segments:
    rec = rec_cache.get(s.recording_id)
    if rec is None:
      rec = rec_cache[s.recording_id] = db.get_recording(s.recording_id)
    dep_name = ''
    if rec.deployment_id is not None:
      if rec.deployment_id not in dep_cache:
        dep_cache[rec.deployment_id] = db.get_deployment(rec.deployment_id).name
      dep_name = dep_cache[rec.deployment_id]
    out.append({
        'recording_id': s.recording_id, 'start_s': s.start_s, 'end_s': s.end_s,
        'filename': rec.filename, 'deployment': dep_name,
        'datetime': rec.datetime.isoformat() if rec.datetime else None,
    })
  return out


def existing_label_segments(
    db: Any,
    label: str,
    label_types: Iterable[LabelType] = (LabelType.POSITIVE,),
    only_without_times: bool = False,
    limit: int = MAX_QUEUE,
) -> list[Segment]:
  """Segments that already carry `label`, in recording/time order.

  only_without_times: skip segments where any annotator already gave exact
  call times for this label (i.e. only whole-segment labels remain).
  """
  wanted = {LabelType(t) for t in label_types}
  rows = db.get_all_annotations(filter=config_dict.create(eq={'label': label}))
  has_times: set[tuple] = set()
  found: dict[tuple, Segment] = {}
  for r in rows:
    seg_offsets = getattr(r, 'segment_offsets', None) or r.offsets
    seg = Segment(r.recording_id, float(seg_offsets[0]), float(seg_offsets[1]))
    if getattr(r, 'extent', None) == schema.EXTENT_CALL:
      has_times.add(seg.key())
    if LabelType(r.label_type) in wanted:
      found.setdefault(seg.key(), seg)
  keys = sorted(k for k in found if not (only_without_times and k in has_times))
  return [found[k] for k in keys[:limit]]


def random_segments(
    db: Any,
    n: int,
    seed: int | None = None,
    deployment: str | None = None,
) -> list[Segment]:
  """n random embedding windows (= the segments Perch scored)."""
  n = max(1, min(int(n), MAX_QUEUE))
  dep_filter = config_dict.create(eq={'name': deployment}) if deployment else None
  ids = np.asarray(db.match_window_ids(deployments_filter=dep_filter))
  if ids.size == 0:
    return []
  rng = np.random.default_rng(seed)
  chosen = rng.choice(ids, size=min(n, ids.size), replace=False)
  out = []
  for wid in chosen:
    w = db.get_window(int(wid))
    out.append(Segment(w.recording_id, float(w.offsets[0]), float(w.offsets[1])))
  return out
