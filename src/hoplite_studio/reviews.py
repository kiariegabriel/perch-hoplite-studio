"""Saving and loading one annotator's review of one segment.

The GUI shows times relative to the segment (0-5 s); this module converts
them to recording time before storing, so Hoplite can match rows to windows.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from typing import Any, Callable, Iterable

from ml_collections import config_dict
from perch_hoplite.db import datatypes
from perch_hoplite.db import sqlite_usearch_impl

from hoplite_studio import schema

LabelType = datatypes.LabelType


class ReviewError(ValueError):
  """A user-facing validation problem. Messages are written for annotators."""


@dataclasses.dataclass
class SoundEntry:
  """One line on the review form: a target answer or an 'other species' row.

  start_s / end_s are seconds relative to the segment start, or both None
  when no precise times were given (row then covers the whole segment).
  """

  label: str
  label_type: LabelType = LabelType.POSITIVE
  start_s: float | None = None
  end_s: float | None = None
  note: str | None = None


@dataclasses.dataclass
class SegmentReview:
  recording_id: int
  segment_offsets: tuple[float, float]  # recording time
  annotator: str
  entries: list[SoundEntry]
  exhaustive: bool = False
  note: str | None = None  # segment-level note, stored on every row as segment_note
  context_s: float = 0.0  # how far times may extend beyond the segment
  query_label: str | None = None  # what was being searched for, if from a search


def _validate(review: SegmentReview, allowed_labels: set[str] | None,
              display: Callable[[str], str]) -> None:
  seg_start, seg_end = review.segment_offsets
  seg_len = seg_end - seg_start
  if seg_len <= 0:
    raise ReviewError('Segment has no length.')
  if not review.annotator.strip():
    raise ReviewError('Please enter your annotator name before saving.')
  if not review.entries:
    raise ReviewError('Nothing to save: answer the target question first.')

  # "+ 0.0" turns -0.0 into 0.0 so annotators never see "-0".
  lo, hi = -review.context_s + 0.0, seg_len + review.context_s
  seen = set()
  for i, e in enumerate(review.entries, start=1):
    if not e.label:
      raise ReviewError(f'Row {i}: please choose a species or sound.')
    where = display(e.label)
    if allowed_labels is not None and e.label not in allowed_labels:
      raise ReviewError(
          f'"{e.label}" is not in the species list. '
          'Pick a suggestion from the list.'
      )
    has_start, has_end = e.start_s is not None, e.end_s is not None
    if has_start != has_end:
      raise ReviewError(f'{where}: enter both start and end, or neither.')
    if has_start:
      if e.label_type == LabelType.NEGATIVE:
        raise ReviewError(
            f'{where}: times are only for sounds that are present.'
        )
      if not (lo <= e.start_s <= hi and lo <= e.end_s <= hi):
        raise ReviewError(
            f'{where}: times must be between {lo:g} and {hi:g} seconds.'
        )
      if e.end_s <= e.start_s:
        raise ReviewError(f'{where}: end must be after start.')
    key = (e.label, e.start_s, e.end_s)
    if key in seen:
      raise ReviewError(f'{where}: this entry appears twice.')
    seen.add(key)


def save_segment_review(
    db: Any,
    review: SegmentReview,
    allowed_labels: Iterable[str] | None = None,
    commit: bool = True,
    display: Callable[[str], str] | None = None,
) -> str:
  """Validates and stores a review, replacing this annotator's previous one.

  Returns the segment_id. Raises ReviewError with an annotator-friendly
  message if the form is invalid; nothing is written in that case.
  `display` turns label ids into the names annotators know, for messages.
  """
  if not schema.is_studio_db(db):
    raise RuntimeError('Database has not been prepared for Perch Hoplite Studio.')
  _validate(review, set(allowed_labels) if allowed_labels is not None else None,
            display or (lambda label: label))

  seg_start, seg_end = review.segment_offsets
  seg = [float(seg_start), float(seg_end)]
  annotator = review.annotator.strip()
  segment_id = uuid.uuid4().hex
  now = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
  query_label = review.query_label
  if query_label is None:
    # Re-editing outside a search (e.g. Review tab) keeps the original search.
    query_label = _previous_query_label(db, review.recording_id, seg, annotator)
  try:
    # Editing a review = replace this annotator's rows for this segment.
    delete_segment_review(db, review.recording_id, seg, annotator, commit=False)

    for e in review.entries:
      if e.start_s is None:
        offsets, extent = seg, schema.EXTENT_SEGMENT
      else:
        offsets = [seg_start + e.start_s, seg_start + e.end_s]
        extent = schema.EXTENT_CALL
      db.insert_annotation(
          recording_id=review.recording_id,
          offsets=[round(x, 3) for x in offsets],
          label=e.label,
          label_type=LabelType(e.label_type),
          provenance=annotator,
          handle_duplicates='error',
          extent=extent,
          segment_offsets=seg,
          segment_id=segment_id,
          exhaustive=int(review.exhaustive),
          note=(e.note or '').strip() or None,
          segment_note=(review.note or '').strip() or None,
          annotated_at=now,
          query_label=query_label or None,
      )
  except Exception:
    db.rollback()  # all-or-nothing: keep the previous review intact
    raise
  if commit:
    db.commit()
  return segment_id


def _previous_query_label(db: Any, recording_id: int, seg: list[float],
                          annotator: str) -> str | None:
  cursor = db._get_cursor()  # pylint: disable=protected-access
  cursor.execute(
      'SELECT query_label FROM annotations WHERE recording_id = ? AND provenance = ? '
      'AND segment_offsets = ? AND query_label IS NOT NULL LIMIT 1',
      (recording_id, annotator, sqlite_usearch_impl.adapt_float_list(list(seg))))
  row = cursor.fetchone()
  return row[0] if row else None


def delete_segment_review(
    db: Any,
    recording_id: int,
    segment_offsets: list[float],
    annotator: str,
    commit: bool = True,
) -> int:
  """Removes one annotator's rows for a segment. Returns rows deleted."""
  cursor = db._get_cursor()  # pylint: disable=protected-access
  cursor.execute(
      'DELETE FROM annotations WHERE recording_id = ? AND provenance = ? '
      'AND segment_offsets = ?',
      (recording_id, annotator, sqlite_usearch_impl.adapt_float_list(list(segment_offsets))),
  )
  n = cursor.rowcount
  if commit:
    db.commit()
  return n


def load_segment_rows(
    db: Any, recording_id: int, segment_offsets: list[float]
) -> list[datatypes.Annotation]:
  """All annotators' rows for a segment (for showing/editing a past review)."""
  seg = [float(x) for x in segment_offsets]
  rows = db.get_all_annotations(
      filter=config_dict.create(eq={'recording_id': recording_id})
  )
  return [r for r in rows if list(getattr(r, 'segment_offsets', []) or []) == seg]

