"""Perch Hoplite Studio annotation schema: extra columns on Hoplite's `annotations` table.

Everything is stored in Hoplite's own `annotations` table so that the stock
Hoplite notebooks and tools keep working on a Studio database.

Row model (one row per sound per reviewed segment):

  offsets          [start, end] in seconds from the start of the RECORDING.
                   For extent='call' these are the annotator's typed times;
                   for extent='segment' they equal segment_offsets.
  label            Standardised label from the species/sound list.
  label_type       Hoplite LabelType: 0=NEGATIVE, 1=POSITIVE, 2=UNCERTAIN.
  provenance       Annotator id (Hoplite's existing column).

Studio columns:

  extent           'call'    -> offsets mark the actual extent of the sound.
                   'segment' -> offsets cover the whole reviewed segment
                                (no precise times given, or a NEGATIVE).
  segment_offsets  [start, end] of the reviewed segment, recording time.
  segment_id       Links all rows saved from one review of one segment.
  exhaustive       1 if the annotator ticked "I've labelled everything I can
                   hear in this segment", else 0. Lets training treat every
                   listed label that is absent from the segment as NEGATIVE.
  note             Free text about this sound.
  segment_note     Free text about the whole segment (same on every row).
  annotated_at     ISO-8601 timestamp of the save.
  query_label      (v2) The label being searched for when the row was saved
                   from an Agile-modelling search (e.g. a Lion row added while
                   reviewing hyena search results has query_label
                   'crocuta_crocuta'). NULL for reviews not made from a
                   search, and for rows saved before v2 (unknown).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import Any

from ml_collections import config_dict

SCHEMA_VERSION = 2
SCHEMA_METADATA_KEY = 'studio_schema'

EXTENT_CALL = 'call'
EXTENT_SEGMENT = 'segment'
EXTENTS = (EXTENT_CALL, EXTENT_SEGMENT)

# (column name, python type understood by Hoplite's add_extra_table_column).
# Hoplite has no bool column type, so `exhaustive` is an int 0/1.
ANNOTATION_COLUMNS: tuple[tuple[str, type], ...] = (
    ('extent', str),
    ('segment_offsets', list),
    ('segment_id', str),
    ('exhaustive', int),
    ('note', str),
    ('segment_note', str),
    ('annotated_at', str),
    ('query_label', str),
)


@dataclasses.dataclass
class MigrationReport:
  schema_version_before: int | None
  columns_added: list[str]
  legacy_rows_backfilled: int
  total_annotations: int

  def __str__(self) -> str:
    before = self.schema_version_before
    return (
        f'Schema version: {before if before is not None else "none"} -> '
        f'{SCHEMA_VERSION}\n'
        f'Columns added: {", ".join(self.columns_added) or "none (already present)"}\n'
        f'Existing annotations backfilled: {self.legacy_rows_backfilled} '
        f'of {self.total_annotations}'
    )


def get_schema_version(db: Any) -> int | None:
  """Returns the Studio schema version of a Hoplite DB, or None if never migrated."""
  try:
    meta = db.get_metadata(SCHEMA_METADATA_KEY)
  except KeyError:
    return None
  return int(meta.version)


def is_studio_db(db: Any) -> bool:
  """True if the DB is migrated and has every Studio column."""
  if get_schema_version(db) != SCHEMA_VERSION:
    return False
  have = set(db.get_extra_table_columns().get('annotations', {}))
  return all(name in have for name, _ in ANNOTATION_COLUMNS)


def needs_upgrade(db: Any) -> bool:
  """True for a database prepared by an older Studio: it is upgraded silently
  on open (only new, empty columns are added)."""
  v = get_schema_version(db)
  return v is not None and v < SCHEMA_VERSION


def migrate(db: Any, commit: bool = True) -> MigrationReport:
  """Adds Studio columns to a Hoplite SQLite DB and backfills existing rows.

  Idempotent: running it twice changes nothing the second time.

  Existing (notebook-made) annotations are window-level labels, so they are
  backfilled as extent='segment', segment_offsets=offsets, exhaustive=0, and
  a deterministic segment_id grouping rows by (recording, window, annotator).
  """
  version_before = get_schema_version(db)
  if version_before is not None and version_before > SCHEMA_VERSION:
    raise RuntimeError(
        f'Database uses Studio schema v{version_before}, newer than this '
        f'software (v{SCHEMA_VERSION}). Please update hoplite-studio.'
    )

  existing = set(db.get_extra_table_columns().get('annotations', {}))
  added = []
  for name, col_type in ANNOTATION_COLUMNS:
    if name not in existing:
      db.add_extra_table_column('annotations', name, col_type)
      added.append(name)

  # Hoplite has no update-annotation API, so backfill with SQL on the DB's own
  # cursor (same connection and transaction as the column additions).
  cursor = db._get_cursor()  # pylint: disable=protected-access
  cursor.execute(
      """
      UPDATE annotations
      SET extent = ?,
          segment_offsets = offsets,
          exhaustive = 0,
          segment_id = 'legacy:' || recording_id || ':' || hex(offsets)
                       || ':' || provenance
      WHERE extent IS NULL
      """,
      (EXTENT_SEGMENT,),
  )
  backfilled = cursor.rowcount
  cursor.execute('SELECT COUNT(*) FROM annotations')
  total = cursor.fetchone()[0]

  meta = config_dict.ConfigDict()
  meta.version = SCHEMA_VERSION
  meta.migrated_at = dt.datetime.now(dt.timezone.utc).isoformat()
  db.insert_metadata(SCHEMA_METADATA_KEY, meta)

  if commit:
    db.commit()
  return MigrationReport(version_before, added, backfilled, total)
