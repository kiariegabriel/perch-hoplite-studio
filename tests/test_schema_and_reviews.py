"""Tests for the Studio schema migration and segment-review storage."""

import tempfile
import unittest

import numpy as np
from perch_hoplite.db import datatypes
from perch_hoplite.db import sqlite_usearch_impl

from hoplite_studio import reviews
from hoplite_studio import schema

LT = datatypes.LabelType


def make_legacy_db(path):
  """A tiny DB shaped like a notebook-made one: 5 s windows, window labels."""
  cfg = sqlite_usearch_impl.get_default_usearch_config(8)
  db = sqlite_usearch_impl.SQLiteUSearchDB.create(db_path=path, usearch_cfg=cfg)
  dep = db.insert_deployment(name='site', project='p')
  rec = db.insert_recording(filename='a/b.WAV', deployment_id=dep)
  rng = np.random.default_rng(0)
  for start in range(0, 30, 5):
    db.insert_window(rec, [float(start), start + 5.0],
                     rng.normal(size=8).astype(np.float32))
  db.insert_annotation(rec, [85.0, 90.0], 'ant', LT.POSITIVE, 'gabe')
  db.insert_annotation(rec, [85.0, 90.0], 'beetle', LT.NEGATIVE, 'gabe')
  db.insert_annotation(rec, [10.0, 15.0], 'ant', LT.NEGATIVE, 'gabe')
  db.commit()
  return db, rec


class MigrationTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.db, self.rec = make_legacy_db(self.tmp.name)

  def tearDown(self):
    self.tmp.cleanup()

  def test_migrate_backfills_legacy_rows(self):
    self.assertIsNone(schema.get_schema_version(self.db))
    report = schema.migrate(self.db)
    self.assertEqual(report.legacy_rows_backfilled, 3)
    self.assertEqual(len(report.columns_added), len(schema.ANNOTATION_COLUMNS))
    self.assertTrue(schema.is_studio_db(self.db))

    rows = self.db.get_all_annotations()
    for r in rows:
      self.assertEqual(r.extent, schema.EXTENT_SEGMENT)
      self.assertEqual(list(r.segment_offsets), list(r.offsets))
      self.assertEqual(r.exhaustive, 0)
    # Rows from the same window+annotator share a segment_id.
    ids = {tuple(r.offsets): r.segment_id for r in rows}
    seg_85 = [r.segment_id for r in rows if list(r.offsets) == [85.0, 90.0]]
    self.assertEqual(len(set(seg_85)), 1)
    self.assertNotEqual(ids[(85.0, 90.0)], ids[(10.0, 15.0)])

  def test_migrate_is_idempotent(self):
    schema.migrate(self.db)
    again = schema.migrate(self.db)
    self.assertEqual(again.columns_added, [])
    self.assertEqual(again.legacy_rows_backfilled, 0)

  def test_reopened_db_still_works_with_plain_hoplite(self):
    schema.migrate(self.db)
    reopened = sqlite_usearch_impl.SQLiteUSearchDB.create(self.tmp.name)
    self.assertEqual(len(reopened.get_all_annotations()), 3)
    self.assertIn('ant', reopened.get_all_labels())


class SegmentReviewTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.db, self.rec = make_legacy_db(self.tmp.name)
    schema.migrate(self.db)
    self.labels = {'ant', 'beetle', 'wind', 'rain'}

  def tearDown(self):
    self.tmp.cleanup()

  def review(self, entries, **kw):
    return reviews.SegmentReview(
        recording_id=self.rec, segment_offsets=(20.0, 25.0),
        annotator='amina', entries=entries, **kw)

  def test_times_stored_in_recording_time(self):
    reviews.save_segment_review(self.db, self.review([
        reviews.SoundEntry('ant', LT.POSITIVE, 1.2, 2.9),
        reviews.SoundEntry('wind', LT.POSITIVE, None, None, note='gusty'),
    ], exhaustive=True), allowed_labels=self.labels)

    rows = {r.label: r for r in reviews.load_segment_rows(
        self.db, self.rec, [20.0, 25.0])}
    self.assertEqual(list(rows['ant'].offsets), [21.2, 22.9])
    self.assertEqual(rows['ant'].extent, schema.EXTENT_CALL)
    self.assertEqual(list(rows['wind'].offsets), [20.0, 25.0])
    self.assertEqual(rows['wind'].extent, schema.EXTENT_SEGMENT)
    self.assertEqual(rows['wind'].note, 'gusty')
    self.assertEqual(rows['ant'].exhaustive, 1)
    self.assertEqual(rows['ant'].segment_id, rows['wind'].segment_id)

  def test_precise_call_maps_to_its_window_only(self):
    reviews.save_segment_review(self.db, self.review([
        reviews.SoundEntry('ant', LT.POSITIVE, 1.2, 2.9)]))
    windows = self.db.get_all_windows()
    ann = [r for r in self.db.get_all_annotations() if r.provenance == 'amina']
    hits = [list(w.offsets) for w in windows if w.intersects(ann[0])]
    self.assertEqual(hits, [[20.0, 25.0]])

  def test_two_calls_same_species(self):
    reviews.save_segment_review(self.db, self.review([
        reviews.SoundEntry('ant', LT.POSITIVE, 0.5, 1.0),
        reviews.SoundEntry('ant', LT.POSITIVE, 3.0, 3.8)]))
    self.assertEqual(
        len(reviews.load_segment_rows(self.db, self.rec, [20.0, 25.0])), 2)

  def test_resave_replaces_previous_review(self):
    reviews.save_segment_review(self.db, self.review([
        reviews.SoundEntry('ant', LT.POSITIVE, 1.0, 2.0),
        reviews.SoundEntry('rain')]))
    reviews.save_segment_review(self.db, self.review([
        reviews.SoundEntry('ant', LT.NEGATIVE)]))
    rows = reviews.load_segment_rows(self.db, self.rec, [20.0, 25.0])
    self.assertEqual([(r.label, r.label_type) for r in rows],
                     [('ant', LT.NEGATIVE)])

  def test_other_annotators_untouched_by_resave(self):
    reviews.save_segment_review(self.db, self.review([reviews.SoundEntry('ant')]))
    other = self.review([reviews.SoundEntry('ant', LT.NEGATIVE)])
    other.annotator = 'gabe'
    reviews.save_segment_review(self.db, other)
    reviews.save_segment_review(self.db, self.review([reviews.SoundEntry('rain')]))
    rows = reviews.load_segment_rows(self.db, self.rec, [20.0, 25.0])
    self.assertEqual(sorted((r.provenance, r.label) for r in rows),
                     [('amina', 'rain'), ('gabe', 'ant')])

  def test_validation_messages(self):
    cases = [
        ([reviews.SoundEntry('ant', LT.POSITIVE, 3.0, 2.0)], 'end must be after'),
        ([reviews.SoundEntry('ant', LT.POSITIVE, 1.0, None)], 'both start and end'),
        ([reviews.SoundEntry('ant', LT.POSITIVE, 1.0, 7.0)], 'between 0 and 5'),
        ([reviews.SoundEntry('ant', LT.NEGATIVE, 1.0, 2.0)], 'only for sounds'),
        ([reviews.SoundEntry('Wnd')], 'not in the species list'),
        ([reviews.SoundEntry('')], 'choose a species'),
        ([reviews.SoundEntry('ant'), reviews.SoundEntry('ant')], 'appears twice'),
        ([], 'answer the target'),
    ]
    for entries, msg in cases:
      with self.subTest(msg=msg):
        with self.assertRaisesRegex(reviews.ReviewError, msg):
          reviews.save_segment_review(self.db, self.review(entries),
                                      allowed_labels=self.labels)
    self.assertEqual(
        reviews.load_segment_rows(self.db, self.rec, [20.0, 25.0]), [])

  def test_context_allows_times_past_segment_edge(self):
    reviews.save_segment_review(self.db, self.review(
        [reviews.SoundEntry('ant', LT.POSITIVE, 4.5, 5.8)], context_s=1.0))
    rows = reviews.load_segment_rows(self.db, self.rec, [20.0, 25.0])
    self.assertEqual(list(rows[0].offsets), [24.5, 25.8])


if __name__ == '__main__':
  unittest.main()


class UpgradeTest(unittest.TestCase):

  def test_v1_database_is_upgraded_on_open(self):
    from ml_collections import config_dict
    from hoplite_studio import server
    with tempfile.TemporaryDirectory() as d:
      db = make_legacy_db(d)[0]
      schema.migrate(db)
      meta = config_dict.ConfigDict()
      meta.version = 1            # as left by Studio before query_label existed
      db.insert_metadata(schema.SCHEMA_METADATA_KEY, meta)
      db.commit()
      self.assertTrue(schema.needs_upgrade(db))
      db.db.close()
      st = server.Studio()
      st.open(d)
      self.assertTrue(st.ready)
      self.assertEqual(schema.get_schema_version(st.db), schema.SCHEMA_VERSION)
      st.close()
