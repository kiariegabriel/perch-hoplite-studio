"""Tests for annotation -> window label rules, the split, metrics and training."""

import pathlib
import tempfile
import unittest

import numpy as np
from ml_collections import config_dict
from perch_hoplite.db import datatypes
from perch_hoplite.db import sqlite_usearch_impl

from hoplite_studio import reviews
from hoplite_studio import schema
from hoplite_studio import training

LT = datatypes.LabelType
SE = reviews.SoundEntry


def make_db(path, n_recordings=1, seconds=40, dim=8, seed=0, emb_fn=None):
  db = sqlite_usearch_impl.SQLiteUSearchDB.create(
      db_path=path, usearch_cfg=sqlite_usearch_impl.get_default_usearch_config(dim))
  dep = db.insert_deployment(name='site', project='p')
  rng = np.random.default_rng(seed)
  recs, wins = [], {}
  for r in range(n_recordings):
    rec = db.insert_recording(filename=f'r{r}.wav', deployment_id=dep)
    recs.append(rec)
    for s in range(0, seconds, 5):
      emb = rng.normal(size=dim).astype(np.float32)
      if emb_fn is not None:
        emb = emb + emb_fn(s).astype(np.float32)
      wins[(rec, s)] = db.insert_window(rec, [float(s), s + 5.0], emb)
  model_config = config_dict.ConfigDict()
  model_config.model_key = 'fake'
  model_config.embedding_dim = dim
  db.insert_metadata('model_config', model_config)
  db.commit()
  schema.migrate(db)
  return db, recs, wins


def review(db, rec, seg, entries, annotator='amina', exhaustive=False, context=1.0):
  reviews.save_segment_review(db, reviews.SegmentReview(
      recording_id=rec, segment_offsets=seg, annotator=annotator,
      entries=entries, exhaustive=exhaustive, context_s=context))


class WindowRuleTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.db, (self.rec,), self.w = make_db(self.tmp.name)

  def tearDown(self):
    self.tmp.cleanup()

  def labels_of(self, label, labels=('ant', 'wind')):
    wl = training.build_window_labels(self.db, labels)
    out = {}
    for (rec, s), wid in self.w.items():
      multihot, mask = wl.get(wid)
      i = wl.index[label]
      if mask[i]:
        out[s] = float(multihot[i])
    return out

  def test_notebook_label_stays_on_its_own_window(self):
    # Hoplite's Window.intersects would also hit 0-5 and 10-15.
    self.db.insert_annotation(self.rec, [5.0, 10.0], 'ant', LT.POSITIVE, 'gabe')
    self.db.commit()
    schema.migrate(self.db)
    self.assertEqual(self.labels_of('ant'), {5: 1.0})

  def test_call_needs_real_overlap(self):
    # 9.9-12.0: 0.1 s in window 5-10 (ignored), 2.0 s in 10-15 (positive).
    review(self.db, self.rec, (10.0, 15.0), [SE('ant', LT.POSITIVE, -0.1, 2.0)])
    self.assertEqual(self.labels_of('ant'), {10: 1.0})

  def test_short_call_inside_window_counts(self):
    review(self.db, self.rec, (5.0, 10.0), [SE('ant', LT.POSITIVE, 2.0, 2.3)])
    self.assertEqual(self.labels_of('ant'), {5: 1.0})

  def test_long_call_spanning_two_windows_marks_both(self):
    review(self.db, self.rec, (5.0, 10.0), [SE('ant', LT.POSITIVE, 3.0, 5.9)], context=1.0)
    self.assertEqual(self.labels_of('ant'), {5: 1.0, 10: 1.0})

  def test_negative_and_uncertain(self):
    review(self.db, self.rec, (15.0, 20.0), [SE('ant', LT.NEGATIVE)])
    review(self.db, self.rec, (20.0, 25.0), [SE('ant', LT.UNCERTAIN, 1.0, 2.0)])
    self.assertEqual(self.labels_of('ant'), {15: 0.0})

  def test_exhaustive_makes_unmentioned_labels_negative(self):
    review(self.db, self.rec, (20.0, 25.0), [SE('wind')], exhaustive=True)
    self.assertEqual(self.labels_of('wind'), {20: 1.0})
    self.assertEqual(self.labels_of('ant'), {20: 0.0})
    counts = training.build_window_labels(self.db, ['ant', 'wind']).counts()
    self.assertEqual(counts['ant'].exhaustive_negative, 1)
    self.assertEqual(counts['ant'].negative, 0)

  def test_not_exhaustive_means_unknown(self):
    review(self.db, self.rec, (20.0, 25.0), [SE('wind')], exhaustive=False)
    self.assertEqual(self.labels_of('ant'), {})

  def test_exhaustive_can_be_switched_off(self):
    review(self.db, self.rec, (20.0, 25.0), [SE('wind')], exhaustive=True)
    wl = training.build_window_labels(
        self.db, ['ant'], training.LabelRules(use_exhaustive_negatives=False))
    self.assertEqual(len(wl.window_ids), 0)

  def test_exhaustive_with_target_call_mentioned_is_not_negative(self):
    # Ant mentioned (call at 4.9-5.0 barely overlaps); must not become a "no".
    review(self.db, self.rec, (20.0, 25.0),
           [SE('ant', LT.POSITIVE, 4.9, 5.0), SE('wind')], exhaustive=True)
    self.assertEqual(self.labels_of('ant'), {20: 1.0})

  def test_annotators_disagreeing_average(self):
    review(self.db, self.rec, (25.0, 30.0), [SE('ant')], annotator='a')
    review(self.db, self.rec, (25.0, 30.0), [SE('ant', LT.NEGATIVE)], annotator='b')
    self.assertEqual(self.labels_of('ant'), {25: 0.5})

  def test_labels_outside_target_are_ignored(self):
    review(self.db, self.rec, (0.0, 5.0), [SE('rain')])
    self.assertEqual(self.labels_of('ant'), {})


class SplitAndMetricsTest(unittest.TestCase):

  def test_split_keeps_recordings_whole(self):
    wl = training.WindowLabels(['ant'])
    wid = 0
    for rec in range(6):
      for k in range(5):
        wl.add(wid, rec, 'ant', positive=k < 2)
        wid += 1
    train_ids, eval_ids = training.split_by_recording(wl, 0.3, np.random.default_rng(0))
    train_recs = {wl.window_recording[w] for w in train_ids}
    eval_recs = {wl.window_recording[w] for w in eval_ids}
    self.assertFalse(train_recs & eval_recs)
    self.assertTrue(eval_recs)
    self.assertEqual(len(train_ids) + len(eval_ids), 30)

  def test_split_also_gets_negatives_into_eval(self):
    # Recordings 0-3 hold the yes answers; recordings 4-9 hold only no answers.
    wl = training.WindowLabels(['ant'])
    wid = 0
    for rec in range(10):
      for k in range(4):
        wl.add(wid, rec, 'ant', positive=rec < 4)
        wid += 1
    _, eval_ids = training.split_by_recording(wl, 0.3, np.random.default_rng(0))
    labels = [wl.get(w)[0][0] for w in eval_ids]
    self.assertGreater(labels.count(1.0), 0)
    self.assertGreaterEqual(labels.count(0.0), 0.3 * 24 - 4)

  def test_single_recording_label_stays_in_training(self):
    wl = training.WindowLabels(['ant'])
    for w in range(4):
      wl.add(w, 0, 'ant', positive=w < 2)
    train_ids, eval_ids = training.split_by_recording(wl, 0.3, np.random.default_rng(0))
    self.assertEqual(len(eval_ids), 0)

  def test_metrics(self):
    y = np.array([1, 1, 0, 0])
    self.assertEqual(training._roc_auc(np.array([0.9, 0.8, 0.1, 0.2]), y), 1.0)
    self.assertEqual(training._roc_auc(np.array([0.1, 0.2, 0.9, 0.8]), y), 0.0)
    self.assertEqual(training._roc_auc(np.array([0.5, 0.5, 0.5, 0.5]), y), 0.5)
    self.assertIsNone(training._roc_auc(np.array([0.5]), np.array([1])))
    self.assertAlmostEqual(training._average_precision(np.array([0.9, 0.1, 0.8, 0.2]), y),
                           (1 / 1 + 2 / 4) / 2)  # hits at ranks 1 and 4


class TrainTest(unittest.TestCase):

  def test_eval_windows_never_reach_training_batches(self):
    with tempfile.TemporaryDirectory() as d:
      db, recs, wins = make_db(d, n_recordings=4, seconds=50, dim=8, seed=1)
      for rec in recs:
        for s in range(0, 30, 5):  # label 6 of 10 windows per recording
          review(db, rec, (float(s), s + 5.0), [SE('ant', LT.POSITIVE if s < 10 else LT.NEGATIVE)])
      wl = training.build_window_labels(db, ['ant'])
      dm = training.StudioDataManager(
          target_labels=('ant',), db=db, batch_size=16, rng=np.random.default_rng(0),
          train_ratio=0.5, min_eval_examples=1, weak_negatives_batch_size=16, window_labels=wl)
      train_ids, eval_ids = dm.get_train_test_split()
      self.assertTrue(len(eval_ids))
      seen = set()
      it = dm.batched_example_iterator(train_ids, repeat=True, add_weak_negatives=True)
      for _ in range(20):
        seen.update(int(i) for i in next(it).idx)
      self.assertFalse(seen & set(int(i) for i in eval_ids))
      unlabelled = set(int(i) for i in db.match_window_ids()) - set(int(i) for i in wl.window_ids)
      self.assertTrue(seen & unlabelled)  # weak negatives do appear

  def test_same_seed_same_classifier(self):
    with tempfile.TemporaryDirectory() as d:
      db, recs, _ = make_db(d, n_recordings=2, seconds=20, dim=8, seed=3)
      for rec in recs:
        for s in range(0, 20, 5):
          review(db, rec, (float(s), s + 5.0), [SE('ant', LT.POSITIVE if s == 0 else LT.NEGATIVE)])
      a, _ = training.train(db, training.TrainSettings(labels=['ant'], num_steps=20))
      b, _ = training.train(db, training.TrainSettings(labels=['ant'], num_steps=20))
      np.testing.assert_allclose(a.beta, b.beta)

  def test_train_save_load(self):
    with tempfile.TemporaryDirectory() as d:
      ant_starts = (0, 10, 20)
      # "ant" windows are separable: shifted along embedding dimension 0.
      shift = lambda s: (4.0 if s in ant_starts else -4.0) * np.eye(8)[0]
      db, recs, _ = make_db(d, n_recordings=4, seconds=50, dim=8, seed=1, emb_fn=shift)
      for rec in recs:
        for s in range(0, 50, 5):
          review(db, rec, (float(s), s + 5.0),
                 [SE('ant', LT.POSITIVE if s in ant_starts else LT.NEGATIVE)])
      clf, report = training.train(db, training.TrainSettings(
          labels=['ant'], num_steps=300, learning_rate=0.01))
      self.assertEqual(report['counts']['ant']['positive'], 12)
      self.assertEqual(report['counts']['ant']['negative'], 28)
      self.assertGreater(report['n_eval_windows'], 0)
      self.assertEqual(report['metrics']['ant']['roc_auc'], 1.0)  # separable data
      cid = training.save_classifier(d, 'ant test', clf, report)
      self.assertEqual(cid, 'ant_test')   # one file per name, no timestamp
      with self.assertRaises(training.ClassifierExistsError):
        training.save_classifier(d, 'ant test', clf, report)
      self.assertEqual(training.save_classifier(d, 'ant test', clf, report, overwrite=True), 'ant_test')
      self.assertEqual(len(list((pathlib.Path(d) / training.CLASSIFIER_DIR).glob('*.pt'))), 1)
      self.assertEqual(training.list_classifiers(d)[0]['id'], cid)
      loaded = training.load_classifier(d, cid)
      self.assertEqual(list(loaded.classes), ['ant'])  # JSON gives a list
      np.testing.assert_allclose(loaded.beta, clf.beta, rtol=1e-6)

  def test_train_refuses_without_positives(self):
    with tempfile.TemporaryDirectory() as d:
      db, (rec,), _ = make_db(d)
      review(db, rec, (0.0, 5.0), [SE('ant', LT.NEGATIVE)])
      with self.assertRaisesRegex(ValueError, 'no "yes" examples'):
        training.train(db, training.TrainSettings(labels=['ant']))


if __name__ == '__main__':
  unittest.main()
