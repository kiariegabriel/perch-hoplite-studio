"""Tests for scanning audio and embedding it (with Hoplite's placeholder model)."""

import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
from perch_hoplite.agile import embed
from perch_hoplite.db import sqlite_usearch_impl
from perch_hoplite.zoo import model_configs
from perch_hoplite.zoo import placeholder_model

from hoplite_studio import embedding

embedding_preset_identity = embedding.preset_identity

SR = 16000


def placeholder_preset(_key):
  # Hoplite's 'placeholder' preset names its class 'placeholder' but the model
  # registry calls it 'placeholder_model', so build it directly.
  cfg = model_configs.get_preset_model_config('placeholder').model_config
  model = placeholder_model.PlaceholderModel.from_config(cfg)
  return model, embed.ModelConfig(model_key='placeholder_model', embedding_dim=128,
                                  model_config=cfg)


def identity(key):
  return ('placeholder_model', 128) if key == 'placeholder' else embedding_preset_identity(key)


def make_audio(root: pathlib.Path):
  """site_a: one 130 s file; site_b: one 30 s file + one corrupt file."""
  for rel, seconds in (('site_a/20240808_095018.wav', 130), ('site_b/20240808_100000.wav', 30)):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, 0.01 * np.random.default_rng(0).normal(size=seconds * SR).astype(np.float32), SR)
  (root / 'site_b' / '20240808_110000.wav').write_bytes(b'not really audio')
  (root / 'site_b' / 'notes.txt').write_text('field notes')


class EmbeddingTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.root = pathlib.Path(self.tmp.name)
    self.audio = self.root / 'audio'
    make_audio(self.audio)
    self.db_path = str(self.root / 'out_db')
    patches = [mock.patch.object(embedding, 'load_preset', placeholder_preset),
               mock.patch.object(embedding, 'preset_identity', identity),
               mock.patch.object(embedding, 'MODEL_KEYS', embedding.MODEL_KEYS | {'placeholder'})]
    for p in patches:
      p.start()
      self.addCleanup(p.stop)

  def tearDown(self):
    self.tmp.cleanup()

  def run_embed(self, should_stop=lambda: False, batch_size=32):
    scan = embedding.scan_audio(str(self.audio), None)
    progress = embedding.Progress(total_chunks=scan['n_chunks'], should_stop=should_stop)
    res = embedding.run_embedding(str(self.audio), scan['file_glob'], 'soil', 'placeholder',
                                  self.db_path, progress, datetime_format=scan['datetime_format'],
                                  batch_size=batch_size)
    return res, progress

  # -- scanning --

  def test_scan(self):
    s = embedding.scan_audio(str(self.audio), None)
    self.assertEqual(s['file_glob'], embedding.ALL_AUDIO)
    self.assertTrue(s['all_audio'])
    self.assertEqual(s['n_files'], 3)
    self.assertEqual(s['file_types'], {'.wav': 3})
    self.assertEqual(s['skipped_types'], {'.txt': 1})   # notes.txt
    self.assertEqual(s['deployments'], {'site_b': 2, 'site_a': 1})
    self.assertEqual(s['datetime_format'], '%Y%m%d_%H%M%S')
    self.assertEqual(s['n_unreadable_probed'], 1)
    self.assertAlmostEqual(s['total_hours'], 160 / 3600, places=2)
    self.assertEqual(s['n_chunks'], 4)  # 130 s -> 3 chunks of 60 s, 30 s -> 1
    # 'audio' is a generic folder name, so the parent folder's name is used.
    self.assertEqual(s['default_dataset_name'], embedding.default_dataset_name(self.audio))
    self.assertEqual(s['default_dataset_name'], self.root.name.strip('_'))

  def test_scan_errors(self):
    with self.assertRaisesRegex(embedding.EmbedError, 'Folder not found'):
      embedding.scan_audio(str(self.root / 'nope'), None)
    with self.assertRaisesRegex(embedding.EmbedError, 'case-sensitive'):
      embedding.scan_audio(str(self.audio), '*/*.WAV')  # a typed pattern keeps its case
    empty = self.root / 'empty'
    empty.mkdir()
    with self.assertRaisesRegex(embedding.EmbedError, 'No audio files'):
      embedding.scan_audio(str(empty), None)

  def test_all_audio_any_case_type_and_depth(self):
    tone = 0.01 * np.random.default_rng(1).normal(size=10 * SR).astype(np.float32)
    for rel, fmt in (('top.WAV', 'WAV'), ('site_a/deep/er/x.Wav', 'WAV'),
                     ('site_c/y.flac', 'FLAC'), ('site_c/z.OGG', 'OGG')):
      (self.audio / rel).parent.mkdir(parents=True, exist_ok=True)
      sf.write(self.audio / rel, tone, SR, format=fmt)
    (self.audio / 'site_c' / '._y.flac').write_bytes(b'macOS metadata')   # hidden
    (self.audio / '.Trashes').mkdir()
    sf.write(self.audio / '.Trashes' / 'old.wav', tone, SR)              # hidden folder
    (self.audio / 'site_c' / 'phone.m4a').write_bytes(b'unsupported')
    s = embedding.scan_audio(str(self.audio), None)
    self.assertEqual(s['n_files'], 7)
    self.assertEqual(s['file_types'], {'.wav': 3, '.WAV': 1, '.Wav': 1, '.flac': 1, '.OGG': 1})
    self.assertEqual(s['skipped_types'], {'.txt': 1, '.m4a': 1})
    self.assertEqual(s['n_same_name_groups'], 0)
    res, _ = self.run_embed()
    db = sqlite_usearch_impl.SQLiteUSearchDB.create(self.db_path)
    names = {r.filename for r in db.get_all_recordings()}
    self.assertIn('site_a/deep/er/x.Wav', names)
    self.assertIn('top.WAV', names)
    self.assertNotIn('site_c/._y.flac', names)
    self.assertEqual(res['windows_in_db'], 160 + 4 * 10)
    self.assertEqual(res['files_without_embeddings'], ['site_b/20240808_110000.wav'])  # corrupt
    # Re-running finds everything already embedded.
    res2, progress = self.run_embed()
    self.assertEqual(progress.embedded, 0)
    self.assertEqual(res2['windows_in_db'], 200)

  def test_same_recording_in_two_types_is_flagged(self):
    sf.write(self.audio / 'site_a' / '20240808_095018.FLAC', np.zeros(SR, np.float32), SR, format='FLAC')
    s = embedding.scan_audio(str(self.audio), None)
    self.assertEqual(s['n_same_name_groups'], 1)
    self.assertEqual(sorted(s['same_name_groups'][0]),
                     ['site_a/20240808_095018.FLAC', 'site_a/20240808_095018.wav'])

  def test_check_files_stops_when_studio_closes(self):
    from hoplite_studio import closing
    self.addCleanup(closing.EVENT.clear)
    closing.EVENT.set()
    with self.assertRaises(closing.Closing):
      embedding.scan_audio(str(self.audio), None)
    with self.assertRaises(closing.Closing):
      embedding.scan_audio(str(self.audio), '**/*.wav')

  def test_typed_pattern_still_works(self):
    s = embedding.scan_audio(str(self.audio), '**/*.wav')
    self.assertFalse(s['all_audio'])
    self.assertEqual(s['n_files'], 3)

  def test_datetime_detection(self):
    self.assertEqual(embedding.detect_datetime_format(['20240808_095018', '20250101_000000'])[0],
                     '%Y%m%d_%H%M%S')
    fmt, frac = embedding.detect_datetime_format(['RBS_G01_20230411_030002'])
    self.assertEqual(frac, 0.0)

  # -- running --

  def test_embed_new_db(self):
    self.assertEqual(embedding.check_output(self.db_path, 'placeholder', 'soil')['status'], 'new')
    res, progress = self.run_embed()
    self.assertFalse(res['stopped'])
    self.assertEqual(res['windows_in_db'], 160)        # 1 s windows
    self.assertEqual(res['chunks_embedded'], 4)
    # The corrupt file is dropped silently by Hoplite; we report it.
    self.assertEqual(res['files_without_embeddings'], ['site_b/20240808_110000.wav'])
    db = sqlite_usearch_impl.SQLiteUSearchDB.create(self.db_path)
    self.assertEqual(sorted(d.name for d in db.get_all_deployments()), ['site_a', 'site_b'])
    recs = {r.filename: r for r in db.get_all_recordings()}
    self.assertEqual(recs['site_a/20240808_095018.wav'].datetime.hour, 9)  # from filename

  def test_rerun_skips_everything(self):
    self.run_embed()
    res, progress = self.run_embed()
    self.assertEqual(res['chunks_embedded'], 0)
    self.assertEqual(res['chunks_skipped'], 4)
    self.assertEqual(res['windows_in_db'], 160)

  def test_stop_then_resume(self):
    calls = {'n': 0}
    def stop_after_two():
      calls['n'] += 1
      return calls['n'] > 2
    res, _ = self.run_embed(should_stop=stop_after_two, batch_size=1)
    self.assertTrue(res['stopped'])
    self.assertGreater(res['windows_in_db'], 0)
    self.assertLess(res['windows_in_db'], 160)
    res2, _ = self.run_embed()
    self.assertEqual(res2['windows_in_db'], 160)     # completed, no duplicates
    self.assertGreater(res2['chunks_skipped'], 0)    # did not redo finished chunks

  def slow_checks(self):
    """Counts Hoplite's per-window duplicate queries (the slow 'approx' filter)."""
    n = {'approx': 0}
    orig = sqlite_usearch_impl.SQLiteUSearchDB.get_all_windows
    def spy(db, *a, **k):
      f = k.get('filter')
      if f is not None and 'approx' in f:
        n['approx'] += 1
      return orig(db, *a, **k)
    return n, mock.patch.object(sqlite_usearch_impl.SQLiteUSearchDB, 'get_all_windows', spy)

  def windows(self):
    db = sqlite_usearch_impl.SQLiteUSearchDB.create(self.db_path)
    recs = {r.id: r.filename for r in db.get_all_recordings()}
    rows = [(recs[w.recording_id], tuple(w.offsets)) for w in db.get_all_windows()]
    db.db.close()
    return rows

  def test_resumed_run_uses_the_fast_duplicate_check(self):
    calls = {'n': 0}
    def stop_after_two():
      calls['n'] += 1
      return calls['n'] > 2
    self.run_embed(should_stop=stop_after_two, batch_size=1)
    n, spy = self.slow_checks()
    with spy:
      res2, _ = self.run_embed()            # every recording exists now: 'skip' mode
    self.assertEqual(res2['windows_in_db'], 160)
    self.assertEqual(n['approx'], 0)       # Hoplite's slow per-window query never ran
    rows = self.windows()
    self.assertEqual(len(rows), len(set(rows)))   # no duplicate windows

  def test_embedding_everything_again_adds_no_duplicates(self):
    self.run_embed()
    before = sorted(self.windows())
    # Pretend nothing was done, so every chunk is embedded again into the DB.
    with mock.patch.object(embedding, 'chunks_already_embedded', lambda *a, **k: set()):
      res, progress = self.run_embed()
    self.assertEqual(progress.embedded, 4)              # all chunks were processed again...
    self.assertEqual(res['windows_in_db'], 160)         # ...and every window was a duplicate
    self.assertEqual(sorted(self.windows()), before)

  def test_existing_db_checks(self):
    self.run_embed()
    chk = embedding.check_output(self.db_path, 'placeholder', 'soil')
    self.assertEqual(chk['status'], 'append')
    self.assertIn('already has "soil"', chk['message'])
    chk = embedding.check_output(self.db_path, 'placeholder', 'river')
    self.assertIn('ADDED', chk['message'])
    with self.assertRaisesRegex(embedding.EmbedError, 'different model'):
      embedding.check_output(self.db_path, 'perch_8', 'soil')

  def test_no_per_thread_db_copies(self):
    with mock.patch.object(sqlite_usearch_impl.SQLiteUSearchDB, 'thread_split',
                           side_effect=AssertionError('thread_split must not be called')):
      res, _ = self.run_embed()
    self.assertEqual(res['windows_in_db'], 160)

  def test_date_format_matching_no_file_is_refused_early(self):
    loaded = []
    with mock.patch.object(embedding, 'load_preset', side_effect=lambda k: loaded.append(k)):
      with self.assertRaisesRegex(embedding.EmbedError, 'None of the file names contain a date'):
        embedding.run_embedding(str(self.audio), '*/*.wav', 'soil', 'placeholder', self.db_path,
                                embedding.Progress(total_chunks=4), datetime_format='%d-%m-%Y')
    self.assertEqual(loaded, [])                       # refused before loading the model
    self.assertFalse(pathlib.Path(self.db_path).exists())

  def test_some_names_without_date_do_not_stop_the_run(self):
    # e.g. xeno-canto style names next to recorder names.
    sf.write(self.audio / 'site_a' / 'lion_1193390_Zambia.wav',
             np.zeros(20 * SR, np.float32), SR)
    res = embedding.run_embedding(str(self.audio), '*/*.wav', 'soil', 'placeholder', self.db_path,
                                  embedding.Progress(total_chunks=5), datetime_format='%Y%m%d_%H%M%S')
    self.assertFalse(res['stopped'])
    self.assertEqual(res['windows_in_db'], 180)       # 130 + 30 + 20
    self.assertEqual(res['n_files_without_date'], 1)  # only the lion file (the corrupt one is dated)
    db = sqlite_usearch_impl.SQLiteUSearchDB.create(self.db_path)
    recs = {r.filename: r.datetime for r in db.get_all_recordings()}
    self.assertIsNone(recs['site_a/lion_1193390_Zambia.wav'])
    self.assertEqual(recs['site_a/20240808_095018.wav'].hour, 9)

  def test_failed_new_db_is_cleaned_up(self):
    with mock.patch.object(embedding.StudioEmbedWorker, 'process_all',
                           side_effect=RuntimeError('boom')):
      with self.assertRaisesRegex(RuntimeError, 'boom'):
        embedding.run_embedding(str(self.audio), '*/*.wav', 'soil', 'placeholder', self.db_path,
                                embedding.Progress(total_chunks=4))
    self.assertFalse(pathlib.Path(self.db_path).exists())

  def test_default_dataset_name(self):
    self.assertEqual(embedding.default_dataset_name(pathlib.Path('/x/lion_spotted_hyena_xeno_canto/data')),
                     'lion_spotted_hyena_xeno_canto')
    self.assertEqual(embedding.default_dataset_name(pathlib.Path('/x/site 7 (2024)')), 'site_7_2024')

  def test_bad_dataset_name(self):
    progress = embedding.Progress(total_chunks=1)
    with self.assertRaisesRegex(embedding.EmbedError, 'Dataset name'):
      embedding.run_embedding(str(self.audio), '*/*.wav', 'my data!', 'placeholder',
                              self.db_path, progress)


if __name__ == '__main__':
  unittest.main()


class PadToFullChunkTest(unittest.TestCase):
  """Perch-family models get one input shape per run (one XLA compile)."""

  def make_model(self):
    from perch_hoplite.zoo import zoo_interface
    import dataclasses

    @dataclasses.dataclass
    class TaxonomyModelTF(zoo_interface.EmbeddingModel):   # same name as Perch's class
      window_size_s: float = 5.0
      hop_size_s: float = 5.0
      calls: list = dataclasses.field(default_factory=list)

      def embed(self, audio):
        self.calls.append(len(audio))
        f = self.frame_audio(audio, self.window_size_s, self.hop_size_s)
        emb = np.stack([f.mean(-1), f.std(-1), f[:, 0]], -1)[:, None, :]
        return zoo_interface.InferenceOutputs(
            embeddings=emb, logits={'label': f[:, :2]}, frontend=f[:, None, :4])

    return TaxonomyModelTF(sample_rate=100)

  def test_one_shape_and_same_windows(self):
    model = self.make_model()
    plain = self.make_model()
    wrapped = embedding._OneAtATimeModel(model, pad_to_s=60.0)
    rng = np.random.default_rng(0)
    for seconds in (60.0, 37.3, 51.2, 12.4, 3.0, 5.0, 59.99, 0.7):
      audio = rng.normal(size=int(seconds * 100)).astype(np.float32)
      got, want = wrapped.embed(audio), plain.embed(audio)
      self.assertEqual(got.embeddings.shape, want.embeddings.shape, seconds)
      np.testing.assert_allclose(got.embeddings, want.embeddings, rtol=1e-6, atol=1e-7)
      np.testing.assert_allclose(got.logits['label'], want.logits['label'])
      np.testing.assert_allclose(got.frontend, want.frontend)
    self.assertEqual(set(model.calls), {6000})   # every call: one full 60 s chunk

  def test_other_models_are_not_padded(self):
    model = self.make_model()
    type(model).__name__ = 'BirdNet'
    wrapped = embedding._OneAtATimeModel(model, pad_to_s=60.0)
    wrapped.embed(np.zeros(1234, np.float32))
    self.assertEqual(model.calls, [1234])

  def test_frame_count(self):
    self.assertEqual(embedding.frame_count(100, 500, 500), 1)    # shorter than a window
    self.assertEqual(embedding.frame_count(500, 500, 500), 1)
    self.assertEqual(embedding.frame_count(1499, 500, 500), 2)   # incomplete window dropped
    self.assertEqual(embedding.frame_count(6000, 500, 500), 12)


class FastDuplicateCheckTest(unittest.TestCase):
  """Studio's duplicate check == Hoplite's 'skip', without its per-row Python."""

  D = 16

  def make_db(self, name):
    db = sqlite_usearch_impl.SQLiteUSearchDB.create(
        str(self.root / name), usearch_cfg=sqlite_usearch_impl.get_default_usearch_config(self.D))
    dep = db.insert_deployment(name='site', project='p')
    recs = [db.insert_recording(filename=f'r{i}.wav', deployment_id=dep) for i in range(3)]
    return db, recs

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.root = pathlib.Path(self.tmp.name)

  def batches(self, recs):
    """Chunks as Hoplite writes them, with repeats, near-repeats and a new chunk length."""
    rng = np.random.default_rng(5)
    out = []
    def chunk(rec, start, length=60.0, win=3.0, jitter=0.0):
      n = int(length // win)
      wins = [{'recording_id': rec, 'offsets': [start + win * i + jitter, start + win * i + win + jitter]}
              for i in range(n)]
      out.append((wins, rng.normal(size=(n, self.D)).astype(np.float32)))
    for rec in recs[:2]:
      chunk(rec, 0.0); chunk(rec, 60.0)
    chunk(recs[0], 60.0)                   # the same chunk again (a resumed run)
    chunk(recs[0], 60.0, jitter=5e-7)      # within 1e-6: duplicates
    chunk(recs[0], 60.0, jitter=5e-6)      # beyond 1e-6: new windows
    chunk(recs[1], 30.0, length=30.0)      # another chunk length: overlaps 30-60 s
    chunk(recs[1], 45.0, length=30.0, win=5.0)   # another window length
    chunk(recs[2], 0.0)                    # a recording with no windows yet
    chunk(recs[2], 0.0)
    return out

  def contents(self, db):
    rows = sorted((w.id, w.recording_id, tuple(w.offsets)) for w in db.get_all_windows())
    embs = db.get_embeddings_batch([r[0] for r in rows])
    return rows, embs

  def test_same_result_as_hoplite(self):
    hop_db, recs = self.make_db('hoplite')
    fast_db, recs2 = self.make_db('fast')
    self.assertEqual(recs, recs2)
    fast = embedding._NoSplitDB(fast_db)
    for wins, embs in self.batches(recs):
      want = hop_db.insert_windows_batch(wins, embs, handle_duplicates='skip')
      got = fast.insert_windows_batch(wins, embs, handle_duplicates='skip')
      self.assertEqual(list(got), list(want))
    (rows_h, emb_h), (rows_f, emb_f) = self.contents(hop_db), self.contents(fast_db)
    self.assertEqual(rows_f, rows_h)
    np.testing.assert_array_equal(emb_f, emb_h)
    self.assertEqual(fast.recordings_read, 3)          # one query per recording

  def test_existing_windows_are_found_and_allow_mode_is_tracked(self):
    db, recs = self.make_db('db')
    first = db.insert_windows_batch([{'recording_id': recs[0], 'offsets': [0.0, 3.0]}],
                                    np.ones((1, self.D), np.float32), handle_duplicates='allow')
    fast = embedding._NoSplitDB(db)
    again = fast.insert_windows_batch([{'recording_id': recs[0], 'offsets': [0.0, 3.0]}],
                                      np.ones((1, self.D), np.float32), handle_duplicates='skip')
    self.assertEqual(list(again), list(first))           # found in the DB, not re-inserted
    new = fast.insert_windows_batch([{'recording_id': recs[0], 'offsets': [3.0, 6.0]}],
                                    np.ones((1, self.D), np.float32), handle_duplicates='allow')
    dup = fast.insert_windows_batch([{'recording_id': recs[0], 'offsets': [3.0, 6.0]}],
                                    np.ones((1, self.D), np.float32), handle_duplicates='skip')
    self.assertEqual(list(dup), list(new))               # windows written in 'allow' mode too
    self.assertEqual(db.count_embeddings(), 2)

  def test_duplicates_inside_a_batch_are_an_error_as_in_hoplite(self):
    db, recs = self.make_db('db')
    w = {'recording_id': recs[0], 'offsets': [0.0, 3.0]}
    with self.assertRaisesRegex(RuntimeError, 'Duplicates found'):
      embedding._NoSplitDB(db).insert_windows_batch([w, dict(w)], np.ones((2, self.D), np.float32),
                                                    handle_duplicates='skip')


def _old_chunks_already_embedded(db, dataset_name, shard_len_s):
  """The previous implementation (one Window object per window), as the reference."""
  from ml_collections import config_dict
  out = set()
  deps = [d.id for d in db.get_all_deployments() if d.project == dataset_name]
  if not deps:
    return out
  recs = {r.id: r.filename for r in db.get_all_recordings(
      filter=config_dict.create(isin={'deployment_id': deps}))}
  if not recs:
    return out
  for w in db.get_all_windows(recordings_filter=config_dict.create(isin={'id': list(recs)})):
    out.add((recs[w.recording_id], int(w.offsets[0] // shard_len_s)))
  return out


class ChunksAlreadyEmbeddedTest(unittest.TestCase):
  """The streaming SQL version gives exactly what the Window-object version gave."""

  def test_same_as_before(self):
    with tempfile.TemporaryDirectory() as tmp:
      db = sqlite_usearch_impl.SQLiteUSearchDB.create(
          tmp, usearch_cfg=sqlite_usearch_impl.get_default_usearch_config(4))
      rng = np.random.default_rng(2)
      for project, sites in (('soil', ('a', 'b')), ('river', ('a', 'c'))):
        for site in sites:
          dep = db.insert_deployment(name=site, project=project)
          for k in range(3):
            rec = db.insert_recording(filename=f'{site}/r{k}.wav', deployment_id=dep)
            win = (1.0, 3.0, 5.0)[k]
            starts = np.arange(0, 137.5, win)            # 137.5 s: a partial last chunk
            db.insert_windows_batch(
                [{'recording_id': rec, 'offsets': [float(s), float(s) + win]} for s in starts],
                rng.normal(size=(len(starts), 4)).astype(np.float32), handle_duplicates='allow')
      db.insert_deployment(name='empty', project='nothing_embedded')
      db.commit()
      for dataset in ('soil', 'river', 'nothing_embedded', 'no_such_dataset'):
        for shard in (60.0, 30.0, 7.5):
          with self.subTest(dataset=dataset, shard=shard):
            self.assertEqual(embedding.chunks_already_embedded(db, dataset, shard),
                             _old_chunks_already_embedded(db, dataset, shard))
      self.assertEqual(len(embedding.chunks_already_embedded(db, 'soil', 60.0)), 6 * 3)
