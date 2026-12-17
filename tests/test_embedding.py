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

  def test_read_once_gives_the_model_the_same_audio(self):
    import hashlib
    def run(db_name, read_once):
      seen = {}
      orig = embedding.StudioEmbedWorker.load_audio
      def spy(worker, source_id):
        a = orig(worker, source_id)
        seen[(source_id.file_id, source_id.offset_s)] = (
            None if a is None else (a.dtype.str, a.shape, hashlib.sha256(a.tobytes()).hexdigest()))
        return a
      patches = [mock.patch.object(embedding.StudioEmbedWorker, 'load_audio', spy)]
      if not read_once:
        patches.append(mock.patch.object(embedding._RecordingCache, 'get', lambda self, p: None))
      reads = []
      orig_init = embedding._RecordingCache.__init__
      def init(cache, *a, **k):
        orig_init(cache, *a, **k)
        reads.append(cache)
      patches.append(mock.patch.object(embedding._RecordingCache, '__init__', init))
      for p in patches:
        p.start()
      try:
        scan = embedding.scan_audio(str(self.audio), None)
        res = embedding.run_embedding(str(self.audio), scan['file_glob'], 'soil', 'placeholder',
                                      str(self.root / db_name), embedding.Progress(total_chunks=4))
      finally:
        for p in patches:
          p.stop()
      return seen, res, reads[0].reads
    new, res_new, n_reads = run('db_new', True)
    old, res_old, _ = run('db_old', False)
    self.assertEqual(new, old)                       # same audio for every chunk
    self.assertEqual(len(new), 4)                    # 3 chunks + 1 chunk
    self.assertEqual(n_reads, 2)                     # each readable recording read once
    for k in ('windows_in_db', 'chunks_embedded', 'files_without_embeddings'):
      self.assertEqual(res_new[k], res_old[k], k)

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


class ReadOnceTest(unittest.TestCase):
  """Chunks cut from a recording read once == Hoplite's chunk-by-chunk reading."""

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.root = pathlib.Path(self.tmp.name)
    rng = np.random.default_rng(3)
    self.files = {}
    for name, sr, ch, fmt, sub, secs in [
        ('songmeter.wav', 48000, 1, 'WAV', 'PCM_16', 150.5),
        ('audiomoth.WAV', 24000, 1, 'WAV', 'PCM_16', 61.0),
        ('stereo.wav', 44100, 2, 'WAV', 'PCM_24', 70.0),
        ('float.wav', 32000, 1, 'WAV', 'FLOAT', 65.0),
        ('lossless.flac', 48000, 1, 'FLAC', 'PCM_24', 125.0),
        ('vorbis.ogg', 22050, 1, 'OGG', 'VORBIS', 62.0)]:
      x = 0.3 * rng.normal(size=(int(secs * sr), ch)).clip(-1, 1)
      path = self.root / name
      sf.write(path, x if ch > 1 else x[:, 0], sr, format=fmt, subtype=sub)
      self.files[name] = secs

  def test_identical_to_hoplite_for_every_chunk(self):
    from perch_hoplite import audio_io
    for name, secs in self.files.items():
      data = (self.root / name).read_bytes()
      for target_sr in (32000, 48000, -1):           # BirdNET 3.0, BirdNET 2.4, native
        for offset in np.arange(0, secs, 60.0):      # every 60 s chunk, the last one partial
          want = audio_io.load_audio_window(str(self.root / name), float(offset), target_sr, 60.0)
          got = embedding._window_from_bytes(data, float(offset), target_sr, 60.0)
          with self.subTest(file=name, sr=target_sr, offset=offset):
            self.assertEqual(got.dtype, want.dtype)
            np.testing.assert_array_equal(got, want)

  def test_each_recording_is_read_once_and_odd_files_are_left_to_hoplite(self):
    cache = embedding._RecordingCache()
    for _ in range(3):
      self.assertIsNotNone(cache.get(str(self.root / 'songmeter.wav')))
    self.assertEqual(cache.reads, 1)
    (self.root / 'song.mp3').write_bytes(b'x')
    self.assertIsNone(cache.get(str(self.root / 'song.mp3')))       # not a soundfile type
    self.assertIsNone(cache.get(str(self.root / 'missing.wav')))    # Hoplite reports it
    small = embedding._RecordingCache(max_file_bytes=1000)
    self.assertIsNone(small.get(str(self.root / 'songmeter.wav')))   # too big: chunk by chunk

  def test_memory_limit_keeps_the_most_recent_recordings(self):
    names = ['songmeter.wav', 'audiomoth.WAV', 'stereo.wav']
    sizes = [(self.root / n).stat().st_size for n in names]
    cache = embedding._RecordingCache(max_bytes=sizes[1] + sizes[2] + 10)
    for n in names:
      cache.get(str(self.root / n))
    self.assertEqual(list(cache._data), [str(self.root / n) for n in names[1:]])

  def test_memory_used_follows_free_memory(self):
    GB = 1_000_000_000
    self.assertEqual(embedding.cache_limits(32 * GB), (int(2.5 * GB), int(1.5 * GB)))  # capped
    self.assertEqual(embedding.cache_limits(8 * GB), (int(1.2 * GB), int(1.2 * GB)))   # 15%
    self.assertEqual(embedding.cache_limits(2 * GB), (int(0.3 * GB), int(0.3 * GB)))
    # Small machine: a 345 MB hour of 48 kHz audio is then read chunk by chunk.
    with mock.patch.object(embedding, 'available_memory_bytes', return_value=1 * GB):
      cache = embedding._RecordingCache()
    self.assertEqual(cache.max_bytes, int(0.15 * GB))
    self.assertEqual(cache.max_file_bytes, int(0.15 * GB))
    self.assertIsNotNone(embedding.available_memory_bytes())   # this machine reports it

  def test_threads_share_one_read(self):
    import concurrent.futures
    cache = embedding._RecordingCache()
    path = str(self.root / 'lossless.flac')
    with concurrent.futures.ThreadPoolExecutor(8) as ex:
      results = list(ex.map(lambda _: cache.get(path), range(32)))
    self.assertEqual(cache.reads, 1)
    self.assertTrue(all(r is results[0] for r in results))
