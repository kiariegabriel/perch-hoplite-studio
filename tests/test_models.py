"""Tests for Studio's own models (BirdNET 3.0) and how they plug into Hoplite.

A fake onnxruntime session stands in for the 345 MB model. One test runs the
real model on the CPU, only if it has already been downloaded.
"""

import hashlib
import importlib.util
import json
import os
import pathlib
import sqlite3
import tempfile
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from hoplite_studio import agile
from hoplite_studio import embedding
from hoplite_studio import models


class _Named:
  def __init__(self, name):
    self.name = name


class FakeSession:
  """onnxruntime.InferenceSession look-alike. Embedding: column 0 = segment
  mean, the rest also depend on the spread; records every batch it is given.
  A session created with the CUDA provider acts as a GPU; with
  `gpu_is_wrong` set, its embeddings differ from the CPU's."""

  calls: list = []
  gpu_is_wrong = False

  def __init__(self, path, sess_options=None, providers=None):
    self.path = path
    self.gpu = any((p[0] if isinstance(p, tuple) else p) == 'CUDAExecutionProvider'
                   for p in providers or [])

  def get_inputs(self):
    return [_Named('input')]

  def get_providers(self):
    return (['CUDAExecutionProvider'] if self.gpu else []) + ['CPUExecutionProvider']

  def run(self, names, feeds):
    x = feeds['input']
    FakeSession.calls.append(x.shape)
    assert names == ['embeddings'], names
    assert x.dtype == np.float32 and x.shape[1] == 96000, x.shape
    j = np.arange(1280)
    wave = np.cos(j) if (self.gpu and FakeSession.gpu_is_wrong) else np.sin(j)
    emb = x.mean(axis=1, keepdims=True) + x.std(axis=1, keepdims=True) * wave
    return [emb.astype(np.float32)]


def fake_model_env(test: unittest.TestCase, tmp: pathlib.Path):
  """Model dir in tmp, the file 'downloaded', and the fake session."""
  (tmp / 'models').mkdir()
  for p in [mock.patch.dict(os.environ, {'HOPLITE_STUDIO_MODEL_DIR': str(tmp / 'models')}),
            mock.patch.object(models, 'birdnet_v3_ready', lambda: True),
            mock.patch('onnxruntime.InferenceSession', FakeSession),
            mock.patch.object(models, '_onnx_providers', lambda: ['CPUExecutionProvider'])]:
    p.start()
    test.addCleanup(p.stop)
  FakeSession.calls = []


class DownloadTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.root = pathlib.Path(self.tmp.name)
    self.src = self.root / 'src.bin'
    self.data = os.urandom(3 * (1 << 20) + 17)   # several read blocks
    self.src.write_bytes(self.data)
    env = mock.patch.dict(os.environ, {'HOPLITE_STUDIO_MODEL_DIR': str(self.root / 'm')})
    env.start()
    self.addCleanup(env.stop)

  def patch_expected(self, data):
    for p in [mock.patch.object(models, 'BIRDNET_V3_SIZE', len(data)),
              mock.patch.object(models, 'BIRDNET_V3_SHA256', hashlib.sha256(data).hexdigest())]:
      p.start()
      self.addCleanup(p.stop)

  def test_model_dir(self):
    self.assertEqual(models.model_dir(), self.root / 'm')
    with mock.patch.dict(os.environ, {'HOPLITE_STUDIO_MODEL_DIR': '', 'XDG_CACHE_HOME': '/x'}):
      self.assertEqual(models.model_dir(), pathlib.Path('/x/hoplite-studio/models'))

  def test_download_checks_and_reports_progress(self):
    self.patch_expected(self.data)
    seen = []
    path = models.ensure_birdnet_v3(lambda d, t: seen.append((d, t)), url=self.src.as_uri())
    self.assertEqual(path.read_bytes(), self.data)
    self.assertEqual(path, models.birdnet_v3_path())
    self.assertTrue(models.birdnet_v3_ready())
    self.assertEqual(seen[-1][0], len(self.data))
    self.assertGreater(len(seen), 2)
    # Already there: no second download.
    self.assertEqual(models.ensure_birdnet_v3(url='file:///does/not/exist'), path)

  def test_damaged_download_is_removed(self):
    self.patch_expected(b'something else entirely')
    with self.assertRaisesRegex(models.ModelDownloadError, 'checksum'):
      models.ensure_birdnet_v3(url=self.src.as_uri())
    self.assertEqual(list((self.root / 'm').iterdir()), [])

  def test_unreachable_url_says_where_to_put_the_file(self):
    with self.assertRaises(models.ModelDownloadError) as e:
      models.ensure_birdnet_v3(url=(self.root / 'missing.onnx').as_uri())
    self.assertIn(str(self.root / 'm'), str(e.exception))

  def test_stop_during_download_leaves_no_partial_file(self):
    self.patch_expected(self.data)

    class Stop(Exception):
      pass

    def stop(done, total):
      raise Stop()
    with self.assertRaises(Stop):
      models.ensure_birdnet_v3(stop, url=self.src.as_uri())
    self.assertEqual(list((self.root / 'm').iterdir()), [])


class BirdNetV3Test(unittest.TestCase):

  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.root = pathlib.Path(tmp.name)
    fake_model_env(self, self.root)

  def test_frames_3s_windows_in_batches(self):
    m = models.BirdNetV3.from_config(models.birdnet_v3_config())
    m.batch_size = 4
    audio = np.concatenate([np.full(96000, i, np.float32) for i in range(10)])  # 30 s
    out = m.embed(audio)
    self.assertEqual(out.embeddings.shape, (10, 1, 1280))
    np.testing.assert_allclose(out.embeddings[:, 0, 0], np.arange(10))   # in order
    self.assertEqual([c[0] for c in FakeSession.calls], [4, 4, 2])
    self.assertEqual(m.device, 'CPU')
    self.assertEqual((m.sample_rate, m.window_size_s, m.hop_size_s), (32000, 3.0, 3.0))

  def test_short_clip_is_padded_to_one_window(self):
    m = models.BirdNetV3.from_config(models.birdnet_v3_config())
    self.assertEqual(m.embed(np.ones(32000, np.float32)).embeddings.shape, (1, 1, 1280))

  def test_config_has_no_local_path_and_ignores_foreign_ones(self):
    cfg = models.birdnet_v3_config()
    self.assertEqual(cfg.model_path, '')
    self.assertEqual(cfg.model_sha256, models.BIRDNET_V3_SHA256)
    cfg.model_path = '/home/someone-else/model.onnx'
    m = models.BirdNetV3.from_config(cfg)
    self.assertEqual(m._session.path, str(models.birdnet_v3_path()))

  def gpu(self, wrong):
    FakeSession.gpu_is_wrong = wrong
    self.addCleanup(setattr, FakeSession, 'gpu_is_wrong', False)
    p = mock.patch.object(models, '_onnx_providers',
                          lambda: [('CUDAExecutionProvider', {}), 'CPUExecutionProvider'])
    p.start()
    self.addCleanup(p.stop)
    return models.BirdNetV3.from_config(models.birdnet_v3_config())

  def test_gpu_that_agrees_with_the_cpu_is_used(self):
    with mock.patch.object(models, '_say') as say:
      m = self.gpu(wrong=False)
    say.assert_called_once_with(models.GPU_OK_MESSAGE)
    self.assertEqual((m.device, m.gpu_note), ('GPU', ''))
    cfg = mock.Mock(model_key='birdnet_v3.0', model_config=models.birdnet_v3_config())
    with mock.patch.object(models, 'get_model_class',
                           return_value=mock.Mock(from_config=lambda _cfg: m)):
      self.assertEqual(agile.load_embedding_model(cfg)[1], 'BirdNET 3.0 (GPU)')

  def test_gpu_with_wrong_results_falls_back_to_the_cpu(self):
    with mock.patch.object(models, '_say') as say:
      m = self.gpu(wrong=True)
    self.assertIn('BirdNET 3.0 is using the CPU', say.call_args[0][0])
    self.assertEqual(m.device, 'CPU')
    self.assertIn('GPU gave wrong results', m.gpu_note)
    cfg = mock.Mock(model_key='birdnet_v3.0', model_config=models.birdnet_v3_config())
    with mock.patch.object(models, 'get_model_class',
                           return_value=mock.Mock(from_config=lambda _cfg: m)):
      self.assertTrue(agile.load_embedding_model(cfg)[1].startswith('BirdNET 3.0 (CPU: the GPU'))
    # Embeddings now come from the CPU session.
    out = m.embed(np.ones(96000, np.float32)).embeddings
    self.assertAlmostEqual(float(out[0, 0, 0]), 1.0)

  def test_tf32_forbidden_by_default(self):
    import hoplite_studio  # pylint: disable=import-outside-toplevel,unused-import
    self.assertEqual(os.environ.get('NVIDIA_TF32_OVERRIDE'), '0')

  def test_check_covers_the_largest_batch(self):
    sizes = []

    class Recorder:
      def run(self, names, feeds):
        sizes.append(len(feeds['input']))
        return [np.ones((len(feeds['input']), 4), np.float32)]
    self.assertEqual(models.gpu_agrees_with_cpu(Recorder(), Recorder(), 'input'), 1.0)
    self.assertIn(models.MAX_BATCH, sizes)
    self.assertEqual(models.BirdNetV3.__dataclass_fields__['batch_size'].default, models.MAX_BATCH)

  def test_check_input_is_varied(self):
    x = models._check_input()
    self.assertEqual(x.shape, (20, 96000))
    self.assertLessEqual(max(models.GPU_CHECK_BATCHES), len(x))
    self.assertTrue((x.std(axis=1) > 0.005).all())

  def test_registry(self):
    self.assertIs(models.get_model_class('birdnet_v3.0'), models.BirdNetV3)
    self.assertEqual(models.get_model_class('placeholder_model').__name__, 'PlaceholderModel')
    self.assertEqual(embedding.preset_identity('birdnet_v3.0'), ('birdnet_v3.0', 1280))
    self.assertIn('birdnet_v3.0', embedding.MODEL_KEYS)

  def test_load_embedding_model_from_db_config(self):
    cfg = mock.Mock(model_key='birdnet_v3.0', model_config=models.birdnet_v3_config())
    model, desc = agile.load_embedding_model(cfg)
    self.assertIsInstance(model, models.BirdNetV3)
    self.assertEqual(desc, 'BirdNET 3.0 (CPU)')


class EmbedWithBirdNetV3Test(unittest.TestCase):
  """The whole Embed-audio path with BirdNET 3.0 (fake session)."""

  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.root = pathlib.Path(tmp.name)
    fake_model_env(self, self.root)
    self.audio = self.root / 'audio'
    (self.audio / 'site').mkdir(parents=True)
    rng = np.random.default_rng(0)
    sf.write(self.audio / 'site' / 'a.wav', 0.01 * rng.normal(size=20 * 48000), 48000)
    self.db = str(self.root / 'db')

  def embed(self):
    progress = embedding.Progress(total_chunks=1)
    return embedding.run_embedding(str(self.audio), '*/*.wav', 'test', 'birdnet_v3.0',
                                   self.db, progress)

  def test_embeds_3s_windows_and_records_the_model(self):
    res = self.embed()
    self.assertEqual(res['model'], 'birdnet_v3.0')
    self.assertEqual(res['windows_in_db'], 6)   # 20 s -> six whole 3 s windows
    con = sqlite3.connect(pathlib.Path(self.db) / 'hoplite.sqlite')
    cfg = json.loads(con.execute(
        "SELECT value FROM hoplite_metadata WHERE key='model_config'").fetchone()[0])
    con.close()
    self.assertEqual((cfg['model_key'], cfg['embedding_dim']), ('birdnet_v3.0', 1280))
    self.assertEqual(cfg['model_config']['window_size_s'], 3.0)
    self.assertEqual(cfg['model_config']['model_path'], '')
    self.assertEqual((res['device'], res['device_note']), ('CPU', ''))
    # Adding more audio with the same model is allowed; another model is not.
    self.assertEqual(embedding.check_output(self.db, 'birdnet_v3.0', 'test')['status'], 'append')
    with self.assertRaisesRegex(embedding.EmbedError, 'different model'):
      embedding.check_output(self.db, 'perch_v2', 'test')

  def test_download_failure_is_a_user_message(self):
    with mock.patch.object(models, 'birdnet_v3_ready', lambda: False), \
        mock.patch.object(models, 'ensure_birdnet_v3',
                          side_effect=models.ModelDownloadError('no internet')):
      with self.assertRaisesRegex(embedding.EmbedError, 'no internet'):
        self.embed()
    self.assertFalse(pathlib.Path(self.db).exists())   # nothing created

  def test_stop_during_download(self):
    def fake_download(progress):
      progress(10, 100)
    progress = embedding.Progress(total_chunks=1, should_stop=lambda: True)
    with mock.patch.object(models, 'birdnet_v3_ready', lambda: False), \
        mock.patch.object(models, 'ensure_birdnet_v3', fake_download):
      res = embedding.run_embedding(str(self.audio), '*/*.wav', 'test', 'birdnet_v3.0',
                                    self.db, progress)
    self.assertTrue(res['stopped'])
    self.assertFalse(pathlib.Path(self.db).exists())


@unittest.skipUnless(models.birdnet_v3_ready() and importlib.util.find_spec('onnxruntime'),
                     'BirdNET 3.0 model not downloaded')
class RealModelTest(unittest.TestCase):
  """The real model on the CPU (runs only where it was downloaded)."""

  def test_real_model(self):
    with mock.patch.object(models, '_onnx_providers', lambda: ['CPUExecutionProvider']):
      m = models.BirdNetV3.from_config(models.birdnet_v3_config())
    t = np.arange(6 * 32000) / 32000
    out = m.embed((0.1 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32))
    self.assertEqual(out.embeddings.shape, (2, 1, 1280))
    self.assertTrue(np.isfinite(out.embeddings).all())
    # Same sound, same embedding.
    np.testing.assert_allclose(out.embeddings[0], out.embeddings[1], rtol=1e-3, atol=1e-4)


if __name__ == '__main__':
  unittest.main()


class SilentWindowTest(unittest.TestCase):
  """Hoplite leaves silent windows uninitialised; Studio makes them zeros."""

  def test_silent_window_becomes_zeros_and_others_are_unchanged(self):
    import warnings
    from perch_hoplite.zoo import placeholder_model
    from perch_hoplite.zoo import model_configs
    model = placeholder_model.PlaceholderModel.from_config(
        model_configs.get_preset_model_config('placeholder').model_config)
    frames = np.random.default_rng(0).normal(size=(3, 1000)).astype(np.float32)
    frames[1] = 0.0                 # digital silence
    frames[2] = 0.3                 # constant (DC) is silent after removing the mean
    original = model.normalize_audio(frames, 0.25)
    models.fix_silent_windows(model)
    with warnings.catch_warnings():
      warnings.simplefilter('error')   # no "uninitialized memory" warning
      fixed = model.normalize_audio(frames, 0.25)
    np.testing.assert_array_equal(fixed[1], 0.0)
    np.testing.assert_array_equal(fixed[2], 0.0)
    np.testing.assert_allclose(fixed[0], original[0])
    self.assertIs(model.normalize_audio(frames, None), frames)
