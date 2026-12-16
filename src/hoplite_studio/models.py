"""Embedding models Studio adds to Hoplite's model zoo: BirdNET 3.0.

Hoplite (pinned) knows BirdNET up to 2.4. BirdNET 3.0 (BirdNET+ V3.0 Global
12K, released 2026 under Apache 2.0) is run here from its official ONNX file:

  * input: raw audio, 3 s at 32 kHz (96,000 samples) per segment, no
    normalisation -- the same as the official `birdnet` package with its
    default band-pass (0-15 kHz, which applies no filter);
  * outputs: `predictions` (11,725 scores) and `embeddings` (1,280 values).
    Studio keeps only the embeddings.

The model file (345 MB) is downloaded from Zenodo on first use, checked
against its SHA-256 and kept in the model folder (see `model_dir`). The
database stores only the file name and hash, never a local path, so a
database can move between computers.

Every place Studio loads a model from a database goes through
`get_model_class`, which knows this model and otherwise asks Hoplite.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import pathlib
import sys
import threading
import urllib.request
from typing import Any, Callable

import numpy as np
from ml_collections import config_dict
from perch_hoplite.zoo import zoo_interface

BIRDNET_V3 = 'birdnet_v3.0'   # Studio's preset name AND the model_key in the DB
BIRDNET_V3_EMBEDDING_DIM = 1280
BIRDNET_V3_FILE = 'BirdNET+_V3.0_Global_12K_FP32.onnx'
BIRDNET_V3_URL = f'https://zenodo.org/records/24362980/files/{BIRDNET_V3_FILE}'
BIRDNET_V3_SIZE = 345_363_389
BIRDNET_V3_SHA256 = '1486452fd754cbddca267f1ef6f15bd244178f117fd1461a4fbc0b14a8dca223'

STUDIO_MODEL_KEYS = {BIRDNET_V3}

ProgressFn = Callable[[int, int], None]   # (bytes done, bytes total)


class ModelDownloadError(RuntimeError):
  """The model file could not be downloaded or failed its check (user-facing)."""


# ------------------------------------------------------------ model files --


def model_dir() -> pathlib.Path:
  """Where downloaded model files are kept.

  HOPLITE_STUDIO_MODEL_DIR if set, else $XDG_CACHE_HOME (or ~/.cache)
  /hoplite-studio/models.
  """
  env = os.environ.get('HOPLITE_STUDIO_MODEL_DIR')
  if env:
    return pathlib.Path(env).expanduser()
  cache = os.environ.get('XDG_CACHE_HOME') or str(pathlib.Path.home() / '.cache')
  return pathlib.Path(cache).expanduser() / 'hoplite-studio' / 'models'


def birdnet_v3_path() -> pathlib.Path:
  return model_dir() / BIRDNET_V3_FILE


_download_lock = threading.Lock()


def _sha256(path: pathlib.Path) -> str:
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for block in iter(lambda: f.read(1 << 20), b''):
      h.update(block)
  return h.hexdigest()


def birdnet_v3_ready() -> bool:
  """True if the model file is present with the right size (cheap check)."""
  p = birdnet_v3_path()
  return p.is_file() and p.stat().st_size == BIRDNET_V3_SIZE


def ensure_birdnet_v3(progress: ProgressFn | None = None,
                      url: str = BIRDNET_V3_URL) -> pathlib.Path:
  """The local model file, downloading (and checking) it if needed."""
  path = birdnet_v3_path()
  with _download_lock:
    if birdnet_v3_ready():
      return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    h = hashlib.sha256()
    done = 0
    try:
      req = urllib.request.Request(url, headers={'User-Agent': 'hoplite-studio'})
      with urllib.request.urlopen(req, timeout=60) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length') or BIRDNET_V3_SIZE)
        while True:
          block = r.read(1 << 20)
          if not block:
            break
          f.write(block)
          h.update(block)
          done += len(block)
          if progress:
            progress(done, total)
    except OSError as e:
      tmp.unlink(missing_ok=True)
      raise ModelDownloadError(
          f'Could not download BirdNET 3.0 ({e}). Check the internet connection and try '
          f'again, or download {url} yourself and put it in {path.parent}') from e
    except BaseException:   # stopped (progress callback) or interrupted
      tmp.unlink(missing_ok=True)
      raise
    if done != BIRDNET_V3_SIZE or h.hexdigest() != BIRDNET_V3_SHA256:
      tmp.unlink(missing_ok=True)
      raise ModelDownloadError(
          'The BirdNET 3.0 download was incomplete or damaged (its checksum does not '
          'match). Try again.')
    os.replace(tmp, path)
    return path


# ------------------------------------------------------------- the model --


def _gpu_present() -> bool:
  """A CUDA GPU is usable (asked through TensorFlow, which Hoplite loads
  anyway). Without this check, onnxruntime-gpu on a computer with no usable
  GPU prints a long 'EP Error' every time before it falls back to the CPU."""
  try:
    import tensorflow as tf  # pylint: disable=g-import-not-at-top
    return bool(tf.config.list_physical_devices('GPU'))
  except Exception:  # pylint: disable=broad-except
    return True   # can't tell: let onnxruntime try (it falls back by itself)


def _onnx_providers() -> list[Any]:
  """CUDA first when onnxruntime-gpu can use it, then the CPU."""
  import onnxruntime as ort  # pylint: disable=g-import-not-at-top

  if 'CUDAExecutionProvider' not in ort.get_available_providers() or not _gpu_present():
    return ['CPUExecutionProvider']
  # onnxruntime-gpu finds CUDA/cuDNN in the nvidia-* pip packages that the
  # GPU build of TensorFlow already installed.
  preload = getattr(ort, 'preload_dlls', None)
  if preload is not None:
    try:
      preload()
    except Exception:  # pylint: disable=broad-except
      pass
  return [('CUDAExecutionProvider', {
      # Grow the GPU memory pool only as needed: Perch/TensorFlow, a notebook
      # or another program may share the GPU.
      'arena_extend_strategy': 'kSameAsRequested',
      # RTX 4060: exact and fast (20 min of audio in 2.0 s). RTX 3060 (WSL2,
      # cuDNN 9.29): logs "No execution plans support the graph" and gives
      # WRONG embeddings (cosine 0.63 vs the CPU) -- caught by the check in
      # BirdNetV3, which then uses the CPU. 'DEFAULT' is exact on both but
      # slower than the CPU (4060: 12.5 s; 3060: 2.6 s per 64 segments).
      'cudnn_conv_algo_search': 'HEURISTIC',
      # Full float32 maths: TF32 moved embeddings to cosine 0.999 (real
      # audio) or 0.56 (noise) vs the CPU. A database embedded on a GPU is
      # often searched from a CPU-only laptop, so they must agree.
      'use_tf32': 0,
  }), 'CPUExecutionProvider']


GPU_CHECK_MIN_COSINE = 0.9999

# Printed in the terminal next to onnxruntime's own messages, which can look
# alarming (cuDNN logs every method it cannot use while it finds one that it
# can, e.g. on an RTX 3060). Those messages are kept for troubleshooting.
GPU_OK_MESSAGE = (
    'BirdNET 3.0 is using the GPU: its results matched the CPU exactly. Messages '
    'from onnxruntime such as "No execution plans support the graph" are harmless here.')


def _say(message: str) -> None:
  """One plain line in the terminal (stderr, like the library messages)."""
  print(message, file=sys.stderr, flush=True)


# Batch sizes checked: a search clip (1), an odd size, and one 60 s chunk
# (20 windows) -- cuDNN may pick a different method for each shape. Plus the
# largest batch BirdNetV3 sends, filled with loud noise: the case that went
# wrong on an RTX 3060 (batches of 24+ ran in TF32 despite use_tf32=0).
GPU_CHECK_BATCHES = (1, 7, 20)
MAX_BATCH = 32


def _check_input() -> np.ndarray:
  """20 test segments of 3 s: noise at several levels (the input that
  exposed both GPU problems), tone sweeps, and mixes."""
  rng = np.random.default_rng(0)
  t = np.arange(96000) / 32000
  rows = []
  for i in range(20):
    sweep = 0.1 * np.sin(2 * np.pi * (300 + 200 * i + 1500 * t) * t)
    noise = rng.normal(0, (0.01, 0.05, 0.2)[i % 3], 96000)
    rows.append((noise, sweep, noise + sweep, 0.5 * noise + sweep)[i % 4])
  return np.stack(rows).astype(np.float32)


def gpu_agrees_with_cpu(gpu_session: Any, cpu_session: Any, input_name: str) -> float:
  """Smallest cosine similarity between GPU and CPU embeddings of the test
  input, over every batch size in GPU_CHECK_BATCHES."""
  def cos(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
  x = _check_input()
  c = cpu_session.run(['embeddings'], {input_name: x})[0]
  worst = 1.0
  for b in GPU_CHECK_BATCHES:
    g = gpu_session.run(['embeddings'], {input_name: x[:b]})[0]
    worst = min(worst, float(cos(g, c[:b]).min()))
  noise = np.random.default_rng(0).normal(0, 0.05, (MAX_BATCH, 96000)).astype(np.float32)
  g = gpu_session.run(['embeddings'], {input_name: noise})[0]
  c = cpu_session.run(['embeddings'], {input_name: noise})[0]
  return min(worst, float(cos(g, c).min()))


def onnx_gpu_available() -> bool:
  """onnxruntime lists a CUDA provider (does not load CUDA)."""
  try:
    import onnxruntime as ort  # pylint: disable=g-import-not-at-top
  except ImportError:
    return False
  return 'CUDAExecutionProvider' in ort.get_available_providers()


@dataclasses.dataclass
class BirdNetV3(zoo_interface.EmbeddingModel):
  """BirdNET 3.0 (ONNX) as a Hoplite EmbeddingModel.

  Audio is framed like Hoplite's other models (`frame_audio`: whole windows
  only; a clip shorter than one window is centre-padded).
  """

  sample_rate: int = 32000
  window_size_s: float = 3.0
  hop_size_s: float = 3.0
  model_path: str = ''          # empty: the downloaded file (see model_dir)
  batch_size: int = MAX_BATCH   # segments per ONNX run; the GPU check covers this size

  def __post_init__(self):
    try:
      import onnxruntime as ort  # pylint: disable=g-import-not-at-top
    except ImportError as e:
      raise ImportError(
          'BirdNET 3.0 needs onnxruntime, which is not installed. Update Studio '
          '(hoplite-studio update) to install it.') from e
    path = self.model_path or str(ensure_birdnet_v3())
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3   # errors only
    self._session = ort.InferenceSession(path, sess_options=opts,
                                         providers=_onnx_providers())
    self._input = self._session.get_inputs()[0].name
    self.gpu_note = ''
    if self.device == 'GPU':
      # Never trust a GPU blindly: some GPU/cuDNN combinations silently
      # compute wrong embeddings. Compare with the CPU once; use the CPU if
      # they disagree.
      cpu = ort.InferenceSession(path, sess_options=opts, providers=['CPUExecutionProvider'])
      cos = gpu_agrees_with_cpu(self._session, cpu, self._input)
      if cos < GPU_CHECK_MIN_COSINE:
        self._session = cpu
        self.gpu_note = f'the GPU gave wrong results (similarity {cos:.3f}), so the CPU is used'
        _say(f'BirdNET 3.0 is using the CPU: on this GPU its results differed from the '
             f'CPU (similarity {cos:.3f}; 1.000 means identical). Embeddings are made on '
             'the CPU instead, so they are correct, only slower.')
      else:
        del cpu
        _say(GPU_OK_MESSAGE)

  @property
  def device(self) -> str:
    return 'GPU' if 'CUDAExecutionProvider' in self._session.get_providers() else 'CPU'

  @classmethod
  def from_config(cls, config: config_dict.ConfigDict) -> 'BirdNetV3':
    known = {f.name for f in dataclasses.fields(cls)}
    cfg = {k: v for k, v in dict(config).items() if k in known}
    # A path recorded on another computer means nothing here.
    if cfg.get('model_path') and not pathlib.Path(cfg['model_path']).is_file():
      cfg['model_path'] = ''
    return cls(**cfg)

  def _run(self, frames: np.ndarray) -> np.ndarray:
    out = []
    for i in range(0, frames.shape[0], self.batch_size):
      batch = np.ascontiguousarray(frames[i:i + self.batch_size], np.float32)
      out.append(self._session.run(['embeddings'], {self._input: batch})[0])
    return np.concatenate(out, axis=0) if out else np.zeros(
        (0, BIRDNET_V3_EMBEDDING_DIM), np.float32)

  def embed(self, audio_array: np.ndarray) -> zoo_interface.InferenceOutputs:
    frames = self.frame_audio(np.asarray(audio_array, np.float32),
                              self.window_size_s, self.hop_size_s)
    emb = self._run(frames)
    return zoo_interface.InferenceOutputs(embeddings=emb[:, np.newaxis, :])

  def batch_embed(self, audio_batch: np.ndarray) -> zoo_interface.InferenceOutputs:
    return zoo_interface.batch_embed_from_embed_fn(self.embed, audio_batch)


def birdnet_v3_config() -> config_dict.ConfigDict:
  """The model_config stored in the database (no local paths)."""
  return config_dict.ConfigDict({
      'model_path': '',
      'model_file': BIRDNET_V3_FILE,
      'model_sha256': BIRDNET_V3_SHA256,
      'version': '3.0',
      'sample_rate': 32000,
      'window_size_s': 3.0,
      'hop_size_s': 3.0,
  })


# ------------------------------------------------- Hoplite fix: silence --


def _normalize_audio(self, framed_audio: np.ndarray, target_peak: float | None) -> np.ndarray:
  """Hoplite's EmbeddingModel.normalize_audio, except that a silent window
  becomes zeros. Hoplite divides with `where=` but no `out=`, so a window
  whose peak is 0 (digital silence, e.g. a recorder gap) is left as
  uninitialised memory and gets a garbage embedding (numpy warns: "'where'
  used without 'out', expect uninitialized memory"). Windows with sound
  are computed exactly as before."""
  if target_peak is None:
    return framed_audio
  framed_audio = framed_audio.copy()
  framed_audio -= np.mean(framed_audio, axis=-1, keepdims=True)
  peak_norm = np.max(np.abs(framed_audio), axis=-1, keepdims=True)
  framed_audio = np.divide(framed_audio, peak_norm, out=np.zeros_like(framed_audio),
                           where=(peak_norm > 0.0))
  return framed_audio * target_peak


def fix_silent_windows(model: Any) -> Any:
  """Applies _normalize_audio to a loaded model (returns the model)."""
  if isinstance(model, zoo_interface.EmbeddingModel):
    model.normalize_audio = _normalize_audio.__get__(model)
  return model


# --------------------------------------------------------------- registry --


def get_model_class(model_key: str) -> type[zoo_interface.EmbeddingModel]:
  """Studio's models, then Hoplite's zoo."""
  if model_key == BIRDNET_V3:
    return BirdNetV3
  from perch_hoplite.zoo import model_configs  # pylint: disable=g-import-not-at-top
  return model_configs.get_model_class(model_key)


def preset_identity(preset: str) -> tuple[str, int] | None:
  """(model_key, embedding_dim) for Studio's own presets; None for Hoplite's."""
  if preset == BIRDNET_V3:
    return BIRDNET_V3, BIRDNET_V3_EMBEDDING_DIM
  return None
