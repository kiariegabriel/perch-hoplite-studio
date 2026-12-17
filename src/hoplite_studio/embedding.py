"""Embedding audio into a Hoplite database, for the GUI.

Wraps Hoplite's EmbedWorker (the same code the 01_embed_audio notebook runs)
and adds what a GUI needs:

  * progress, ETA and a Stop button (checked between batches);
  * resume: chunks already in the database are skipped *before* the model
    runs (Hoplite would re-embed them and then discard the duplicates);
  * a list of files that could not be read (Hoplite only logs them);
  * no per-thread database copies: Hoplite's worker opens one DB copy per
    audio thread (never used), and each copy loads the whole vector index
    into RAM -- costly when adding audio to a large database.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as dt
import math
import os
import pathlib
import re
import threading
import time
from typing import Any, Callable, Iterator

from ml_collections import config_dict
from perch_hoplite.agile import embed
from perch_hoplite.agile import timestamp_resolver as ts_resolver
from perch_hoplite.agile import source_info
from perch_hoplite.db import sqlite_usearch_impl
from perch_hoplite.zoo import zoo_interface

from hoplite_studio import closing
from hoplite_studio import models

AUDIO_EXTENSIONS = {'.wav', '.flac', '.mp3', '.ogg', '.aiff', '.aif'}

# "Which files" value meaning: every audio file (AUDIO_EXTENSIONS, any letter
# case) in the folder and all its subfolders, skipping hidden files/folders.
# It is also a valid glob, so Hoplite tools that re-read the stored config
# still find the files (they skip what they cannot read).
ALL_AUDIO = '**/*'

# Models offered in the GUI: each was loaded and run on this setup.
MODELS = [
    {'key': 'perch_v2', 'name': 'Perch v2 (recommended)',
     'about': 'Birds, insects, amphibians, mammals and more. 5 s windows. '
              'Fast on a GPU; works without one, but slowly.'},
    {'key': 'birdnet_v3.0', 'name': 'BirdNET 3.0',
     'about': 'Birds, plus other animals (11,709 species). 3 s windows, 32 kHz. '
              'Uses the GPU when there is one. The first use downloads the model '
              '(345 MB, Apache 2.0) from Zenodo.'},
    {'key': 'birdnet_V2.4', 'name': 'BirdNET 2.4',
     'about': 'Birds. 3 s windows, 48 kHz. Runs on the CPU (TensorFlow Lite) even '
              'when there is a GPU, so it is slower than Perch v2 on a GPU machine.'},
    {'key': 'perch_8', 'name': 'Perch v1 (perch_8)',
     'about': 'Birds only. Older; use Perch v2 unless you need to match old work.'},
    {'key': 'surfperch', 'name': 'SurfPerch', 'about': 'Coral reefs and other underwater sound.'},
    {'key': 'multispecies_whale', 'name': 'Multispecies whale', 'about': 'Whales and other marine mammals.'},
]
MODEL_KEYS = {m['key'] for m in MODELS}

DATETIME_FORMATS = [
    '%Y%m%d_%H%M%S', '%Y%m%d-%H%M%S', '%Y%m%dT%H%M%S', '%Y-%m-%d_%H-%M-%S',
    '%Y-%m-%dT%H-%M-%S', '%Y-%m-%d %H-%M-%S', '%Y%m%d%H%M%S', '%y%m%d_%H%M%S',
]


class EmbedError(ValueError):
  """A problem the user can fix; message is user-facing."""


# ----------------------------------------------------------------- scanning --


def _hidden(name: str) -> bool:
  # '.Trashes', '._REC001.WAV' (macOS copies on exFAT drives), '.git', ...
  return name.startswith('.')


def list_audio(base: pathlib.Path, file_glob: str) -> tuple[list[pathlib.Path], collections.Counter]:
  """Files to embed, sorted, and a Counter of skipped non-audio extensions.

  ALL_AUDIO walks every folder level and keeps audio files whatever the case
  of their extension (.wav, .WAV, .Wav); any other pattern is used as typed.
  """
  skipped: collections.Counter = collections.Counter()
  if file_glob != ALL_AUDIO:
    files = []
    for p in base.glob(file_glob):
      closing.check()
      if p.is_file():
        files.append(p)
    return sorted(files), skipped
  files = []
  for folder, dirs, names in os.walk(base):
    closing.check()
    dirs[:] = sorted(d for d in dirs if not _hidden(d))
    for n in names:
      if _hidden(n):
        continue
      ext = os.path.splitext(n)[1].lower()
      if ext in AUDIO_EXTENSIONS:
        files.append(pathlib.Path(folder) / n)
      else:
        skipped[ext or '(no extension)'] += 1
  return sorted(files), skipped


def same_name_different_type(base: pathlib.Path, files: list[pathlib.Path]) -> list[list[str]]:
  """Groups like [site/REC1.WAV, site/REC1.flac]: probably one recording twice."""
  groups = collections.defaultdict(list)
  for p in files:
    groups[str(p.relative_to(base).with_suffix('')).lower()].append(str(p.relative_to(base)))
  return [g for g in groups.values() if len(g) > 1]


GENERIC_FOLDER_NAMES = {'data', 'audio', 'recordings', 'raw', 'wav', 'wavs', 'sound', 'sounds'}


def default_dataset_name(base: pathlib.Path) -> str:
  """Folder name as a dataset name; for generic names like 'data' use the
  parent too: .../lion_spotted_hyena_xeno_canto/data -> lion_spotted_hyena_xeno_canto."""
  name = base.name
  if name.lower() in GENERIC_FOLDER_NAMES and base.parent.name:
    name = base.parent.name
  return re.sub(r'[^A-Za-z0-9_-]+', '_', name).strip('_') or 'dataset'


def _counts_text(c) -> str:
  return ', '.join(f'{n:,} {k}' for k, n in c.most_common(6))


def _matches(stem: str, fmt: str) -> bool:
  try:
    dt.datetime.strptime(stem, fmt)
    return True
  except ValueError:
    return False


def detect_datetime_format(stems: list[str]) -> tuple[str | None, float]:
  """Best filename date format and the fraction of files it matches."""
  if not stems:
    return None, 0.0
  best, best_frac = None, 0.0
  for fmt in DATETIME_FORMATS:
    ok = 0
    for s in stems:
      try:
        dt.datetime.strptime(s, fmt)
        ok += 1
      except ValueError:
        pass
    if ok / len(stems) > best_frac:
      best, best_frac = fmt, ok / len(stems)
  return best, best_frac


def scan_audio(base_path: str, file_glob: str | None, shard_len_s: float = 60.0,
               max_probe: int = 3000) -> dict[str, Any]:
  """Counts files, audio hours, sample rates and deployments before embedding.

  Reads at most `max_probe` file headers; beyond that totals are estimated.
  """
  import soundfile as sf  # pylint: disable=g-import-not-at-top

  base = pathlib.Path(base_path.strip()).expanduser()
  if not base.is_dir():
    raise EmbedError(f'Folder not found: {base}')
  glob = (file_glob or '').strip() or ALL_AUDIO
  files, skipped = list_audio(base, glob)
  if not files:
    if glob == ALL_AUDIO:
      raise EmbedError('No audio files (.wav, .flac, .mp3, .ogg, .aiff) were found in this '
                       'folder or its subfolders.'
                       + (f' Other files found: {_counts_text(skipped)}.' if skipped else ''))
    raise EmbedError(f'No files match "{glob}" in {base}. Leave "Which files" empty to use '
                     'all audio files. Note that a typed pattern is case-sensitive '
                     '(.WAV is not .wav).')
  probe = files if len(files) <= max_probe else files[::math.ceil(len(files) / max_probe)]
  durations, rates, unreadable = [], collections.Counter(), []
  for p in probe:
    closing.check()
    try:
      info = sf.info(str(p))
      durations.append(info.duration)
      rates[info.samplerate] += 1
    except Exception:  # pylint: disable=broad-except
      unreadable.append(str(p.relative_to(base)))
  scale = len(files) / max(len(probe), 1)
  total_s = sum(durations) * scale
  chunks = sum(max(1, math.ceil(d / shard_len_s)) for d in durations) * scale if shard_len_s else len(files)
  deployments = collections.Counter(
      str(p.relative_to(base)).split('/')[0] if '/' in str(p.relative_to(base)) else '(dataset name)'
      for p in files)
  fmt, frac = detect_datetime_format([p.stem for p in probe[:500]])
  return {
      'base_path': str(base), 'file_glob': glob, 'all_audio': glob == ALL_AUDIO,
      'file_types': dict(collections.Counter(p.suffix for p in files).most_common()),
      'skipped_types': dict(skipped.most_common(10)), 'n_skipped': sum(skipped.values()),
      'same_name_groups': (dups := same_name_different_type(base, files))[:10],
      'n_same_name_groups': len(dups),
      'n_files': len(files), 'estimated': len(probe) < len(files),
      'total_hours': round(total_s / 3600, 2), 'n_chunks': int(round(chunks)),
      'sample_rates': {str(k): v for k, v in rates.most_common()},
      'deployments': dict(deployments.most_common(50)),
      'n_deployments': len(deployments),
      'examples': [str(p.relative_to(base)) for p in files[:5]],
      'unreadable': unreadable[:20], 'n_unreadable_probed': len(unreadable),
      'datetime_format': fmt if frac >= 0.8 else None, 'datetime_match': round(frac, 2),
      'default_dataset_name': default_dataset_name(base),
  }


# ------------------------------------------------------------ output check --


def preset_identity(model_key: str) -> tuple[str, int]:
  """(Hoplite model_key, embedding_dim) a preset writes into model_config."""
  from perch_hoplite.zoo import model_configs  # pylint: disable=g-import-not-at-top

  own = models.preset_identity(model_key)
  if own is not None:
    return own
  preset = model_configs.get_preset_model_config(model_key)
  return preset.model_key, int(preset.embedding_dim)


def check_output(db_path: str, model_key: str, dataset_name: str,
                 base_path: str | None = None) -> dict[str, Any]:
  """What will happen at db_path: new DB, add to a compatible DB, or refuse."""
  if model_key not in MODEL_KEYS:
    raise EmbedError(f'Unknown model: {model_key}')
  out = pathlib.Path(db_path.strip()).expanduser()
  if not db_path.strip():
    raise EmbedError('Choose a folder for the new database.')
  if not (out / 'hoplite.sqlite').exists():
    if out.exists() and not out.is_dir():
      raise EmbedError(f'{out} is a file, not a folder.')
    if out.exists() and any(out.iterdir()):
      return {'status': 'new', 'message':
              f'A new database will be created inside {out} (the folder already '
              'has other files; they are left alone).'}
    return {'status': 'new', 'message': f'A new database will be created in {out}.'}

  other = embedding_in_progress(out)
  if other is not None and other.get('pid') != os.getpid():
    raise EmbedError(in_use_message(other))
  # Read the SQLite file directly (read-only): opening it through Hoplite
  # would load the whole vector index just to answer this question.
  import json  # pylint: disable=g-import-not-at-top
  import sqlite3  # pylint: disable=g-import-not-at-top
  con = sqlite3.connect(f'file:{out / "hoplite.sqlite"}?mode=ro', uri=True)
  try:
    row = con.execute("SELECT value FROM hoplite_metadata WHERE key='model_config'").fetchone()
    existing = json.loads(row[0]) if row else None
    n_windows = con.execute('SELECT COUNT(*) FROM windows').fetchone()[0]
    projects = [r[0] for r in con.execute('SELECT DISTINCT project FROM deployments')]
    row = con.execute("SELECT value FROM hoplite_metadata WHERE key='audio_sources'").fetchone()
    sources = json.loads(row[0]).get('audio_globs', []) if row else []
  finally:
    con.close()
  want_key, want_dim = preset_identity(model_key)
  if existing is not None and (existing['model_key'] != want_key
                               or int(existing['embedding_dim']) != int(want_dim)):
    raise EmbedError(
        'This database was made with a different model '
        f'({existing["model_key"]}, {existing["embedding_dim"]} numbers per segment). '
        'Embeddings from different models cannot be mixed: choose that model, '
        'or a new folder.')
  old_base = next((g.get('base_path') for g in sources if g.get('dataset_name') == dataset_name), None)
  if (base_path and old_base
      and pathlib.Path(base_path).expanduser().resolve() != pathlib.Path(old_base).expanduser().resolve()):
    # Hoplite keeps ONE folder per dataset name: the new folder replaces the
    # old one, and Studio then looks for ALL of the dataset's audio there.
    return {'status': 'append', 'warn': True, 'n_windows': n_windows, 'projects': projects,
            'message': (
                f'"{dataset_name}" in this database was embedded from {old_base}. Using the '
                f'same dataset name with another folder makes Studio look for ALL of '
                f'"{dataset_name}"\'s recordings in {base_path} from now on. Do this only if '
                'the audio was MOVED there (same subfolders). For new recordings in another '
                'folder, use a new dataset name instead.')}
  if base_path:
    here = pathlib.Path(base_path).expanduser().resolve()
    for g in sources:
      if g.get('dataset_name') == dataset_name or not g.get('base_path'):
        continue
      there = pathlib.Path(g['base_path']).expanduser().resolve()
      if here == there or there in here.parents or here in there.parents:
        # Skipping audio already done works per dataset name: under a new name
        # the recordings already in the DB would be embedded a second time.
        where = ('this folder' if here == there else
                 'a folder that contains this one' if there in here.parents else
                 'a folder inside this one')
        return {'status': 'append', 'warn': True, 'n_windows': n_windows, 'projects': projects,
                'message': (
                    f'Dataset "{g["dataset_name"]}" in this database was embedded from {where} '
                    f'({there}). Under the new name "{dataset_name}", recordings already in the '
                    'database would be embedded a second time, so searches would show those '
                    f'sounds twice. To add new recordings there, use the name '
                    f'"{g["dataset_name"]}" (only new files are embedded).')}
  if dataset_name in projects:
    msg = (f'This database already has "{dataset_name}" ({n_windows:,} segments in total). '
           'Audio already embedded is skipped, so this continues or adds new files. '
           'Labels and classifiers in the database are kept.')
  else:
    msg = (f'"{dataset_name}" will be ADDED to an existing database '
           f'({n_windows:,} segments; datasets: {", ".join(projects) or "none"}). '
           'Labels and classifiers in the database are kept.')
  return {'status': 'append', 'message': msg, 'n_windows': n_windows, 'projects': projects}


# --------------------------------------------------------------- the run --


@dataclasses.dataclass
class Progress:
  """Shared between the worker and the GUI job."""
  total_chunks: int
  phase: str = 'starting'
  done: int = 0          # chunks finished (embedded or skipped)
  embedded: int = 0      # chunks actually run through the model
  skipped: int = 0       # chunks already in the DB
  started: float = dataclasses.field(default_factory=time.time)
  embed_started: float | None = None
  errors: list[tuple[str, str]] = dataclasses.field(default_factory=list)
  should_stop: Callable[[], bool] = lambda: False

  def eta_s(self) -> float | None:
    if not self.embedded or self.embed_started is None:
      return None
    rate = self.embedded / max(time.time() - self.embed_started, 1e-6)
    return max(self.total_chunks - self.done, 0) / rate if rate else None


class StopRequested(Exception):
  pass


class _ProgressSources(source_info.AudioSources):
  """AudioSources that reports progress, honours Stop, and skips chunks
  already embedded -- but only while the embedding phase is running."""

  progress: Progress | None = None
  already_done: set[tuple[str, int]] | None = None
  file_list: list[pathlib.Path] | None = None   # ALL_AUDIO: Studio's own file list...
  file_list_dataset: str | None = None          # ...for this dataset only

  def _listed_sources(self, target_dataset_name=None) -> Iterator[source_info.SourceId]:
    """Hoplite's iterate_all_sources, but over file_list instead of a glob.

    Hoplite keeps one glob per dataset, and no single glob can say "audio
    files of any type and letter case". Sharding follows Hoplite exactly.
    """
    for g in self.audio_globs:
      if target_dataset_name is not None and g.dataset_name != target_dataset_name:
        continue
      if g.dataset_name != self.file_list_dataset:
        # Another dataset already in the DB: Hoplite's own glob as usual.
        yield from super().iterate_all_sources(g.dataset_name)
        continue
      base = pathlib.Path(g.base_path)
      for path in self.file_list:
        file_id = path.relative_to(base).as_posix()
        audio_len_s, sample_rate_hz = self._get_audio_len_s_and_sample_rate_hz(path)
        if g.shard_len_s is None:
          yield source_info.SourceId(dataset_name=g.dataset_name, file_id=file_id, offset_s=0,
                                     shard_len_s=-1, filepath=path.as_posix(),
                                     sample_rate_hz=sample_rate_hz)
          continue
        if audio_len_s <= 0:
          continue
        shard = 0
        while g.max_shards_per_file is None or shard < g.max_shards_per_file:
          offset_s = shard * g.shard_len_s
          if offset_s >= audio_len_s or (offset_s + g.shard_len_s > audio_len_s
                                         and audio_len_s - offset_s < g.min_audio_len_s):
            break
          yield source_info.SourceId(dataset_name=g.dataset_name, file_id=file_id,
                                     offset_s=offset_s, shard_len_s=g.shard_len_s,
                                     filepath=path.as_posix(), sample_rate_hz=sample_rate_hz)
          shard += 1

  def iterate_all_sources(self, target_dataset_name=None) -> Iterator[source_info.SourceId]:
    p = self.progress
    sources = (self._listed_sources(target_dataset_name) if self.file_list is not None
               else super().iterate_all_sources(target_dataset_name))
    for s in sources:
      if p is None or p.phase != 'embedding':
        yield s
        continue
      if p.should_stop():
        raise StopRequested()
      p.done += 1
      if self.already_done and s.shard_len_s and s.shard_len_s > 0:
        if (s.file_id, int(round(s.offset_s / s.shard_len_s))) in self.already_done:
          p.skipped += 1
          continue
      if p.embed_started is None:
        p.embed_started = time.time()
      p.embedded += 1
      yield s


class _NoSplitDB:
  """Delegates to a DB but makes thread_split() return the same DB.

  Hoplite's EmbedWorker opens a DB copy per audio thread and never uses it
  (all writes go through the main DB); each copy would load the full vector
  index into memory.
  """

  def __init__(self, db):
    self._db = db

  def thread_split(self):
    return self._db

  def __getattr__(self, name):
    return getattr(self._db, name)


def frame_count(n_samples: int, window: int, hop: int) -> int:
  """Windows Hoplite's frame_audio makes of n_samples (a clip shorter than
  one window is padded to one; an incomplete last window is dropped)."""
  return 1 if n_samples < window else 1 + (n_samples - window) // hop


# Models whose GPU build is compiled (XLA) once per input shape. Perch v2 on
# an RTX 4060: a new number of windows costs 7.5-10.5 s to compile, a seen
# one 0.05 s; a folder of recordings of many lengths was mostly compiling.
PAD_TO_FULL_CHUNK = {'TaxonomyModelTF'}


class _OneAtATimeModel:
  """Lets Hoplite's audio threads read files in parallel but run the model
  one call at a time. Benchmarked on an 8 GB RTX 4060 (Perch v2, 6.1 h of
  audio, 60 s chunks): ~100 s and ~2.4 GB this way vs ~170 s and ~5.5 GB with
  Hoplite's 8 concurrent calls, which can also hit RESOURCE_EXHAUSTED when
  another process (e.g. a notebook) shares the GPU.

  With pad_to_s (the chunk length), a Perch-family model gets every chunk
  padded with silence to a full chunk and only the real windows are kept:
  one input shape, so one compile. The real windows hold exactly the same
  samples as without padding.
  """

  def __init__(self, model, pad_to_s: float | None = None):
    self._model = model
    self._lock = threading.Lock()
    self._pad = None
    if pad_to_s and pad_to_s > 0 and type(model).__name__ in PAD_TO_FULL_CHUNK:
      sr = int(model.sample_rate)
      window = int(model.window_size_s * sr)
      hop = int(model.hop_size_s * sr)
      self._pad = (window, hop, frame_count(int(round(pad_to_s * sr)), window, hop))

  def embed(self, audio_array):
    with self._lock:
      if self._pad is None:
        return self._model.embed(audio_array)
      window, hop, full = self._pad
      n = frame_count(len(audio_array), window, hop)
      if n >= full:
        return self._model.embed(audio_array)
      import librosa  # pylint: disable=g-import-not-at-top
      import numpy as np  # pylint: disable=g-import-not-at-top
      if len(audio_array) < window:   # as frame_audio would: centred in one window
        audio_array = librosa.util.pad_center(audio_array, size=window)
      padded = np.zeros(window + (full - 1) * hop, dtype=audio_array.dtype)
      padded[:len(audio_array)] = audio_array
      out = self._model.embed(padded)
      return zoo_interface.InferenceOutputs(
          embeddings=None if out.embeddings is None else out.embeddings[:n],
          logits=None if out.logits is None else {k: v[:n] for k, v in out.logits.items()},
          separated_audio=out.separated_audio,
          batched=out.batched,
          frontend=None if out.frontend is None else out.frontend[:n])

  def __getattr__(self, name):
    return getattr(self._model, name)


class _TolerantFilenameTimestamps(ts_resolver.TimestampFromFilename):
  """Hoplite's filename timestamps, but a file whose name has no date gets no
  timestamp instead of stopping the whole run (Hoplite's per-window code
  calls strptime without handling the error)."""

  def get_filepath_timestamp(self, filepath=None, subchunk_offset_s=None, base_timestamp=None):
    try:
      return super().get_filepath_timestamp(filepath, subchunk_offset_s, base_timestamp)
    except ValueError:
      return None


# ------------------------------------------------- reading audio once --

# Hoplite reads every chunk (60 s) separately: it opens the file twice (a
# "can soundfile read it?" check, then the read), seeks, and reads through
# Python in small pieces. On a slow path -- WSL's /mnt/c, USB or network
# drives -- each of those is a round-trip, and the GPU waits for audio.
# Here each recording is read ONCE, in one large read, and its chunks are cut
# from that copy with exactly Hoplite's steps, so the audio (and therefore the
# embeddings) is identical. Anything unusual goes through Hoplite unchanged.
SOUNDFILE_SUFFIXES = ('.wav', '.flac', '.ogg', '.opus')  # Hoplite's soundfile types
MAX_FILE_BYTES = 1_500_000_000     # larger recordings: Hoplite's chunk-by-chunk reading
CACHE_BYTES = 2_500_000_000        # recordings kept in memory at once (most recent)...
CACHE_SHARE_OF_FREE_MEMORY = 0.15  # ...but at most this share of the memory free now


def available_memory_bytes() -> int | None:
  """Memory the system can still give out (Linux/WSL: MemAvailable), or None."""
  try:
    with open('/proc/meminfo', encoding='ascii') as f:
      for line in f:
        if line.startswith('MemAvailable:'):
          return int(line.split()[1]) * 1024
  except (OSError, ValueError, IndexError):
    pass
  try:   # macOS and others: half the physical memory as a rough stand-in
    return os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') // 2
  except (OSError, ValueError, AttributeError):
    return None


def cache_limits(available: int | None = None) -> tuple[int, int]:
  """(memory for recordings, largest recording kept) for this machine now."""
  if available is None:
    available = available_memory_bytes()
  total = CACHE_BYTES if available is None else min(
      CACHE_BYTES, int(available * CACHE_SHARE_OF_FREE_MEMORY))
  return total, min(MAX_FILE_BYTES, total)


class _RecordingCache:
  """Whole recordings as bytes, each read once; shared by the audio threads."""

  def __init__(self, max_bytes: int | None = None, max_file_bytes: int | None = None):
    # Defaults follow the memory free when the run starts (see cache_limits).
    auto_total, auto_file = cache_limits()
    self.max_bytes = auto_total if max_bytes is None else max_bytes
    self.max_file_bytes = min(self.max_bytes, auto_file if max_file_bytes is None else max_file_bytes)
    self._data: collections.OrderedDict[str, bytes] = collections.OrderedDict()
    self._lock = threading.Lock()
    self._loading: dict[str, threading.Lock] = {}
    self.reads = 0          # recordings read from disk (tests, diagnostics)

  def get(self, path: str) -> bytes | None:
    """The recording's bytes, or None: let Hoplite read it its own way."""
    if not path.lower().endswith(SOUNDFILE_SUFFIXES):
      return None
    with self._lock:
      if path in self._data:
        self._data.move_to_end(path)
        return self._data[path]
      file_lock = self._loading.setdefault(path, threading.Lock())
    with file_lock:   # one thread reads a recording; the others wait for it
      try:
        with self._lock:
          if path in self._data:
            self._data.move_to_end(path)
            return self._data[path]
        try:
          if os.path.getsize(path) > self.max_file_bytes:
            return None
          with open(path, 'rb') as f:
            data = f.read()
        except OSError:
          return None   # Hoplite reads it again and reports the problem
        with self._lock:
          self.reads += 1
          self._data[path] = data
          total = sum(len(d) for d in self._data.values())
          while total > self.max_bytes and len(self._data) > 1:
            _, old = self._data.popitem(last=False)
            total -= len(old)
        return data
      finally:
        with self._lock:
          self._loading.pop(path, None)


def _window_from_bytes(data: bytes, offset_s: float, sample_rate: int,
                       window_size_s: float, dtype: str = 'float32'):
  """perch_hoplite.audio_io.load_audio_window_soundfile, reading from memory.

  Same steps in the same order (seek, read, first channel, polyphase
  resampling of this window alone), so the result is the same array.
  """
  import io  # pylint: disable=g-import-not-at-top

  import librosa  # pylint: disable=g-import-not-at-top
  import numpy as np  # pylint: disable=g-import-not-at-top
  import soundfile  # pylint: disable=g-import-not-at-top

  sf = soundfile.SoundFile(io.BytesIO(data))
  if offset_s > 0:
    offset = int(np.float32(offset_s) * sf.samplerate)
    sf.seek(offset)
  if window_size_s < 0:
    a = sf.read()
  else:
    window_size = int(window_size_s * sf.samplerate)
    a = sf.read(window_size)
  if len(a.shape) == 2:
    a = a[:, 0]
  if sample_rate > 0:
    a = librosa.resample(y=a, orig_sr=sf.samplerate, target_sr=sample_rate, res_type='polyphase')
  return a.astype(dtype)


class StudioEmbedWorker(embed.EmbedWorker):
  """EmbedWorker that keeps our progress-reporting AudioSources and records
  unreadable files instead of only logging them."""

  def __init__(self, *args, progress: Progress, already_done=None, file_list=None, **kwargs):
    # file_list: (files, dataset_name) when embedding ALL_AUDIO.
    self._file_list = file_list
    self._recordings = _RecordingCache()
    self._progress = progress
    self._already_done = already_done
    super().__init__(*args, **kwargs)
    self._wrap_sources()

  def _wrap_sources(self):
    wrapped = _ProgressSources(audio_globs=tuple(self.audio_sources.audio_globs))
    wrapped.progress = self._progress
    wrapped.already_done = self._already_done
    wrapped.file_list, wrapped.file_list_dataset = self._file_list or (None, None)
    self.audio_sources = wrapped

  def _update_audio_sources(self):
    super()._update_audio_sources()   # may replace self.audio_sources
    self._wrap_sources()

  def load_audio(self, source_id):
    """Hoplite's load_audio, cutting the chunk from a recording read once."""
    import numpy as np  # pylint: disable=g-import-not-at-top
    import soundfile  # pylint: disable=g-import-not-at-top

    data = self._recordings.get(source_id.filepath)
    if data is not None:
      try:
        return np.array(_window_from_bytes(
            data, source_id.offset_s, self.get_sample_rate_hz(source_id), source_id.shard_len_s))
      except (soundfile.LibsndfileError, ValueError, RuntimeError, EOFError):
        pass   # e.g. a cut-off recording: Hoplite's own fallbacks and error reporting
    return super().load_audio(source_id)

  def _log_error(self, source_id, exception, counter_name):
    super()._log_error(source_id, exception, counter_name)
    self._progress.errors.append((f'{source_id.file_id} @ {source_id.offset_s:g} s',
                                  f'{counter_name}: {exception}'))

  def add_deployments(self, *a, **k):
    self._progress.phase = 'finding deployments'
    return super().add_deployments(*a, **k)

  def add_recordings(self, *a, **k):
    self._progress.phase = 'listing recordings'
    return super().add_recordings(*a, **k)

  def embed_dataset(self, *a, **k):
    self._progress.phase = 'embedding'
    return super().embed_dataset(*a, **k)


# ------------------------------------------------------- in-use marker --

# Written into the database folder while an embedding run writes it, so other
# Studios (started with another --port), notebooks and scripts can tell.
# The in-process guard (server_embed) only covers this Studio.
IN_USE_MARKER = 'EMBEDDING_IN_PROGRESS.txt'


def _pid_alive(pid: int) -> bool:
  try:
    os.kill(pid, 0)
  except ProcessLookupError:
    return False
  except PermissionError:
    return True
  except OSError:
    return False
  return True


def embedding_in_progress(db_dir: str | pathlib.Path) -> dict[str, Any] | None:
  """The run writing db_dir according to its marker, or None.

  Markers left by a run that crashed (its process is gone) are ignored;
  markers from another computer are believed (we cannot check them).
  """
  import json  # pylint: disable=g-import-not-at-top
  import socket  # pylint: disable=g-import-not-at-top

  marker = pathlib.Path(db_dir).expanduser() / IN_USE_MARKER
  try:
    info = json.loads(marker.read_text(encoding='utf-8').split('\n---\n', 1)[1])
  except (OSError, IndexError, ValueError):
    return None
  if info.get('host') == socket.gethostname() and not _pid_alive(int(info.get('pid', -1))):
    return None
  return info


def in_use_message(info: dict[str, Any]) -> str:
  return (f'This database is being embedded right now (dataset "{info.get("dataset")}", '
          f'started {info.get("started")}, by another Perch Hoplite Studio, process '
          f'{info.get("pid")} on {info.get("host")}). Open it when that run has finished.')


def _write_marker(out: pathlib.Path, dataset_name: str) -> None:
  import json  # pylint: disable=g-import-not-at-top
  import socket  # pylint: disable=g-import-not-at-top

  info = {'pid': os.getpid(), 'host': socket.gethostname(), 'dataset': dataset_name,
          'started': dt.datetime.now().strftime('%Y-%m-%d %H:%M')}
  (out / IN_USE_MARKER).write_text(
      'Perch Hoplite Studio is embedding audio into this database right now.\n'
      'Do not open it in a notebook, a script or another Studio until this file is gone\n'
      '(two programs writing it at once can lose embeddings or labels).\n'
      'If no embedding is running (e.g. the computer crashed), delete this file.\n---\n'
      + json.dumps(info), encoding='utf-8')


def _remove_marker(out: pathlib.Path) -> None:
  try:
    m = out / IN_USE_MARKER
    if embedding_in_progress(out) is None or _marker_pid(m) == os.getpid():
      m.unlink(missing_ok=True)
  except OSError:
    pass


def _marker_pid(m: pathlib.Path) -> int | None:
  import json  # pylint: disable=g-import-not-at-top
  try:
    return int(json.loads(m.read_text(encoding='utf-8').split('\n---\n', 1)[1])['pid'])
  except (OSError, IndexError, ValueError, KeyError):
    return None


def chunks_already_embedded(db: Any, dataset_name: str,
                            shard_len_s: float) -> set[tuple[str, int]]:
  """(file_id, chunk index) pairs that already have windows in this dataset."""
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


def load_preset(model_key: str):
  """(embedding model, Hoplite ModelConfig) for a preset. Tests replace this."""
  from perch_hoplite.zoo import model_configs  # pylint: disable=g-import-not-at-top

  if model_key == models.BIRDNET_V3:
    return models.BirdNetV3(), embed.ModelConfig(
        model_key=models.BIRDNET_V3, embedding_dim=models.BIRDNET_V3_EMBEDDING_DIM,
        model_config=models.birdnet_v3_config())
  preset = model_configs.get_preset_model_config(model_key)
  return models.fix_silent_windows(preset.load_model()), embed.ModelConfig(
      model_key=preset.model_key, embedding_dim=preset.embedding_dim,
      model_config=preset.model_config)


def run_embedding(
    base_path: str, file_glob: str, dataset_name: str, model_key: str,
    db_path: str, progress: Progress, shard_len_s: float = 60.0,
    datetime_format: str | None = None, min_audio_len_s: float = 1.0,
    audio_threads: int = 8, batch_size: int = 32,
) -> dict[str, Any]:
  """Embeds every matching file into the DB at db_path (created if needed)."""

  if model_key not in MODEL_KEYS:
    raise EmbedError(f'Unknown model: {model_key}')
  if not re.fullmatch(r'[A-Za-z0-9_-]+', dataset_name or ''):
    raise EmbedError('Dataset name: use letters, digits, "-" and "_" only.')
  base = pathlib.Path(base_path).expanduser()
  n_without_date = 0
  if datetime_format:
    # Check before the slow model loading: a format that matches no file name
    # is a mistake; one that matches only some is fine (others get no date).
    stems = [p.stem for p in list_audio(base, file_glob)[0]]
    n_without_date = sum(1 for st in stems if not _matches(st, datetime_format))
    if stems and n_without_date == len(stems):
      raise EmbedError(
          f'None of the file names contain a date in the format {datetime_format} '
          f'(e.g. "{stems[0]}"). Untick "Read recording date/time from file names" '
          'in More options, or fix the format.')
  if model_key == models.BIRDNET_V3 and not models.birdnet_v3_ready():
    def downloading(done: int, total: int) -> None:
      if progress.should_stop():
        raise StopRequested()
      progress.phase = f'downloading BirdNET 3.0 ({done / 1e6:.0f} of {total / 1e6:.0f} MB)'
    progress.phase = 'downloading BirdNET 3.0'
    try:
      models.ensure_birdnet_v3(downloading)
    except StopRequested:
      return {'db_path': str(pathlib.Path(db_path).expanduser()), 'stopped': True,
              'windows_in_db': 0, 'chunks_embedded': 0, 'chunks_skipped': 0, 'errors': [],
              'n_errors': 0, 'files_without_embeddings': [], 'n_files_without_embeddings': 0,
              'n_files_without_date': n_without_date, 'model': model_key,
              'elapsed_s': round(time.time() - progress.started, 1)}
    except models.ModelDownloadError as e:
      raise EmbedError(str(e)) from e
  progress.phase = 'loading the model'
  model, model_config = load_preset(model_key)
  out = pathlib.Path(db_path).expanduser()
  existed = out.exists()
  out.mkdir(parents=True, exist_ok=True)
  other = embedding_in_progress(out)
  if other is not None and other.get('pid') != os.getpid():
    raise EmbedError(in_use_message(other))
  _write_marker(out, dataset_name)
  try:
    is_new = not (out / 'hoplite.sqlite').exists()
    db = sqlite_usearch_impl.SQLiteUSearchDB.create(
        str(out), usearch_cfg=(sqlite_usearch_impl.get_default_usearch_config(model_config.embedding_dim)
                               if is_new else None))
    progress.phase = 'checking what is already embedded'
    already = set() if is_new else chunks_already_embedded(db, dataset_name, shard_len_s)
    sources = source_info.AudioSources((source_info.AudioSourceConfig(
        dataset_name=dataset_name, base_path=str(pathlib.Path(base_path).expanduser()),
        file_glob=file_glob, min_audio_len_s=min_audio_len_s, target_sample_rate_hz=-2,
        shard_len_s=shard_len_s),))
    worker = StudioEmbedWorker(
        audio_sources=sources, model_config=model_config, db=_NoSplitDB(db),
        embedding_model=_OneAtATimeModel(model, pad_to_s=shard_len_s), audio_worker_threads=audio_threads,
        timestamp_file_pattern=datetime_format or None,
        timestamp_resolver=(_TolerantFilenameTimestamps(db=db, datetime_format=datetime_format)
                            if datetime_format else None),
        progress=progress, already_done=already,
        file_list=((list_audio(base, file_glob)[0], dataset_name) if file_glob == ALL_AUDIO else None))
    stopped = False
    try:
      # Stop takes effect between batches (32 chunks of audio by default).
      worker.process_all(target_dataset_name=dataset_name, handle_duplicates='skip',
                         batch_size=batch_size)
    except StopRequested:
      stopped = True
    except Exception:
      # A brand-new database that got nothing would otherwise be left behind
      # and look like "an existing database" to the next attempt.
      db.commit()
      if is_new and db.count_embeddings() == 0:
        db.db.close()
        for f in ('hoplite.sqlite', 'hoplite.sqlite-journal', 'usearch.index'):
          (out / f).unlink(missing_ok=True)
        _remove_marker(out)
        if not existed and not any(out.iterdir()):
          out.rmdir()
      raise
    finally:
      try:
        db.commit()   # keep everything embedded so far; a re-run resumes from here
      except Exception:  # pylint: disable=broad-except
        pass
    n = db.count_embeddings()
    # Files Hoplite silently dropped (unreadable, empty, shorter than
    # min_audio_len_s): matched by the pattern but with no embeddings.
    embedded_files = {f for f, _ in chunks_already_embedded(db, dataset_name, shard_len_s)}
    missing = [] if stopped else sorted(
        str(p.relative_to(base)) for p in list_audio(base, file_glob)[0]
        if str(p.relative_to(base)) not in embedded_files)
    db.db.close()
    return {'db_path': str(out), 'stopped': stopped, 'windows_in_db': n,
            'chunks_embedded': progress.embedded, 'chunks_skipped': progress.skipped,
            'errors': progress.errors[:200], 'n_errors': len(progress.errors),
            'files_without_embeddings': missing[:200], 'n_files_without_embeddings': len(missing),
            'n_files_without_date': n_without_date,
            'model': model_config.model_key, 'elapsed_s': round(time.time() - progress.started, 1),
            # Only models that report it (BirdNET 3.0): where it ran, and why
            # not on the GPU when the GPU failed its check.
            'device': getattr(model, 'device', None), 'device_note': getattr(model, 'gpu_note', '')}
  finally:
    _remove_marker(out)