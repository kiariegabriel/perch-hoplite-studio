"""Embed-audio API routes, the folder browser and the job list."""

from __future__ import annotations

import os
import pathlib
from typing import Any

import fastapi
import pydantic

from hoplite_studio import agile
from hoplite_studio import closing
from hoplite_studio import embedding
from hoplite_studio import jobs as jobs_lib


# Embedding reads these; example clips may also be m4a/aac (decoded by librosa).
AUDIO_FILE_SUFFIXES = embedding.AUDIO_EXTENSIONS | agile.AUDIO_SUFFIXES


class ScanIn(pydantic.BaseModel):
  base_path: str
  file_glob: str | None = None
  shard_len_s: float = 60.0


class CheckIn(pydantic.BaseModel):
  db_path: str
  model_key: str
  dataset_name: str
  base_path: str | None = None   # audio folder, to warn about a changed folder


class StartIn(pydantic.BaseModel):
  base_path: str
  file_glob: str
  dataset_name: str
  model_key: str = 'perch_v2'
  db_path: str
  shard_len_s: float = 60.0
  datetime_format: str | None = None
  n_chunks: int = 0  # from the scan, for the progress bar


def gpu_info() -> dict[str, Any]:
  try:
    import tensorflow as tf  # pylint: disable=g-import-not-at-top
    gpus = tf.config.list_physical_devices('GPU')
    names = [tf.config.experimental.get_device_details(g).get('device_name', 'GPU')
             for g in gpus]
  except Exception:  # pylint: disable=broad-except
    names = []
  from hoplite_studio import models  # pylint: disable=g-import-not-at-top
  return {'has_gpu': bool(names), 'gpus': names,
          # BirdNET 3.0 runs on onnxruntime, which needs its own GPU build.
          'onnx_gpu': models.onnx_gpu_available(),
          'birdnet_v3_downloaded': models.birdnet_v3_ready()}


def register(app: fastapi.FastAPI, studio: Any, user_error: type[Exception]) -> None:

  def same_dir(a: str | pathlib.Path | None, b: str | pathlib.Path | None) -> bool:
    if not a or not b:
      return False
    return pathlib.Path(a).expanduser().resolve() == pathlib.Path(b).expanduser().resolve()

  def running_embed_job():
    return next((j for j in studio.jobs.list()
                 if j.kind == 'embed' and j.status == 'running'), None)

  # Opening a DB that an embedding job is writing would put two Hoplite
  # objects on the same files: refuse until the job finishes.
  def guard_open(path: str) -> None:
    job = running_embed_job()
    if job and same_dir(job.result_hint, path):
      raise user_error('This database is being embedded right now. Open it when the '
                       'Embed audio tab says it has finished.', 409)
    # A run in another Studio process (e.g. started with another --port).
    other = embedding.embedding_in_progress(path)
    if other is not None and other.get('pid') != os.getpid():
      raise user_error(embedding.in_use_message(other), 409)
  studio.open_guards.append(guard_open)

  @app.get('/api/embed/models')
  def models():
    return {'models': embedding.MODELS, **gpu_info()}

  @app.get('/api/fs/list')
  def list_folder(path: str = '', files: bool = False):
    """Folder browser for choosing audio/DB folders on the server computer."""
    p = pathlib.Path(path).expanduser() if path.strip() else pathlib.Path.home()
    if not p.is_dir():
      raise user_error(f'Folder not found: {p}', 404)
    try:
      entries = sorted(p.iterdir(), key=lambda e: e.name.lower())
    except PermissionError as e:
      raise user_error(f'No permission to open {p}', 403) from e
    dirs, n_audio, audio_files = [], 0, []
    for e in entries:
      closing.check()
      if e.name.startswith('.'):
        continue
      try:
        if e.is_dir():
          dirs.append({'name': e.name, 'path': str(e),
                       'is_db': (e / 'hoplite.sqlite').exists()})
        elif e.suffix.lower() in AUDIO_FILE_SUFFIXES:
          n_audio += 1
          if files and len(audio_files) < 1000:
            audio_files.append({'name': e.name, 'path': str(e)})
      except OSError:
        continue
    shortcuts = [str(pathlib.Path.home())]
    for root in ('/media', '/mnt', '/data'):
      if os.path.isdir(root):
        shortcuts.append(root)
    return {'path': str(p), 'parent': str(p.parent) if p.parent != p else None,
            'dirs': dirs, 'n_audio_files': n_audio, 'files': audio_files,
            'is_db': (p / 'hoplite.sqlite').exists(), 'shortcuts': shortcuts}

  @app.post('/api/embed/scan')
  def scan(body: ScanIn):
    try:
      return embedding.scan_audio(body.base_path, body.file_glob,
                                  max(5.0, min(body.shard_len_s, 3600.0)))
    except embedding.EmbedError as e:
      raise user_error(str(e)) from e

  @app.post('/api/embed/check')
  def check(body: CheckIn):
    job = running_embed_job()
    if job and same_dir(job.result_hint, body.db_path):
      raise user_error('This database is being embedded right now.')
    try:
      return embedding.check_output(body.db_path, body.model_key, body.dataset_name,
                                    body.base_path)
    except embedding.EmbedError as e:
      raise user_error(str(e)) from e

  @app.post('/api/embed/start')
  def start(body: StartIn):
    if running_embed_job():
      raise user_error('An embedding job is already running. Wait for it to finish or stop it.')
    try:
      embedding.check_output(body.db_path, body.model_key, body.dataset_name)
    except embedding.EmbedError as e:
      raise user_error(str(e)) from e
    db_path = str(pathlib.Path(body.db_path).expanduser())
    reopen = same_dir(studio.db_dir, db_path)

    def work(job: jobs_lib.Job):
      progress = embedding.Progress(total_chunks=max(body.n_chunks, 1),
                                    should_stop=lambda: job.cancel_requested)

      def report():
        eta = progress.eta_s()
        job.progress = min(progress.done / max(progress.total_chunks, 1), 0.999)
        job.message = (f'{progress.phase}: {progress.done:,} of {progress.total_chunks:,} '
                       f'chunks' + (f' ({progress.skipped:,} already done)' if progress.skipped else '')
                       + (f' · about {int(eta // 60)} min {int(eta % 60)} s left' if eta else ''))

      if reopen:  # embedding into the open DB: close it for labelling meanwhile
        with studio.lock:
          studio.close()
      import threading  # pylint: disable=g-import-not-at-top
      stop_ticker = threading.Event()

      def ticker():
        while not stop_ticker.wait(1.0):
          report()
      threading.Thread(target=ticker, daemon=True).start()
      try:
        result = embedding.run_embedding(
            body.base_path, body.file_glob, body.dataset_name, body.model_key, db_path,
            progress, shard_len_s=body.shard_len_s, datetime_format=body.datetime_format)
      finally:
        stop_ticker.set()
        report()
        if reopen:
          try:
            studio.open(db_path, check_guards=False)  # this job is the writer
          except Exception as e:  # pylint: disable=broad-except
            job.error = f'Embedding finished, but reopening the database failed: {e}'
      if result['stopped']:
        job.message = (f'Stopped after {result["chunks_embedded"]:,} chunks. Start again with '
                       'the same settings to continue where it stopped.')
      return result

    job = studio.jobs.start('embed', f'Embed {body.dataset_name} into {db_path}', work,
                            result_hint=db_path)
    return job.to_json()

  @app.get('/api/jobs')
  def list_jobs(kind: str | None = None):
    return [j.to_json() for j in studio.jobs.list() if kind is None or j.kind == kind]
