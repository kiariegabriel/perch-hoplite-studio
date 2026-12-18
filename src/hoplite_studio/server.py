"""Perch Hoplite Studio web server: a JSON API plus the static browser GUI.

Run with `hoplite-studio serve`. One process serves one database at a time;
all DB access goes through a lock, so a small team can label concurrently.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib.resources
import pathlib
import re
import threading
import time
from typing import Any, Callable, Literal

import fastapi
from fastapi import responses, staticfiles
import pydantic
from perch_hoplite.db import datatypes
from perch_hoplite.db import sqlite_usearch_impl

from hoplite_studio import __version__
from hoplite_studio import agile
from hoplite_studio import closing
from hoplite_studio import audio
from hoplite_studio import jobs as jobs_lib
from hoplite_studio import label_admin
from hoplite_studio import labels as labels_lib
from hoplite_studio import labels_export
from hoplite_studio import queues
from hoplite_studio import reviews
from hoplite_studio import schema
from hoplite_studio import server_agile
from hoplite_studio import server_embed

LabelType = datatypes.LabelType
MAX_CONTEXT_S = 2.0
_ANSWER_FROM_TYPE = {LabelType.POSITIVE: 'yes', LabelType.NEGATIVE: 'no',
                     LabelType.UNCERTAIN: 'unsure'}


class UserError(Exception):
  """Something the user can fix; message is shown as-is in the GUI."""

  def __init__(self, message: str, status: int = 400):
    super().__init__(message)
    self.status = status


def _window_length(db: Any) -> float:
  """Segment length in seconds: measured from a stored window (reliable for
  every model), else the model config, else 5 s."""
  ids = db.match_window_ids(limit=1)
  if len(ids):
    w = db.get_window(int(ids[0]))
    if w.offsets[1] > w.offsets[0]:
      return float(w.offsets[1] - w.offsets[0])
  try:
    return float(db.get_metadata('model_config').model_config.window_size_s)
  except (KeyError, AttributeError):
    return 5.0


class Studio:
  """Server-side state: the open database, its label list, settings."""

  def __init__(self, audio_root: str | None = None):
    self.lock = threading.RLock()
    self.db: Any = None
    self.db_dir: pathlib.Path | None = None
    self.labels = labels_lib.LabelList()
    self.labels_added: list[str] = []
    self.audio_root = audio_root
    self.window_s = 5.0
    self.model = agile.ModelHolder()  # embedding model, loaded on first use
    self.jobs = jobs_lib.Jobs()
    self.queries = agile.QueryClips()  # example clips (by path; uploads are temporary)
    # Cached so per-request checks never touch the DB: Hoplite's DB object
    # shares ONE sqlite cursor, so every DB access must hold self.lock.
    self.ready = False
    self.shut_down = False   # Studio.shutdown ran
    self._shutdown_lock = threading.Lock()
    self.open_guards: list = []  # callables(path) that may refuse to open a DB

  # -- database ---------------------------------------------------------------

  def open(self, path: str, check_guards: bool = True) -> None:
    db_dir = pathlib.Path(path.strip()).expanduser()
    if db_dir.name == 'hoplite.sqlite':
      db_dir = db_dir.parent
    if not (db_dir / 'hoplite.sqlite').is_file():
      # Never let Hoplite create an empty DB because of a typo.
      raise UserError(f'No Hoplite database (hoplite.sqlite) found in:\n{db_dir}')
    if check_guards:
      for guard in self.open_guards:
        guard(str(db_dir))
    with self.lock:
      self.close()
      self.db = sqlite_usearch_impl.SQLiteUSearchDB.create(str(db_dir))
      self.db_dir = db_dir
      self.model = agile.ModelHolder()  # a new DB may use a different model
      self.window_s = _window_length(self.db)
      if schema.needs_upgrade(self.db):
        schema.migrate(self.db)   # e.g. v1 -> v2 adds the query_label column
      self.ready = schema.is_studio_db(self.db)
      if self.ready:
        self._load_labels()

  def shutdown(self, say: Callable[[str], None] = print, wait_s: float = 120.0) -> list[Any]:
    """Studio is closing (Ctrl+C): stop running jobs the way their Stop
    button does, let them save, then save and close the database.

    Labels are saved as they are made, but an embedding run is only saved at
    its end, when stopped, and every 128 batches by Hoplite: without this,
    Ctrl+C could lose up to 4,096 chunks of embedding work.
    Returns the jobs that did not stop within wait_s.
    """
    with self._shutdown_lock:   # a 2nd Ctrl+C may call this while it runs: wait, then skip
      if self.shut_down:   # ran already (lifespan, then the command line's safety call)
        return []
      self.shut_down = True
      return self._shutdown(say, wait_s)

  def _shutdown(self, say, wait_s) -> list[Any]:
    if not closing.EVENT.is_set():   # the Ctrl+C handler may have said it already
      say('Closing Perch Hoplite Studio…')
    closing.EVENT.set()
    running = [j for j in self.jobs.list() if j.status == 'running']
    for job in running:
      job.cancel_requested = True
      if job.kind == 'embed':
        say('An embedding job is running: stopping it and saving what is done so far…')
      elif job.kind == 'inference':
        say('A classifier run is running: stopping it (its CSV file will be incomplete).')
    deadline = time.time() + wait_s
    while any(j.status == 'running' for j in running) and time.time() < deadline:
      time.sleep(0.2)
    stuck = [j for j in running if j.status == 'running']
    for job in running:
      if job.kind == 'embed' and job not in stuck:
        say('Embedding saved. Start the same embedding again to continue where it stopped.')
    for job in stuck:
      say(f'"{job.description}" did not stop within {wait_s:.0f} s; work since its last save '
          'may be lost (running it again redoes it).')
    with self.lock:
      if self.db is not None:
        try:
          self.db.commit()
        except Exception:  # pylint: disable=broad-except
          pass
      self.close()
    if not stuck:
      say('Everything is saved.')
    return stuck

  def close(self) -> None:
    """Closes the open DB (caller holds self.lock)."""
    if self.db is not None:
      try:
        self.db.db.close()
      except Exception:  # pylint: disable=broad-except
        pass
    self.db, self.db_dir, self.ready = None, None, False
    self.labels = labels_lib.LabelList()

  def _load_labels(self) -> None:
    self.labels, self.labels_added = labels_lib.LabelList.for_database(
        self.db_dir, self.db.get_all_labels())
    self._labels_mtime = self._labels_file_mtime()

  def _labels_file_mtime(self) -> float | None:
    try:
      return (self.db_dir / labels_lib.DB_LABELS_FILENAME).stat().st_mtime
    except (OSError, TypeError):
      return None

  def refresh_labels(self) -> None:
    """Re-reads studio_labels.csv if it changed on disk (e.g. edited in
    Excel), so new species appear without reopening the database. A broken
    edit keeps the previous list and reports the problem."""
    mtime = self._labels_file_mtime()
    if mtime is None or mtime == getattr(self, '_labels_mtime', None):
      return
    self._labels_mtime = mtime
    try:
      self.labels = labels_lib.LabelList.from_csv(self.db_dir / labels_lib.DB_LABELS_FILENAME)
      self.labels_error = None
    except labels_lib.LabelListError as e:
      self.labels_error = f'The species list file has a problem, so the previous list is still used: {e}'

  def save_labels(self, change) -> None:
    """Applies `change(self.labels)` and writes studio_labels.csv. Call with
    the lock held. Refuses while the file on disk has an unfixed problem, so
    a hand edit in progress is never overwritten."""
    self.refresh_labels()
    if getattr(self, 'labels_error', None):
      raise UserError(self.labels_error + ' Fix the file first, then try again.', 409)
    new = labels_lib.LabelList(self.labels.entries)
    change(new)
    new.to_csv(self.db_dir / labels_lib.DB_LABELS_FILENAME)
    self.labels = new
    self._labels_mtime = self._labels_file_mtime()

  def migrate(self) -> schema.MigrationReport:
    db = self.require_db(studio=False)
    with self.lock:
      report = schema.migrate(db)
      self.ready = True
      self._load_labels()
    return report

  def require_db(self, studio: bool = True) -> Any:
    if self.db is None:
      raise UserError('Open a database first.', 409)
    if studio and not self.ready:
      raise UserError('This database needs to be prepared for Perch Hoplite Studio '
                      'first (Setup → Prepare database).', 409)
    if studio:
      self.refresh_labels()   # cheap: one file-time check
    return self.db

  def status(self) -> dict[str, Any]:
    if self.db is None:
      return {'db_path': None, 'version': __version__}
    if self.ready:
      self.refresh_labels()
    with self.lock:
      ready = self.ready
      counts = self.db.count_each_label() if ready else {}
      pos = self.db.count_each_label(LabelType.POSITIVE) if ready else {}
      db_labels = [
          {'label': l, 'display_name': self.display(l), 'total': n,
           'positive': pos.get(l, 0)}
          for l, n in sorted(counts.items(), key=lambda kv: self.display(kv[0]))]
      return {
          'version': __version__,
          'db_path': str(self.db_dir),
          'studio_ready': ready,
          'window_s': self.window_s,
          'n_recordings': len(self.db.get_all_recordings()),
          'n_windows': self.db.count_embeddings(),
          'deployments': sorted(d.name for d in self.db.get_all_deployments()),
          'db_labels': db_labels,
          'label_list_size': len(self.labels),
          'label_list_path': (str(self.db_dir / labels_lib.DB_LABELS_FILENAME)
                              if ready else None),
          'labels_added': self.labels_added,
          'labels_error': getattr(self, 'labels_error', None),
          'audio_root': self.audio_root,
          'audio_base_paths': audio.audio_base_paths(self.db),
          'model_loaded': self.model.description or None,
      }

  def display(self, label: str) -> str:
    e = self.labels.get(label)
    return e.display_name if e else labels_lib.display_from_label_id(label)

  # -- audio -----------------------------------------------------------------

  def clip(self, recording_id: int, start_s: float, end_s: float,
           context_s: float) -> audio.Clip:
    db = self.require_db(studio=False)
    context_s = min(max(context_s, 0.0), MAX_CONTEXT_S)
    with self.lock:
      rec = db.get_recording(recording_id)
      bases = audio.audio_base_paths(db)
    path = audio.resolve_recording_path(rec.filename, bases, self.audio_root)
    return audio.load_clip(path, start_s - context_s, end_s + context_s)


# -- request bodies -------------------------------------------------------------


class OpenIn(pydantic.BaseModel):
  path: str


class SettingsIn(pydantic.BaseModel):
  audio_root: str | None = None


class NewSoundIn(pydantic.BaseModel):
  kind: Literal['species', 'other'] = 'species'
  common_name: str = ''
  scientific_name: str = ''
  category: str = ''
  aliases: str = ''


class ClearIn(pydantic.BaseModel):
  labels: list[str] | None = None
  annotators: list[str] | None = None
  answers: list[str] | None = None
  with_segments: bool = False
  expected_rows: int = -1
  confirm: str = ''

  def selection(self) -> label_admin.Selection:
    return label_admin.Selection(self.labels, self.annotators, self.answers, self.with_segments)


class QueueIn(pydantic.BaseModel):
  source: Literal['existing_labels', 'random']
  label: str | None = None
  include_negatives: bool = False
  only_without_times: bool = False
  n: int = 50
  seed: int | None = None
  deployment: str | None = None


class TimesIn(pydantic.BaseModel):
  start: float | None = None
  end: float | None = None


class TargetIn(pydantic.BaseModel):
  label: str
  answer: Literal['yes', 'no', 'unsure'] | None = None
  calls: list[TimesIn] = []


class OtherIn(pydantic.BaseModel):
  label: str = ''
  start: float | None = None
  end: float | None = None
  note: str | None = None


class ReviewIn(pydantic.BaseModel):
  recording_id: int
  start_s: float
  end_s: float
  annotator: str
  target: TargetIn | None = None
  others: list[OtherIn] = []
  exhaustive: bool = False
  note: str | None = None
  context_s: float = 0.0
  query_label: str | None = None  # set when saving from an Agile-modelling search


def machine_id() -> str:
  """A short id for this computer and user (not secret; never leaves it).

  The browser keeps Studio's memory (recent databases, the review queue,
  forms) per web address, and a local Studio and one reached through an SSH
  tunnel are both http://localhost:8765. The page keeps path-holding memory
  per machine id instead, so one machine's paths never show on another.
  """
  import hashlib  # pylint: disable=g-import-not-at-top
  import socket  # pylint: disable=g-import-not-at-top

  return hashlib.sha256(f'{socket.gethostname()}|{pathlib.Path.home()}'.encode()).hexdigest()[:12]


class PathsIn(pydantic.BaseModel):
  paths: list[str]


def wav_response(request: fastapi.Request | None, data: bytes,
                 headers: dict[str, str] | None = None) -> responses.Response:
  """WAV bytes with HTTP Range support, so browsers can seek in <audio>
  (without it, Chrome jumps back to 0 when you drag the playback position)."""
  headers = {'Accept-Ranges': 'bytes', 'Cache-Control': 'no-store', **(headers or {})}
  rng = request.headers.get('range') if request is not None else None
  m = re.fullmatch(r'bytes=(\d*)-(\d*)', (rng or '').strip())
  if not m or (not m.group(1) and not m.group(2)):
    return responses.Response(data, media_type='audio/wav', headers=headers)
  size = len(data)
  if m.group(1):
    start = int(m.group(1))
    end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
  else:  # suffix range: last N bytes
    start, end = max(0, size - int(m.group(2))), size - 1
  if start >= size or start > end:
    return responses.Response(status_code=416, headers={'Content-Range': f'bytes */{size}'})
  headers['Content-Range'] = f'bytes {start}-{end}/{size}'
  return responses.Response(data[start:end + 1], status_code=206, media_type='audio/wav',
                            headers=headers)


def spectrogram_response(clip: audio.Clip, max_freq_hz: float | None,
                         width_px: int, height_px: int) -> responses.Response:
  """PNG spectrogram (Perch style) + frequency-axis info in headers."""
  import json  # pylint: disable=g-import-not-at-top
  png, info = audio.spectrogram_png(
      clip.samples, clip.sample_rate, max_freq_hz=max_freq_hz,
      width_px=max(100, min(width_px, 2400)), height_px=max(40, min(height_px, 800)))
  return responses.Response(png, media_type='image/png', headers={
      'X-Max-Freq-Hz': str(info['top_hz']),
      'X-Freq-Ticks': json.dumps(info['ticks']),
      'X-Clip-Start': f'{clip.start_s:.4f}', 'X-Clip-End': f'{clip.end_s:.4f}',
      'Cache-Control': 'no-store'})


def review_entries(body: ReviewIn, studio: Studio) -> list[reviews.SoundEntry]:
  """Turns the GUI form into storage rows (validation happens in reviews)."""
  entries = []
  t = body.target
  if t is not None:
    if t.answer is None:
      raise reviews.ReviewError(
          f'Is "{studio.display(t.label)}" present? Choose Yes, No or Unsure.')
    if t.answer == 'no':
      entries.append(reviews.SoundEntry(t.label, LabelType.NEGATIVE))
    else:
      lt = LabelType.POSITIVE if t.answer == 'yes' else LabelType.UNCERTAIN
      calls = [c for c in t.calls if c.start is not None or c.end is not None]
      if calls:
        entries += [reviews.SoundEntry(t.label, lt, c.start, c.end) for c in calls]
      else:
        entries.append(reviews.SoundEntry(t.label, lt))
  for o in body.others:
    if not o.label and o.start is None and o.end is None and not o.note:
      continue  # an untouched empty row
    entries.append(reviews.SoundEntry(o.label, LabelType.POSITIVE, o.start,
                                      o.end, o.note))
  if not entries:
    raise reviews.ReviewError(
        'Nothing to save. Add at least one sound, or choose '
        '"Background only (nothing of interest)".')
  return entries


# -- app ------------------------------------------------------------------------


def create_app(db_path: str | None = None,
               audio_root: str | None = None) -> fastapi.FastAPI:
  studio = Studio(audio_root=audio_root)

  @contextlib.asynccontextmanager
  async def lifespan(_app):
    yield
    # Ctrl+C (or the server stopping): save before the process ends.
    await asyncio.to_thread(studio.shutdown)

  app = fastapi.FastAPI(title='Perch Hoplite Studio', version=__version__, lifespan=lifespan)
  app.state.studio = studio
  if db_path:
    studio.open(db_path)

  @app.exception_handler(closing.Closing)
  async def _closing(_, exc: closing.Closing):
    return responses.JSONResponse({'detail': str(exc)}, status_code=503)

  @app.exception_handler(UserError)
  async def _user_error(_, exc: UserError):
    return responses.JSONResponse({'detail': str(exc)}, status_code=exc.status)

  @app.exception_handler(reviews.ReviewError)
  async def _review_error(_, exc: reviews.ReviewError):
    return responses.JSONResponse({'detail': str(exc)}, status_code=422)

  @app.exception_handler(audio.AudioNotFoundError)
  async def _audio_missing(_, exc: audio.AudioNotFoundError):
    return responses.JSONResponse({'detail': str(exc)}, status_code=404)

  # -- database & settings --

  @app.get('/api/status')
  def get_status():
    return studio.status()

  @app.post('/api/open')
  def open_db(body: OpenIn):
    studio.open(body.path)
    return studio.status()

  @app.post('/api/migrate')
  def migrate():
    report = studio.migrate()
    return {'report': str(report), **studio.status()}

  @app.post('/api/settings')
  def settings(body: SettingsIn):
    root = (body.audio_root or '').strip() or None
    if root and not pathlib.Path(root).expanduser().is_dir():
      raise UserError(f'Folder not found: {root}')
    studio.audio_root = str(pathlib.Path(root).expanduser()) if root else None
    return studio.status()

  # -- labels --

  @app.get('/api/labels/export')
  def export_labels():
    """All labels in the open database as a CSV download."""
    import datetime as _dt  # pylint: disable=g-import-not-at-top
    db = studio.require_db()
    with studio.lock:
      rows = labels_export.label_rows(db, studio.labels)
    name = f'{studio.db_dir.name}_labels_{_dt.date.today().isoformat()}.csv'
    return responses.Response(labels_export.to_csv(rows), media_type='text/csv; charset=utf-8',
                              headers={'Content-Disposition': f'attachment; filename="{name}"',
                                       'X-Rows': str(len(rows))})

  @app.get('/api/labels/search')
  def search_labels(response: fastapi.Response, q: str = '', limit: int = 12):
    studio.require_db()
    if q.strip():
      return [e.to_json() for e in studio.labels.search(q, limit=min(limit, 50))]
    # Empty box: sounds used in this database first, then the rest.
    with studio.lock:
      used = studio.db.get_all_labels()
    shown, total = studio.labels.browse(used, limit=min(limit, 50))
    response.headers['X-Total'] = str(total)
    return [{**e.to_json(), 'used': is_used} for e, is_used in shown]

  @app.get('/api/labels/guidelines')
  def label_guidelines():
    return {'guidelines': list(labels_lib.GUIDELINES), 'categories': list(labels_lib.CATEGORIES)}

  def _checked(body: 'NewSoundIn') -> dict[str, Any]:
    return labels_lib.check_new_entry(studio.labels, body.kind, body.common_name,
                                      body.scientific_name, body.category, body.aliases)

  @app.post('/api/labels/check')
  def check_label(body: NewSoundIn):
    """Live feedback for the "Add a new sound" form (nothing is saved)."""
    studio.require_db()
    with studio.lock:
      studio.refresh_labels()
      r = _checked(body)
    return {'label': r['label'], 'ok': r['entry'] is not None, 'errors': r['errors'],
            'similar': r['similar']}

  @app.post('/api/labels/add')
  def add_label(body: NewSoundIn):
    studio.require_db()
    with studio.lock:
      studio.refresh_labels()
      r = _checked(body)
      if r['entry'] is None:
        raise UserError(' '.join(r['errors']) or 'This sound cannot be added.')
      studio.save_labels(lambda lst: lst.add(r['entry']))
    return {'entry': r['entry'].to_json(), 'label_list_size': len(studio.labels)}

  def _import_plan(data: bytes, filename: str, builtin: str):
    if builtin == 'example_kenya':
      entries, problems = labels_lib.LabelList.example_kenya().entries, []
    elif builtin:
      raise UserError(f'Unknown built-in list "{builtin}".')
    else:
      if not data:
        raise UserError('Choose a file first.')
      if len(data) > 5_000_000:
        raise UserError('That file is too big for a species list (over 5 MB).')
      entries, problems = labels_lib.parse_list_file(data, filename)
    return labels_lib.plan_merge(studio.labels, entries), problems

  def _plan_json(plan, problems):
    sample = lambda es: [e.to_json() for e in es[:200]]
    return {'add': sample(plan['add']), 'n_add': len(plan['add']),
            'update': sample(plan['update']), 'n_update': len(plan['update']),
            'n_same': len(plan['same']),
            'skipped': [{**e.to_json(), 'reason': why} for e, why in plan['skipped'][:200]],
            'n_skipped': len(plan['skipped']), 'problems': problems[:200],
            'n_problems': len(problems)}

  @app.post('/api/labels/import')
  async def import_labels(request: fastapi.Request, filename: str = '', builtin: str = '',
                          apply: bool = False):
    """Loads a species list (Studio/other CSV or BirdNET labels .txt) into the
    open database's list. Adds only: nothing is removed. apply=false previews."""
    studio.require_db()
    data = await request.body()
    with studio.lock:
      studio.refresh_labels()
      plan, problems = _import_plan(data, filename, builtin)
      if apply:
        studio.save_labels(lambda lst: labels_lib.apply_merge(lst, plan))
    return {**_plan_json(plan, problems), 'applied': apply,
            'label_list_size': len(studio.labels)}

  # -- clearing labels / removing list entries --

  @app.get('/api/labels/clear/options')
  def clear_options():
    db = studio.require_db()
    with studio.lock:
      c = db._get_cursor()  # pylint: disable=protected-access
      c.execute('SELECT provenance, COUNT(*) FROM annotations GROUP BY provenance ORDER BY provenance')
      annotators = [{'name': a, 'total': n} for a, n in c.fetchall()]
      counts = db.count_each_label()
    classes = sorted(({'label': l, 'display_name': studio.display(l), 'total': n}
                      for l, n in counts.items() if n), key=lambda d: d['display_name'].lower())
    return {'classes': classes, 'annotators': annotators,
            'backups': label_admin.list_backups(studio.db_dir)}

  @app.post('/api/labels/clear/preview')
  def clear_preview(body: ClearIn):
    db = studio.require_db()
    with studio.lock:
      return label_admin.preview(db, body.selection(), studio.display)

  @app.post('/api/labels/clear')
  def clear_labels(body: ClearIn):
    db = studio.require_db()
    with studio.lock:
      try:
        return label_admin.clear(db, studio.db_dir, body.selection(), studio.display,
                                 body.expected_rows, body.confirm)
      except label_admin.ClearError as e:
        raise UserError(str(e)) from None

  @app.post('/api/labels/clear/undo')
  def undo_clear(body: dict[str, str]):
    db = studio.require_db()
    with studio.lock:
      try:
        n = label_admin.undo(db, studio.db_dir, body.get('file', ''))
      except label_admin.ClearError as e:
        raise UserError(str(e)) from None
    return {'restored': n, 'backups': label_admin.list_backups(studio.db_dir)}

  @app.post('/api/labels/remove')
  def remove_from_list(body: dict[str, str]):
    """Removes an entry from the species list; refused while labels use it."""
    db = studio.require_db()
    label = body.get('label', '')
    with studio.lock:
      studio.refresh_labels()
      if label not in studio.labels:
        raise UserError('That entry is not in the species list.')
      n = db.count_each_label().get(label, 0)
      if n:
        raise UserError(f'"{studio.display(label)}" is used by {n} labels. Clear those labels '
                        'first if you really want to remove it.')
      studio.save_labels(lambda lst: lst.remove(label))
    return {'label_list_size': len(studio.labels)}

  @app.get('/api/labels/template')
  def label_template():
    text = ('label,display_name,category,scientific_name,aliases\n'
            ',Spotted Hyena,biophony,Crocuta crocuta,fisi;hyaena\n'
            ',Lion,biophony,Panthera leo,simba\n'
            'generator_hum,Generator hum,anthropophony,,generator;hum\n')
    return responses.Response('\ufeff' + text, media_type='text/csv; charset=utf-8',
                              headers={'Content-Disposition': 'attachment; filename="species_list_template.csv"'})

  # -- queues --

  @app.post('/api/queue')
  def make_queue(body: QueueIn):
    db = studio.require_db()
    with studio.lock:
      if body.source == 'existing_labels':
        if not body.label:
          raise UserError('Choose which label to review.')
        types = [LabelType.POSITIVE]
        if body.include_negatives:
          types += [LabelType.NEGATIVE, LabelType.UNCERTAIN]
        segs = queues.existing_label_segments(
            db, body.label, types, body.only_without_times)
      else:
        segs = queues.random_segments(db, body.n, body.seed,
                                      body.deployment or None)
      return {'segments': queues.describe(db, segs)}

  # -- one segment --

  @app.get('/api/segment')
  def get_segment(recording_id: int, start_s: float, end_s: float):
    db = studio.require_db()
    with studio.lock:
      rows = reviews.load_segment_rows(db, recording_id, [start_s, end_s])
      info = queues.describe(db, [queues.Segment(recording_id, start_s, end_s)])[0]
    out = []
    for r in rows:
      precise = getattr(r, 'extent', None) == schema.EXTENT_CALL
      out.append({
          'annotator': r.provenance, 'label': r.label,
          'display_name': studio.display(r.label),
          'answer': _ANSWER_FROM_TYPE[LabelType(r.label_type)],
          'start': round(r.offsets[0] - start_s, 3) if precise else None,
          'end': round(r.offsets[1] - start_s, 3) if precise else None,
          'note': getattr(r, 'note', None),
          'exhaustive': bool(getattr(r, 'exhaustive', 0)),
          'segment_note': getattr(r, 'segment_note', None),
          'annotated_at': getattr(r, 'annotated_at', None),
      })
    return {**info, 'rows': out}

  @app.get('/api/audio')
  def get_audio(request: fastapi.Request, recording_id: int, start_s: float, end_s: float,
                context_s: float = 0.0, boost: bool = False):
    clip = studio.clip(recording_id, start_s, end_s, context_s)
    samples = audio.boost(clip.samples) if boost else clip.samples
    return wav_response(request, audio.to_wav_bytes(samples, clip.sample_rate), {
        # Clip edges relative to the segment start (negative = before it).
        'X-Clip-Start': f'{clip.start_s - start_s:.4f}',
        'X-Clip-End': f'{clip.end_s - start_s:.4f}',
        'X-Sample-Rate': str(clip.sample_rate),
    })

  @app.get('/api/spectrogram')
  def get_spectrogram(recording_id: int, start_s: float, end_s: float,
                      context_s: float = 0.0, max_freq_hz: float | None = None,
                      width_px: int = 1000, height_px: int = 340):
    clip = studio.clip(recording_id, start_s, end_s, context_s)
    return spectrogram_response(clip, max_freq_hz, width_px, height_px)

  @app.post('/api/review')
  def save_review(body: ReviewIn):
    db = studio.require_db()
    review = reviews.SegmentReview(
        recording_id=body.recording_id,
        segment_offsets=(body.start_s, body.end_s),
        annotator=body.annotator,
        entries=review_entries(body, studio),
        exhaustive=body.exhaustive,
        note=body.note,
        context_s=min(max(body.context_s, 0.0), MAX_CONTEXT_S),
        query_label=body.query_label or None,
    )
    with studio.lock:
      seg_id = reviews.save_segment_review(db, review,
                                           allowed_labels=studio.labels.labels,
                                           display=studio.display)
    return {'segment_id': seg_id, 'rows_saved': len(review.entries)}

  server_agile.register(app, studio, UserError)
  server_embed.register(app, studio, UserError)

  # -- GUI --

  static_dir = importlib.resources.files('hoplite_studio') / 'static'
  app.mount('/static', staticfiles.StaticFiles(directory=str(static_dir)),
            name='static')

  @app.middleware('http')
  async def revalidate_gui(request: fastapi.Request, call_next):
    # The browser must check for a newer page/script on every load (a cheap
    # "not modified" reply if unchanged), so an update shows up without a
    # hard refresh.
    response = await call_next(request)
    if request.url.path == '/' or request.url.path.startswith('/static/'):
      response.headers['Cache-Control'] = 'no-cache'
    return response

  @app.get('/api/machine.js')
  def machine_js():
    # Loaded by index.html before app.js, so the id is known synchronously.
    return responses.Response(f'window.STUDIO_MACHINE = "{machine_id()}";\n',
                              media_type='text/javascript',
                              headers={'Cache-Control': 'no-cache'})

  @app.post('/api/fs/existing_databases')
  def existing_databases(body: PathsIn):
    """Which of these folders hold a Hoplite database on this computer."""
    out = []
    for p in body.paths[:50]:
      try:
        if (pathlib.Path(p).expanduser() / 'hoplite.sqlite').is_file():
          out.append(p)
      except (OSError, ValueError):
        pass
    return {'existing': out}

  @app.get('/')
  def index():
    return responses.FileResponse(str(static_dir / 'index.html'))

  return app
