"""Agile-modelling API routes: query clips, search, quick answers, training,
classifier review and whole-database inference."""

from __future__ import annotations

import collections
import datetime as dt
import pathlib
from typing import Any, Literal

import fastapi
from fastapi import responses
import pydantic
from perch_hoplite.db import datatypes

from hoplite_studio import agile
from hoplite_studio import audio
from hoplite_studio import inference
from hoplite_studio import jobs as jobs_lib
from hoplite_studio import queues
from hoplite_studio import training

LabelType = datatypes.LabelType
_TYPE = {'yes': LabelType.POSITIVE, 'no': LabelType.NEGATIVE,
         'unsure': LabelType.UNCERTAIN}
MAX_RESULTS = 500


class QueryIn(pydantic.BaseModel):
  kind: Literal['audio', 'segment', 'centroid']
  query_id: str | None = None      # audio
  start_s: float = 0.0             # audio / segment
  end_s: float | None = None       # segment
  recording_id: int | None = None  # segment
  label: str | None = None         # centroid


class SearchIn(pydantic.BaseModel):
  query: QueryIn
  target_label: str
  annotator: str = ''
  n: int = 50
  thorough: bool = False
  hide_labelled: bool = True
  # Target sampling: return segments whose similarity is closest to this
  # score (exact search over all segments) instead of the most similar.
  target_score: float | None = None


class QuickIn(pydantic.BaseModel):
  recording_id: int
  start_s: float
  end_s: float
  annotator: str
  label: str
  answer: Literal['yes', 'no', 'unsure']


class TrainIn(pydantic.BaseModel):
  labels: list[str]
  name: str = ''
  overwrite: bool = False  # replace an existing classifier with the same name
  min_call_overlap_s: float = 0.5
  use_exhaustive_negatives: bool = True
  num_steps: int = 128
  learning_rate: float = 1e-3


class ClassifierSearchIn(pydantic.BaseModel):
  classifier_id: str
  label: str
  mode: Literal['top', 'target', 'borderline'] = 'top'  # borderline = target 0
  target_logit: float = 0.0
  sample_size: int | None = None  # random subset of segments; None = all
  n: int = 50
  annotator: str = ''
  hide_labelled: bool = True


class DistributionIn(pydantic.BaseModel):
  query: QueryIn | None = None       # similarity scores for a search query
  classifier_id: str | None = None   # or classifier logits for a label
  label: str | None = None


class InferenceIn(pydantic.BaseModel):
  classifier_id: str
  threshold: float = 0.0
  labels: list[str] | None = None
  filename: str | None = None   # default: <classifier>_thr<threshold>_<date>.csv
  overwrite: bool = False       # replace an existing CSV with the same name


def register(app: fastapi.FastAPI, studio: Any, user_error: type[Exception]) -> None:
  """Adds /api/agile/* and /api/jobs/* routes."""

  def db_dir() -> pathlib.Path:
    studio.require_db()
    return studio.db_dir

  def check_label(label: str) -> None:
    if label not in studio.labels:
      raise user_error(f'"{label}" is not in the species list.')

  # -- example clip -----------------------------------------------------------

  def clip_info(qid: str) -> dict[str, Any]:
    path = studio.queries.path(qid)
    import soundfile as sf  # pylint: disable=g-import-not-at-top
    try:
      info = sf.info(str(path))
      duration, sr = info.duration, info.samplerate
    except RuntimeError:
      import librosa  # pylint: disable=g-import-not-at-top
      duration, sr = librosa.get_duration(path=str(path)), None
    return {'query_id': qid, 'duration_s': round(float(duration), 3), 'sample_rate': sr,
            'window_s': studio.window_s, 'name': path.name, 'path': str(path)}

  @app.post('/api/agile/query_file')
  def choose_query_file(body: dict[str, Any]):
    """Use an audio file on this computer as the example, where it is."""
    studio.require_db()
    try:
      return clip_info(studio.queries.add_path(body.get('path', '')))
    except (ValueError, FileNotFoundError) as e:
      raise user_error(str(e)) from e

  @app.post('/api/agile/query_audio')
  async def upload_query(request: fastapi.Request, filename: str):
    """Upload (for when Studio runs on another machine): temporary only."""
    studio.require_db()
    data = await request.body()
    try:
      return clip_info(studio.queries.add_upload(filename, data))
    except (ValueError, FileNotFoundError) as e:
      raise user_error(str(e)) from e

  def query_clip(qid: str, start_s: float, end_s: float) -> audio.Clip:
    try:
      path = studio.queries.path(qid)
    except (ValueError, FileNotFoundError) as e:
      raise user_error(str(e), 404) from e
    try:
      return audio.load_clip(path, start_s, end_s)
    except RuntimeError:
      # Formats libsndfile can't read (e.g. m4a): decode with librosa.
      import librosa  # pylint: disable=g-import-not-at-top
      y, sr = librosa.load(str(path), sr=None, mono=True, offset=max(0, start_s),
                           duration=end_s - max(0, start_s))
      return audio.Clip(y.astype('float32'), int(sr), max(0, start_s),
                        max(0, start_s) + len(y) / sr, end_s)

  # Browsers fetch <audio> in several Range requests: keep the last few
  # encoded clips so each piece doesn't re-read and re-encode the file.
  wav_cache: collections.OrderedDict = collections.OrderedDict()

  @app.get('/api/agile/query_audio/{qid}/audio')
  def query_audio(request: fastapi.Request, qid: str, start_s: float = 0.0,
                  end_s: float = 60.0, boost: bool = True):
    from hoplite_studio import server  # pylint: disable=g-import-not-at-top
    key = (qid, round(start_s, 3), round(end_s, 3), boost)
    if key not in wav_cache:
      clip = query_clip(qid, start_s, end_s)
      samples = audio.boost(clip.samples) if boost else clip.samples
      wav_cache[key] = (audio.to_wav_bytes(samples, clip.sample_rate), clip)
      while len(wav_cache) > 6:
        wav_cache.popitem(last=False)
    wav_cache.move_to_end(key)
    data, clip = wav_cache[key]
    return server.wav_response(request, data, {
        'X-Clip-Start': f'{clip.start_s:.4f}', 'X-Clip-End': f'{clip.end_s:.4f}',
        'X-Sample-Rate': str(clip.sample_rate)})

  @app.get('/api/agile/query_audio/{qid}/spectrogram')
  def query_spectrogram(qid: str, start_s: float = 0.0, end_s: float = 60.0,
                        max_freq_hz: float | None = None, width_px: int = 1000,
                        height_px: int = 300):
    from hoplite_studio import server  # pylint: disable=g-import-not-at-top
    clip = query_clip(qid, start_s, end_s)
    return server.spectrogram_response(clip, max_freq_hz, width_px, height_px)

  # -- search -----------------------------------------------------------------

  def query_embedding(q: QueryIn) -> tuple[Any, str]:
    db = studio.require_db()
    if q.kind == 'audio':
      if not q.query_id:
        raise user_error('Upload an example clip first.')
      try:
        path = studio.queries.path(q.query_id)
      except (ValueError, FileNotFoundError) as e:
        raise user_error(str(e)) from e
      model = studio.model.get(db, studio.lock)  # slow the first time
      try:
        emb = agile.embed_clip(model, path, q.start_s, studio.window_s)
      except ValueError as e:
        raise user_error(str(e)) from e
      return emb, f'example clip from {q.start_s:g} s ({studio.model.description})'
    if q.kind == 'segment':
      if q.recording_id is None or q.end_s is None:
        raise user_error('Choose a segment to search with.')
      with studio.lock:
        wid = agile.window_for_segment(db, q.recording_id, q.start_s, q.end_s)
        return db.get_embedding(wid), 'a segment from this database'
    if not q.label:
      raise user_error('Choose which label\'s examples to search with.')
    with studio.lock:
      try:
        emb, n = agile.centroid_query(db, q.label)
      except ValueError as e:
        raise user_error(str(e)) from e
    return emb, f'the average of {n} segment(s) labelled "{studio.display(q.label)}"'

  @app.post('/api/agile/search')
  def search(body: SearchIn):
    db = studio.require_db()
    check_label(body.target_label)
    emb, described = query_embedding(body.query)
    n = max(1, min(body.n, MAX_RESULTS))
    with studio.lock:
      exclude = (agile.labelled_segments(db, body.target_label, body.annotator)
                 if body.hide_labelled and body.annotator.strip() else None)
      if body.target_score is None:
        hits = agile.similarity_search(db, emb, n, body.thorough, exclude)
      else:
        # As the notebook's db.search(target_score=...): exact search over all
        # segments, the n closest to the target, shown most similar first.
        hits = agile.vector_search(db, emb, n, target=body.target_score, exclude=exclude,
                                   sort_by_score=True)
        described += f': the {len(hits)} segments with scores closest to {body.target_score:g}'
      results = agile.to_results(db, hits, body.target_label, body.annotator)
    return {'results': results, 'query': described,
            'hidden_already_labelled': len(exclude or ())}

  @app.post('/api/agile/score_distribution')
  def score_distribution(body: DistributionIn):
    """Histogram of scores over 2,048 random segments, plus the best score,
    so users can choose a target score that means something."""
    db = studio.require_db()
    if body.classifier_id:
      clf = load_clf(body.classifier_id)
      try:
        vec, bias = agile.classifier_vector(clf, body.label or '')
      except ValueError as e:
        raise user_error(str(e)) from e
      kind = 'logit'
    elif body.query is not None:
      vec, _ = query_embedding(body.query)
      bias, kind = 0.0, 'similarity'
    else:
      raise user_error('Nothing to score.')
    with studio.lock:
      dist = agile.score_distribution(db, vec, bias)
      top = agile.vector_search(db, vec, 1, bias=bias)
    dist['top'] = round(top[0][1], 3) if top else None
    dist['kind'] = kind
    return dist

  @app.post('/api/agile/statuses')
  def statuses(body: dict[str, Any]):
    """Refresh ✓/✗ marks for a list of results after labelling."""
    db = studio.require_db()
    segs = [queues.Segment(int(s['recording_id']), float(s['start_s']), float(s['end_s']))
            for s in body.get('segments', [])]
    with studio.lock:
      return agile.answers_for(db, segs, body.get('label'), body.get('annotator'))

  @app.post('/api/review/quick')
  def quick(body: QuickIn):
    db = studio.require_db()
    with studio.lock:
      agile.set_target_answer(db, body.recording_id, (body.start_s, body.end_s),
                              body.annotator, body.label, _TYPE[body.answer],
                              allowed_labels=studio.labels.labels,
                              display=studio.display, query_label=body.label)
    return {'ok': True}

  # -- training ---------------------------------------------------------------

  def rules(min_call_overlap_s: float, use_exhaustive: bool) -> training.LabelRules:
    return training.LabelRules(min_call_overlap_s=max(0.05, min(min_call_overlap_s, 5.0)),
                               use_exhaustive_negatives=use_exhaustive)

  @app.get('/api/agile/label_summary')
  def label_summary(min_call_overlap_s: float = 0.5, use_exhaustive: bool = True):
    db = studio.require_db()
    with studio.lock:
      counts = training.summarize_labels(db, rules(min_call_overlap_s, use_exhaustive))
    return [{'label': l, 'display_name': studio.display(l), **c.to_json()}
            for l, c in sorted(counts.items(), key=lambda kv: studio.display(kv[0]))]

  @app.post('/api/agile/train')
  def train(body: TrainIn):
    db = studio.require_db()
    if not body.labels:
      raise user_error('Tick at least one label to train.')
    for l in body.labels:
      check_label(l)
    settings = training.TrainSettings(
        labels=list(body.labels), rules=rules(body.min_call_overlap_s,
                                              body.use_exhaustive_negatives),
        num_steps=max(16, min(body.num_steps, 5000)),
        learning_rate=max(1e-5, min(body.learning_rate, 0.1)))
    name = body.name.strip() or '_'.join(body.labels)[:60]
    cid = training.classifier_id(name)
    if (db_dir() / training.CLASSIFIER_DIR / f'{cid}.pt').exists() and not body.overwrite:
      # Checked BEFORE training so nobody waits for a run that can't be saved.
      raise user_error(f'A classifier named "{cid}" already exists. Choose another name, '
                       'or confirm that you want to replace it.', 409)
    with studio.lock:
      try:
        clf, report = training.train(db, settings)
      except ValueError as e:
        raise user_error(str(e)) from e
    report['display_names'] = {l: studio.display(l) for l in body.labels}
    cid = training.save_classifier(db_dir(), name, clf, report, overwrite=body.overwrite)
    return {'id': cid, 'name': name, **report}

  @app.get('/api/agile/classifiers')
  def classifiers():
    return training.list_classifiers(db_dir())

  def load_clf(cid: str):
    try:
      return training.load_classifier(db_dir(), cid)
    except (ValueError, FileNotFoundError) as e:
      raise user_error(str(e), 404) from e

  @app.post('/api/agile/classifier_search')
  def classifier_search(body: ClassifierSearchIn):
    db = studio.require_db()
    clf = load_clf(body.classifier_id)
    n = max(1, min(body.n, MAX_RESULTS))
    with studio.lock:
      exclude = (agile.labelled_segments(db, body.label, body.annotator)
                 if body.hide_labelled and body.annotator.strip() else None)
      target = 0.0 if body.mode == 'borderline' else body.target_logit
      sample = body.sample_size if body.sample_size and body.sample_size > 0 else None
      try:
        hits = agile.classifier_search(db, clf, body.label, n, body.mode, exclude,
                                       sample_size=sample, target=target)
      except ValueError as e:
        raise user_error(str(e)) from e
      results = agile.to_results(db, hits, body.label, body.annotator)
    if body.mode == 'top':
      what = 'highest-scoring'
    elif target == 0:
      what = 'borderline (logit near 0: the classifier is least sure about these)'
    else:
      what = f'logit near {target:g}'
    desc = f'{what} segments for "{studio.display(body.label)}"'
    if sample:
      desc += f' (searched a random {sample:,} segments)'
    return {'results': results, 'query': desc,
            'hidden_already_labelled': len(exclude or ())}

  # -- whole-database inference -----------------------------------------------

  @app.get('/api/agile/inference_default_name')
  def inference_default_name(classifier_id: str, threshold: float = 0.0):
    return {'filename': inference.default_filename(classifier_id, threshold)}

  @app.get('/api/agile/inference_runs')
  def inference_runs():
    return inference.list_runs(db_dir())

  @app.post('/api/agile/inference')
  def run_inference(body: InferenceIn):
    db = studio.require_db()
    clf = load_clf(body.classifier_id)
    try:
      out = inference.output_path(
          db_dir(), body.filename or inference.default_filename(body.classifier_id, body.threshold))
    except ValueError as e:
      raise user_error(str(e)) from e
    busy = any(j.kind == 'inference' and j.status == 'running' and j.result_hint == str(out)
               for j in studio.jobs.list())
    if busy:
      raise user_error(f'"{out.name}" is being written by a run that is still going.')
    if out.exists() and not body.overwrite:
      raise user_error(f'A CSV named "{out.name}" already exists. Choose another name, '
                       'or confirm that you want to replace it.', 409)

    def work(job: jobs_lib.Job):
      def progress(frac, msg):
        job.progress, job.message = frac, msg
      try:
        res = inference.run_inference_csv(
            db, clf, out, body.threshold, body.labels, studio.display, progress,
            lock=studio.lock, should_stop=lambda: job.cancel_requested)
      except InterruptedError as e:
        raise jobs_lib.JobCancelled() from e
      res['filename'] = out.name
      res['classifier_id'] = body.classifier_id
      res['created_at'] = dt.datetime.now().isoformat(timespec='seconds')
      res['display_names'] = {l: studio.display(l) for l in res['detections']}
      inference.write_summary(out, res)
      return res

    job = studio.jobs.start('inference', f'Run {body.classifier_id} on all audio → {out.name}',
                            work, result_hint=str(out))
    return job.to_json()

  @app.get('/api/agile/inference_file/{name}')
  def inference_file(name: str):
    folder = (db_dir() / inference.INFERENCE_DIR).resolve()
    path = (folder / name).resolve()
    if path.parent != folder or path.suffix != '.csv' or not path.exists():
      raise user_error('File not found.', 404)
    return responses.FileResponse(str(path), media_type='text/csv', filename=name)

  @app.get('/api/jobs/{job_id}')
  def get_job(job_id: str):
    job = studio.jobs.get(job_id)
    if job is None:
      raise user_error('Unknown job (the server may have restarted).', 404)
    return job.to_json()

  @app.post('/api/jobs/{job_id}/cancel')
  def cancel_job(job_id: str):
    job = studio.jobs.get(job_id)
    if job is None:
      raise user_error('Unknown job.', 404)
    job.cancel_requested = True
    return job.to_json()
