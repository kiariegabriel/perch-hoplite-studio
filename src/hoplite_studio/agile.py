"""Agile modelling: queries, similarity search and classifier-driven search.

Query sources:
  * an uploaded audio clip (embedded with the DB's model, e.g. Perch v2),
  * a segment already in the DB (its stored embedding; no model needed),
  * the average embedding of all windows already labelled "yes" for a label.
"""

from __future__ import annotations

import pathlib
import re
import tempfile
import threading
import uuid
from typing import Any, Sequence

import numpy as np
from ml_collections import config_dict
from perch_hoplite.db import brutalism
from perch_hoplite.db import datatypes
from perch_hoplite.db import score_functions

from hoplite_studio import queues
from hoplite_studio import reviews
from hoplite_studio import schema
from hoplite_studio import training

LabelType = datatypes.LabelType
AUDIO_SUFFIXES = {'.wav', '.flac', '.mp3', '.ogg', '.m4a', '.aac', '.aiff', '.aif'}
_ANSWER = {LabelType.POSITIVE: 'yes', LabelType.NEGATIVE: 'no',
           LabelType.UNCERTAIN: 'unsure'}


# ------------------------------------------------------------ query audio --


class QueryClips:
  """Example ("seed") clips for searches.

  * Files chosen on this computer are used where they are -- nothing is
    copied (users keep their seed examples organised in their own folders).
  * Uploads (needed only when Studio runs on another machine, e.g. a VM,
    which cannot see the user's files) go to a temporary folder that is
    deleted when Studio stops -- never into the database folder.
  """

  def __init__(self):
    self._paths: dict[str, pathlib.Path] = {}
    self._tmp = tempfile.TemporaryDirectory(prefix='hoplite_studio_uploads_')

  def add_path(self, path: str | pathlib.Path) -> str:
    p = pathlib.Path(str(path).strip()).expanduser()
    if not p.is_file():
      raise ValueError(f'File not found: {p}')
    if p.suffix.lower() not in AUDIO_SUFFIXES:
      raise ValueError(f'"{p.name}" is not a supported audio file '
                       f'({", ".join(sorted(AUDIO_SUFFIXES))}).')
    for qid, known in self._paths.items():   # same file -> same id
      if known == p.resolve():
        return qid
    qid = uuid.uuid4().hex[:12]
    self._paths[qid] = p.resolve()
    return qid

  def add_upload(self, filename: str, data: bytes) -> str:
    suffix = pathlib.Path(filename).suffix.lower()
    if suffix not in AUDIO_SUFFIXES:
      raise ValueError(f'"{filename}" is not a supported audio file '
                       f'({", ".join(sorted(AUDIO_SUFFIXES))}).')
    if not data:
      raise ValueError('The uploaded file is empty.')
    stem = re.sub(r'[^A-Za-z0-9_-]+', '_', pathlib.Path(filename).stem)[:60] or 'query'
    dest = pathlib.Path(self._tmp.name) / f'{uuid.uuid4().hex[:8]}_{stem}{suffix}'
    dest.write_bytes(data)
    return self.add_path(dest)

  def path(self, qid: str) -> pathlib.Path:
    if not re.fullmatch(r'[0-9a-f]{12}', qid or ''):
      raise ValueError('Bad query id.')
    p = self._paths.get(qid)
    if p is None or not p.exists():
      raise FileNotFoundError('The example clip is no longer available; choose it again.')
    return p


class ModelHolder:
  """Loads the DB's embedding model once, on first use (it takes a while)."""

  def __init__(self):
    self._model = None
    self._lock = threading.Lock()
    self.description = ''

  def get(self, db: Any, db_lock: Any = None):
    """db_lock guards the (shared-cursor) DB while reading the model config;
    the slow model loading itself happens outside it."""
    with self._lock:
      if self._model is None:
        if db_lock is not None:
          with db_lock:
            cfg = db.get_metadata('model_config')
        else:
          cfg = db.get_metadata('model_config')
        self._model, self.description = load_embedding_model(cfg)
      return self._model

  def set(self, model: Any, description: str = 'injected') -> None:
    self._model, self.description = model, description


def load_embedding_model(cfg: Any):
  """The model that made the DB's embeddings (from its model_config metadata);
  Perch v2 GPU build -> CPU build if this computer has no GPU."""
  from perch_hoplite.zoo import model_configs  # pylint: disable=g-import-not-at-top

  tfhub = str(cfg.model_config.get('tfhub_path', '') or '')
  if tfhub.endswith('/perch_v2') and not model_configs.has_gpu_tf():
    from hoplite_studio import models  # pylint: disable=g-import-not-at-top
    preset = model_configs.get_preset_model_config('perch_v2_cpu')
    return (models.fix_silent_windows(preset.load_model()),
            'Perch v2 (CPU build; this computer has no GPU)')
  from hoplite_studio import models  # pylint: disable=g-import-not-at-top

  model = models.fix_silent_windows(
      models.get_model_class(cfg.model_key).from_config(cfg.model_config))
  if cfg.model_key == models.BIRDNET_V3:
    if model.gpu_note:
      return model, f'BirdNET 3.0 (CPU: {model.gpu_note})'
    return model, f'BirdNET 3.0 ({model.device})'
  return model, f'{cfg.model_key} {tfhub.rsplit("/", 1)[-1]}'.strip()


def embed_clip(model: Any, path: str | pathlib.Path, start_s: float,
               window_s: float) -> np.ndarray:
  """Embeds window_s seconds of a file starting at start_s (padded if short)."""
  import librosa  # pylint: disable=g-import-not-at-top

  sr = int(model.sample_rate)
  audio, _ = librosa.load(str(path), sr=sr, mono=True, offset=max(0.0, start_s),
                          duration=window_s)
  want = int(round(window_s * sr))
  if len(audio) < want // 4:
    raise ValueError('The chosen start time is past the end of the clip.')
  if len(audio) < want:
    audio = np.pad(audio, (0, want - len(audio)))
  out = model.embed(audio[:want].astype(np.float32))
  return np.asarray(out.embeddings[0, 0], np.float32)


# ---------------------------------------------------------------- windows --


def window_for_segment(db: Any, recording_id: int, start_s: float,
                       end_s: float) -> int:
  """The embedding window with these exact offsets (or the best-covering one)."""
  wins = db.get_all_windows(
      recordings_filter=config_dict.create(eq={'id': recording_id}))
  best, best_ov = None, 0.0
  for w in wins:
    ov = min(w.offsets[1], end_s) - max(w.offsets[0], start_s)
    if ov > best_ov:
      best, best_ov = w.id, ov
  if best is None:
    raise ValueError('No embedding found for that segment.')
  return int(best)


def centroid_query(db: Any, label: str) -> tuple[np.ndarray, int]:
  """Mean embedding of the windows labelled 'yes' for label (Studio rules)."""
  wl = training.build_window_labels(db, [label])
  ids = [w for w in wl.window_ids if wl.get(w)[0][0] >= 0.5]
  if not ids:
    raise ValueError(f'No windows are labelled "yes" for this label yet.')
  embs = np.asarray(db.get_embeddings_batch(np.array(ids)), np.float32)
  return embs.mean(axis=0), len(ids)


# ----------------------------------------------------------------- search --


def to_results(db: Any, hits: Sequence[tuple[int, float]], label: str | None,
                annotator: str | None) -> list[dict[str, Any]]:
  segs = []
  for wid, score in hits:
    w = db.get_window(int(wid))
    segs.append((queues.Segment(w.recording_id, float(w.offsets[0]),
                                float(w.offsets[1])), int(wid), float(score)))
  described = queues.describe(db, [s for s, _, _ in segs])
  statuses = answers_for(db, [s for s, _, _ in segs], label, annotator)
  out = []
  for (seg, wid, score), d, st in zip(segs, described, statuses):
    out.append({**d, 'window_id': wid, 'score': round(score, 4), **st})
  return out


def answers_for(db: Any, segs: Sequence[queues.Segment], label: str | None,
                annotator: str | None) -> list[dict[str, Any]]:
  """For each segment: this annotator's answer for label, and whether anyone
  has reviewed it (so results can show ✓/✗/? and 'reviewed by others')."""
  out = [{'answer': None, 'detailed': False, 'reviewed_by_others': False} for _ in segs]
  if not segs:
    return out
  me = (annotator or '').strip().lower()
  by_rec: dict[int, list[Any]] = {}
  for rec in {s.recording_id for s in segs}:
    by_rec[rec] = db.get_all_annotations(
        filter=config_dict.create(eq={'recording_id': rec}))
  for i, s in enumerate(segs):
    for a in by_rec[s.recording_id]:
      seg = getattr(a, 'segment_offsets', None) or a.offsets
      if abs(seg[0] - s.start_s) > 1e-6 or abs(seg[1] - s.end_s) > 1e-6:
        continue
      if a.provenance.strip().lower() != me:
        out[i]['reviewed_by_others'] = True
        continue
      if a.label == label:
        out[i]['answer'] = _ANSWER[LabelType(a.label_type)]
      if a.label != label or getattr(a, 'extent', None) == schema.EXTENT_CALL:
        out[i]['detailed'] = True
  return out


def similarity_search(db: Any, query: np.ndarray, n: int, thorough: bool = False,
                      exclude: set[tuple] | None = None) -> list[tuple[int, float]]:
  """Top-n windows by dot-product similarity, skipping excluded segments."""
  want = n + (len(exclude) if exclude else 0)
  k = min(max(want * 2, n), 5000)
  res = db.search(query, search_list_size=k, approximate=not thorough)
  hits = sorted(((r.window_id, r.sort_score) for r in res.search_results),
                key=lambda h: -h[1])
  return _filter_excluded(db, hits, exclude, n)


def vector_search(db: Any, vector: np.ndarray, n: int, bias: float = 0.0,
                  target: float | None = None, exclude: set[tuple] | None = None,
                  sample_size: int | None = None,
                  sort_by_score: bool = False) -> list[tuple[int, float]]:
  """Exact (brute-force) search scoring every window as vector·embedding + bias.

  target=None: the n highest scores.
  target=t:    the n windows whose score is CLOSEST to t ("target sampling"
               for a query, "margin sampling" for a classifier with t≈0).
               Returned scores are the real scores, not the distance to t.
  sample_size: only consider this many randomly chosen windows (as the
               notebook's sample_size): a NEW random subset each call, like
               the notebook (no fixed seed); None = all windows.
  sort_by_score: with a target, re-sort the selected windows by their real
               score, highest first -- what Hoplite's db.search does for
               target sampling (brutalism.rerank). Margin sampling in the
               notebook keeps closest-to-target order (the default here).
  """
  score_fn = score_functions.get_score_fn('dot', bias=float(bias), target_score=target)
  k = min(n + (len(exclude) if exclude else 0) * 2, 5000)
  # Single-threaded on purpose: threaded_brute_search opens one DB copy per
  # worker thread, and each copy loads the whole vector index into RAM.
  res = brutalism.brute_search(db, np.asarray(vector, np.float32), k,
                               score_fn=score_fn, sample_size=sample_size)
  hits = sorted(((int(r.window_id), float(r.sort_score)) for r in res.search_results),
                key=lambda h: -h[1])
  if target is not None and hits:
    # sort_score is -|score - target|; report the actual score instead.
    embs = np.asarray(db.get_embeddings_batch(np.array([h[0] for h in hits])), np.float32)
    scores = embs @ np.asarray(vector, np.float32) + float(bias)
    hits = [(h[0], float(sc)) for h, sc in zip(hits, scores)]
    if sort_by_score:
      # Keep the n closest (after hiding excluded ones), then order them.
      return sorted(_filter_excluded(db, hits, exclude, n), key=lambda h: -h[1])
  return _filter_excluded(db, hits, exclude, n)


def classifier_vector(clf: Any, label: str) -> tuple[np.ndarray, float]:
  classes = list(clf.classes)
  if label not in classes:
    raise ValueError(f'This classifier was not trained on "{label}".')
  i = classes.index(label)
  return np.asarray(clf.beta[:, i], np.float32), float(clf.beta_bias[i])


def classifier_search(db: Any, clf: Any, label: str, n: int,
                      mode: str = 'top', exclude: set[tuple] | None = None,
                      sample_size: int | None = None,
                      target: float = 0.0) -> list[tuple[int, float]]:
  """Highest classifier scores ('top'), or the windows whose logit is closest
  to `target` ('target'/'borderline'; logit 0 = probability 0.5 = the
  classifier is least sure, the most useful segments to label next)."""
  vec, bias = classifier_vector(clf, label)
  return vector_search(db, vec, n, bias=bias,
                       target=None if mode == 'top' else float(target),
                       exclude=exclude, sample_size=sample_size)


def score_distribution(db: Any, vector: np.ndarray, bias: float = 0.0,
                       sample: int = 2048, bins: int = 40) -> dict[str, Any]:
  """Scores of a random sample of windows, for choosing a target score
  (what the notebook plots as a histogram)."""
  fn = score_functions.get_score_fn('dot', bias=float(bias))
  scores = np.asarray(brutalism.get_random_embedding_scores(
      db, np.asarray(vector, np.float32), score_fn=fn, sample_size=sample,
      rng_seed=42), np.float64)
  counts, edges = np.histogram(scores, bins=bins)
  pct = {str(p): round(float(np.percentile(scores, p)), 3) for p in (5, 25, 50, 75, 95, 99)}
  return {'counts': counts.tolist(), 'edges': [round(float(e), 4) for e in edges],
          'min': round(float(scores.min()), 3), 'max': round(float(scores.max()), 3),
          'percentiles': pct, 'n': int(scores.size)}


def _filter_excluded(db, hits, exclude, n):
  if not exclude:
    return hits[:n]
  out = []
  for wid, score in hits:
    w = db.get_window(int(wid))
    key = (w.recording_id, round(float(w.offsets[0]), 3), round(float(w.offsets[1]), 3))
    if key not in exclude:
      out.append((wid, score))
    if len(out) >= n:
      break
  return out


def labelled_segments(db: Any, label: str, annotator: str) -> set[tuple]:
  """Segments this annotator already answered for label (to hide them)."""
  me = annotator.strip().lower()
  out = set()
  for a in db.get_all_annotations(filter=config_dict.create(eq={'label': label})):
    if a.provenance.strip().lower() == me:
      seg = getattr(a, 'segment_offsets', None) or a.offsets
      out.add((a.recording_id, round(float(seg[0]), 3), round(float(seg[1]), 3)))
  return out


# ------------------------------------------------------------ quick answer --


def set_target_answer(db: Any, recording_id: int, segment: tuple[float, float],
                      annotator: str, label: str, label_type: LabelType,
                      allowed_labels: set[str] | None = None,
                      display=None, query_label: str | None = None) -> str:
  """Grid-view Yes/No/Unsure: changes ONLY the answer for `label`, keeping this
  annotator's call times for it (if still a yes/unsure), other species,
  notes and the exhaustive flag for the segment."""
  seg = [float(segment[0]), float(segment[1])]
  me = annotator.strip()
  rows = [r for r in reviews.load_segment_rows(db, recording_id, seg)
          if r.provenance == me]
  entries, exhaustive, seg_note = [], False, None
  keep_target_calls = []
  for r in rows:
    exhaustive = exhaustive or bool(getattr(r, 'exhaustive', 0))
    seg_note = seg_note or getattr(r, 'segment_note', None)
    precise = getattr(r, 'extent', None) == schema.EXTENT_CALL
    start = r.offsets[0] - seg[0] if precise else None
    end = r.offsets[1] - seg[0] if precise else None
    if r.label == label:
      if precise:
        keep_target_calls.append((start, end))
      continue
    entries.append(reviews.SoundEntry(r.label, LabelType(r.label_type), start, end,
                                      getattr(r, 'note', None)))
  if label_type != LabelType.NEGATIVE and keep_target_calls:
    entries += [reviews.SoundEntry(label, label_type, s, e) for s, e in keep_target_calls]
  else:
    entries.append(reviews.SoundEntry(label, label_type))
  return reviews.save_segment_review(
      db, reviews.SegmentReview(recording_id, (seg[0], seg[1]), me, entries,
                                exhaustive=exhaustive, note=seg_note,
                                context_s=2.0, query_label=query_label),
      allowed_labels=allowed_labels, display=display)
