"""Turning annotations into per-window training labels, and training classifiers.

Perch scores fixed embedding windows (e.g. 5 s, hop 5 s). Annotations are
either whole-segment answers or calls with exact times, so we must decide
which windows each annotation speaks for. Rules (all thresholds adjustable):

  * Call with exact times (extent='call'), POSITIVE: a window is positive if
    it contains at least min(min_call_overlap_s, half the call) of the call.
    A 0.3 s pulse fully inside a window counts; a call that only touches a
    window's edge (or clips it by 0.1 s) does not. This replaces Hoplite's
    `Window.intersects`, which counts windows that merely touch end-to-end,
    so a label on 85-90 s also lands on 80-85 s and 90-95 s.
  * Whole-segment answer (extent='segment', and all notebook labels), any of
    POSITIVE / NEGATIVE: applies to windows covering at least
    min_segment_coverage of the segment (with hop = window this is exactly
    the reviewed window).
  * UNCERTAIN answers are never used as training labels.
  * Exhaustive reviews ("I've labelled everything I can hear"): every target
    label that the annotator did NOT mention anywhere in that segment becomes
    a NEGATIVE for the segment's window(s).

Several annotators' answers are averaged (as Hoplite does): a window with one
yes and one no gets 0.5. A label with no answer for a window is masked out
(unknown), never assumed negative.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as dt
import json
import pathlib
import re
import warnings
from typing import Any, Iterable, Sequence

import numpy as np
from ml_collections import config_dict
from perch_hoplite.agile import classifier as hoplite_classifier
from perch_hoplite.agile import classifier_data
from perch_hoplite.db import datatypes

from hoplite_studio import schema

LabelType = datatypes.LabelType
CLASSIFIER_DIR = 'studio_classifiers'


@dataclasses.dataclass
class LabelRules:
  min_call_overlap_s: float = 0.5
  min_segment_coverage: float = 0.9
  use_exhaustive_negatives: bool = True


@dataclasses.dataclass
class LabelCounts:
  positive: int = 0          # windows with a yes
  negative: int = 0          # windows with an explicit no
  exhaustive_negative: int = 0  # windows that are "no" via exhaustive reviews
  recordings_with_positive: int = 0

  def to_json(self) -> dict[str, int]:
    return dataclasses.asdict(self)


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
  return max(0.0, min(a1, b1) - max(a0, b0))


class WindowLabels:
  """Per-window multihot targets + masks for a set of labels."""

  def __init__(self, labels: Sequence[str]):
    self.labels = tuple(labels)
    self.index = {l: i for i, l in enumerate(self.labels)}
    self._pos: dict[int, np.ndarray] = {}
    self._neg: dict[int, np.ndarray] = {}
    self._exh: dict[int, np.ndarray] = {}  # negatives that came from exhaustive
    self.window_recording: dict[int, int] = {}

  def _row(self, store, wid):
    if wid not in store:
      store[wid] = np.zeros(len(self.labels), np.float32)
    return store[wid]

  def add(self, wid: int, rec: int, label: str, positive: bool,
          exhaustive: bool = False) -> None:
    i = self.index.get(label)
    if i is None:
      return
    self.window_recording[wid] = rec
    if positive:
      self._row(self._pos, wid)[i] += 1
    else:
      self._row(self._neg, wid)[i] += 1
      if exhaustive:
        self._row(self._exh, wid)[i] += 1

  @property
  def window_ids(self) -> np.ndarray:
    return np.array(sorted(self.window_recording), dtype=np.int64)

  def get(self, wid: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(self.labels)
    pos = self._pos.get(wid, np.zeros(n, np.float32))
    neg = self._neg.get(wid, np.zeros(n, np.float32))
    count = pos + neg
    return pos / np.maximum(count, 1.0), count > 0

  def counts(self) -> dict[str, LabelCounts]:
    out = {l: LabelCounts() for l in self.labels}
    pos_recs = collections.defaultdict(set)
    for wid in self.window_recording:
      multihot, mask = self.get(wid)
      exh = self._exh.get(wid)
      for l, i in self.index.items():
        if not mask[i]:
          continue
        if multihot[i] >= 0.5:
          out[l].positive += 1
          pos_recs[l].add(self.window_recording[wid])
        elif exh is not None and exh[i] > 0:
          out[l].exhaustive_negative += 1
        else:
          out[l].negative += 1
    for l in self.labels:
      out[l].recordings_with_positive = len(pos_recs[l])
    return out


def build_window_labels(
    db: Any,
    labels: Sequence[str] | None = None,
    rules: LabelRules | None = None,
) -> WindowLabels:
  """Applies the rules above to every annotation in the DB."""
  rules = rules or LabelRules()
  if labels is None:
    labels = sorted(db.get_all_labels())
  wl = WindowLabels(labels)
  target = set(labels)
  anns = db.get_all_annotations()
  by_rec = collections.defaultdict(list)
  for a in anns:
    by_rec[a.recording_id].append(a)
  if not by_rec:
    return wl

  windows = db.get_all_windows(
      recordings_filter=config_dict.create(isin={'id': list(by_rec)}))
  win_by_rec = collections.defaultdict(list)
  for w in windows:
    win_by_rec[w.recording_id].append((w.id, float(w.offsets[0]), float(w.offsets[1])))

  for rec, rec_anns in by_rec.items():
    rec_windows = win_by_rec.get(rec, [])

    def covering(s0: float, s1: float):
      seg_len = max(s1 - s0, 1e-9)
      for wid, w0, w1 in rec_windows:
        # The segment must cover most of the window AND the window most of the
        # segment, so a whole-segment answer never spills onto neighbours.
        ov = _overlap(w0, w1, s0, s1)
        if ov >= rules.min_segment_coverage * min(w1 - w0, seg_len):
          yield wid

    # Exhaustive reviews: group rows by (segment, annotator).
    groups = collections.defaultdict(list)
    for a in rec_anns:
      if a.label not in target and not getattr(a, 'exhaustive', 0):
        continue
      lt = LabelType(a.label_type)
      extent = getattr(a, 'extent', None) or schema.EXTENT_SEGMENT
      a0, a1 = float(a.offsets[0]), float(a.offsets[1])
      if a.label in target and lt != LabelType.UNCERTAIN:
        if extent == schema.EXTENT_CALL and lt == LabelType.POSITIVE:
          need = min(rules.min_call_overlap_s, 0.5 * (a1 - a0))
          for wid, w0, w1 in rec_windows:
            if _overlap(w0, w1, a0, a1) >= need - 1e-9:
              wl.add(wid, rec, a.label, positive=True)
        else:
          for wid in covering(a0, a1):
            wl.add(wid, rec, a.label, positive=lt == LabelType.POSITIVE)
      if getattr(a, 'exhaustive', 0):
        seg = getattr(a, 'segment_offsets', None) or a.offsets
        groups[(float(seg[0]), float(seg[1]), a.provenance)].append(a.label)

    if rules.use_exhaustive_negatives:
      for (s0, s1, _), mentioned in groups.items():
        absent = target - set(mentioned)
        for wid in covering(s0, s1):
          for label in absent:
            wl.add(wid, rec, label, positive=False, exhaustive=True)
  return wl


# --------------------------------------------------------------- training --


@dataclasses.dataclass
class StudioDataManager(classifier_data.AgileDataManager):
  """Hoplite's AgileDataManager with Studio labelling rules and a split that
  holds out whole recordings for evaluation."""

  window_labels: WindowLabels | None = None

  def get_target_labels(self) -> tuple[str, ...]:
    return self.window_labels.labels

  def get_multihot_labels(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
    return self.window_labels.get(int(idx))

  def get_train_test_split(self) -> tuple[np.ndarray, np.ndarray]:
    return split_by_recording(self.window_labels, 1.0 - self.train_ratio, self.rng)

  def batched_example_iterator(  # pyrefly: ignore[bad-override]
      self,
      labeled_ids: np.ndarray,
      repeat: bool = False,
      add_weak_negatives: bool = False,
  ):
    """Like Hoplite's, but weak negatives come only from windows that NOBODY
    labelled. Hoplite draws them from "all windows minus the training ids",
    which puts the evaluation windows -- with their true labels and full
    weight -- into training, so evaluation scores come out too optimistic."""
    examples = classifier_data.batched(
        self.labeled_example_iterator(labeled_ids, repeat=repeat), self.batch_size)
    if not add_weak_negatives:
      for batch in examples:
        yield classifier_data.LabeledExample.create_batched(batch)
      return
    weak_ids = np.setdiff1d(np.asarray(self.db.match_window_ids()),
                            self.window_labels.window_ids)
    if len(weak_ids) == 0:  # everything is labelled: no weak negatives needed
      for batch in examples:
        yield classifier_data.LabeledExample.create_batched(batch)
      return
    weak = classifier_data.batched(
        self.labeled_example_iterator(weak_ids, repeat=True),
        self.weak_negatives_batch_size)
    for batch, weak_batch in zip(examples, weak):
      yield classifier_data.LabeledExample.create_batched(batch).join_batches(
          classifier_data.LabeledExample.create_batched(weak_batch))


def split_by_recording(wl: WindowLabels, eval_ratio: float,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  """Puts whole recordings into the eval set.

  For each label (rarest first), add random recordings until ~eval_ratio of
  its "yes" windows AND ~eval_ratio of its "no" windows are in eval, but
  always keep at least one recording with that answer for training. Labels
  whose yes (or no) answers all come from one recording get none in eval.
  """
  ids = wl.window_ids
  by_answer = {True: collections.defaultdict(collections.Counter),   # label -> rec -> n
               False: collections.defaultdict(collections.Counter)}
  for wid in ids:
    multihot, mask = wl.get(wid)
    rec = wl.window_recording[wid]
    for l, i in wl.index.items():
      if mask[i]:
        by_answer[bool(multihot[i] >= 0.5)][l][rec] += 1
  eval_recs: set[int] = set()

  def fill(per_rec: collections.Counter) -> None:
    recs = sorted(per_rec)
    if len(recs) < 2:
      return
    total = sum(per_rec.values())
    rng.shuffle(recs)
    have = sum(per_rec[r] for r in recs if r in eval_recs)
    in_eval = sum(1 for r in recs if r in eval_recs)
    for r in recs:
      if have >= max(1, eval_ratio * total) or in_eval >= len(recs) - 1:
        break
      if r not in eval_recs:
        eval_recs.add(r)
        in_eval += 1
        have += per_rec[r]

  order = sorted(wl.labels, key=lambda l: sum(by_answer[True][l].values()))
  for positive in (True, False):  # yes first (usually scarcer), then no
    for l in order:
      fill(by_answer[positive][l])
  is_eval = np.array([wl.window_recording[w] in eval_recs for w in ids], bool)
  return ids[~is_eval], ids[is_eval]


def _roc_auc(scores: np.ndarray, y: np.ndarray) -> float | None:
  """ROC-AUC via the Mann-Whitney U statistic (ties get average ranks)."""
  pos_n, neg_n = int((y == 1).sum()), int((y == 0).sum())
  if not pos_n or not neg_n:
    return None
  order = np.argsort(scores, kind='mergesort')
  sorted_scores = scores[order]
  ranks = np.empty(len(scores))
  i = 0
  while i < len(sorted_scores):
    j = i
    while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
      j += 1
    ranks[order[i:j + 1]] = (i + j) / 2 + 1
    i = j + 1
  u = ranks[y == 1].sum() - pos_n * (pos_n + 1) / 2
  return float(u / (pos_n * neg_n))


def _average_precision(scores: np.ndarray, y: np.ndarray) -> float | None:
  if not (y == 1).any():
    return None
  order = np.argsort(-scores, kind='mergesort')
  y = y[order]
  hits = np.cumsum(y)
  precision = hits / np.arange(1, len(y) + 1)
  return float((precision * y).sum() / y.sum())


def evaluate(clf: hoplite_classifier.LinearClassifier, db: Any,
             wl: WindowLabels, eval_ids: np.ndarray) -> dict[str, dict[str, Any]]:
  """Per-label metrics, using only windows that HAVE an answer for the label."""
  out = {}
  if len(eval_ids) == 0:
    return {l: {'n_pos': 0, 'n_neg': 0} for l in wl.labels}
  embs = db.get_embeddings_batch(eval_ids)
  logits = clf(np.asarray(embs, np.float32))
  for l, i in wl.index.items():
    ys, ss = [], []
    for k, wid in enumerate(eval_ids):
      multihot, mask = wl.get(wid)
      if mask[i]:
        ys.append(1 if multihot[i] >= 0.5 else 0)
        ss.append(logits[k, i])
    y, s = np.array(ys), np.array(ss)
    m: dict[str, Any] = {'n_pos': int((y == 1).sum()), 'n_neg': int((y == 0).sum())}
    if len(y):
      pred = s > 0
      tp = int((pred & (y == 1)).sum())
      m['precision'] = tp / int(pred.sum()) if pred.any() else None
      m['recall'] = tp / m['n_pos'] if m['n_pos'] else None
      m['roc_auc'] = _roc_auc(s, y)
      m['average_precision'] = _average_precision(s, y)
    out[l] = m
  return out


@dataclasses.dataclass
class TrainSettings:
  labels: list[str]
  rules: LabelRules = dataclasses.field(default_factory=LabelRules)
  learning_rate: float = 1e-3
  weak_neg_weight: float = 0.05
  num_steps: int = 128
  train_ratio: float = 0.8
  batch_size: int = 128
  weak_negatives_batch_size: int = 128
  seed: int = 5


def train(db: Any, settings: TrainSettings) -> tuple[
    hoplite_classifier.LinearClassifier, dict[str, Any]]:
  """Trains a linear classifier with Studio rules. Returns (classifier, report)."""
  wl = build_window_labels(db, settings.labels, settings.rules)
  counts = wl.counts()
  no_pos = [l for l, c in counts.items() if c.positive == 0]
  if no_pos:
    raise ValueError(
        'These labels have no "yes" examples yet, so a classifier cannot learn '
        f'them: {", ".join(no_pos)}. Label some examples or untick them.')
  if not any(c.negative + c.exhaustive_negative for c in counts.values()):
    raise ValueError('There are no "no" examples yet. Answer "No" on some '
                     'search results so the classifier learns what to ignore.')
  rng = np.random.default_rng(settings.seed)
  import tensorflow as tf  # pylint: disable=g-import-not-at-top
  tf.keras.utils.set_random_seed(settings.seed)  # same labels -> same classifier
  dm = StudioDataManager(
      target_labels=tuple(settings.labels), db=db, batch_size=settings.batch_size,
      rng=rng, train_ratio=settings.train_ratio, min_eval_examples=1,
      weak_negatives_batch_size=settings.weak_negatives_batch_size,
      window_labels=wl)
  train_ids, eval_ids = dm.get_train_test_split()
  with warnings.catch_warnings():
    # Hoplite also runs its own (unmasked) evaluation, which we don't use and
    # which warns about divisions by zero on small eval sets.
    warnings.simplefilter('ignore', RuntimeWarning)
    clf, _ = hoplite_classifier.train_linear_classifier(
        data_manager=dm, learning_rate=settings.learning_rate,
        weak_neg_weight=settings.weak_neg_weight,
        num_train_steps=settings.num_steps, train_idxes=train_ids,
        eval_idxes=eval_ids if len(eval_ids) else train_ids[:1])
  metrics = evaluate(clf, db, wl, eval_ids)
  report = {
      'labels': list(settings.labels),
      'counts': {l: c.to_json() for l, c in counts.items()},
      'n_train_windows': int(len(train_ids)),
      'n_eval_windows': int(len(eval_ids)),
      'eval_recordings': int(len({wl.window_recording[w] for w in eval_ids})),
      'metrics': metrics,
      'warnings': advice(counts, metrics),
      'settings': {k: v for k, v in dataclasses.asdict(settings).items() if k != 'labels'},
      'trained_at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
  }
  return clf, report


def advice(counts: dict[str, LabelCounts],
           metrics: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
  """Plain-language warnings per label, shown next to the scores."""
  out: dict[str, list[str]] = {}
  for l, c in counts.items():
    msgs = []
    negs = c.negative + c.exhaustive_negative
    if c.positive < 10:
      msgs.append(f'Only {c.positive} "yes" example(s): label more to get a reliable classifier.')
    if negs < 10:
      msgs.append(f'Only {negs} "no" example(s): the classifier hardly knows what this '
                  'label is NOT. Answer "No" on look-alike search results.')
    if c.recordings_with_positive < 2:
      msgs.append('All "yes" examples come from one recording, so the classifier was '
                  'not tested on new recordings.')
    m = metrics.get(l, {})
    if c.recordings_with_positive >= 2 and not m.get('n_pos'):
      msgs.append('No "yes" examples ended up in the test recordings; scores are missing.')
    elif m and (m.get('n_pos', 0) < 5 or m.get('n_neg', 0) < 5):
      msgs.append(f'Tested on only {m.get("n_pos", 0)} yes / {m.get("n_neg", 0)} no '
                  'segment(s), so these scores are rough. Label more, from more recordings.')
    elif m.get('recall') is not None and m['recall'] < 0.5:
      msgs.append('Finds fewer than half of the test examples at the default threshold. '
                  'Review "borderline" results to improve it.')
    if msgs:
      out[l] = msgs
  return out


# ------------------------------------------------------------ persistence --


class ClassifierExistsError(FileExistsError):
  """A classifier with this name exists and overwrite was not requested."""


def classifier_id(name: str) -> str:
  """File-safe id from a classifier name: 'Ring-necked dove v2' -> 'Ring-necked_dove_v2'."""
  return re.sub(r'[^A-Za-z0-9_-]+', '_', name.strip()).strip('_') or 'classifier'


def save_classifier(db_dir: str | pathlib.Path, name: str,
                    clf: hoplite_classifier.LinearClassifier,
                    report: dict[str, Any], overwrite: bool = False) -> str:
  """Saves `<name>.pt` (Hoplite's format, loadable in the notebooks) plus a
  `<name>.json` report. One classifier per name: saving again under the same
  name replaces it only when overwrite=True; use a new name to keep both."""
  folder = pathlib.Path(db_dir) / CLASSIFIER_DIR
  folder.mkdir(exist_ok=True)
  cid = classifier_id(name)
  if (folder / f'{cid}.pt').exists() and not overwrite:
    raise ClassifierExistsError(
        f'A classifier named "{cid}" already exists. Choose another name, or '
        'confirm that you want to replace it.')
  clf.save(str(folder / f'{cid}.pt'))
  (folder / f'{cid}.json').write_text(json.dumps({'id': cid, 'name': name, **report}, indent=1))
  return cid


def list_classifiers(db_dir: str | pathlib.Path) -> list[dict[str, Any]]:
  folder = pathlib.Path(db_dir) / CLASSIFIER_DIR
  out = []
  for p in folder.glob('*.json') if folder.exists() else []:
    try:
      out.append(json.loads(p.read_text()))
    except (OSError, ValueError):
      continue
  return sorted(out, key=lambda c: c.get('trained_at', ''), reverse=True)


def load_classifier(db_dir: str | pathlib.Path,
                    cid: str) -> hoplite_classifier.LinearClassifier:
  if not re.fullmatch(r'[A-Za-z0-9_-]+', cid):
    raise ValueError('Bad classifier id.')
  path = pathlib.Path(db_dir) / CLASSIFIER_DIR / f'{cid}.pt'
  if not path.exists():
    raise FileNotFoundError(f'Classifier not found: {cid}')
  return hoplite_classifier.LinearClassifier.load(str(path))


def summarize_labels(db: Any, rules: LabelRules | None = None,
                     labels: Iterable[str] | None = None) -> dict[str, LabelCounts]:
  return build_window_labels(db, list(labels) if labels else None, rules).counts()
