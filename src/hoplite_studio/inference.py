"""Run a trained classifier over every embedding window and write a CSV."""

from __future__ import annotations

import contextlib
import csv
import datetime as dt
import json
import pathlib
import re
from typing import Any, Callable, Sequence

import numpy as np

INFERENCE_DIR = 'studio_inference'
COLUMNS = ('filename', 'deployment', 'recording_datetime', 'window_start_s',
           'window_end_s', 'label', 'display_name', 'logit', 'probability')


def run_inference_csv(
    db: Any, clf: Any, out_path: str | pathlib.Path, threshold: float,
    labels: Sequence[str] | None = None,
    display: Callable[[str], str] = lambda l: l,
    progress: Callable[[float, str], None] | None = None,
    batch_size: int = 4096,
    lock: Any = None,
    should_stop: Callable[[], bool] | None = None,
) -> dict[str, Any]:
  """Writes one row per (window, label) whose logit exceeds `threshold`.

  logit 0 = probability 0.5. Returns a summary with detections per label.
  `lock` (if given) is held one batch at a time, so a GUI sharing the same DB
  connection stays responsive; `should_stop` is checked between batches.
  """
  guard = lock if lock is not None else contextlib.nullcontext()
  classes = list(clf.classes)
  labels = [l for l in (labels or classes) if l in classes]
  if not labels:
    raise ValueError('None of the chosen labels are in this classifier.')
  idx = np.array([classes.index(l) for l in labels])
  beta = np.asarray(clf.beta, np.float32)[:, idx]
  bias = np.asarray(clf.beta_bias, np.float32)[idx]
  with guard:
    ids = np.asarray(db.match_window_ids(), np.int64)
  ids.sort()
  rec_cache: dict[int, tuple[str, str, str]] = {}
  dep_cache: dict[int, str] = {}
  counts = {l: 0 for l in labels}

  out_path = pathlib.Path(out_path)
  tmp = out_path.with_suffix('.partial')
  try:
    with open(tmp, 'w', newline='') as f:
      w = csv.writer(f)
      w.writerow(COLUMNS)
      for start in range(0, len(ids), batch_size):
        if should_stop and should_stop():
          raise InterruptedError('stopped')
        with guard:
          batch = ids[start:start + batch_size]
          logits = np.asarray(db.get_embeddings_batch(batch), np.float32) @ beta + bias
          rows, cols = np.nonzero(logits > threshold)
          for r, c in zip(rows, cols):
            wid = int(batch[r])
            win = db.get_window(wid)
            rec = rec_cache.get(win.recording_id)
            if rec is None:
              recording = db.get_recording(win.recording_id)
              dep = ''
              if recording.deployment_id is not None:
                if recording.deployment_id not in dep_cache:
                  dep_cache[recording.deployment_id] = db.get_deployment(
                      recording.deployment_id).name
                dep = dep_cache[recording.deployment_id]
              rec = rec_cache[win.recording_id] = (
                  recording.filename, dep,
                  recording.datetime.isoformat() if recording.datetime else '')
            lg = float(logits[r, c])
            label = labels[c]
            counts[label] += 1
            w.writerow([rec[0], rec[1], rec[2], f'{win.offsets[0]:g}', f'{win.offsets[1]:g}',
                        label, display(label), f'{lg:.4f}', f'{0.5 * (1 + np.tanh(lg / 2)):.4f}'])
        if progress:
          done = min(start + batch_size, len(ids))
          progress(done / max(len(ids), 1), f'{done:,} of {len(ids):,} segments scored')
  except BaseException:
    tmp.unlink(missing_ok=True)  # never leave a half-written CSV behind
    raise
  tmp.replace(out_path)
  return {'path': str(out_path), 'windows_scored': int(len(ids)),
          'detections': counts, 'threshold': threshold}


def default_filename(classifier_id: str, threshold: float) -> str:
  """e.g. 'ring_necked_dove_classifier_thr2_2026-12-04_1605.csv'."""
  stamp = dt.datetime.now().strftime('%Y-%m-%d_%H%M')
  return f'{classifier_id}_thr{threshold:g}_{stamp}.csv'


def clean_filename(name: str) -> str:
  """A safe CSV file name: letters, digits, '.', '_' and '-' only, ends in .csv."""
  name = name.strip()
  if name.lower().endswith('.csv'):
    name = name[:-4]
  name = re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('._')
  if not name:
    raise ValueError('Please give the CSV file a name.')
  return f'{name}.csv'


def output_path(db_dir: str | pathlib.Path, filename: str) -> pathlib.Path:
  folder = pathlib.Path(db_dir) / INFERENCE_DIR
  folder.mkdir(exist_ok=True)
  return folder / clean_filename(filename)


def write_summary(csv_path: pathlib.Path, summary: dict[str, Any]) -> None:
  """Small JSON next to the CSV so earlier runs can be listed without
  reading the (possibly large) CSV."""
  csv_path.with_suffix('.json').write_text(json.dumps(summary, indent=1))


def list_runs(db_dir: str | pathlib.Path) -> list[dict[str, Any]]:
  folder = pathlib.Path(db_dir) / INFERENCE_DIR
  runs = []
  for csv_path in folder.glob('*.csv') if folder.exists() else []:
    info: dict[str, Any] = {'filename': csv_path.name, 'path': str(csv_path)}
    side = csv_path.with_suffix('.json')
    if side.exists():
      try:
        info.update(json.loads(side.read_text()))
      except (OSError, ValueError):
        pass
    info.setdefault('created_at', dt.datetime.fromtimestamp(
        csv_path.stat().st_mtime).isoformat(timespec='seconds'))
    info['size_bytes'] = csv_path.stat().st_size
    runs.append(info)
  return sorted(runs, key=lambda r: r.get('created_at', ''), reverse=True)
