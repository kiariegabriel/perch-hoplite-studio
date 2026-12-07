"""Tiny background-job runner for long tasks (whole-DB inference, embedding).

Jobs run in a daemon thread and report progress; the GUI polls /api/jobs/{id}.
Jobs live in memory: they are forgotten if the server restarts.
"""

from __future__ import annotations

import dataclasses
import threading
import time
import traceback
import uuid
from typing import Any, Callable


@dataclasses.dataclass
class Job:
  id: str
  kind: str
  description: str
  status: str = 'running'  # running | done | failed | cancelled
  progress: float = 0.0    # 0..1
  message: str = ''
  result: Any = None
  error: str | None = None
  started: float = dataclasses.field(default_factory=time.time)
  finished: float | None = None
  cancel_requested: bool = False
  result_hint: str | None = None  # e.g. the DB folder an embedding job writes to

  def to_json(self) -> dict[str, Any]:
    d = dataclasses.asdict(self)
    d['elapsed_s'] = round((self.finished or time.time()) - self.started, 1)
    return d


class JobCancelled(Exception):
  pass


class Jobs:

  def __init__(self):
    self._jobs: dict[str, Job] = {}
    self._lock = threading.Lock()

  def start(self, kind: str, description: str,
            fn: Callable[[Job], Any], result_hint: str | None = None) -> Job:
    """Runs fn(job) in a thread; fn may update job.progress / job.message and
    should check job.cancel_requested (or call check_cancel) between steps."""
    job = Job(id=uuid.uuid4().hex[:12], kind=kind, description=description,
              result_hint=result_hint)
    with self._lock:
      self._jobs[job.id] = job

    def run():
      try:
        job.result = fn(job)
        job.status = 'done'
        job.progress = 1.0
      except JobCancelled:
        job.status = 'cancelled'
      except Exception as e:  # pylint: disable=broad-except
        job.status = 'failed'
        job.error = str(e) or e.__class__.__name__
        job.message = traceback.format_exc(limit=3)
      finally:
        job.finished = time.time()

    threading.Thread(target=run, daemon=True, name=f'job-{job.id}').start()
    return job

  def get(self, job_id: str) -> Job | None:
    return self._jobs.get(job_id)

  def list(self) -> list[Job]:
    return sorted(self._jobs.values(), key=lambda j: -j.started)


def check_cancel(job: Job) -> None:
  if job.cancel_requested:
    raise JobCancelled()
