"""Studio is closing (Ctrl+C): a flag that slow work checks so it can stop.

Background jobs have their own Stop (cancel_requested). This is for single
requests that can take long, such as "Check files" on a big folder: without
it the server waits silently for them, and a second Ctrl+C lands in that wait.
"""

from __future__ import annotations

import threading

EVENT = threading.Event()


class Closing(Exception):
  """Raised by slow request work once Studio is closing."""


def check() -> None:
  if EVENT.is_set():
    raise Closing('Perch Hoplite Studio is closing.')
