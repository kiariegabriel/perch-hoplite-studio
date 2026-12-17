"""Command line: `hoplite-studio serve` (the GUI) and `hoplite-studio migrate`."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import pathlib
import sys

# Heavy imports (TensorFlow via Hoplite) happen inside the commands, so a
# Ctrl+C while Studio is starting is caught there and not shown as a traceback.


def _migrate(args: argparse.Namespace) -> int:
  from perch_hoplite.db import sqlite_usearch_impl  # pylint: disable=g-import-not-at-top

  from hoplite_studio import schema  # pylint: disable=g-import-not-at-top

  db_dir = pathlib.Path(args.db_dir)
  if not (db_dir / 'hoplite.sqlite').exists():
    print(f'No hoplite.sqlite found in {db_dir}', file=sys.stderr)
    return 1
  if not args.yes:
    print(f'This will add Perch Hoplite Studio columns to:\n  {db_dir}\n'
          'Make a backup copy first if this is your only copy.')
    if input('Continue? [y/N] ').strip().lower() != 'y':
      print('Cancelled.')
      return 1
  db = sqlite_usearch_impl.SQLiteUSearchDB.create(str(db_dir))
  print(schema.migrate(db))
  return 0


def running_in_wsl(proc_version: str | None = None) -> bool:
  """True inside Windows Subsystem for Linux (its kernel names Microsoft)."""
  if proc_version is None:
    try:
      proc_version = pathlib.Path('/proc/version').read_text()
    except OSError:
      return False
  return 'microsoft' in proc_version.lower()


def open_browser(url: str, fallback, wsl: bool | None = None) -> None:
  """Opens url in the user's browser. Inside WSL there is no Linux browser,
  so ask Windows to open its default browser (WSL forwards localhost)."""
  import subprocess  # pylint: disable=g-import-not-at-top

  if running_in_wsl() if wsl is None else wsl:
    for cmd in (['cmd.exe', '/c', 'start', '', url], ['explorer.exe', url]):
      try:
        # Run from a Windows folder so cmd.exe doesn't warn about Linux paths.
        cwd = '/mnt/c' if pathlib.Path('/mnt/c').is_dir() else None
        subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return
      except OSError:
        continue
    print(f'Open {url} in your Windows browser.')
    return
  fallback(url)


DEFAULT_PORT = 8765
PORT_TRIES = 20   # 8765 busy -> try 8766 ... 8785


def bind_port(host: str, port: int):
  """A socket bound to (host, port), or None if the port is taken.

  Studio binds the socket itself and hands it to uvicorn, so the port that
  is checked is exactly the port that is used.
  """
  import socket  # pylint: disable=g-import-not-at-top

  sock = socket.socket(socket.AF_INET6 if ':' in host else socket.AF_INET, socket.SOCK_STREAM)
  # Allow a quick restart (old connections in TIME_WAIT); on Linux this
  # does NOT let two programs listen on the same port.
  sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
  try:
    sock.bind((host, port))
  except OSError:
    sock.close()
    return None
  return sock


def url_for(host: str, port: int) -> str:
  return f'http://{"localhost" if host in ("127.0.0.1", "0.0.0.0") else host}:{port}'


def is_studio(url: str, timeout: float = 1.0) -> bool:
  """True if a Perch Hoplite Studio answers at url."""
  import urllib.request  # pylint: disable=g-import-not-at-top

  try:
    with urllib.request.urlopen(url + '/', timeout=timeout) as r:
      return b'Perch Hoplite Studio' in r.read(65536)
  except Exception:  # pylint: disable=broad-except
    return False


def pick_port(host: str, port: int | None, studio_at=is_studio, bind=bind_port):
  """Where to run: ('socket', sock, port), ('existing', url) or ('error', message).

  * the port is free -> use it;
  * another Studio answers there -> use that one (two Studios on one
    database would get in each other's way);
  * busy, and the user chose the port (--port) -> error;
  * busy, default port -> the next free port.
  """
  explicit = port is not None
  port = DEFAULT_PORT if port is None else port
  sock = bind(host, port)
  if sock is not None:
    return ('socket', sock, port)
  if studio_at(url_for(host, port)):
    return ('existing', url_for(host, port))
  if explicit:
    return ('error', f'Port {port} is already used by another program. Stop that program, '
                     f'or choose another port, e.g. --port {port + 1}.')
  for p in range(port + 1, port + 1 + PORT_TRIES):
    sock = bind(host, p)
    if sock is not None:
      return ('socket', sock, p)
    if studio_at(url_for(host, p)):   # an earlier Studio that moved here too
      return ('existing', url_for(host, p))
  return ('error', f'Ports {port}-{port + PORT_TRIES} are all in use. Choose one with --port.')


GRACEFUL_TIMEOUT_S = 10   # longest wait for an open request after Ctrl+C


def make_exit_handler(say=print):
  """What Ctrl+C does, given uvicorn's own handler `default(sig, frame)`.

  1st: say "Closing…" at once and tell slow requests to stop; uvicorn then
  closes gently (running jobs stop and save: Studio.shutdown).
  2nd: say "Closing now."; uvicorn stops waiting for open requests. Saving
  the database still happens.
  """
  from hoplite_studio import closing  # pylint: disable=g-import-not-at-top

  def handle(default, sig, frame):
    if not closing.EVENT.is_set():
      say('Closing Perch Hoplite Studio…')
      closing.EVENT.set()
    else:
      say('Closing now.')
    default(sig, frame)
  return handle


def _serve(args: argparse.Namespace) -> int:
  try:
    return _serve_inner(args)
  except KeyboardInterrupt:
    # Ctrl+C before the server was running (e.g. while TensorFlow loads).
    print('\nCancelled; Perch Hoplite Studio was not started.')
    return 1


def _serve_inner(args: argparse.Namespace) -> int:
  import threading  # pylint: disable=g-import-not-at-top
  import webbrowser  # pylint: disable=g-import-not-at-top

  choice = pick_port(args.host, args.port)
  if choice[0] == 'error':
    print(choice[1], file=sys.stderr)
    return 1
  if choice[0] == 'existing':
    url = choice[1]
    print(f'Perch Hoplite Studio is already running at {url} (probably in another '
          'terminal window), so it was not started again.'
          + ('' if args.no_browser else ' Opening it in your browser.'))
    if args.db:
      print(f'Open {args.db} from the database menu there, or stop the other Studio '
            '(Ctrl+C in its window) and start again.')
    if not args.no_browser:
      open_browser(url, webbrowser.open)
    return 0
  _, sock, port = choice

  import uvicorn  # pylint: disable=g-import-not-at-top

  from hoplite_studio import server  # pylint: disable=g-import-not-at-top

  if port != (args.port or DEFAULT_PORT):
    print(f'Port {DEFAULT_PORT} is already used by another program (for example a VS Code '
          f'or SSH port forward to a VM), so Studio uses port {port} instead.')
  app = server.create_app(db_path=args.db, audio_root=args.audio_root)
  url = url_for(args.host, port)
  print(f'Perch Hoplite Studio is running at {url}  (press Ctrl+C to stop)')
  if args.host == '0.0.0.0':
    print('WARNING: listening on all network interfaces with no login. '
          'Only do this on a trusted network; on Azure prefer an SSH tunnel.')
  if not args.no_browser:
    threading.Timer(1.5, lambda: open_browser(url, webbrowser.open)).start()
  config = uvicorn.Config(app, host=args.host, port=port, log_level='warning',
                          timeout_graceful_shutdown=GRACEFUL_TIMEOUT_S)
  on_exit = make_exit_handler()

  class StudioServer(uvicorn.Server):
    saving = False

    def handle_exit(self, sig, frame):
      if self.saving:
        # 3rd+ press while the 2nd one saves: calling shutdown again here
        # (same thread, inside the running save) would wait on its own lock.
        print('Saving; one moment…', flush=True)
        return
      first = not self.should_exit
      on_exit(super().handle_exit, sig, frame)
      if not first:
        # uvicorn would still wait out the time limit: save and leave now.
        self.saving = True
        app.state.studio.shutdown()
        _leave()
      if first:
        # Requests cancelled at the time limit are expected now: no tracebacks.
        logging.getLogger('uvicorn.error').setLevel(logging.CRITICAL)
        threading.Timer(2.0, self._say_if_waiting).start()

    def _say_if_waiting(self):
      if not self.force_exit and any(not t.done() for t in self.server_state.tasks):
        print(f'Waiting for an open request (e.g. "Check files") to stop; at most '
              f'{GRACEFUL_TIMEOUT_S - 2} s more…', flush=True)

  try:
    # Ctrl+C: uvicorn shuts down gently (Studio stops running jobs and saves,
    # see Studio.shutdown), then passes the Ctrl+C on; nothing is left to do.
    StudioServer(config).run(sockets=[sock])
  except KeyboardInterrupt:
    pass
  # A 2nd Ctrl+C makes uvicorn skip the app's shutdown, where Studio saves:
  # save here (does nothing if done already), ignoring further presses.
  signal.signal(signal.SIGINT, lambda *_: print('Saving; one moment…', flush=True))
  app.state.studio.shutdown()
  _leave()


def _leave() -> None:
  """Exit once Studio.shutdown has saved and closed the database.

  Exits at once rather than let Python wait for request threads still
  finishing (e.g. a file check on a slow drive): that silent wait invites a
  second Ctrl+C, which would show a traceback.
  """
  print('Perch Hoplite Studio is closed.')
  sys.stdout.flush()
  sys.stderr.flush()
  os._exit(0)


def _export_labels(args: argparse.Namespace) -> int:
  import datetime as dt  # pylint: disable=g-import-not-at-top

  from perch_hoplite.db import sqlite_usearch_impl as impl  # pylint: disable=g-import-not-at-top

  from hoplite_studio import labels as labels_lib  # pylint: disable=g-import-not-at-top
  from hoplite_studio import labels_export  # pylint: disable=g-import-not-at-top

  db_dir = pathlib.Path(args.db_dir).expanduser()
  if not (db_dir / 'hoplite.sqlite').exists():
    print(f'No hoplite.sqlite found in {db_dir}', file=sys.stderr)
    return 1
  db = impl.SQLiteUSearchDB.create(str(db_dir), readonly=True)
  list_path = db_dir / labels_lib.DB_LABELS_FILENAME
  label_list = labels_lib.LabelList.from_csv(list_path) if list_path.exists() else labels_lib.LabelList.default()
  rows = labels_export.label_rows(db, label_list)
  out = pathlib.Path(args.output or f'{db_dir.name}_labels_{dt.date.today().isoformat()}.csv').expanduser()
  out.write_text(labels_export.to_csv(rows), encoding='utf-8')
  print(f'Wrote {len(rows)} labels to {out.resolve()}')
  return 0


def _update(args: argparse.Namespace) -> int:
  from hoplite_studio import updater  # pylint: disable=g-import-not-at-top

  try:
    print(updater.run_update(pull=not args.no_pull))
    return 0
  except updater.UpdateError as e:
    print(f'Update failed: {e}', file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(prog='hoplite-studio')
  sub = parser.add_subparsers(dest='command', required=True)
  m = sub.add_parser('migrate', help='Prepare a Hoplite DB for Perch Hoplite Studio.')
  m.add_argument('db_dir', help='Folder containing hoplite.sqlite')
  m.add_argument('-y', '--yes', action='store_true', help='Do not ask to confirm.')
  m.set_defaults(func=_migrate)

  s = sub.add_parser('serve', help='Start the Perch Hoplite Studio GUI in your browser.')
  s.add_argument('--db', help='Database folder to open at start (optional)')
  s.add_argument('--audio-root', help='Folder where the audio now lives, if moved')
  s.add_argument('--host', default='127.0.0.1',
                 help='127.0.0.1 = this computer only (default, safest)')
  s.add_argument('--port', type=int, default=None,
                 help=f'Port (default {DEFAULT_PORT}; if it is busy, the next free one)')
  s.add_argument('--no-browser', action='store_true', help="Don't open a browser")
  s.set_defaults(func=_serve)

  e = sub.add_parser('export-labels', help='Write all labels of a database to a CSV file.')
  e.add_argument('db_dir', help='Folder containing hoplite.sqlite')
  e.add_argument('-o', '--output', help='CSV file to write (default: <db>_labels_<date>.csv here)')
  e.set_defaults(func=_export_labels)

  u = sub.add_parser('update', help='Get the latest Perch Hoplite Studio and matching packages.')
  u.add_argument('--no-pull', action='store_true',
                 help='Only make the installed packages match uv.lock')
  u.set_defaults(func=_update)
  args = parser.parse_args(argv)
  return args.func(args)


if __name__ == '__main__':
  sys.exit(main())
