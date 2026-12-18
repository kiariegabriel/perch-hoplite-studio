"""Tests for the command line (browser opening inside WSL)."""

import unittest
from unittest import mock

from hoplite_studio import cli


class BrowserTest(unittest.TestCase):

  def test_wsl_detection(self):
    self.assertTrue(cli.running_in_wsl(
        'Linux version 5.15.153.1-microsoft-standard-WSL2 (gcc ...)'))
    self.assertFalse(cli.running_in_wsl('Linux version 6.17.0-40-generic (buildd@...) Ubuntu'))

  def test_wsl_opens_the_windows_browser(self):
    fallback = mock.Mock()
    with mock.patch('subprocess.Popen') as popen:
      cli.open_browser('http://localhost:8765', fallback, wsl=True)
    self.assertEqual(popen.call_args[0][0], ['cmd.exe', '/c', 'start', '', 'http://localhost:8765'])
    fallback.assert_not_called()

  def test_wsl_without_cmd_tries_explorer_then_prints(self):
    with mock.patch('subprocess.Popen', side_effect=OSError) as popen, \
         mock.patch('builtins.print') as printed:
      cli.open_browser('http://localhost:8765', mock.Mock(), wsl=True)
    self.assertEqual([c[0][0][0] for c in popen.call_args_list], ['cmd.exe', 'explorer.exe'])
    self.assertIn('Windows browser', printed.call_args[0][0])

  def test_normal_linux_uses_the_usual_browser(self):
    fallback = mock.Mock()
    cli.open_browser('http://localhost:8765', fallback, wsl=False)
    fallback.assert_called_once_with('http://localhost:8765')


class PortTest(unittest.TestCase):
  """Choosing the port for `serve`."""

  def setUp(self):
    import socket
    # A real busy port: something listening, like a VS Code port forward.
    self.busy = socket.socket()
    self.busy.bind(('127.0.0.1', 0))
    self.busy.listen()
    self.addCleanup(self.busy.close)
    self.port = self.busy.getsockname()[1]
    self.opened = []
    self.addCleanup(lambda: [s.close() for s in self.opened])

  def pick(self, port, studio=False):
    choice = cli.pick_port('127.0.0.1', port, studio_at=lambda url: studio)
    if choice[0] == 'socket':
      self.opened.append(choice[1])
    return choice

  def test_free_port_is_used(self):
    free = cli.bind_port('127.0.0.1', 0)
    free_port = free.getsockname()[1]
    free.close()
    kind, sock, port = self.pick(free_port)
    self.assertEqual((kind, port), ('socket', free_port))
    self.assertEqual(sock.getsockname()[1], free_port)

  def test_busy_default_port_moves_to_a_free_one(self):
    with mock.patch.object(cli, 'DEFAULT_PORT', self.port):
      kind, sock, port = self.pick(None)
    self.assertEqual(kind, 'socket')
    self.assertGreater(port, self.port)
    self.assertLessEqual(port, self.port + cli.PORT_TRIES)
    self.assertEqual(sock.getsockname()[1], port)

  def test_busy_chosen_port_is_an_error(self):
    kind, message = self.pick(self.port)
    self.assertEqual(kind, 'error')
    self.assertIn(f'--port {self.port + 1}', message)

  def test_studio_already_running_is_reused(self):
    with mock.patch.object(cli, 'DEFAULT_PORT', self.port):
      self.assertEqual(self.pick(None, studio=True), ('existing', f'http://localhost:{self.port}'))

  def test_studio_that_moved_to_a_later_port_is_reused(self):
    # 8765 held by another program, a Studio already on 8766: use that Studio.
    later = f'http://localhost:{self.port + 1}'
    with mock.patch.object(cli, 'DEFAULT_PORT', self.port):
      choice = cli.pick_port('127.0.0.1', None, studio_at=lambda url: url == later,
                             bind=lambda h, p: None)
    self.assertEqual(choice, ('existing', later))

  def test_no_free_port_at_all(self):
    choice = cli.pick_port('127.0.0.1', None, studio_at=lambda url: False, bind=lambda h, p: None)
    self.assertEqual(choice[0], 'error')

  def test_is_studio_only_for_studio_pages(self):
    import http.server
    import threading

    class Page(http.server.BaseHTTPRequestHandler):
      body = b''

      def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(Page.body)

      def log_message(self, *a):
        pass
    srv = http.server.HTTPServer(('127.0.0.1', 0), Page)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    self.addCleanup(srv.shutdown)
    url = f'http://127.0.0.1:{srv.server_address[1]}'
    Page.body = b'<title>Perch Hoplite Studio</title>'
    self.assertTrue(cli.is_studio(url))
    Page.body = b'<title>Jupyter</title>'
    self.assertFalse(cli.is_studio(url))
    self.assertFalse(cli.is_studio('http://127.0.0.1:9', timeout=0.5))   # nothing there


if __name__ == '__main__':
  unittest.main()


class CtrlCTest(unittest.TestCase):

  def setUp(self):
    from hoplite_studio import closing
    self.closing = closing
    self.addCleanup(closing.EVENT.clear)

  def test_first_press_says_closing_second_says_now(self):
    said, passed_on = [], []
    handle = cli.make_exit_handler(say=said.append)
    handle(lambda sig, frame: passed_on.append(sig), 2, None)
    self.assertEqual(said, ['Closing Perch Hoplite Studio…'])
    self.assertTrue(self.closing.EVENT.is_set())   # "Check files" etc. stop
    handle(lambda sig, frame: passed_on.append(sig), 2, None)
    self.assertEqual(said[-1], 'Closing now.')
    self.assertEqual(passed_on, [2, 2])             # uvicorn still does its part

  def test_ctrl_c_while_starting(self):
    with mock.patch.object(cli, '_serve_inner', side_effect=KeyboardInterrupt), \
         mock.patch('builtins.print') as p:
      self.assertEqual(cli._serve(mock.Mock()), 1)
    self.assertIn('was not started', p.call_args[0][0])


class ImportOrderTest(unittest.TestCase):
  """ml_dtypes must be loaded before usearch's NumKong (crash on AMD EPYC otherwise)."""

  def test_ml_dtypes_loads_before_numkong(self):
    import subprocess, sys
    for entry in ('import hoplite_studio.cli', 'import hoplite_studio.server',
                  'import hoplite_studio.embedding'):
      out = subprocess.run(
          [sys.executable, '-X', 'importtime', '-c', entry],
          capture_output=True, text=True, check=True).stderr
      order = [line.rsplit('|', 1)[1].strip() for line in out.splitlines() if '|' in line]
      with self.subTest(entry=entry):
        if 'numkong' in order:
          self.assertIn('ml_dtypes', order)
          self.assertLess(order.index('ml_dtypes'), order.index('numkong'))
