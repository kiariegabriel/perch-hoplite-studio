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


if __name__ == '__main__':
  unittest.main()
