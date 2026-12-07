"""Tests for `hoplite-studio update` against a real local git 'remote'."""

import pathlib
import subprocess
import tempfile
import unittest

from hoplite_studio import updater


def git(cwd, *a):
  subprocess.run(['git', '-C', str(cwd), *a], check=True, capture_output=True, text=True)


class UpdaterTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    root = pathlib.Path(self.tmp.name)
    # "GitHub": a bare repo. "Developer": pushes. "Laptop": a clone that updates.
    self.remote = root / 'remote.git'
    subprocess.run(['git', 'init', '-q', '--bare', '-b', 'main', str(self.remote)], check=True)
    self.dev = root / 'dev'
    subprocess.run(['git', 'clone', '-q', str(self.remote), str(self.dev)], check=True,
                   capture_output=True)
    for d in (self.dev,):
      git(d, 'config', 'user.email', 't@example.org'); git(d, 'config', 'user.name', 'T')
    self.write('pyproject.toml', 'x'); self.write('src/hoplite_studio/server.py', 'v1')
    self.write('src/hoplite_studio/static/app.js', 'v1')
    self.commit_push('first')
    self.laptop = root / 'laptop'
    subprocess.run(['git', 'clone', '-q', str(self.remote), str(self.laptop)], check=True,
                   capture_output=True)
    self.syncs = []

  def tearDown(self):
    self.tmp.cleanup()

  def write(self, rel, text):
    p = self.dev / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)

  def commit_push(self, msg):
    git(self.dev, 'add', '-A'); git(self.dev, 'commit', '-q', '-m', msg); git(self.dev, 'push', '-q')

  def runner(self, cmd, **kw):
    if cmd[1:3] == ['sync', '--locked']:
      self.syncs.append((cmd, kw['env']['UV_PROJECT_ENVIRONMENT']))
      return subprocess.CompletedProcess(cmd, 0, '', '')
    return subprocess.run(cmd, **kw)

  def update(self, **kw):
    return updater.run_update(self.laptop, run=self.runner, uv='uv', extras=['gpu', 'test'],
                              env_prefix='/envs/studio', say=lambda m: None, **kw)

  def test_nothing_new(self):
    self.assertIn('Already up to date', self.update())
    self.assertEqual(self.syncs, [])

  def test_python_change_means_restart_and_sync(self):
    self.write('src/hoplite_studio/server.py', 'v2'); self.commit_push('py')
    self.assertIn('Restart Studio', self.update())
    self.assertEqual((self.laptop / 'src/hoplite_studio/server.py').read_text(), 'v2')
    cmd, env = self.syncs[0]
    self.assertEqual(cmd, ['uv', 'sync', '--locked', '--extra', 'gpu', '--extra', 'test'])
    self.assertEqual(env, '/envs/studio')

  def test_page_change_means_reload_only(self):
    self.write('src/hoplite_studio/static/app.js', 'v2'); self.commit_push('js')
    self.assertIn('Reload the page', self.update())

  def test_local_edits_block_cleanly(self):
    self.write('src/hoplite_studio/server.py', 'v2'); self.commit_push('py')
    (self.laptop / 'src/hoplite_studio/server.py').write_text('my local edit')
    with self.assertRaisesRegex(updater.UpdateError, 'If you changed files in this folder'):
      self.update()

  def test_extras_detection(self):
    self.assertEqual(updater.installed_extras({'nvidia-cudnn-cu12', 'pytest'}, 'linux'), ['gpu', 'test'])
    self.assertEqual(updater.installed_extras({'tensorflow'}, 'linux'), ['cpu'])
    self.assertEqual(updater.installed_extras({'nvidia-cudnn-cu12'}, 'darwin'), ['cpu'])

  def test_advice(self):
    self.assertIn('Restart', updater.advice(['uv.lock']))
    self.assertIn('Restart', updater.advice(['src/hoplite_studio/data/sample_species.csv']))
    self.assertIn('nothing else', updater.advice(['docs/DEVLOG.md']))


if __name__ == '__main__':
  unittest.main()
