"""`hoplite-studio update`: pull the latest code and match the locked packages.

Studio is installed in editable mode from a git clone, so updating is:
  1. `git pull --ff-only` in the clone;
  2. `uv sync --locked` into the environment Studio runs from, keeping the
     same options (gpu or cpu, plus test tools if installed), so every
     laptop ends up with exactly the package versions in uv.lock;
  3. telling the user whether to restart Studio or just reload the page.
"""

from __future__ import annotations

import importlib.metadata
import os
import pathlib
import shutil
import subprocess
import sys
from typing import Callable, Iterable, Sequence

Runner = Callable[..., subprocess.CompletedProcess]


class UpdateError(RuntimeError):
  """A problem the user can act on; message is user-facing."""


def project_root() -> pathlib.Path:
  """The git clone Studio runs from (editable install: src/hoplite_studio/..)."""
  root = pathlib.Path(__file__).resolve().parents[2]
  if not (root / 'pyproject.toml').exists() or not (root / '.git').exists():
    raise UpdateError(
        f'Studio is not running from a git clone ({root}). Install it with '
        '"git clone" as described in docs/INSTALL_WSL.md to use "update".')
  return root


def installed_extras(installed: Iterable[str] | None = None,
                     platform: str = sys.platform) -> list[str]:
  """Which install options this environment has: gpu or cpu, and test."""
  if installed is None:
    installed = {d.metadata['Name'].lower() for d in importlib.metadata.distributions()}
  installed = {n.lower() for n in installed}
  gpu = platform.startswith('linux') and any(n.startswith('nvidia-cudnn') for n in installed)
  extras = ['gpu' if gpu else 'cpu']
  if 'pytest' in installed:
    extras.append('test')
  return extras


def advice(changed: Sequence[str]) -> str:
  """What the user must do after an update, given the changed file paths."""
  if not changed:
    return 'Already up to date: nothing to do.'
  restart = [f for f in changed if f.endswith('.py') or f in ('pyproject.toml', 'uv.lock')
             or f.startswith('src/hoplite_studio/data/')]
  if any(f.startswith('src/') or f in ('pyproject.toml', 'uv.lock') for f in restart):
    return 'Updated. Restart Studio (Ctrl+C in its window, then start it again) and reload the page.'
  if any(f.startswith('src/hoplite_studio/static/') for f in changed):
    return 'Updated. Reload the page in your browser (no restart needed).'
  return 'Updated (documentation or tests only): nothing else to do.'


def find_uv() -> str:
  for cand in (shutil.which('uv'), str(pathlib.Path.home() / '.local/bin/uv'), '/snap/bin/uv'):
    if cand and pathlib.Path(cand).exists():
      return cand
  raise UpdateError('uv was not found. Install it: curl -LsSf https://astral.sh/uv/install.sh | sh')


def run_update(root: pathlib.Path | None = None, pull: bool = True,
               run: Runner = subprocess.run, uv: str | None = None,
               extras: list[str] | None = None, env_prefix: str = sys.prefix,
               say: Callable[[str], None] = print) -> str:
  """Performs the update; returns the advice shown to the user."""
  root = root or project_root()

  def git(*a) -> str:
    r = run(['git', '-C', str(root), *a], capture_output=True, text=True)
    if r.returncode != 0:
      raise UpdateError(r.stderr.strip() or f'git {" ".join(a)} failed')
    return r.stdout.strip()

  before = git('rev-parse', 'HEAD')
  if pull:
    say('Getting the latest version…')
    try:
      git('pull', '--ff-only')
    except UpdateError as e:
      raise UpdateError(
          'Could not get the latest version. If you changed files in this folder, '
          'keep a copy of your changes and undo them ("git status" shows them), '
          f'then try again.\nDetails: {e}') from None
  after = git('rev-parse', 'HEAD')
  changed = [f for f in git('diff', '--name-only', before, after).splitlines() if f] \
      if before != after else []

  if changed or not pull:
    extras = extras or installed_extras()
    cmd = [uv or find_uv(), 'sync', '--locked']
    for e in extras:
      cmd += ['--extra', e]
    say(f'Matching the installed packages to uv.lock ({", ".join(extras)})…')
    env = {**os.environ, 'UV_PROJECT_ENVIRONMENT': env_prefix}
    r = run(cmd, cwd=str(root), env=env, capture_output=True, text=True)
    if r.returncode != 0:
      raise UpdateError(f'Installing packages failed:\n{(r.stderr or r.stdout).strip()[-2000:]}')
  return advice(changed) if pull else 'Packages match uv.lock. Restart Studio if it is running.'
