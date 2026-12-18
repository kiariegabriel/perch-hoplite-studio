# Installing Perch Hoplite Studio (Ubuntu, or Windows via WSL2)

Studio runs on Linux. On Windows it runs inside Ubuntu (WSL2) and you use it
from your normal Windows browser (Chrome/Edge), usually at http://localhost:8765
(if another program already uses that port, Studio picks the next free one,
e.g. 8766, and prints the address).
On plain Ubuntu, skip step 1.

## What you need

| Item | Notes |
|---|---|
| Windows 10 (21H2+) or 11 with WSL2 | `wsl --install` done (Windows only) |
| **Ubuntu 24.04** | the version Studio is developed and tested on |
| The code | public on GitHub: https://github.com/kiariegabriel/perch-hoplite-studio (no account needed) |
| Internet | ~8 GB of packages with GPU support; the Perch v2 model (~0.4 GB) and, if you use it, the BirdNET 3.0 model (345 MB) on first use |
| NVIDIA GPU (optional) | only the **Windows** NVIDIA driver; never install a driver inside WSL |
| ~15 GB free disk | packages + model + room for databases |

## 1. Open Ubuntu (Windows only)

In PowerShell:

```powershell
wsl --list --verbose          # must show Ubuntu-24.04 with VERSION 2
wsl --install -d Ubuntu-24.04 # only if it is not there yet
```

Start it from the Start menu (**Ubuntu 24.04**). The first start asks for a
Linux username and password: remember the password (needed for `sudo`).

## 2. System packages

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y git curl ffmpeg
nvidia-smi        # GPU check; if "command not found" on WSL, update the Windows NVIDIA driver
```

## 3. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

## 4. Get the code

```bash
mkdir -p ~/repos && cd ~/repos
git clone https://github.com/kiariegabriel/perch-hoplite-studio.git
cd perch-hoplite-studio
```

## 5. Install

```bash
uv sync --locked --extra gpu --extra test      # with an NVIDIA GPU
# uv sync --locked --extra cpu --extra test    # without a GPU (embedding is slow)
```

This creates `.venv` inside the folder with exactly the package versions in
`uv.lock` (the versions Studio was tested with). It takes 10–30 minutes.

## 6. Check the install

```bash
.venv/bin/python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# GPU machine: one PhysicalDevice ... GPU:0   (CPU machine: [])
.venv/bin/python -m pytest -q tests            # expect: "... passed"
```

## 7. Start Studio

```bash
~/repos/perch-hoplite-studio/.venv/bin/hoplite-studio serve
```

Your browser opens Studio (on WSL, the Windows browser). The address is
printed in the Ubuntu window ("Perch Hoplite Studio is running at …"), usually
http://localhost:8765; if the browser does not open, type that address in
Chrome/Edge. Keep the Ubuntu window open while you work.

**To stop Studio, press Ctrl+C once** in the Ubuntu window. A running
embedding is stopped and saved first (start it again later to continue).

**Next:** the [user guide](../README.md#step-1-embed-audio-make-a-database)
walks through the tabs, starting with making a database from your recordings.

Shortcuts (once): `perch_studio` starts Studio and `perch_studio_update`
updates it.

```bash
bash ~/repos/perch-hoplite-studio/scripts/add_shortcuts.sh
source ~/.bashrc
```

On a server or VM that you reach through an SSH tunnel, add `--no-browser`
(`bash …/add_shortcuts.sh --no-browser`), so Studio does not try to open a
browser on the server. The script can be run again; it replaces its earlier
lines in `~/.bashrc` (a backup is kept as `~/.bashrc.bak-perch-studio`).

## 8. Updating

First stop Studio (Ctrl+C in its window), then:

```bash
perch_studio_update     # = hoplite-studio update
```

It downloads the latest version and makes the installed packages match
`uv.lock` (keeping GPU or CPU as installed). Start Studio again and reload the
browser page once with **Ctrl+Shift+R**. If it says you have local changes,
you edited files in the folder: keep a copy of anything you need, then undo
them (`git status` shows them; `git restore <file>` undoes one).

## 9. Your data on WSL

* Windows drives are under `/mnt`: `C:\...` → `/mnt/c/...`, an external drive
  `E:` → `/mnt/e/...`. Studio's **Browse…** button has a **/mnt** shortcut.
* **Audio can stay on the Windows drive** (`/mnt/...`). Studio reads it fast
  enough there; there is no need to copy recordings into Ubuntu.
* **Keep databases in Ubuntu's own folders** (e.g. `~/dbs/`). A database is
  read and written in many small pieces, which is slow on `/mnt`, and its
  file locking is less reliable there.
* **Long embedding runs:** keep the laptop plugged in and set Windows not to
  sleep while plugged in (Settings → System → Power). Sleep, a restart for
  updates or closing the Ubuntu window ends the run; it is saved regularly,
  and starting it again with the same settings continues where it stopped.
* **While a database is being embedded**, don't open it anywhere else (a
  Hoplite notebook, a script, a second Studio); its folder then contains
  `EMBEDDING_IN_PROGRESS.txt`. See the
  [user guide](../README.md#step-1-embed-audio-make-a-database).
* **A database from another computer:** copy the whole database folder (it
  contains `hoplite.sqlite` and `usearch.index`) and open it in Studio. If the
  audio is in a different place, click the database name in the toolbar →
  **⚙ Details & audio folder…** and enter where the recordings are now.
* **Embedding large projects needs memory.** WSL may use only half of the
  computer's memory by default, and while embedding, Studio keeps the whole
  search index in memory (about 3 GB per 1,000 hours of audio with BirdNET
  3.0; searching and labelling need far less, see the
  [user guide](../README.md#step-1-embed-audio-make-a-database)). For large
  projects, raise the limit: in Windows, create `C:\Users\<you>\.wslconfig`
  (in Notepad, save as "All files" so it does not become `.wslconfig.txt`):
  ```ini
  [wsl2]
  memory=24GB
  swap=8GB
  ```
  then run `wsl --shutdown` in PowerShell and reopen Ubuntu; `free -h` shows
  the new total. Choose about 8 GB less than the computer has, so Windows
  keeps enough. This is a ceiling, not a reservation: Windows has all the
  memory when WSL is not using it.
* Databases, audio, classifiers and CSV results are never part of the GitHub
  repository; share them separately.

## Troubleshooting

| Problem | Fix |
|---|---|
| Installing uv ends with `bash: …/.local/bin/env: No such file or directory` | harmless: uv is installed. Check with `uv --version`; if that says "command not found", run `export PATH="$HOME/.local/bin:$PATH"` and add the same line to `~/.bashrc` |
| `wsl --list --verbose` shows VERSION 1 | `wsl --set-version Ubuntu-24.04 2` |
| `git clone` asks for a password / "not found" | check the address: https://github.com/kiariegabriel/perch-hoplite-studio.git |
| `nvidia-smi: command not found` in WSL | update the Windows NVIDIA driver; do not install one in Ubuntu |
| GPU list is `[]` after installing with `--extra gpu` | check `nvidia-smi`; then `wsl --shutdown` in PowerShell and reopen Ubuntu |
| Browser cannot connect | Studio must be running in the Ubuntu window; use the address it printed (usually http://localhost:8765), or the same with 127.0.0.1 instead of localhost |
| Studio says it uses port 8766 (or another) instead of 8765 | 8765 is taken by another program, e.g. VS Code or SSH forwarding a VM's ports; use the address it prints. If a Studio is already running, it is opened instead of a second one |
| Terminal shows `[cudnn_frontend] Error: No execution plans support the graph` | harmless when Studio then prints "BirdNET 3.0 is using the GPU: its results matched the CPU exactly". If it prints "is using the CPU", embeddings are still correct (made on the CPU), only slower |
| Task Manager shows the NVIDIA GPU at 0% while embedding | its default graph shows 3D graphics, not computing: pick "Cuda" or "Compute" in one of the GPU graph's menus. The embedding result line says "on the GPU" or "on the CPU" |
| Browser shows the old page after an update | reload once with **Ctrl+Shift+R** |
| "This database is being embedded right now" when opening a database | an embedding run (in this or another Studio) is writing it: wait until it finishes, or stop it in the Embed audio tab of the Studio running it. If no run is going on, the leftover `EMBEDDING_IN_PROGRESS.txt` is ignored on its own; restarting Studio or deleting that file also clears it |
| The page says "Lost contact with Studio" and the Ubuntu window shows `Killed`, or Studio is gone | Studio ran out of memory (check: `sudo dmesg \| grep -i "out of memory"`). Embedding into a large database needs more memory than WSL gets by default: raise it as described in section 9. What was saved is kept; start the same run again to continue |
| Something odd after Windows sleep | `wsl --shutdown` in PowerShell, reopen Ubuntu, start Studio again |

## Without GitHub access

A `.tar.gz` of the folder works too: unpack it, then follow steps 5–7. Such
a copy cannot use `update`; get a new archive for new versions.
