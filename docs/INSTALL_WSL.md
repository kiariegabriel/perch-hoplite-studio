# Installing Perch Hoplite Studio (Ubuntu, or Windows via WSL2)

Studio runs on Linux. On Windows it runs inside Ubuntu (WSL2) and you use it
from your normal Windows browser (Chrome/Edge) at http://localhost:8765.
On plain Ubuntu, skip step 1.

## What you need

| Item | Notes |
|---|---|
| Windows 10 (21H2+) or 11 with WSL2 | `wsl --install` done (Windows only) |
| **Ubuntu 24.04** | the version Studio is developed and tested on |
| **GitHub access** to the repository | a GitHub account invited to the (private) repository |
| Internet | ~8 GB of packages with GPU support; the Perch v2 model (~0.4 GB) on first use |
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
sudo apt install -y git curl ffmpeg gh
nvidia-smi        # GPU check; if "command not found" on WSL, update the Windows NVIDIA driver
```

## 3. Install uv and log in to GitHub

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
gh auth login     # GitHub.com → HTTPS → "Login with a web browser"; follow the code shown
gh auth setup-git # lets git use that login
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

Your browser opens http://localhost:8765 (on WSL the Windows browser; if not,
type the address in Chrome/Edge). Keep the window open; **Ctrl+C** stops Studio.

Shortcut (once):

```bash
echo "alias studio='~/repos/perch-hoplite-studio/.venv/bin/hoplite-studio serve'" >> ~/.bashrc
echo "alias studio-update='~/repos/perch-hoplite-studio/.venv/bin/hoplite-studio update'" >> ~/.bashrc
source ~/.bashrc
```

## 8. Updating

```bash
studio-update     # = hoplite-studio update
```

It downloads the latest version, makes the installed packages match
`uv.lock` (keeping GPU or CPU as installed), and tells you whether to
**restart Studio** or just **reload the page**. If it says you have local
changes, you edited files in the folder: keep a copy of anything you need,
then undo them (`git status` shows them; `git restore <file>` undoes one).

## 9. Your data

* On WSL, Windows drives are under `/mnt`: `C:\...` → `/mnt/c/...`, an external
  drive `E:` → `/mnt/e/...`. Studio's **Browse…** button has a **/mnt** shortcut.
* Reading audio from `/mnt/...` is slower than from Ubuntu's own folders; for
  big embedding jobs copy the audio into Ubuntu first (e.g. `~/audio/`).
* To use a database made on another computer: copy the whole database folder
  (it contains `hoplite.sqlite` and `usearch.index`), open it in Studio, and if
  the audio is in a different place, set it under **Database → Audio folder**.
* Databases, audio, classifiers and CSV results are never part of the GitHub
  repository; share them separately.

## Troubleshooting

| Problem | Fix |
|---|---|
| `wsl --list --verbose` shows VERSION 1 | `wsl --set-version Ubuntu-24.04 2` |
| `git clone` asks for a password / "not found" | run `gh auth login` and `gh auth setup-git`; ask to be invited to the repository |
| `nvidia-smi: command not found` in WSL | update the Windows NVIDIA driver; do not install one in Ubuntu |
| GPU list is `[]` after installing with `--extra gpu` | check `nvidia-smi`; then `wsl --shutdown` in PowerShell and reopen Ubuntu |
| Browser cannot connect | Studio must be running in the Ubuntu window; try http://127.0.0.1:8765 |
| "Address already in use" | another Studio is running; stop it, or `serve --port 8770` |
| Something odd after Windows sleep | `wsl --shutdown` in PowerShell, reopen Ubuntu, start Studio again |

## Without GitHub access

A `.tar.gz` of the folder works too: unpack it, then follow steps 5–7. Such
a copy cannot use `update`; get a new archive for new versions.
