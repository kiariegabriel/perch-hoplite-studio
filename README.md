# Perch Hoplite Studio

A point-and-click interface for [Perch Hoplite](https://github.com/google-research/perch-hoplite)
agile modelling, for people who don't write code. You turn a folder of
recordings into a searchable database, find a sound by example, label what
you hear, and train a classifier that finds the sound across all your audio.
Everything runs in your web browser, on your own computer.

**The workflow, one tab per step:**

1. **Embed audio**: turn your recordings into a database.
2. **Agile modelling**: search for a sound, label the results, train a classifier, and run it.
3. **Review**: go back over earlier labels, or label random segments.

Studio uses Hoplite's database and trainer unchanged, so databases stay
compatible with Hoplite's own notebooks.

## Contents

- [Install](#install)
- [Start and stop Studio](#start-and-stop-studio)
- [Use Studio on a remote machine (VM)](#use-studio-on-a-remote-machine-vm)
- [Step 1: Embed audio (make a database)](#step-1-embed-audio-make-a-database)
- [Open a database](#open-a-database)
- [Step 2: Agile modelling](#step-2-agile-modelling)
- [Step 3: Review](#step-3-review)
- [Species list, exporting and clearing labels](#species-list-exporting-and-clearing-labels)
- [Models](#models)
- [What is stored where](#what-is-stored-where)
- [Command line reference](#command-line-reference)
- [How Studio differs from Hoplite, and why](#how-studio-differs-from-hoplite-and-why)
- [Development](#development) · [License and citation](#license-and-citation)

## Install

Step-by-step guide for Ubuntu, or Windows via WSL2:
**[docs/INSTALL_WSL.md](docs/INSTALL_WSL.md)**.

In short (Ubuntu 24.04; [uv](https://docs.astral.sh/uv/) installs Python 3.12):

```bash
git clone https://github.com/kiariegabriel/perch-hoplite-studio.git
cd perch-hoplite-studio
uv sync --locked --extra gpu --extra test   # or --extra cpu without an NVIDIA GPU
```

`uv.lock` fixes the exact version of every package, and Perch Hoplite is
pinned to a tested commit, so every computer runs the same set.

## Start and stop Studio

```bash
.venv/bin/hoplite-studio serve
```

Your browser opens Studio at http://localhost:8765. You don't need a
database to start: with none open, Studio shows **1 · Embed audio**, where
you make one, or you open an existing one (see [Open a database](#open-a-database)).

* **Type your name** (top right) before labelling. Every label records who
  made it.
* Studio runs only on this computer. Keep the terminal window open while you
  work.
* If port 8765 is already used by another program, Studio uses the next free
  one (8766, …) and prints the address. If Studio is already running, the
  browser simply opens it instead of starting a second copy.
* **To stop Studio, press Ctrl+C once** in its terminal window. It stops any
  running job, saves, and closes within a few seconds. Labels are saved the
  moment you make them.
* **To update:** stop Studio, run `.venv/bin/hoplite-studio update`, and start
  it again. Then reload the browser page with Ctrl+Shift+R.
* **Shortcuts:** `bash scripts/add_shortcuts.sh` (add `--no-browser` on a
  server) adds `perch_studio` (start) and `perch_studio_update` (update) to
  your shell.

## Use Studio on a remote machine (VM)

Studio can run on a more powerful computer, such as a cloud VM with a GPU,
while you use it from your own laptop's browser. Tested on an Azure VM
(Ubuntu, NVIDIA Tesla T4, AMD EPYC processor) reached over SSH.

1. **On the remote machine**, install exactly as above (in its own folder;
   it does not touch other Python environments or Jupyter kernels there),
   then start Studio without a browser:
   ```bash
   .venv/bin/hoplite-studio serve --no-browser
   ```
   (or `bash scripts/add_shortcuts.sh --no-browser` once, then `perch_studio`).
2. **On your laptop**, open an SSH tunnel and keep that terminal open:
   ```bash
   ssh -L 8765:localhost:8765 <user>@<vm-address>
   ```
   then open http://localhost:8765 in your laptop's browser. If a Studio on
   your laptop already uses 8765, use `-L 8780:localhost:8765` and open
   http://localhost:8780. VS Code Remote-SSH port forwarding works too.
3. **Updating** the remote copy: stop it (Ctrl+C), `perch_studio_update`,
   start it, then Ctrl+Shift+R in the browser. The tunnel can stay open: it
   forwards to whatever runs on the VM's port 8765.

**Security.** Studio has no login: whoever can reach its address can use it
with the permissions of the account that started it (see folder names, play
audio files, add or delete labels). It therefore listens only on the machine
itself (`127.0.0.1`); the SSH tunnel brings it to your laptop through your
existing SSH login, and to nobody else.
* Never start it with `--host 0.0.0.0` on a VM, and never open its port in a
  firewall or network security group.
* People who can log into the VM (or run notebooks on it) can reach a Studio
  running there; if they have their own, more limited accounts, stop Studio
  when you are not using it.
* Studio sends nothing out; only downloads (packages, models, updates) leave
  the VM.
* A shared Studio for several people needs a proper login in front of it
  (e.g. an authenticating proxy). Set that up with whoever administers the VM.

The browser keeps Studio's memory (recent databases, forms, the review queue)
separately for each machine, so a local Studio and a remote one at the same
address do not mix their paths.

## Step 1: Embed audio (make a database)

Embedding runs a model over your recordings and stores a short numeric
"fingerprint" (an embedding) for every few seconds of audio. Searching and
classifiers work on these fingerprints, which is why it must be done first.
It takes a while (about real time on a CPU with Perch v2, much faster with a
GPU) but only once.

1. **Audio to embed.** Choose the folder with your recordings (**Browse…**)
   and press **Check files**. Studio counts the files, hours, file types and
   sample rates, lists files it cannot read, and detects dates in file names.
   * **Which files:** leave it empty to use **all audio files** (.wav, .flac,
     .mp3, .ogg, .aiff, in any letter case: `.wav`, `.WAV`, `.Wav`) in the
     folder and every subfolder, at any depth. Other files (.txt, images,
     unsupported types such as .m4a) are left out and listed, and so are
     hidden files (names starting with `.`, e.g. macOS `._REC001.WAV` copies).
     To narrow down, type a pattern: `*` = any name, `**/` = any subfolder
     depth, e.g. `site_A/**/*.WAV`. A typed pattern is case-sensitive.
   * **Deployments** (sites or recorders) are the **first-level subfolders** of
     the folder you choose, so choose the folder whose subfolders are your sites.
   * If the same recording exists in two types (`REC001.WAV` and
     `REC001.flac`), Studio warns: both would be embedded.
2. **Model.** Perch v2 is the default. See [Models](#models).
3. **Where to save the database.** Choose a folder for the new database and a
   dataset name (letters, digits, `-`, `_`).
4. **Start embedding.** The progress card shows chunks done and the time
   left. The run continues inside Studio, so you can reload or close the page,
   or use other tabs meanwhile.
   * **Stop** keeps everything done so far. Start again with the same settings
     to continue: finished chunks are skipped.
   * When it finishes, press **Open this database for agile modelling**.

**Adding more audio later.** Choose the same database folder and model.
Labels, reviews and classifiers in the database are kept.

| New recordings are… | Use |
|---|---|
| in the **same folder** (e.g. new site folders) | the same folder and the **same dataset name**; only new files are embedded |
| in a **different folder** | that folder and a **new dataset name** |
| the same recordings **moved** to another drive | the new folder and the **same dataset name** |

Studio keeps one folder per dataset name, and warns you when a choice would
point a dataset at the wrong folder or embed recordings a second time.
Classifier results (CSV files) cover only the audio that existed when you
ran them, so run the classifier again for the new audio.

**While a database is being embedded**, its folder contains
`EMBEDDING_IN_PROGRESS.txt`. Studio won't open that database until the run
ends. Don't open it in other programs either (a Hoplite notebook, a script,
or a second Studio): two programs writing one database can lose work. The
file is removed when the run ends; a file left by a crash is ignored
automatically.

**Speed tips.** Keep the database on a fast local disk. On Windows/WSL,
keep it in Ubuntu's own folders (e.g. `~/dbs/`) even if the audio stays on
`/mnt/c/...`.

**Memory for large databases.** The search index (`usearch.index`) holds
windows × numbers per window × 2 bytes:

| Model | Per 1,000 hours of audio |
|---|---|
| Perch v2 (5 s windows, 1,536 numbers) | ≈ 2.2 GB |
| BirdNET 3.0 (3 s windows, 1,280 numbers) | ≈ 3.1 GB |
| BirdNET 2.4 (3 s windows, 1,024 numbers) | ≈ 2.5 GB |

* **Searching, labelling, training and running classifiers** read the index
  from disk as needed (Hoplite opens it memory-mapped). Studio itself then
  needs little memory; the operating system keeps the parts in use cached
  and gives that memory back when it is short. Measured on a 3.25 GB index:
  opening took 0.1 s and 0.08 GB, a search 0.01 s, and a scan of every
  window (as for classifier reviews) 7 s and 0.14 GB.
* **Embedding** (making a database, adding audio, or continuing a stopped
  run) keeps the whole index in Studio's own memory, growing to its full
  size: allow that plus a few GB. For example, 4,100 hours with BirdNET 3.0
  is a 13.4 GB index, so embedding into it needs about 16 GB or more. If the
  computer has less, split the project into several databases (e.g. by
  season or site group). On Windows, WSL gets only half of the computer's
  memory by default; see [docs/INSTALL_WSL.md](docs/INSTALL_WSL.md#9-your-data-on-wsl)
  for raising it.

## Open a database

The **Database** card (or, once a database is open, the database name in the
toolbar → **📂 Open another database…**) opens any folder that contains
`hoplite.sqlite`, including databases made with Hoplite's notebooks.

* **The first time** a database is opened, Studio asks you to **Prepare
  database**. This adds columns for call times, notes and other sounds.
  Existing labels are kept and notebooks keep working. Back up the database
  first if it's your only copy.
* **If the audio has moved** (another drive or computer), open the database,
  click its name in the toolbar → **⚙ Details & audio folder…**, and enter
  the folder where the recordings are now. Searching works without the audio;
  listening needs it.
* The toolbar under the header shows the open database, its size, and the
  **📋 Species list**, **⬇ Export labels** and **🗑 Clear labels** buttons.

## Step 2: Agile modelling

1. **Search for a sound** in one of three ways:
   * **an example clip**: **Choose a file…** with the sound (it is read
     where it is; nothing is copied), then click its spectrogram or drag the
     slider to pick the window that contains the sound. The clip is embedded
     with the database's model.
   * **the average of everything labelled "yes" so far**, to find more of the
     same, or
   * **🔍 Find similar** on any segment while you are labelling.
2. **Label the results.** Choose between two views:
   * **List** view gives the full form: is the sound present, exact call
     times, other sounds in the segment, notes, and "I've labelled everything I
     can hear".
   * **Grid** view gives quick Yes/No/Unsure answers, keeping any details
     already entered.
3. **Train a classifier** on everyone's Yes/No answers. Tick the sounds to
   include; each needs some "yes" and some "no" answers. Studio uses
   Hoplite's linear classifier and saves it in the database folder
   (`studio_classifiers/`, with a report).
4. **Use the classifier:**
   * **Review highest scores** or **Review around logit**. Labelling the
     uncertain segments (logit 0 = 50% sure) improves the next classifier the
     fastest.
   * **Run on all audio → CSV**: writes one row per segment and sound above the
     chosen threshold (`studio_inference/`).

How answers become training labels:

* A call with exact times counts for a window only if at least 0.5 s of it
  (or half the call, if shorter) falls inside the window.
* "I've labelled everything" turns every unlisted sound into a "no" for that
  segment.
* Evaluation holds out whole recordings, and scores each sound only where it
  has an answer.

## Step 3: Review

Go back over segments chosen *without* a search:

* **Segments that already have a label**: add exact call times or other
  sounds to earlier Yes/No labels, or check someone else's labels.
* **Random segments**: list everything you hear ("I've labelled everything").
  This gives honest "no" examples that a search would never show, and
  optionally asks about one specific sound.

**Resume where I stopped** continues an unfinished review.

## Species list, exporting and clearing labels

**📋 Species list.** Each database has its own list of sounds
(`studio_labels.csv` next to `hoplite.sqlite`). A new database starts with
general sound classes (wind, rain, engine, silence, …) plus any labels
already in it. Species are region-specific, so each project adds its own:

* **＋ Add a new sound** at the bottom of any species search box. For an
  animal, the scientific name is required and becomes the permanent id
  (`Crocuta crocuta` → `crocuta_crocuta`). Similar entries are suggested, and
  exact duplicates are refused.
* **Load a list from a file**: a CSV (`display_name` or "common name",
  `scientific_name`, optional `category`, `aliases`; a template is offered) or
  a BirdNET labels file. A preview shows what will change. Loading only adds;
  nothing is removed or renamed.
* **Load example list (Kenya)**: 164 Kenyan birds plus lion, spotted hyena and
  African savanna elephant.
* **Remove** an entry added by mistake. This is refused while labels use it.

Annotators search by common name, scientific name or other names. Clicking an
empty search box lists the sounds **used in this database** first (for
example labels made in a Hoplite notebook, which are added to the list
automatically), then the others; type to search the whole list. The CSV can
also be edited in Excel; Studio notices the change.

**⬇ Export labels** downloads every label as a CSV spreadsheet.

**🗑 Clear labels** deletes labels in bulk, filtered by sound, annotator and
answer (yes/no/unsure). A preview shows what will go, and you confirm by
typing the sound's name. The deleted rows are first saved to `label_backups/`
in the database folder, and **Undo** puts them back. Segments marked "I've
labelled everything" that lose some of their labels also lose that mark, so a
cleared sound isn't treated as absent in training (Undo restores it too).

## Models

| Model | Best for | Window | Notes |
|---|---|---|---|
| **Perch v2** (default) | birds, insects, amphibians, mammals and more | 5 s | fast on a GPU; about real time on a CPU |
| **BirdNET 3.0** | birds plus other animals (11,709 species) | 3 s | downloads 345 MB on first use; fast even on a CPU |
| BirdNET 2.4 | birds | 3 s | runs on the CPU only |
| Perch v1 (perch_8) | birds | 5 s | older; for matching earlier work |
| SurfPerch | coral reefs, underwater sound | 5 s | |
| Multispecies whale | whales and other marine mammals | 5 s | |

A database holds one model. Embeddings from different models can't be mixed,
so Studio refuses to add audio with another model.

**BirdNET 3.0** ("BirdNET+ V3.0 Global 12K") runs the official ONNX file and
gives exactly what the official `birdnet` package gives.
* **Download:** the model is fetched from
  [Zenodo](https://zenodo.org/records/24362980) the first time you use it, and
  its SHA-256 checksum is verified. It is kept in
  `~/.cache/hoplite-studio/models/` (or `HOPLITE_STUDIO_MODEL_DIR`). For an
  offline computer, put `BirdNET+_V3.0_Global_12K_FP32.onnx` there yourself.
* **Licence:** the model is licensed Apache 2.0, with the BirdNET team's
  acceptable use policy. Studio does not include the model.
* **Hoplite's notebooks** can open a BirdNET 3.0 database made by Studio, but
  can't embed new query clips with it.

**GPU accuracy.** Studio turns off NVIDIA's reduced-precision TF32 maths,
so embeddings made on a GPU match those made on a CPU. A database embedded on
a GPU can therefore be searched from a laptop without one. BirdNET 3.0 also
compares GPU and CPU results on test sounds when it loads, and uses the CPU if
they differ. The terminal says which it uses.

## What is stored where

Everything lives in the database folder:

| File / folder | What it is |
|---|---|
| `hoplite.sqlite` | recordings, segments and labels (Hoplite's format) |
| `usearch.index` | the embeddings and the search index |
| `studio_labels.csv` | this database's species / sound list |
| `studio_classifiers/` | trained classifiers (`.pt`, Hoplite's format) and their reports (`.json`) |
| `studio_inference/` | CSV results of running a classifier on all audio |
| `label_backups/` | labels removed with **Clear labels** (restorable) |
| `EMBEDDING_IN_PROGRESS.txt` | only while an embedding run is writing |

Audio is not copied. The database remembers each recording's path inside the
folder it was embedded from.

**Labels** are rows in Hoplite's own `annotations` table (one row per sound per
reviewed segment), so Hoplite's notebooks can read them. Studio adds these
columns:

| Column | Meaning |
|---|---|
| `extent` | `call` = the annotator typed start/end times; `segment` = the row covers the whole segment |
| `segment_offsets` | the reviewed segment, `[start, end]` in recording seconds |
| `segment_id` | links all rows saved from one review |
| `exhaustive` | 1 = "I've labelled everything I can hear in this segment" |
| `note`, `segment_note` | free text about this sound / about the whole segment |
| `annotated_at` | when it was saved |
| `query_label` | what was being searched for when the row was saved in Agile modelling (empty from the Review tab and in older rows) |

`offsets` are always stored in recording time; the GUI shows times within the
segment (0–5 s). The annotator's name is Hoplite's `provenance`.

## Command line reference

All commands are `.venv/bin/hoplite-studio <command>` (or just
`hoplite-studio` if the environment is activated).

| Command | What it does |
|---|---|
| `serve` | start Studio and open the browser |
| `serve --db FOLDER` | start with this database open |
| `serve --audio-root FOLDER` | the audio now lives in FOLDER (the same as **Audio folder** in the GUI) |
| `serve --port N` | use exactly port N (an error if it is busy) |
| `serve --no-browser` | don't open a browser (on a remote machine reached through an SSH tunnel) |
| `update` | get the latest Studio and the matching packages |
| `migrate FOLDER` | prepare a database for Studio (the same as **Prepare database**) |
| `export-labels FOLDER [-o FILE]` | write all labels of a database to a CSV file |

## How Studio differs from Hoplite, and why

Studio uses Perch Hoplite's database, models and trainer as they are, and stays
compatible with Hoplite's notebooks. In a few places it changes how Hoplite is
*called*, because measurements showed a problem. "Upstream" says whether the
issue is still in Hoplite's own code (main branch, checked 2026-12-17). These
observations have not yet been reported to the Hoplite team.

| What Studio does differently | Why (what was observed) | Upstream |
|---|---|---|
| **Fast duplicate check** when writing to a database that already has the recording (every run after Stop/Start, and when adding audio) | Hoplite checks each new window against every stored window of the recording, one Python comparison per row while holding Python's lock. Writes were ~50× slower (about 390 vs 20,000 chunks/min). A real run on an RTX 3060 managed ~110 chunks/min after a restart, with the GPU idle most of the time, although the model alone ran at ~720 and loading at ~890 chunks/min. Studio applies Hoplite's exact rule (same recording, times within 1 µs) with one database query per recording, so the same windows are kept and skipped. A resumed test run went from 585 to 2,039 chunks/min. | still present |
| **Real resume**: chunks already in the database are skipped *before* loading and embedding | Hoplite has no resume step of its own: a second run over the same audio loads and embeds every chunk again and discards the duplicates only when writing. | Hoplite only skips at write time |
| **Silent windows become zeros** | Hoplite's peak normalisation divides with NumPy's `where=` but no `out=`, so windows with no signal (digital silence, or a constant value) are left "uninitialised" by NumPy's rules, and NumPy warns about it every time. In our tests they came out as zeros (800 tries), so we have **not** seen wrong embeddings; Studio makes zeros guaranteed. | still present |
| **No TF32 on NVIDIA GPUs, plus a GPU-vs-CPU check for BirdNET 3.0** | TF32 (reduced-precision maths on RTX 30xx and newer) made BirdNET 3.0 GPU embeddings differ from CPU ones: cosine ~0.999 on an RTX 4060, and as low as 0.56 on test noise on an RTX 3060, where batches of 24+ used TF32 even with it switched off in ONNX Runtime. In BirdNET-Analyzer, which uses the same model and default settings, TF32 changed 7 of 313 detections. Perch v2 is barely affected (0.999999), and costs about 8% more time with TF32 off. | Hoplite added its own BirdNET 3.0 on 2026-12-11; it runs with ONNX Runtime's defaults, i.e. TF32 **on** |
| **Perch chunks padded to one length** | Perch v2's GPU model compiles once for every new number of 5 s windows it is given (7.5–10.5 s each, vs 0.05 s for a size it has seen), so recordings of varied lengths spent most of their time compiling. Studio pads short chunks with silence to the full chunk length, and keeps only the real windows. Each window is computed on its own, so embeddings are identical; a 23-file test folder went from 89 s to 19 s. | still present |
| **Model calls one at a time on the GPU; no per-thread database copies** | Hoplite's 8 parallel model calls used ~5.5 GB of GPU memory vs ~2.4 GB, were slower (~170 s vs ~100 s for 6.1 h of audio), and can run out of memory. Each audio thread also opened its own database copy, loading the whole search index again. TensorFlow takes only the GPU memory it needs. | still present |
| **"All audio files"**: every audio type and letter case, at any folder depth, with hidden files skipped | Hoplite takes one file pattern per dataset, and a pattern is case-sensitive (`*.wav` misses `.WAV`). Studio lists the files itself and passes them to Hoplite's normal chunking. | by design |
| **In-use marker** `EMBEDDING_IN_PROGRESS.txt` while a database is being written | Two programs writing one database each keep their own copy of the search index in memory, and the last one to save overwrites the other's additions. | not in Hoplite |
| **Saves on Ctrl+C**; files that produce no embeddings are listed | Hoplite saves every 128 batches (4,096 chunks), so a hard stop could lose that much work, and it skips unreadable files silently. | not in Hoplite |
| **Training labels from call times** | A call counts for a window only if ≥ 0.5 s of it (or half the call) is inside, where Hoplite's `Window.intersects` also counts windows that merely touch it. Evaluation holds out whole recordings, and weak negatives come only from unlabelled windows (Hoplite's trainer also draws them from the evaluation windows). | by design |

**Tried and not kept:** reading each recording into memory once, instead of
Hoplite's chunk-by-chunk reading. Embeddings were identical and loading was
2.4× faster on a local disk, but on WSL's `/mnt/c` it was *slower* (630 vs
888 chunks/min, because one thread read a whole file while the others waited)
and loading turned out not to be the bottleneck. It was reverted; Studio reads
audio exactly as Hoplite does.

None of these changes alter what a model computes. Where a change could, the
embeddings were compared bit for bit with Hoplite's own path (identical), or
with the CPU (TF32).

## Development

```bash
.venv/bin/python -m pytest tests     # 188 tests; browser checks: tests/browser/README.md
```

Studio loads `ml_dtypes` (TensorFlow's small number types) before `usearch`
(see `src/hoplite_studio/__init__.py`): usearch's NumKong library registers
overlapping NumPy types, and the other order crashed Python on an AMD EPYC
processor. Keep that import first.

To upgrade Hoplite or other packages: change `pyproject.toml`, run `uv lock`,
run the tests, then commit.

## License and citation

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Copyright 2026 Natural State. Built on
[Perch Hoplite](https://github.com/google-research/perch-hoplite) (Apache 2.0).

If you use Studio in your work, please cite it: GitHub's **"Cite this
repository"** button uses [CITATION.cff](CITATION.cff).
