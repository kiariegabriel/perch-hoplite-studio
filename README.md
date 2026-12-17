# Perch Hoplite Studio

A GUI and richer annotation layer for [Perch Hoplite](https://github.com/google-research/perch-hoplite)
agile modelling, aimed at annotators without a programming background.

Status: **all four steps done**. Tabs, in workflow order: **1 · Embed audio → 2 · Agile modelling → 3 · Review**.

## Annotation model

Everything lives in Hoplite's own `annotations` table (one row per sound per
reviewed segment), so stock Hoplite notebooks keep working. Studio adds columns:

| column | meaning |
|---|---|
| `extent` | `call` = annotator typed start/end; `segment` = row covers the whole segment |
| `segment_offsets` | the reviewed segment, `[start, end]` in recording seconds |
| `segment_id` | links all rows saved from one review |
| `exhaustive` | 1 = "I've labelled everything I can hear in this segment" |
| `note`, `segment_note` | free text about this sound / about the whole segment |
| `annotated_at` | save time |
| `query_label` | (schema v2) what was being searched for when the row was saved in Agile modelling, e.g. a Lion row saved while reviewing hyena results; empty from the Review tab and in older rows |

`offsets` are always stored in **recording time**; the GUI shows times
relative to the segment (0–5 s). Annotator = Hoplite's `provenance`.

## Install

Full step-by-step guide (Ubuntu, or Windows via WSL2): **[docs/INSTALL_WSL.md](docs/INSTALL_WSL.md)**.

In short (Ubuntu 24.04, Python 3.12 via [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/kiariegabriel/perch-hoplite-studio.git
cd perch-hoplite-studio
uv sync --locked --extra gpu --extra test   # or --extra cpu without an NVIDIA GPU
.venv/bin/hoplite-studio serve              # opens http://localhost:8765 (or the next free port)
.venv/bin/hoplite-studio update             # later: get the latest version
```

`uv.lock` fixes the exact version of every package (and Perch Hoplite is pinned
to a tested commit in `pyproject.toml`), so every computer runs the same set.
To upgrade Hoplite or other packages: change `pyproject.toml`, run `uv lock`,
run the tests, then commit and push.

## Start the GUI

```bash
hoplite-studio serve --db /path/to/db_folder        # opens http://localhost:8765 (or the next free port)
hoplite-studio serve --audio-root /new/audio/place  # if the audio has moved
```

The server listens on this computer only. On an Azure VM, connect with an SSH
tunnel: `ssh -L 8765:localhost:8765 <vm>` then open http://localhost:8765.
The second number is the port Studio printed on the VM; the first is the
port on your computer (pick a free one, e.g. `ssh -L 8780:localhost:8765 <vm>`
and open http://localhost:8780, if a local Studio already uses 8765).

If port 8765 is already taken (for example by a VS Code or SSH port forward
to a VM), Studio uses the next free port (8766, …) and says so. If a Studio
is already running, it is opened in the browser instead of starting a second
one. `--port N` asks for one port exactly (an error if it is busy).

## Review tab

Go back over segments chosen without a search: add exact call times or other
species to earlier labels, check other people's labels, or survey random
segments ("I've labelled everything"; honest "no" examples).

## Agile modelling tab

1. **Search** with an uploaded example clip (embedded with the DB's model,
   e.g. Perch v2), the average of segments already labelled "yes", or any
   segment via **🔍 Find similar** while labelling.
2. **Label the results** in the same tab: *List* view (full form: call
   times, other species, "labelled everything") or *Grid* view (quick
   Yes/No/Unsure that keeps any details already entered).
3. **Train** a linear classifier (Hoplite's trainer) on everyone's answers,
   then review its highest-scoring or borderline segments, or run it on all
   audio to a CSV (`studio_inference/`). Classifiers are saved in
   `studio_classifiers/` in Hoplite's format (`.pt`) plus a `.json` report.

How answers become training labels (differs from the Hoplite notebook):

* A call with exact times counts for a window only if at least 0.5 s of it
  (or half the call, if shorter) is inside. Notebook labels apply only to
  their own window; Hoplite's `Window.intersects` also counts neighbours
  that merely touch.
* "I've labelled everything" makes every unlisted label a "no" for that segment.
* Evaluation holds out whole recordings, scores each label only where it
  has an answer, and weak negatives come only from unlabelled windows
  (Hoplite's trainer also draws them from the evaluation windows).

## Embed audio tab

Choose the folder with the recordings (**Browse…**), press **Check files**
(counts files/hours per file type, detects dates in file names),
pick a model, choose where to save the database, and **Start embedding**.

* **Which files:** leave it empty to embed **all audio files** (.wav, .flac,
  .mp3, .ogg, .aiff, in any letter case: `.wav`, `.WAV`, `.Wav`) in the folder
  and **every subfolder, at any depth**. Other files (.txt, .csv, images, and
  types Studio cannot read such as .m4a) are left out and listed; hidden files
  (names starting with `.`, e.g. macOS `._REC001.WAV` copies) are always left
  out. Each file is stored by its path inside the chosen folder
  (`site_A/2024-03/REC001.WAV`). A recording present in two types
  (`REC001.WAV` and `REC001.flac`) is flagged, since both would be embedded.
  To narrow down, type a pattern instead: `*` = any name, `**/` = any
  subfolder depth, e.g. `**/*.flac` or `site_A/*.WAV`; a typed pattern is
  case-sensitive.

* **Deployments = first-level subfolders** of the chosen folder, so choose
  the folder whose subfolders are your sites/recorders.
* **Stop** keeps everything done so far; start again with the same settings
  to continue (finished chunks are skipped, not re-embedded). Closing Studio
  with **Ctrl+C** does the same: it stops a running embedding, saves it, then
  closes (Hoplite itself only saves every 128 batches, so a hard stop could
  lose up to 4,096 chunks of work). **One Ctrl+C is enough at any time**: a
  "Check files" or folder listing in progress stops at once, and Studio never
  waits more than 10 s for an open request. Pressing again closes at once
  (still saving the database first).
* To add more audio later, choose the same database folder and model.
  Labels, reviews and classifiers already in the database are kept; if the
  database is open in Studio it is closed during the run and reopened after.
  New files in the **same folder**: use the same dataset name (only the new
  files are embedded). Recordings in **another folder**: use a **new dataset
  name**. Studio keeps one folder per dataset name, so reusing a name with
  another folder means "the audio moved there" and is warned about.
  Using a new name for a folder that is already in the database (or a folder
  inside/around it) would embed those recordings a second time; Studio warns.
  Classifier scores for the new audio need the classifier to be run again.
* While a database is being embedded, Studio will not open it; do not open
  it in other programs either (a Hoplite notebook, a script, or a second
  Studio started with another `--port`). Each program keeps its own copy of
  the search index in memory, and the last one to save would overwrite the
  other's additions.
  During a run the database folder holds `EMBEDDING_IN_PROGRESS.txt`; every
  Studio refuses to open or embed into a database with this file, and it is
  removed when the run ends. A file left by a crash is ignored automatically
  on the same computer (its process is gone); you may also delete it.
* Models offered: Perch v2 (default), BirdNET 3.0, BirdNET 2.4, Perch v1,
  SurfPerch, multispecies whale. Without a GPU, Perch v2 embeds at roughly real
  time; BirdNET 3.0 is much faster on a CPU (see below).

### BirdNET 3.0

BirdNET 3.0 ("BirdNET+ V3.0 Global 12K", 11,709 species, mostly birds) looks
at **3 s windows at 32 kHz** and gives 1,280 numbers per window. Studio runs
the official ONNX file with ONNX Runtime and gets exactly what the official
`birdnet` package gets (checked: cosine similarity 1.0 on real recordings).

* **First use downloads the model** (345 MB) from
  [Zenodo](https://zenodo.org/records/24362980) and checks its SHA-256. It is
  kept in `~/.cache/hoplite-studio/models/` (set `HOPLITE_STUDIO_MODEL_DIR` to
  use another folder). Offline computer: put `BirdNET+_V3.0_Global_12K_FP32.onnx`
  in that folder yourself.
* **GPU:** used when there is one (`onnxruntime-gpu`, which uses the CUDA 12
  libraries TensorFlow installs), but only after a check: when the model
  loads, Studio embeds test sounds on the GPU and on the CPU and uses the
  CPU if they differ. Studio also forbids NVIDIA's reduced-precision TF32
  maths (`NVIDIA_TF32_OVERRIDE=0`): on an RTX 3060 it otherwise changed
  BirdNET 3.0 embeddings for batches of 24+ segments. Embeddings made on a
  GPU therefore match those made on a CPU. Without one it runs on the CPU, still
  fast: 21 minutes of audio took 11 s on a 20-thread laptop CPU (i9-13900H).
* The database records the model as `birdnet_v3.0`. Hoplite's own notebooks do
  not know this model, so they can open such a database but cannot embed new
  query clips with it; Studio can.
* The model is licensed Apache 2.0 with the BirdNET team's acceptable use
  policy (see the Zenodo page). Studio does not include the model; it downloads it.

Differences from Hoplite's notebook embedding: model calls run one at a time
on the GPU (benchmark on an 8 GB RTX 4060, 6.1 h of audio: ~100 s and ~2.4 GB
one-at-a-time vs ~170 s and ~5.5 GB with Hoplite's 8 parallel calls; parallel
calls can also run out of memory when another process shares the GPU); no per-thread
copies of the database; files that produce no embeddings are listed;
TensorFlow only takes the GPU memory it needs (`TF_FORCE_GPU_ALLOW_GROWTH`).

* **One input size for Perch models.** Perch v2's GPU model is compiled once
  for every new number of 5 s windows it is given, which takes several
  seconds of CPU time (7.5–10.5 s on an RTX 4060; a size it has seen takes
  0.05 s). Recordings of many different lengths therefore spent most of their
  time compiling. Studio pads each chunk of a Perch-family model (Perch v2,
  Perch v1, SurfPerch) with silence to the full chunk length and keeps only
  the real windows, so the model compiles once. Embeddings are identical; the
  23-file lion/hyena test folder went from 89 s to 19 s on an RTX 3060.
* **Fast duplicate check when adding to a database.** When a recording is
  already in the database (every recording after Stop and Start, because a
  run registers all recordings when it begins, and when adding to an
  existing database), Hoplite checks each new window against all stored
  windows of that recording with a Python comparison per row, holding
  Python's lock meanwhile. That made database writes about 50× slower and
  starved the GPU (a WSL RTX 3060 run managed ~110 chunks/min after a
  Stop/Start, while the model alone ran at ~720 and loading at ~890). Studio reads a recording's windows once and compares them in
  numpy with Hoplite's exact rule (same recording, offsets within 1e-6), so
  the same windows are skipped; a resumed test run went from 585 to 2,039
  chunks/min.
* **No TF32 on the GPU.** NVIDIA's reduced-precision TF32 maths (on RTX 30xx
  and newer) can make GPU embeddings differ from CPU embeddings. Studio turns
  it off for every model (`NVIDIA_TF32_OVERRIDE=0`; set it yourself to
  override), so a database embedded on a GPU can be searched from a laptop
  without one. Cost: Perch v2 about 8% slower; see BirdNET 3.0 above for why
  it matters.

## Species / sound list

Each database has its own `studio_labels.csv` next to `hoplite.sqlite`
(columns: `label, display_name, category, scientific_name, aliases`). A new
database starts with the **sound classes only** (wind, rain, engine, silence,
anthropophony, geophony, biophony, …; `src/hoplite_studio/data/non_event_labels.csv`)
plus any labels already used in it. Species are region-specific, so each
project adds its own:

* **＋ Add a new sound**: at the bottom of any species search box. For an
  animal the scientific name is required (it becomes the permanent id,
  `Crocuta crocuta` -> `crocuta_crocuta`); exact duplicates are refused and
  similar entries are suggested ("Use this"). Guidelines are in the form.
* **Species list → Load a list from a file**: a CSV (`display_name` or
  "common name", `scientific_name`, optional `category`, `aliases`; a template
  is offered) or a BirdNET labels file (`Scientific name_Common Name` per
  line). A preview shows what will change. Loading only adds: nothing is
  removed or renamed; an entry with the same id or scientific name gains the
  new names as search words.
* **Load example list (Kenya)**: 164 Kenyan birds plus lion, spotted hyena and
  African savanna elephant.

* **Remove an entry** added by mistake (Species list panel); refused while
  any labels use it.

The file can also be edited in Excel; Studio notices the change. Annotators
search by common name, scientific name or other names.

## Database toolbar

Under the green header, a toolbar shows the open database (click its name
for the folder path, recent databases, "Open another database…" and the
audio-folder settings), its size, and **📋 Species list**, **⬇ Export
labels** and **🗑 Clear labels**. It stays at the top while scrolling; ▴
minimises it to just the database name (remembered by the browser).

## Clearing labels

**🗑 Clear labels** in the database toolbar deletes labels in bulk, filtered by
class, annotator and answer (yes/no/unsure). Clearing a class removes every
label of that class, whether it was the search target or noted as another
sound, and leaves the other classes alone. An option also removes the other
sounds saved in the same reviews; the preview lists them. You confirm by
typing the class name (or `DELETE`). Before deleting, the rows are saved to
`label_backups/` in the database folder (a restorable `.json` and a readable
`.csv`); **Undo** puts them back. Segments marked "I've labelled everything"
that lose only some labels have that mark removed (restored by Undo), so a
cleared class is not treated as absent in training.

Since schema v2, each label saved from an Agile-modelling search also records
what was being searched for (`query_label`). Older labels have it empty.
Databases from older Studio versions are upgraded automatically when opened
(one empty column is added; notebooks are unaffected).

## Prepare a database

```bash
hoplite-studio migrate /path/to/db_folder     # folder containing hoplite.sqlite
```

Safe to run twice. Existing labels become `extent='segment'`, `exhaustive=0`.
Back up first if it's your only copy.

## How Studio differs from Hoplite, and why

Studio uses Perch Hoplite's database, models and trainer as they are, and stays
compatible with Hoplite's notebooks. In a few places it changes how Hoplite is
*called*, because measurements showed a problem. "Upstream" says whether the
issue is still in Hoplite's own code (main branch, checked 2026-12-17). These
observations have not yet been reported to the Hoplite team.

| What Studio does differently | Why (what was observed) | Upstream |
|---|---|---|
| **Fast duplicate check** when writing to a database that already has the recording (every run after Stop/Start, and when adding audio) | Hoplite checks each new window against every stored window of the recording, one Python comparison per row while holding Python's lock. Writes were ~50× slower (about 390 vs 20,000 chunks/min). A real run on an RTX 3060 managed ~110 chunks/min after a restart, with the GPU idle most of the time, although the model alone ran at ~720 and loading at ~890 chunks/min. Studio applies Hoplite's exact rule (same recording, times within 1 µs) with one database query per recording, so the same windows are kept and skipped. | still present |
| **Real resume**: chunks already in the database are skipped *before* loading and embedding | Hoplite has no resume step of its own: a second run over the same audio loads and embeds every chunk again and discards the duplicates only when writing. | Hoplite only skips at write time |
| **Silent windows become zeros** | Hoplite's peak normalisation divides with NumPy's `where=` but no `out=`, so windows with no signal (digital silence, or a constant value) are left "uninitialised" by NumPy's rules, and NumPy warns about it every time. In our tests they came out as zeros (800 tries), so we have **not** seen wrong embeddings; Studio makes zeros guaranteed. | still present |
| **No TF32 on NVIDIA GPUs, plus a GPU-vs-CPU check for BirdNET 3.0** | TF32 (reduced-precision maths on RTX 30xx and newer) made BirdNET 3.0 GPU embeddings differ from CPU ones: cosine ~0.999 on an RTX 4060, and as low as 0.56 on test noise on an RTX 3060, where batches of 24+ used TF32 even with it switched off in ONNX Runtime. In BirdNET-Analyzer, which uses the same model and default settings, TF32 changed 7 of 313 detections. Perch v2 is barely affected (0.999999). | Hoplite added its own BirdNET 3.0 on 2026-12-11; it runs with ONNX Runtime's defaults, i.e. TF32 **on** |
| **Perch chunks padded to one length** | Perch v2's GPU model compiles once for every new input length (7.5–10.5 s each); recordings of varied lengths spent most of their time compiling. Embeddings are identical; a test folder went from 89 s to 19 s. | still present |
| **Model calls one at a time on the GPU; no per-thread database copies** | Hoplite's 8 parallel model calls used ~5.5 GB of GPU memory vs ~2.4 GB, were slower (~170 s vs ~100 s for 6.1 h of audio), and can run out of memory. Each audio thread also opened its own database copy, loading the whole search index again. | still present |
| **"All audio files"**: every audio type and letter case, at any folder depth, with hidden files skipped | Hoplite takes one file pattern per dataset, and a pattern is case-sensitive (`*.wav` misses `.WAV`). Studio lists the files itself and passes them to Hoplite's normal chunking. | by design |
| **In-use marker** `EMBEDDING_IN_PROGRESS.txt` while a database is being written | Two programs writing one database each keep their own copy of the search index in memory, and the last one to save overwrites the other's additions. | not in Hoplite |
| **Saves on Ctrl+C** | Hoplite saves every 128 batches (4,096 chunks); a hard stop could lose that much work. | not in Hoplite |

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
python -m pytest tests     # 181 tests; browser checks: tests/browser/README.md
```

## License and citation

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Copyright 2026 Natural State. Built on
[Perch Hoplite](https://github.com/google-research/perch-hoplite) (Apache 2.0).

If you use Studio in your work, please cite it: GitHub's **"Cite this
repository"** button uses [CITATION.cff](CITATION.cff).
