"""Finding recordings on disk and cutting playable clips from them.

Clips are read from the ORIGINAL file at its native sample rate (e.g. 48 kHz),
not Perch's 32 kHz, so annotators hear the full frequency range.
"""

from __future__ import annotations

import dataclasses
import io
import pathlib
from typing import Any, Sequence

import numpy as np
import soundfile as sf


class AudioNotFoundError(FileNotFoundError):
  """The recording file is not where the DB says. Message is user-facing."""


def audio_base_paths(db: Any) -> list[str]:
  """Base folders recorded in the DB at embedding time (audio_sources)."""
  try:
    sources = db.get_metadata('audio_sources')
  except KeyError:
    return []
  return [g['base_path'] for g in sources.get('audio_globs', [])]


def resolve_recording_path(
    filename: str,
    base_paths: Sequence[str],
    override_root: str | pathlib.Path | None = None,
) -> pathlib.Path:
  """Finds a recording, trying the user's override folder first.

  Mirrors Hoplite's audio_loader (first base folder where the file exists),
  plus an override for when the audio was moved to another drive/computer.
  """
  candidates = []
  if override_root:
    candidates.append(pathlib.Path(override_root) / filename)
  candidates += [pathlib.Path(b) / filename for b in base_paths]
  for c in candidates:
    if c.is_file():
      return c
  tried = '\n  '.join(str(c.parent) for c in candidates) or '(no folders known)'
  raise AudioNotFoundError(
      f'Cannot find the audio file "{filename}". Looked in:\n  {tried}\n'
      'If the audio has moved, set the audio folder in Settings.')


@dataclasses.dataclass
class Clip:
  samples: np.ndarray  # float32 mono
  sample_rate: int
  start_s: float  # recording time of the first sample
  end_s: float
  recording_duration_s: float


def load_clip(path: str | pathlib.Path, start_s: float, end_s: float) -> Clip:
  """Reads [start_s, end_s) of a recording, clamped to the file's length."""
  with sf.SoundFile(str(path)) as f:
    sr = f.samplerate
    total = f.frames
    first = max(0, int(round(start_s * sr)))
    last = min(total, int(round(end_s * sr)))
    if last <= first:
      raise ValueError(
          f'Requested {start_s:.2f}-{end_s:.2f} s but the recording is only '
          f'{total / sr:.2f} s long.')
    f.seek(first)
    data = f.read(last - first, dtype='float32', always_2d=True)
  return Clip(samples=data.mean(axis=1),  # mix multichannel to mono
              sample_rate=sr, start_s=first / sr, end_s=last / sr,
              recording_duration_s=total / sr)


def boost(samples: np.ndarray, target_peak: float = 0.9) -> np.ndarray:
  """Peak-normalises quiet audio so faint calls are audible."""
  peak = float(np.max(np.abs(samples))) if samples.size else 0.0
  if peak <= 1e-9:
    return samples
  return samples * (target_peak / peak)


def to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
  buf = io.BytesIO()
  sf.write(buf, np.clip(samples, -1.0, 1.0), sample_rate, format='WAV',
           subtype='PCM_16')
  return buf.getvalue()


PERCH_DISPLAY_SR = 32000            # Perch Hoplite resamples to this for display
FREQ_TICKS_HZ = (256, 512, 1024, 2048, 4096, 8192)


def spectrogram_png(samples: np.ndarray, sample_rate: int,
                    max_freq_hz: float | None = None,
                    width_px: int = 1000, height_px: int = 340
                    ) -> tuple[bytes, dict[str, object]]:
  """A spectrogram drawn exactly like Perch Hoplite's notebooks.

  Uses Hoplite's own `pcen_melspec_display` (PCEN mel spectrogram, 160 mel
  bands, 10 ms hop, on audio resampled to 32 kHz) and the 'Greys' colormap
  (white background, dark = sound), on a mel frequency axis.

  The image has no axes and spans exactly the clip, so the browser can line
  up its own time axis, playhead and call markers. Returns (png, info) where
  info['ticks'] = [(hz, fraction of image height from the bottom), ...] for
  drawing the frequency labels, and info['top_hz'].
  max_freq_hz only crops the top of the image; it does not change the values.
  """
  import librosa  # pylint: disable=g-import-not-at-top
  import matplotlib  # pylint: disable=g-import-not-at-top
  matplotlib.use('Agg')
  from matplotlib import pyplot as plt  # pylint: disable=g-import-not-at-top
  from perch_hoplite.agile import embedding_display  # pylint: disable=g-import-not-at-top

  sr = PERCH_DISPLAY_SR
  if sample_rate != sr:
    samples = librosa.resample(samples.astype(np.float32), orig_sr=sample_rate, target_sr=sr)
  min_len = 4 * (sr // 100) + 1
  if len(samples) < min_len:
    samples = np.pad(samples, (0, min_len - len(samples)))
  spec = embedding_display.pcen_melspec_display(samples, sr)   # [frames, 160 mels]
  n_mels = spec.shape[1]
  nyquist = sr / 2
  # librosa's default mel bands (fmin=0, fmax=sr/2, Slaney): band edges are
  # evenly spaced in mel, so image height is linear in mel.
  edges_hz = librosa.mel_frequencies(n_mels=n_mels + 2, fmin=0.0, fmax=nyquist)
  top_hz = nyquist
  if max_freq_hz and 0 < max_freq_hz < nyquist:
    keep = int(np.searchsorted(edges_hz[1:-1], max_freq_hz, side='right'))
    keep = max(keep, 8)
    spec = spec[:, :keep]
    top_hz = float(edges_hz[keep])
  mel_top = librosa.hz_to_mel(top_hz)
  ticks = [(f, round(float(librosa.hz_to_mel(f) / mel_top), 4))
           for f in FREQ_TICKS_HZ if f < top_hz * 0.97]

  fig = plt.figure(figsize=(width_px / 100, height_px / 100), dpi=100)
  ax = fig.add_axes((0, 0, 1, 1))
  ax.imshow(spec.T, origin='lower', aspect='auto', cmap='Greys')
  ax.set_axis_off()
  buf = io.BytesIO()
  fig.savefig(buf, format='png', dpi=100)
  plt.close(fig)
  return buf.getvalue(), {'ticks': ticks, 'top_hz': round(top_hz)}
