"""The standardised species/sound list and its type-ahead search.

A project's list is a CSV with columns:
  label           Stored id (what goes in the DB). snake_case, never shown alone.
                  For species it is derived from the scientific name
                  ("Accipiter tachiro" -> "accipiter_tachiro"), which is more
                  stable than common names.
  display_name    What annotators see and search: the common name.
  category        biophony | geophony | anthropophony | other
  scientific_name Optional; also searchable.
  aliases         Optional, ';'-separated extra search words ("car;truck").

Each database gets its own list, `studio_labels.csv`, next to hoplite.sqlite,
so it can be edited in Excel. Annotators can only pick from it.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.resources
import pathlib
import re
from typing import Iterable

CATEGORIES = ('biophony', 'geophony', 'anthropophony', 'other')
DB_LABELS_FILENAME = 'studio_labels.csv'
_LABEL_RE = re.compile(r'^[a-z0-9]+(_[a-z0-9]+)*$')
_FIELDS = ('label', 'display_name', 'category', 'scientific_name', 'aliases')


def make_label_id(name: str) -> str:
  """"Accipiter tachiro" -> "accipiter_tachiro"; "Grey Crowned-Crane" -> ..."""
  return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')


def display_from_label_id(label: str) -> str:
  """'ant_stridulation_type_1' -> 'Ant stridulation type 1'."""
  text = label.replace('_', ' ').strip()
  return text[:1].upper() + text[1:]


@dataclasses.dataclass(frozen=True)
class LabelEntry:
  label: str
  display_name: str
  category: str = 'other'
  scientific_name: str = ''
  aliases: tuple[str, ...] = ()

  def search_terms(self) -> list[str]:
    # Order matters: index 0 (display name) is weighted highest.
    return [t.lower() for t in (self.display_name, self.scientific_name,
                                self.label.replace('_', ' '), *self.aliases) if t]

  def to_json(self) -> dict[str, object]:
    return {'label': self.label, 'display_name': self.display_name,
            'category': self.category, 'scientific_name': self.scientific_name}


class LabelListError(ValueError):
  pass


class LabelList:
  """An ordered, validated species/sound list with search."""

  def __init__(self, entries: Iterable[LabelEntry] = ()):
    self.entries: list[LabelEntry] = []
    self._by_label: dict[str, LabelEntry] = {}
    for e in entries:
      self.add(e)

  def add(self, entry: LabelEntry) -> None:
    if not _LABEL_RE.match(entry.label):
      raise LabelListError(
          f'"{entry.label}" is not a valid label id: use lowercase letters, '
          'digits and single underscores, e.g. "ant_stridulation_type_1".')
    if entry.label in self._by_label:
      raise LabelListError(f'"{entry.label}" is already in the list.')
    if entry.category not in CATEGORIES:
      raise LabelListError(
          f'"{entry.label}": category must be one of {", ".join(CATEGORIES)}.')
    if not entry.display_name.strip():
      raise LabelListError(f'"{entry.label}" needs a display name.')
    self.entries.append(entry)
    self._by_label[entry.label] = entry

  def extend(self, other: 'LabelList', skip_existing: bool = True) -> None:
    for e in other.entries:
      if skip_existing and e.label in self:
        continue
      self.add(e)

  def __contains__(self, label: str) -> bool:
    return label in self._by_label

  def __len__(self) -> int:
    return len(self.entries)

  def get(self, label: str) -> LabelEntry | None:
    return self._by_label.get(label)

  @property
  def labels(self) -> set[str]:
    return set(self._by_label)

  def search(self, query: str, limit: int = 10) -> list[LabelEntry]:
    """Type-ahead suggestions, best first.

    Ranking: a word starting with the query ("gos" -> African Goshawk) beats
    the query found mid-word ("hawk" -> Goshawk); common-name matches beat
    scientific-name and alias matches; ties keep list order. Every query
    word must match something.
    """
    words = query.lower().split()
    if not words:
      return self.entries[:limit]
    scored = []
    for i, e in enumerate(self.entries):
      terms = e.search_terms()
      total = 0
      for w in words:
        best = 0
        for rank, term in enumerate(terms):
          weight = 2 if rank == 0 else 1
          if any(tok.startswith(w) for tok in re.split(r"[\s_/\-()']+", term)):
            best = max(best, 10 * weight)
          elif w in term:
            best = max(best, 3 * weight)
        if not best:
          break
        total += best
      else:
        scored.append((-total, i, e))
    return [e for _, _, e in sorted(scored)[:limit]]

  def missing_from(self, db_labels: Iterable[str]) -> list[str]:
    """Labels already in a DB but not in this list."""
    return sorted(set(db_labels) - self.labels)

  # ---- loading -------------------------------------------------------------

  @classmethod
  def from_csv(cls, path: str | pathlib.Path) -> 'LabelList':
    with open(path, newline='', encoding='utf-8-sig') as f:
      return cls._from_rows(csv.DictReader(f), str(path))

  @classmethod
  def from_birdnet_labels(cls, path: str | pathlib.Path,
                          category: str = 'biophony') -> 'LabelList':
    """Reads a BirdNET labels file: one 'Scientific name_Common name' per line."""
    out = cls()
    with open(path, encoding='utf-8-sig') as f:
      for n, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
          continue
        sci, sep, common = line.partition('_')
        if not sep or not sci.strip() or not common.strip():
          raise LabelListError(
              f'{path}, line {n}: expected "Scientific name_Common name", '
              f'got "{line}".')
        try:
          out.add(LabelEntry(make_label_id(sci), common.strip(), category,
                             sci.strip()))
        except LabelListError as e:
          raise LabelListError(f'{path}, line {n}: {e}') from None
    return out

  @classmethod
  def _packaged(cls, name: str) -> 'LabelList':
    res = importlib.resources.files('hoplite_studio') / 'data' / name
    with res.open(newline='', encoding='utf-8') as f:
      return cls._from_rows(csv.DictReader(f), name)

  @classmethod
  def non_events(cls) -> 'LabelList':
    """Wind, rain, engines, livestock, 'background', etc."""
    return cls._packaged('non_event_labels.csv')

  @classmethod
  def default(cls) -> 'LabelList':
    """Sample species list followed by the non-event labels."""
    out = cls._packaged('sample_species.csv')
    out.extend(cls.non_events())
    return out

  @classmethod
  def for_database(cls, db_dir: str | pathlib.Path,
                   db_labels: Iterable[str] = ()) -> tuple['LabelList', list[str]]:
    """Loads a DB's studio_labels.csv, creating it from the default if needed.

    Labels already used in the DB but missing from the list are appended
    (display name made from the id) so old annotations stay selectable.
    Returns (list, labels that were appended).
    """
    path = pathlib.Path(db_dir) / DB_LABELS_FILENAME
    out = cls.from_csv(path) if path.exists() else cls.default()
    added = out.missing_from(db_labels)
    for label in added:
      out.add(LabelEntry(label, display_from_label_id(label), 'other'))
    if added or not path.exists():
      out.to_csv(path)
    return out, added

  @classmethod
  def _from_rows(cls, rows, source: str) -> 'LabelList':
    out = cls()
    for n, row in enumerate(rows, start=2):  # row 1 is the header
      try:
        out.add(LabelEntry(
            label=(row.get('label') or '').strip(),
            display_name=(row.get('display_name') or '').strip(),
            category=(row.get('category') or 'other').strip().lower(),
            scientific_name=(row.get('scientific_name') or '').strip(),
            aliases=tuple(a.strip() for a in (row.get('aliases') or '').split(';')
                          if a.strip()),
        ))
      except LabelListError as e:
        raise LabelListError(f'{source}, line {n}: {e}') from None
    return out

  def to_csv(self, path: str | pathlib.Path) -> None:
    with open(path, 'w', newline='', encoding='utf-8') as f:
      w = csv.writer(f)
      w.writerow(_FIELDS)
      for e in self.entries:
        w.writerow([e.label, e.display_name, e.category, e.scientific_name,
                    ';'.join(e.aliases)])
