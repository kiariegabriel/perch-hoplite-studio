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
so it can be edited in Excel. A new database starts with the sound classes only
(wind, rain, engine, silence, ...); species are added in Studio as they are
heard ("+ Add a new sound", see `check_new_entry`) or loaded from a file
(`parse_list_file` + `plan_merge`). Annotators pick from the list.
"""

from __future__ import annotations

import csv
import dataclasses
import difflib
import importlib.resources
import io
import os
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
            'category': self.category, 'scientific_name': self.scientific_name,
            'aliases': list(self.aliases)}

  @property
  def is_placeholder(self) -> bool:
    """Made by Studio for a label found in the DB but missing from the list."""
    return not self.scientific_name and self.display_name == display_from_label_id(self.label)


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

  def browse(self, used: Iterable[str], limit: int = 50) -> tuple[list[tuple[LabelEntry, bool]], int]:
    """What an empty search box shows: (entry, used) pairs and the list size.

    Sounds already labelled in this database come first (most likely what
    the annotator wants; e.g. labels from a notebook, which are appended to
    the end of the list), then the rest in list order.
    """
    used = set(used)
    first = [e for e in self.entries if e.label in used]
    rest = [e for e in self.entries if e.label not in used]
    return [(e, True) for e in first][:limit] + [(e, False) for e in rest][:max(0, limit - len(first))], len(self.entries)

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
    """What a new database starts with: the sound classes only. Species are
    region-specific, so each project adds its own."""
    return cls.non_events()

  @classmethod
  def example_kenya(cls) -> 'LabelList':
    """Built-in example list (Kenyan birds + lion, hyena, elephant) that can
    be loaded into a database like any other file."""
    return cls._packaged('sample_species.csv')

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
    """Writes the list; via a temporary file so a crash never leaves half a list."""
    path = pathlib.Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
      w = csv.writer(f, lineterminator='\n')
      w.writerow(_FIELDS)
      for e in self.entries:
        w.writerow([e.label, e.display_name, e.category, e.scientific_name,
                    ';'.join(e.aliases)])
    os.replace(tmp, path)

  def remove(self, label: str) -> None:
    self.entries = [e for e in self.entries if e.label != label]
    self._by_label.pop(label, None)

  def replace_entry(self, entry: LabelEntry) -> None:
    """Swaps in a new version of an entry with the same label (e.g. more aliases)."""
    i = next(i for i, e in enumerate(self.entries) if e.label == entry.label)
    self.entries[i] = entry
    self._by_label[entry.label] = entry


# ---------------------------------------------------------------------------
# Adding a sound in Studio, and loading a list from a file.

GUIDELINES = (
    'For an animal, always give the scientific name ("Genus species"). It becomes '
    'the permanent id, so labels from different people and projects match.',
    'Use the standard common name (e.g. from eBird or IUCN); put local names '
    '(e.g. "fisi") under Other names.',
    'Not sure of the species? Use "Bird (unidentified)", "Frog (unidentified)", '
    'etc. instead of inventing one.',
    'One entry per species: calls and songs are the same species; describe call '
    'types in the note.',
)
_SCI_RE = re.compile(r'^[A-Z][a-z-]+( [a-z-]+){1,2}$')  # Genus species [subspecies]


def _squash(text: str) -> str:
  return ' '.join((text or '').split())


def normalise_scientific(name: str) -> str:
  """'crocuta  CROCUTA' -> 'Crocuta crocuta'."""
  words = _squash(name).split(' ')
  if not words or not words[0]:
    return ''
  return ' '.join([words[0].capitalize()] + [w.lower() for w in words[1:]])


def _aliases(raw: str | Iterable[str]) -> tuple[str, ...]:
  items = raw.split(';') if isinstance(raw, str) else raw
  out = []
  for a in items:
    a = _squash(a)
    if a and a.lower() not in (x.lower() for x in out):
      out.append(a)
  return tuple(out)


def similar_entries(lst: LabelList, common: str = '', scientific: str = '',
                    aliases: Iterable[str] = (), limit: int = 6) -> list[dict[str, str]]:
  """Entries that may be the same sound, with the reason, strongest first."""
  common_l, sci_l = _squash(common).lower(), _squash(scientific).lower()
  typed = {t.lower() for t in (common_l, sci_l, *aliases) if t}
  found: dict[str, tuple[int, str]] = {}

  def note(e, score, reason):
    if e.label not in found or found[e.label][0] < score:
      found[e.label] = (score, reason)

  for e in lst.entries:
    disp, sci = e.display_name.lower(), e.scientific_name.lower()
    if sci_l and sci == sci_l:
      note(e, 100, 'same scientific name')
    if common_l and disp == common_l:
      note(e, 95, 'same common name')
    hit = typed & {a.lower() for a in e.aliases}
    if hit:
      note(e, 80, f'"{sorted(hit)[0]}" is already another name for it')
    if common_l and difflib.SequenceMatcher(None, common_l, disp).ratio() >= 0.8:
      note(e, 60, 'similar spelling')
    if sci_l and sci and difflib.SequenceMatcher(None, sci_l, sci).ratio() >= 0.85:
      note(e, 60, 'similar scientific name')
  # Plus ordinary search hits ("hyena" finds Striped Hyena), weakest.
  for q in (common_l, sci_l):
    if len(q) >= 3:
      for e in lst.search(q, limit=4):
        note(e, 10, 'similar name')
  ranked = sorted(found.items(), key=lambda kv: -kv[1][0])[:limit]
  return [{**lst.get(label).to_json(), 'reason': reason} for label, (_, reason) in ranked]


def check_new_entry(lst: LabelList, kind: str, common: str, scientific: str = '',
                    category: str = '', aliases: str | Iterable[str] = ''
                    ) -> dict[str, object]:
  """Validates a sound typed into the "Add a new sound" form.

  kind: 'species' (scientific name required; id from it) or 'other' (id from
  the common name). Returns {'label', 'entry' (None if errors), 'errors',
  'similar'}. Exact duplicates are errors; near matches are only listed.
  """
  common = _squash(common)
  sci = normalise_scientific(scientific)
  al = _aliases(aliases)
  errors = []
  if kind not in ('species', 'other'):
    errors.append('Choose whether this is a species or another sound.')
  if not common:
    errors.append('Give a common name (what annotators will see).')
  if kind == 'species':
    if not sci:
      errors.append('Give the scientific name, e.g. "Crocuta crocuta". It is the '
                    'permanent id that makes labels match across projects.')
    elif not _SCI_RE.match(sci):
      errors.append(f'"{sci}" does not look like a scientific name: use two words, '
                    '"Genus species", e.g. "Crocuta crocuta".')
    label = make_label_id(sci) if sci else ''
    category = category or 'biophony'
  else:
    label = make_label_id(common)
    category = category or 'other'
  if category not in CATEGORIES:
    errors.append(f'Group must be one of {", ".join(CATEGORIES)}.')
  similar = similar_entries(lst, common, sci, al)
  if label and label in lst:
    errors.append(f'Already in the list as "{lst.get(label).display_name}". Use that one.')
  for s in similar:
    if s['reason'] in ('same scientific name', 'same common name') and s['label'] != label:
      errors.append(f'"{s["display_name"]}" already has the {s["reason"][5:]}. Use that one, '
                    'or check the spelling.')
  entry = None
  if not errors and label:
    entry = LabelEntry(label, common, category, sci, al)
    try:
      LabelList().add(entry)   # the id and other basic rules
    except LabelListError as e:
      errors.append(str(e))
      entry = None
  return {'label': label, 'entry': entry, 'errors': errors, 'similar': similar}


def parse_list_file(data: bytes, filename: str = '') -> tuple[list[LabelEntry], list[str]]:
  """Reads an uploaded list: a Studio CSV, any CSV with common/scientific name
  columns, or a BirdNET labels file ("Scientific name_Common name" per line).
  Returns (entries, problems); bad lines are reported, not fatal."""
  try:
    text = data.decode('utf-8-sig')
  except UnicodeDecodeError:
    text = data.decode('latin-1')
    problems = ['The file is not UTF-8; accented letters may be wrong. In Excel, save as "CSV UTF-8".']
  else:
    problems = []
  lines = [l for l in text.splitlines() if l.strip()]
  if not lines:
    return [], ['The file is empty.']
  header = [h.strip().lower() for h in next(csv.reader([lines[0]]))]
  names = {'display_name', 'common_name', 'common name', 'scientific_name', 'scientific name'}
  entries = []
  if len(header) > 1 and names & set(header):
    for n, row in enumerate(csv.DictReader(io.StringIO('\n'.join(lines))), start=2):
      row = {(k or '').strip().lower(): (v or '').strip() for k, v in row.items() if k}
      common = row.get('display_name') or row.get('common_name') or row.get('common name') or ''
      sci = normalise_scientific(row.get('scientific_name') or row.get('scientific name') or '')
      cat = (row.get('category') or ('biophony' if sci else 'other')).lower()
      label = row.get('label') or make_label_id(sci or common)
      try:
        e = LabelEntry(label, _squash(common) or sci, cat, sci, _aliases(row.get('aliases', '')))
        LabelList().add(e)
        entries.append(e)
      except LabelListError as err:
        problems.append(f'Line {n}: {err}')
  else:
    for n, line in enumerate(lines, start=1):
      sci, sep, common = line.strip().partition('_')
      sci = normalise_scientific(sci)
      if not sep or not sci or not common.strip():
        problems.append(f'Line {n}: expected "Scientific name_Common name", got "{line.strip()}".')
        continue
      entries.append(LabelEntry(make_label_id(sci), _squash(common), 'biophony', sci))
  return entries, problems


def plan_merge(current: LabelList, incoming: Iterable[LabelEntry]) -> dict[str, list]:
  """What loading a list would do. Nothing is ever removed:
  add      new entries;
  update   existing entries (same id or scientific name) that gain other names;
  same     already in the list, nothing new;
  skipped  (entry, reason) e.g. same common name as a different species.
  """
  by_sci = {e.scientific_name.lower(): e for e in current.entries if e.scientific_name}
  by_name = {e.display_name.lower(): e for e in current.entries}
  plan = {'add': [], 'update': [], 'same': [], 'skipped': []}
  seen: dict[str, LabelEntry] = {}
  for e in incoming:
    if e.label in seen:
      plan['skipped'].append((e, 'listed twice in the file'))
      continue
    seen[e.label] = e
    old = current.get(e.label) or (by_sci.get(e.scientific_name.lower()) if e.scientific_name else None)
    if old and old.is_placeholder:
      # A bare id like "Crocuta crocuta" gets the file's proper names.
      plan['update'].append(dataclasses.replace(
          e, label=old.label, aliases=_aliases([*e.aliases, *old.aliases])))
      continue
    if old:
      extra = _aliases([*old.aliases, *([e.display_name] if e.display_name.lower() != old.display_name.lower() else []),
                        *e.aliases])
      if len(extra) > len(old.aliases):
        plan['update'].append(dataclasses.replace(old, aliases=extra))
      else:
        plan['same'].append(old)
      continue
    clash = by_name.get(e.display_name.lower())
    if clash:
      plan['skipped'].append((e, f'same common name as "{clash.display_name}" '
                                 f'({clash.scientific_name or clash.label}) already in the list'))
      continue
    plan['add'].append(e)
  return plan


def apply_merge(current: LabelList, plan: dict[str, list]) -> None:
  for e in plan['update']:
    current.replace_entry(e)
  for e in plan['add']:
    current.add(e)
