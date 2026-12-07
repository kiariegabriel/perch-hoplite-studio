"""Tests for the species/sound list and type-ahead search."""

import pathlib
import tempfile
import unittest

from hoplite_studio import labels as L


class LabelListTest(unittest.TestCase):

  def setUp(self):
    self.ll = L.LabelList.default()

  def top(self, q, n=3):
    return [e.display_name for e in self.ll.search(q, limit=n)]

  def test_default_is_species_then_non_events(self):
    self.assertIn('accipiter_tachiro', self.ll)
    self.assertEqual(self.ll.get('accipiter_tachiro').display_name, 'African Goshawk')
    self.assertEqual(self.ll.get('accipiter_tachiro').scientific_name, 'Accipiter tachiro')
    for non_event in ('wind', 'rain', 'engine', 'background'):
      self.assertIn(non_event, self.ll)
    self.assertEqual(self.ll.entries[-1].label, L.LabelList.non_events().entries[-1].label)

  def test_search_by_common_name_first(self):
    self.assertEqual(self.top('gos')[0], 'African Goshawk')
    self.assertEqual(self.top('hadada')[0], 'Hadada Ibis')
    self.assertEqual(self.top('crowned crane')[0], 'Grey Crowned-Crane')  # hyphen split
    self.assertEqual(self.top('Vanellus')[0], 'Blacksmith Lapwing')     # scientific
    self.assertEqual(self.top('boda')[0], 'Engine / vehicle')          # alias
    self.assertEqual(self.top('WIND')[0], 'Wind')                      # case
    self.assertEqual(self.top('zzzz'), [])

  def test_common_name_beats_alias(self):
    # "rain" is the Rain entry's name, and only an alias elsewhere ("storm" etc.).
    self.assertEqual(self.top('rain')[0], 'Rain')

  def test_label_ids(self):
    self.assertEqual(L.make_label_id('Accipiter tachiro'), 'accipiter_tachiro')
    self.assertEqual(L.make_label_id("Grey Crowned-Crane"), 'grey_crowned_crane')
    self.assertEqual(L.display_from_label_id('ant_stridulation_type_1'), 'Ant stridulation type 1')

  def test_invalid_entries_rejected(self):
    for bad, msg in [
        (L.LabelEntry('Wind Gust', 'Wind gust', 'geophony'), 'not a valid label'),
        (L.LabelEntry('wind', 'Wind again', 'geophony'), 'already in the list'),
        (L.LabelEntry('hail', 'Hail', 'weather'), 'category must be'),
        (L.LabelEntry('hail', ' ', 'geophony'), 'needs a display name'),
    ]:
      with self.subTest(msg=msg), self.assertRaisesRegex(L.LabelListError, msg):
        self.ll.add(bad)

  def test_birdnet_labels_file(self):
    with tempfile.TemporaryDirectory() as d:
      p = pathlib.Path(d) / 'labels.txt'
      p.write_text('Bostrychia hagedash_Hadada Ibis\n\nVanellus armatus_Blacksmith Lapwing\n')
      ll = L.LabelList.from_birdnet_labels(p)
      self.assertEqual([e.label for e in ll.entries], ['bostrychia_hagedash', 'vanellus_armatus'])
      p.write_text('Bostrychia hagedash Hadada Ibis\n')
      with self.assertRaisesRegex(L.LabelListError, 'line 1: expected'):
        L.LabelList.from_birdnet_labels(p)

  def test_csv_round_trip_and_line_numbers(self):
    with tempfile.TemporaryDirectory() as d:
      p = f'{d}/labels.csv'
      self.ll.to_csv(p)
      self.assertEqual(L.LabelList.from_csv(p).entries, self.ll.entries)
      with open(p, 'a') as f:
        f.write('Bad Label,Bad,other,,\n')
      with self.assertRaisesRegex(L.LabelListError, rf'line {len(self.ll) + 2}'):
        L.LabelList.from_csv(p)

  def test_for_database_creates_file_and_adds_db_labels(self):
    with tempfile.TemporaryDirectory() as d:
      ll, added = L.LabelList.for_database(d, ['wind', 'ant_stridulation_type_1'])
      self.assertEqual(added, ['ant_stridulation_type_1'])
      self.assertEqual(ll.get('ant_stridulation_type_1').display_name, 'Ant stridulation type 1')
      self.assertTrue((pathlib.Path(d) / L.DB_LABELS_FILENAME).exists())
      # Second open reads the file; nothing new to add.
      ll2, added2 = L.LabelList.for_database(d, ['wind', 'ant_stridulation_type_1'])
      self.assertEqual(added2, [])
      self.assertEqual(len(ll2), len(ll))


if __name__ == '__main__':
  unittest.main()
