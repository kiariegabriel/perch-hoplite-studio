"""Tests for the species/sound list and type-ahead search."""

import pathlib
import tempfile
import unittest

from hoplite_studio import labels as L


class LabelListTest(unittest.TestCase):

  def setUp(self):
    # The built-in Kenyan example list plus the sound classes (as if loaded).
    self.ll = L.LabelList.example_kenya()
    self.ll.extend(L.LabelList.non_events())

  def top(self, q, n=3):
    return [e.display_name for e in self.ll.search(q, limit=n)]

  def test_new_databases_start_with_sound_classes_only(self):
    d = L.LabelList.default()
    for label in ('wind', 'rain', 'engine', 'background', 'silence', 'anthropophony',
                  'geophony', 'biophony'):
      self.assertIn(label, d)
    self.assertNotIn('accipiter_tachiro', d)
    self.assertNotIn('panthera_leo', d)

  def test_example_list_then_non_events(self):
    self.assertIn('accipiter_tachiro', self.ll)
    self.assertEqual(self.ll.get('accipiter_tachiro').display_name, 'African Goshawk')
    self.assertEqual(self.ll.get('accipiter_tachiro').scientific_name, 'Accipiter tachiro')
    for non_event in ('wind', 'rain', 'engine', 'background'):
      self.assertIn(non_event, self.ll)
    self.assertEqual(self.ll.entries[-1].label, L.LabelList.non_events().entries[-1].label)

  def test_browse_puts_used_sounds_first_and_respects_the_limit(self):
    ll = L.LabelList.default()
    last = ll.entries[-1].label
    shown, total = ll.browse([last, 'not_in_list'], limit=4)
    self.assertEqual(total, len(ll.entries))
    self.assertEqual([(e.label, used) for e, used in shown][0], (last, True))
    self.assertEqual([e.label for e, _ in shown[1:]], [e.label for e in ll.entries[:3]])
    self.assertFalse(any(used for _, used in shown[1:]))
    shown, _ = ll.browse([], limit=100)
    self.assertEqual([e.label for e, _ in shown], [e.label for e in ll.entries])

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


class AddAndImportTest(unittest.TestCase):

  def setUp(self):
    self.ll = L.LabelList.default()
    self.ll.add(L.LabelEntry('crocuta_crocuta', 'Spotted Hyena', 'biophony',
                             'Crocuta crocuta', ('fisi',)))

  def check(self, **kw):
    kw.setdefault('kind', 'species')
    return L.check_new_entry(self.ll, **kw)

  def test_species_id_comes_from_scientific_name(self):
    r = self.check(common='  Lion ', scientific='panthera  LEO', aliases='simba; Simba;')
    self.assertEqual(r['errors'], [])
    self.assertEqual(r['label'], 'panthera_leo')
    e = r['entry']
    self.assertEqual((e.display_name, e.scientific_name, e.category, e.aliases),
                     ('Lion', 'Panthera leo', 'biophony', ('simba',)))

  def test_species_needs_a_proper_scientific_name(self):
    self.assertIn('Give the scientific name', self.check(common='Lion')['errors'][0])
    self.assertIn('does not look like', self.check(common='Lion', scientific='Lion')['errors'][0])
    self.assertIsNone(self.check(common='Lion', scientific='Lion')['entry'])

  def test_other_sounds_need_no_scientific_name(self):
    r = self.check(kind='other', common='Generator hum', category='anthropophony')
    self.assertEqual((r['errors'], r['label']), ([], 'generator_hum'))

  def test_exact_duplicates_blocked_near_ones_listed(self):
    same_sci = self.check(common='Spotted Hyaena', scientific='Crocuta crocuta')
    self.assertIn('Already in the list as "Spotted Hyena"', same_sci['errors'][0])
    same_name = self.check(common='spotted hyena', scientific='Hyaena hyaena')
    self.assertTrue(any('common name' in x for x in same_name['errors']))
    near = self.check(common='Spoted Hyena', scientific='Hyaena hyaenaa')
    self.assertIsNotNone(near['entry'])           # allowed ...
    self.assertEqual(near['similar'][0]['label'], 'crocuta_crocuta')   # ... but shown
    alias = self.check(kind='other', common='Fisi')
    self.assertTrue(any('another name' in s['reason'] for s in alias['similar']))
    self.assertEqual(self.check(kind='other', common='Wind')['entry'], None)

  def test_parse_birdnet_and_csv_files(self):
    es, probs = L.parse_list_file(b'Panthera leo_Lion\nbad line\n\nCrocuta crocuta_Spotted Hyaena\n')
    self.assertEqual([e.label for e in es], ['panthera_leo', 'crocuta_crocuta'])
    self.assertIn('Line 2', probs[0])
    csv_bytes = ('\ufeffCommon name,Scientific name,aliases\nL\u00e9opard,Panthera pardus,chui\n'
                 'Generator,,\n').encode('utf-8')
    es, probs = L.parse_list_file(csv_bytes)
    self.assertEqual(probs, [])
    self.assertEqual([(e.label, e.display_name, e.category) for e in es],
                     [('panthera_pardus', 'L\u00e9opard', 'biophony'), ('generator', 'Generator', 'other')])

  def test_merge_adds_never_removes(self):
    incoming, _ = L.parse_list_file(
        b'Crocuta crocuta_Spotted Hyaena\nPanthera leo_Lion\nPanthera leo_Lion\n'
        b'Fake species_Wind\n')
    before = len(self.ll)
    plan = L.plan_merge(self.ll, incoming)
    self.assertEqual([e.label for e in plan['add']], ['panthera_leo'])
    self.assertEqual(plan['update'][0].aliases, ('fisi', 'Spotted Hyaena'))
    self.assertEqual([why for _, why in plan['skipped']][0], 'listed twice in the file')
    self.assertIn('same common name', plan['skipped'][1][1])
    L.apply_merge(self.ll, plan)
    self.assertEqual(len(self.ll), before + 1)
    self.assertEqual(self.ll.search('hyaena')[0].label, 'crocuta_crocuta')

  def test_merge_gives_placeholders_proper_names(self):
    self.ll.add(L.LabelEntry('panthera_leo', 'Panthera leo', 'other'))   # as made for an unknown DB label
    plan = L.plan_merge(self.ll, L.parse_list_file(b'Panthera leo_Lion\n')[0])
    L.apply_merge(self.ll, plan)
    e = self.ll.get('panthera_leo')
    self.assertEqual((e.display_name, e.scientific_name, e.category), ('Lion', 'Panthera leo', 'biophony'))

  def test_to_csv_round_trip_unix_endings(self):
    with tempfile.TemporaryDirectory() as d:
      p = pathlib.Path(d) / 'l.csv'
      self.ll.to_csv(p)
      self.assertNotIn(b'\r', p.read_bytes())
      self.assertEqual(len(L.LabelList.from_csv(p)), len(self.ll))
