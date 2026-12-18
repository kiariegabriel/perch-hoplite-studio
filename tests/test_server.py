"""End-to-end tests of the web API on a tiny DB with real WAV files."""

import io
import time
import os
import pathlib
import tempfile
import unittest
import unittest.mock

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from ml_collections import config_dict
from perch_hoplite.db import datatypes
from perch_hoplite.db import sqlite_usearch_impl

from hoplite_studio import server

LT = datatypes.LabelType
SR = 48000


def make_project(root: pathlib.Path):
  """Audio folder with two 20 s recordings + a legacy-style Hoplite DB."""
  audio_dir = root / 'audio'
  (audio_dir / 'siteA').mkdir(parents=True)
  t = np.arange(20 * SR) / SR
  for name in ('r1.WAV', 'r2.WAV'):
    sf.write(audio_dir / 'siteA' / name, 0.05 * np.sin(2 * np.pi * 3000 * t), SR)

  db_dir = root / 'db'
  db = sqlite_usearch_impl.SQLiteUSearchDB.create(
      db_path=str(db_dir), usearch_cfg=sqlite_usearch_impl.get_default_usearch_config(8))
  sources = config_dict.ConfigDict()
  sources.audio_globs = [{'dataset_name': 'test', 'base_path': str(audio_dir),
                          'file_glob': '*/*.WAV'}]
  db.insert_metadata('audio_sources', sources)
  dep = db.insert_deployment(name='siteA', project='test')
  rng = np.random.default_rng(0)
  recs = []
  for name in ('r1.WAV', 'r2.WAV'):
    rec = db.insert_recording(filename=f'siteA/{name}', deployment_id=dep)
    recs.append(rec)
    for s in range(0, 20, 5):
      db.insert_window(rec, [float(s), s + 5.0], rng.normal(size=8).astype(np.float32))
  db.insert_annotation(recs[0], [5.0, 10.0], 'ant_stridulation_type_1', LT.POSITIVE, 'gabe')
  db.insert_annotation(recs[0], [10.0, 15.0], 'ant_stridulation_type_1', LT.NEGATIVE, 'gabe')
  db.commit()
  return db_dir, audio_dir, recs


class ServerTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.root = pathlib.Path(self.tmp.name)
    self.db_dir, self.audio_dir, self.recs = make_project(self.root)
    self.client = TestClient(server.create_app())

  def tearDown(self):
    self.tmp.cleanup()

  def studio_db(self):
    """A second connection to the test DB, for checking stored rows."""
    import contextlib
    @contextlib.contextmanager
    def cm():
      db = sqlite_usearch_impl.SQLiteUSearchDB.create(str(self.db_dir))
      try:
        yield db
      finally:
        db.db.close()
    return cm()

  def open_and_migrate(self):
    r = self.client.post('/api/open', json={'path': str(self.db_dir)})
    self.assertEqual(r.status_code, 200, r.text)
    self.assertFalse(r.json()['studio_ready'])
    r = self.client.post('/api/migrate')
    self.assertEqual(r.status_code, 200, r.text)
    self.assertTrue(r.json()['studio_ready'])
    return r.json()

  # -- database ---------------------------------------------------------------

  def test_open_refuses_folder_without_db(self):
    empty = self.root / 'not_a_db'
    empty.mkdir()
    r = self.client.post('/api/open', json={'path': str(empty)})
    self.assertEqual(r.status_code, 400)
    self.assertIn('No Hoplite database', r.json()['detail'])
    self.assertFalse((empty / 'hoplite.sqlite').exists())  # nothing created

  def test_empty_search_shows_this_databases_sounds_first(self):
    self.open_and_migrate()
    r = self.client.get('/api/labels/search?q=&limit=50')
    entries = r.json()
    # The notebook label is appended at the END of the list, but shown first.
    self.assertEqual(entries[0]['label'], 'ant_stridulation_type_1')
    self.assertTrue(entries[0]['used'])
    self.assertFalse(any(e['used'] for e in entries[1:]))
    self.assertEqual(int(r.headers['X-Total']), len(entries))   # 27 defaults + 1, all shown
    self.assertEqual(len(entries), 28)
    few = self.client.get('/api/labels/search?q=&limit=5')
    self.assertEqual(len(few.json()), 5)
    self.assertEqual(int(few.headers['X-Total']), 28)             # "type to search all 28"
    typed = self.client.get('/api/labels/search?q=stridulation').json()
    self.assertEqual(typed[0]['label'], 'ant_stridulation_type_1')
    self.assertNotIn('used', typed[0])                             # typing works as before

  def test_labelling_blocked_until_migrated(self):
    self.client.post('/api/open', json={'path': str(self.db_dir)})
    r = self.client.get('/api/labels/search?q=wind')
    self.assertEqual(r.status_code, 409)
    self.assertIn('prepared', r.json()['detail'])

  def test_status_after_migrate(self):
    s = self.open_and_migrate()
    self.assertEqual(s['n_recordings'], 2)
    self.assertEqual(s['n_windows'], 8)
    self.assertEqual(s['deployments'], ['siteA'])
    self.assertEqual(s['labels_added'], ['ant_stridulation_type_1'])
    self.assertEqual(s['db_labels'][0]['display_name'], 'Ant stridulation type 1')
    self.assertTrue((self.db_dir / 'studio_labels.csv').exists())

  def test_species_list_edits_apply_without_reopening(self):
    self.open_and_migrate()
    self.assertEqual(self.client.get('/api/labels/search?q=zzhyrax').json(), [])
    path = self.db_dir / 'studio_labels.csv'
    time.sleep(0.01)
    with open(path, 'a') as f:
      f.write('procavia_capensis,Rock Hyrax,biophony,Procavia capensis,zzhyrax\n')
    os.utime(path, (time.time() + 5, time.time() + 5))   # make the change visible
    r = self.client.get('/api/labels/search?q=zzhyrax').json()
    self.assertEqual(r[0]['display_name'], 'Rock Hyrax')
    ok = self.client.post('/api/review', json={'recording_id': self.recs[1], 'start_s': 0, 'end_s': 5,
                                                'annotator': 'a', 'others': [{'label': 'procavia_capensis'}]})
    self.assertEqual(ok.status_code, 200, ok.text)
    # A broken edit keeps the previous list and says what is wrong.
    with open(path, 'a') as f:
      f.write('Bad Label,Bad,other,,\n')
    os.utime(path, (time.time() + 10, time.time() + 10))
    self.assertEqual(self.client.get('/api/labels/search?q=zzhyrax').json()[0]['label'], 'procavia_capensis')
    self.assertIn('species list file has a problem', self.client.get('/api/status').json()['labels_error'])

  def test_example_list_includes_lion_hyena_elephant(self):
    self.open_and_migrate()
    self.load_example_list()
    for q, name in (('simba', 'Lion'), ('Crocuta', 'Spotted Hyena'), ('tembo', 'African Savanna Elephant')):
      self.assertEqual(self.client.get(f'/api/labels/search?q={q}').json()[0]['display_name'], name)

  def load_example_list(self):
    r = self.client.post('/api/labels/import?builtin=example_kenya&apply=true')
    self.assertEqual(r.status_code, 200, r.text)
    return r.json()

  def test_new_database_has_sound_classes_only(self):
    self.open_and_migrate()
    self.assertEqual(self.client.get('/api/labels/search?q=hadada').json(), [])
    self.assertEqual(self.client.get('/api/labels/search?q=silence').json()[0]['label'], 'silence')

  def test_add_a_new_sound(self):
    self.open_and_migrate()
    body = {'kind': 'species', 'common_name': 'Spotted Hyena', 'scientific_name': 'crocuta crocuta',
            'aliases': 'fisi'}
    chk = self.client.post('/api/labels/check', json=body).json()
    self.assertEqual((chk['ok'], chk['label']), (True, 'crocuta_crocuta'))
    r = self.client.post('/api/labels/add', json=body)
    self.assertEqual(r.status_code, 200, r.text)
    self.assertEqual(self.client.get('/api/labels/search?q=fisi').json()[0]['label'], 'crocuta_crocuta')
    self.assertIn('Crocuta crocuta', (self.db_dir / 'studio_labels.csv').read_text())
    again = self.client.post('/api/labels/add', json={**body, 'common_name': 'Spotted Hyaena'})
    self.assertEqual(again.status_code, 400)
    self.assertIn('Already in the list', again.json()['detail'])
    # A new species can be used straight away.
    ok = self.client.post('/api/review', json={'recording_id': self.recs[1], 'start_s': 0, 'end_s': 5,
                                                'annotator': 'a', 'others': [{'label': 'crocuta_crocuta'}]})
    self.assertEqual(ok.status_code, 200, ok.text)

  def test_import_preview_then_apply(self):
    self.open_and_migrate()
    data = 'Panthera leo_Lion\nCrocuta crocuta_Spotted Hyena\nnot a label line\n'.encode()
    pre = self.client.post('/api/labels/import?filename=Labels.txt', content=data).json()
    self.assertEqual((pre['n_add'], pre['n_problems'], pre['applied']), (2, 1, False))
    self.assertEqual(self.client.get('/api/labels/search?q=lion').json(), [])   # preview saves nothing
    done = self.client.post('/api/labels/import?filename=Labels.txt&apply=true', content=data).json()
    self.assertTrue(done['applied'])
    self.assertEqual(self.client.get('/api/labels/search?q=lion').json()[0]['label'], 'panthera_leo')
    again = self.client.post('/api/labels/import?filename=Labels.txt', content=data).json()
    self.assertEqual((again['n_add'], again['n_same']), (0, 2))
    self.assertEqual(self.client.get('/api/labels/template').status_code, 200)

  def test_list_not_overwritten_while_file_is_broken(self):
    self.open_and_migrate()
    path = self.db_dir / 'studio_labels.csv'
    with open(path, 'a') as f:
      f.write('Bad Label,Bad,other,,\n')
    os.utime(path, (time.time() + 5, time.time() + 5))
    r = self.client.post('/api/labels/add', json={'kind': 'other', 'common_name': 'Generator hum'})
    self.assertEqual(r.status_code, 409)
    self.assertIn('Bad Label', path.read_text())

  def test_gui_files_are_revalidated(self):
    for path in ('/', '/static/app.js', '/static/species.js'):
      r = self.client.get(path)
      self.assertEqual((r.status_code, r.headers.get('cache-control')), (200, 'no-cache'), path)

  def test_label_search(self):
    self.open_and_migrate()
    self.load_example_list()
    r = self.client.get('/api/labels/search?q=hadada').json()
    self.assertEqual(r[0]['display_name'], 'Hadada Ibis')
    self.assertEqual(r[0]['label'], 'bostrychia_hagedash')

  # -- queues -----------------------------------------------------------------

  def test_queue_existing_labels(self):
    self.open_and_migrate()
    r = self.client.post('/api/queue', json={
        'source': 'existing_labels', 'label': 'ant_stridulation_type_1'}).json()
    self.assertEqual([(s['start_s'], s['end_s']) for s in r['segments']], [(5.0, 10.0)])
    self.assertEqual(r['segments'][0]['filename'], 'siteA/r1.WAV')
    r = self.client.post('/api/queue', json={
        'source': 'existing_labels', 'label': 'ant_stridulation_type_1',
        'include_negatives': True}).json()
    self.assertEqual(len(r['segments']), 2)

  def test_queue_only_without_times_drops_refined(self):
    self.open_and_migrate()
    self.save(self.recs[0], 5.0, 10.0, target={'label': 'ant_stridulation_type_1',
                                               'answer': 'yes', 'calls': [{'start': 1, 'end': 2}]},
              annotator='gabe')
    r = self.client.post('/api/queue', json={
        'source': 'existing_labels', 'label': 'ant_stridulation_type_1',
        'only_without_times': True}).json()
    self.assertEqual(r['segments'], [])

  def test_queue_random(self):
    self.open_and_migrate()
    r = self.client.post('/api/queue', json={'source': 'random', 'n': 5, 'seed': 1}).json()
    self.assertEqual(len(r['segments']), 5)
    self.assertEqual(len({(s['recording_id'], s['start_s']) for s in r['segments']}), 5)

  # -- audio ------------------------------------------------------------------

  def test_audio_clip_native_rate_with_context(self):
    self.open_and_migrate()
    r = self.client.get(f'/api/audio?recording_id={self.recs[0]}&start_s=5&end_s=10&context_s=1')
    self.assertEqual(r.status_code, 200)
    self.assertEqual(r.headers['X-Clip-Start'], '-1.0000')
    self.assertEqual(r.headers['X-Clip-End'], '6.0000')
    data, sr = sf.read(io.BytesIO(r.content))
    self.assertEqual(sr, SR)
    self.assertEqual(len(data), 7 * SR)

  def test_audio_context_clamped_at_recording_start(self):
    self.open_and_migrate()
    r = self.client.get(f'/api/audio?recording_id={self.recs[0]}&start_s=0&end_s=5&context_s=1')
    self.assertEqual(r.headers['X-Clip-Start'], '0.0000')

  def test_audio_supports_range_requests(self):
    # Browsers need byte ranges to seek inside <audio>.
    self.open_and_migrate()
    url = f'/api/audio?recording_id={self.recs[0]}&start_s=0&end_s=5'
    full = self.client.get(url)
    self.assertEqual(full.headers['Accept-Ranges'], 'bytes')
    size = len(full.content)
    r = self.client.get(url, headers={'Range': 'bytes=100-199'})
    self.assertEqual(r.status_code, 206)
    self.assertEqual(r.content, full.content[100:200])
    self.assertEqual(r.headers['Content-Range'], f'bytes 100-199/{size}')
    r = self.client.get(url, headers={'Range': 'bytes=1000-'})
    self.assertEqual(r.content, full.content[1000:])
    r = self.client.get(url, headers={'Range': 'bytes=-50'})
    self.assertEqual(r.content, full.content[-50:])
    r = self.client.get(url, headers={'Range': f'bytes={size + 10}-'})
    self.assertEqual(r.status_code, 416)

  def test_audio_boost(self):
    self.open_and_migrate()
    r = self.client.get(f'/api/audio?recording_id={self.recs[0]}&start_s=0&end_s=5&boost=true')
    data, _ = sf.read(io.BytesIO(r.content))
    self.assertGreater(np.abs(data).max(), 0.85)

  def test_missing_audio_gives_helpful_message_and_override_fixes_it(self):
    self.open_and_migrate()
    moved = self.root / 'moved_audio'
    self.audio_dir.rename(moved)
    r = self.client.get(f'/api/audio?recording_id={self.recs[0]}&start_s=0&end_s=5')
    self.assertEqual(r.status_code, 404)
    self.assertIn('Cannot find the audio file', r.json()['detail'])
    r = self.client.post('/api/settings', json={'audio_root': str(moved)})
    self.assertEqual(r.status_code, 200)
    r = self.client.get(f'/api/audio?recording_id={self.recs[0]}&start_s=0&end_s=5')
    self.assertEqual(r.status_code, 200)

  def test_spectrogram_png(self):
    """Perch-style: audio resampled to 32 kHz, so the top is 16 kHz; mel ticks."""
    import json
    self.open_and_migrate()
    r = self.client.get(f'/api/spectrogram?recording_id={self.recs[0]}&start_s=0&end_s=5')
    self.assertEqual(r.status_code, 200)
    self.assertEqual(r.content[:4], b'\x89PNG')
    self.assertEqual(r.headers['X-Max-Freq-Hz'], '16000')
    ticks = json.loads(r.headers['X-Freq-Ticks'])
    self.assertEqual([t[0] for t in ticks], [256, 512, 1024, 2048, 4096, 8192])
    fracs = [t[1] for t in ticks]
    self.assertEqual(fracs, sorted(fracs))           # increasing up the image
    self.assertTrue(0 < fracs[0] and fracs[-1] < 1)
    # Cropping keeps ticks below the new top, rescaled to the taller image.
    r = self.client.get(f'/api/spectrogram?recording_id={self.recs[0]}&start_s=0&end_s=5&max_freq_hz=4000')
    top = int(r.headers['X-Max-Freq-Hz'])
    self.assertTrue(3900 <= top <= 4200, top)
    self.assertEqual([t[0] for t in json.loads(r.headers['X-Freq-Ticks'])], [256, 512, 1024, 2048])

  def test_spectrogram_matches_perch_hoplite(self):
    """The pixels come from Hoplite's own pcen_melspec_display."""
    import io
    from unittest import mock
    from perch_hoplite.agile import embedding_display
    from hoplite_studio import audio as audio_lib
    calls = []
    real = embedding_display.pcen_melspec_display
    with mock.patch.object(embedding_display, 'pcen_melspec_display',
                           side_effect=lambda *a, **k: calls.append(a[1]) or real(*a, **k)):
      png, info = audio_lib.spectrogram_png(np.zeros(SR * 2, np.float32), SR)
    self.assertEqual(calls, [32000])   # resampled to Perch's display rate first

  # -- reviews ----------------------------------------------------------------

  def save(self, rec, start, end, **body):
    payload = {'recording_id': rec, 'start_s': start, 'end_s': end,
               'annotator': body.pop('annotator', 'amina'), **body}
    return self.client.post('/api/review', json=payload)

  # -- clearing labels --------------------------------------------------------

  def _two_reviews(self):
    """Hyena search: hyena yes + insects, exhaustive. Lion search: lion yes +
    hyena as a secondary sound. Plus a 'b' annotator's hyena 'no'."""
    self.open_and_migrate()
    self.load_example_list()
    ok = lambda r: self.assertEqual(r.status_code, 200, r.text)
    ok(self.save(self.recs[1], 0.0, 5.0, query_label='crocuta_crocuta', exhaustive=True,
                 target={'label': 'crocuta_crocuta', 'answer': 'yes', 'calls': []},
                 others=[{'label': 'insects'}]))
    ok(self.save(self.recs[1], 5.0, 10.0, query_label='panthera_leo',
                 target={'label': 'panthera_leo', 'answer': 'yes', 'calls': []},
                 others=[{'label': 'crocuta_crocuta'}]))
    ok(self.save(self.recs[0], 0.0, 5.0, annotator='b',
                 target={'label': 'crocuta_crocuta', 'answer': 'no', 'calls': []}))

  def counts(self):
    return {d['label']: d['total'] for d in self.client.get('/api/labels/clear/options').json()['classes']}

  def test_search_target_is_recorded(self):
    self._two_reviews()
    rows = self.client.get('/api/labels/export').text
    self.assertIn('crocuta_crocuta', rows)
    with self.studio_db() as db:
      got = {(a.label, a.query_label) for a in db.get_all_annotations()}
    self.assertIn(('insects', 'crocuta_crocuta'), got)
    self.assertIn(('crocuta_crocuta', 'panthera_leo'), got)
    self.assertIn(('crocuta_crocuta', None), got)       # Review tab: no search

  def test_clear_one_class_backup_and_undo(self):
    self._two_reviews()
    sel = {'labels': ['crocuta_crocuta']}
    pre = self.client.post('/api/labels/clear/preview', json=sel).json()
    self.assertEqual((pre['n_rows'], pre['confirm_phrase'], pre['n_unflagged']), (3, 'Spotted Hyena', 1))
    bad = self.client.post('/api/labels/clear', json={**sel, 'expected_rows': 3, 'confirm': 'yes'})
    self.assertEqual(bad.status_code, 400)
    self.assertIn('type: Spotted Hyena', bad.json()['detail'])
    stale = self.client.post('/api/labels/clear', json={**sel, 'expected_rows': 2, 'confirm': 'spotted hyena'})
    self.assertIn('Preview again', stale.json()['detail'])
    done = self.client.post('/api/labels/clear', json={**sel, 'expected_rows': 3, 'confirm': 'spotted hyena'})
    self.assertEqual(done.status_code, 200, done.text)
    self.assertEqual(self.counts(), {'ant_stridulation_type_1': 2, 'insects': 1, 'panthera_leo': 1})   # others kept
    with self.studio_db() as db:
      self.assertEqual([a.exhaustive for a in db.get_all_annotations() if a.label == 'insects'], [0])
    self.assertTrue(pathlib.Path(done.json()['backup']).is_file())
    backups = self.client.get('/api/labels/clear/options').json()['backups']
    self.assertEqual(backups[0]['n_rows'], 3)
    undo = self.client.post('/api/labels/clear/undo', json={'file': backups[0]['file']})
    self.assertEqual(undo.json()['restored'], 3)
    self.assertEqual(self.counts(), {'ant_stridulation_type_1': 2, 'crocuta_crocuta': 3, 'insects': 1, 'panthera_leo': 1})
    with self.studio_db() as db:
      anns = db.get_all_annotations()
      self.assertEqual([a.exhaustive for a in anns if a.label == 'insects'], [1])
      self.assertEqual(sorted(a.query_label or '' for a in anns if a.label == 'crocuta_crocuta'),
                       ['', 'crocuta_crocuta', 'panthera_leo'])
    self.assertEqual(self.client.get('/api/labels/clear/options').json()['backups'], [])

  def test_clear_filters_and_whole_reviews(self):
    self._two_reviews()
    p = lambda **kw: self.client.post('/api/labels/clear/preview', json=kw).json()
    self.assertEqual(p(labels=['crocuta_crocuta'], annotators=['b'])['n_rows'], 1)
    self.assertEqual(p(labels=['crocuta_crocuta'], answers=['yes'])['n_rows'], 2)
    whole = p(labels=['crocuta_crocuta'], annotators=['amina'], with_segments=True)
    self.assertEqual(whole['n_rows'], 4)
    self.assertEqual(sorted(whole['other_classes_also_cleared']), ['Insects (crickets / cicadas)', 'Lion'])
    self.assertEqual(whole['confirm_phrase'], 'DELETE')
    self.assertEqual(p()['confirm_phrase'], 'DELETE ALL')

  def test_remove_from_species_list(self):
    self._two_reviews()
    used = self.client.post('/api/labels/remove', json={'label': 'crocuta_crocuta'})
    self.assertEqual(used.status_code, 400)
    self.assertIn('used by 3 labels', used.json()['detail'])
    ok = self.client.post('/api/labels/remove', json={'label': 'bostrychia_hagedash'})
    self.assertEqual(ok.status_code, 200, ok.text)
    self.assertEqual(self.client.get('/api/labels/search?q=hadada').json(), [])

  def test_full_review_round_trip(self):
    self.open_and_migrate()
    self.load_example_list()
    r = self.save(self.recs[1], 0.0, 5.0,
                  target={'label': 'ant_stridulation_type_1', 'answer': 'yes',
                          'calls': [{'start': 1.2, 'end': 2.9}, {'start': 3.5, 'end': 4.0}]},
                  others=[{'label': 'wind', 'note': 'gusty'},
                          {'label': 'bostrychia_hagedash', 'start': 0.5, 'end': 4.5},
                          {'label': ''}],  # empty row is ignored
                  exhaustive=True, note='recorder bumped at end')
    self.assertEqual(r.status_code, 200, r.text)
    self.assertEqual(r.json()['rows_saved'], 4)

    seg = self.client.get(f'/api/segment?recording_id={self.recs[1]}&start_s=0&end_s=5').json()
    rows = sorted(seg['rows'], key=lambda x: (x['label'], x['start'] or 0))
    self.assertEqual([(x['label'], x['answer'], x['start'], x['end']) for x in rows], [
        ('ant_stridulation_type_1', 'yes', 1.2, 2.9),
        ('ant_stridulation_type_1', 'yes', 3.5, 4.0),
        ('bostrychia_hagedash', 'yes', 0.5, 4.5),
        ('wind', 'yes', None, None),
    ])
    wind = [x for x in rows if x['label'] == 'wind'][0]
    self.assertEqual(wind['note'], 'gusty')
    self.assertEqual(wind['segment_note'], 'recorder bumped at end')
    self.assertTrue(wind['exhaustive'])
    self.assertEqual(rows[2]['display_name'], 'Hadada Ibis')

  def test_yes_without_times_is_whole_segment(self):
    self.open_and_migrate()
    r = self.save(self.recs[1], 5.0, 10.0, target={
        'label': 'ant_stridulation_type_1', 'answer': 'yes', 'calls': [{'start': None, 'end': None}]})
    self.assertEqual(r.status_code, 200, r.text)
    seg = self.client.get(f'/api/segment?recording_id={self.recs[1]}&start_s=5&end_s=10').json()
    self.assertEqual([(x['answer'], x['start']) for x in seg['rows']], [('yes', None)])

  def test_validation_errors_are_readable(self):
    self.open_and_migrate()
    cases = [
        ({'target': {'label': 'ant_stridulation_type_1', 'answer': None}}, 'Choose Yes, No or Unsure'),
        ({'target': {'label': 'ant_stridulation_type_1', 'answer': 'yes',
                     'calls': [{'start': 3, 'end': 2}]}}, 'end must be after start'),
        ({'others': [{'label': 'wnd'}]}, 'not in the species list'),
        ({'others': [{'label': 'wind', 'start': 1}]}, 'both start and end'),
        ({'others': [{'label': 'wind', 'start': 4, 'end': 5.5}]}, 'between 0 and 5'),
        ({}, 'Background only'),
        ({'annotator': '  ', 'others': [{'label': 'wind'}]}, 'annotator name'),
    ]
    for body, msg in cases:
      with self.subTest(msg=msg):
        r = self.save(self.recs[1], 0.0, 5.0, **body)
        self.assertEqual(r.status_code, 422, r.text)
        self.assertIn(msg, r.json()['detail'])

  def test_context_allows_times_beyond_segment(self):
    self.open_and_migrate()
    r = self.save(self.recs[1], 5.0, 10.0, others=[{'label': 'wind', 'start': 4.5, 'end': 5.8}],
                  context_s=1)
    self.assertEqual(r.status_code, 200, r.text)

  def test_resave_replaces_and_keeps_legacy_rows_of_others(self):
    self.open_and_migrate()
    # 'amina' refines gabe's legacy segment; gabe's row must survive.
    self.save(self.recs[0], 5.0, 10.0, target={
        'label': 'ant_stridulation_type_1', 'answer': 'yes', 'calls': [{'start': 1, 'end': 2}]})
    self.save(self.recs[0], 5.0, 10.0, target={
        'label': 'ant_stridulation_type_1', 'answer': 'no'})
    seg = self.client.get(f'/api/segment?recording_id={self.recs[0]}&start_s=5&end_s=10').json()
    self.assertEqual(sorted((x['annotator'], x['answer']) for x in seg['rows']),
                     [('amina', 'no'), ('gabe', 'yes')])

  def test_export_labels_csv(self):
    import csv as csv_lib
    self.open_and_migrate()
    r = self.save(self.recs[1], 5.0, 10.0,
                  target={'label': 'ant_stridulation_type_1', 'answer': 'yes',
                          'calls': [{'start': 1.2, 'end': 2.9}]},
                  others=[{'label': 'wind', 'note': 'gusty'}], exhaustive=True, note='rain later')
    self.assertEqual(r.status_code, 200, r.text)
    resp = self.client.get('/api/labels/export')
    self.assertEqual(resp.status_code, 200)
    self.assertIn('attachment; filename="db_labels_', resp.headers['content-disposition'])
    rows = list(csv_lib.DictReader(io.StringIO(resp.text.lstrip('\ufeff'))))
    self.assertEqual(len(rows), 4)   # 2 legacy notebook rows + the 2 new ones
    call = [x for x in rows if x['label'] == 'ant_stridulation_type_1' and x['annotator'] == 'amina'][0]
    self.assertEqual((call['call_start_s'], call['call_end_s']), ('6.2', '7.9'))  # recording time
    self.assertEqual((call['segment_start_s'], call['segment_end_s']), ('5', '10'))
    self.assertEqual((call['answer'], call['whole_segment'], call['labelled_everything']), ('yes', 'no', 'yes'))
    self.assertEqual(call['filename'], 'siteA/r2.WAV')
    self.assertEqual(call['deployment'], 'siteA')
    self.assertEqual(call['segment_note'], 'rain later')
    wind = [x for x in rows if x['label'] == 'wind'][0]
    self.assertEqual((wind['common_name'], wind['category'], wind['note']), ('Wind', 'geophony', 'gusty'))
    self.assertEqual((wind['call_start_s'], wind['whole_segment']), ('', 'yes'))
    legacy_no = [x for x in rows if x['annotator'] == 'gabe' and x['answer'] == 'no'][0]
    self.assertEqual(legacy_no['common_name'], 'Ant stridulation type 1')
    # Same rows from the command line.
    from hoplite_studio import cli
    out = self.root / 'labels.csv'
    self.assertEqual(cli.main(['export-labels', str(self.db_dir), '-o', str(out)]), 0)
    self.assertEqual(out.read_bytes().decode('utf-8'), resp.text)  # identical, incl. \r\n

  def test_gui_is_served(self):
    r = self.client.get('/')
    self.assertEqual(r.status_code, 200)
    self.assertIn('Perch Hoplite Studio', r.text)
    self.assertEqual(self.client.get('/static/app.js').status_code, 200)


if __name__ == '__main__':
  unittest.main()


class ShutdownTest(unittest.TestCase):
  """Ctrl+C: running jobs are stopped like the Stop button, then saved."""

  def setUp(self):
    from hoplite_studio import closing
    self.closing = closing
    self.addCleanup(closing.EVENT.clear)

  def test_shutdown_runs_once_and_tells_slow_requests(self):
    studio = server.Studio()
    said = []
    studio.shutdown(say=said.append, wait_s=1)
    self.assertTrue(self.closing.EVENT.is_set())
    self.assertEqual(studio.shutdown(say=said.append, wait_s=1), [])
    self.assertEqual(said.count('Closing Perch Hoplite Studio…'), 1)

  def test_requests_during_closing_get_a_plain_answer(self):
    app = server.create_app()
    with TestClient(app) as client:
      self.closing.EVENT.set()
      r = client.get('/api/fs/list', params={'path': '/'})
      self.assertEqual(r.status_code, 503)
      self.assertIn('closing', r.json()['detail'])

  def test_running_embedding_is_stopped_and_saved(self):
    studio = server.Studio()
    saved = []

    def embed(job):
      while not job.cancel_requested:   # like run_embedding's should_stop
        time.sleep(0.01)
      saved.append('committed what was done')
      return {'stopped': True}
    studio.jobs.start('embed', 'Embed x into y', embed)
    said = []
    stuck = studio.shutdown(say=said.append, wait_s=5)
    self.assertEqual(stuck, [])
    self.assertEqual(saved, ['committed what was done'])
    self.assertEqual(said[0], 'Closing Perch Hoplite Studio…')
    self.assertTrue(any('stopping it and saving' in s for s in said))
    self.assertTrue(any('continue where it stopped' in s for s in said))
    self.assertEqual(said[-1], 'Everything is saved.')

  def test_job_that_does_not_stop_is_reported(self):
    studio = server.Studio()
    release = []
    studio.jobs.start('inference', 'Run clf on all audio', lambda job: release.append(
        time.sleep(1.0)))
    said = []
    stuck = studio.shutdown(say=said.append, wait_s=0.2)
    self.assertEqual(len(stuck), 1)
    self.assertTrue(any('did not stop within' in s for s in said))
    self.assertNotIn('Everything is saved.', said)

  def test_closing_the_app_runs_shutdown(self):
    app = server.create_app()
    studio = app.state.studio
    with unittest.mock.patch.object(studio, 'shutdown') as shutdown:
      with TestClient(app) as client:
        self.assertEqual(client.get('/api/status').status_code, 200)
      shutdown.assert_called_once()


class MachineMemoryTest(unittest.TestCase):
  """The page keeps path-holding memory per machine (local vs SSH tunnel)."""

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.c = TestClient(server.create_app())

  def test_machine_id_script(self):
    r = self.c.get('/api/machine.js')
    self.assertEqual(r.status_code, 200)
    self.assertIn('javascript', r.headers['content-type'])
    self.assertEqual(r.text, f'window.STUDIO_MACHINE = "{server.machine_id()}";\n')
    self.assertRegex(server.machine_id(), r'^[0-9a-f]{12}$')   # no host or user name shown
    self.assertEqual(server.machine_id(), server.machine_id())
    self.assertIn('/api/machine.js', self.c.get('/').text)    # loaded by the page

  def test_existing_databases_keeps_only_databases_on_this_machine(self):
    root = pathlib.Path(self.tmp.name)
    (root / 'db_here').mkdir()
    (root / 'db_here' / 'hoplite.sqlite').write_bytes(b'')
    (root / 'not_a_db').mkdir()
    paths = [str(root / 'db_here'), str(root / 'not_a_db'), '/somewhere/on/another/laptop_db']
    r = self.c.post('/api/fs/existing_databases', json={'paths': paths})
    self.assertEqual(r.json(), {'existing': [str(root / 'db_here')]})
