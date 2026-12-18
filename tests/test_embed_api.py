"""End-to-end tests of the Embed-audio API (placeholder model)."""

import pathlib
import tempfile
import time
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from hoplite_studio import embedding
from hoplite_studio import server

import test_embedding as te  # reuse audio maker + placeholder model


class EmbedApiTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.root = pathlib.Path(self.tmp.name)
    self.audio = self.root / 'audio'
    te.make_audio(self.audio)
    for p in [mock.patch.object(embedding, 'load_preset', te.placeholder_preset),
              mock.patch.object(embedding, 'preset_identity', te.identity),
              mock.patch.object(embedding, 'MODEL_KEYS', embedding.MODEL_KEYS | {'placeholder'})]:
      p.start()
      self.addCleanup(p.stop)
    self.app = server.create_app()
    self.c = TestClient(self.app)

  def tearDown(self):
    self.tmp.cleanup()

  def wait(self, job_id, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
      job = self.c.get(f'/api/jobs/{job_id}').json()
      if job['status'] != 'running':
        return job
      time.sleep(0.1)
    self.fail('job did not finish')

  def start(self, db, **kw):
    scan = self.c.post('/api/embed/scan', json={'base_path': str(self.audio)}).json()
    body = {'base_path': str(self.audio), 'file_glob': scan['file_glob'], 'dataset_name': 'soil',
            'model_key': 'placeholder', 'db_path': str(db), 'n_chunks': scan['n_chunks'],
            'datetime_format': scan['datetime_format'], **kw}
    return self.c.post('/api/embed/start', json=body)

  def test_models_and_gpu_info(self):
    r = self.c.get('/api/embed/models').json()
    self.assertEqual(r['models'][0]['key'], 'perch_v2')
    self.assertIn('has_gpu', r)

  def test_folder_browser(self):
    r = self.c.get(f'/api/fs/list?path={self.audio}').json()
    self.assertEqual([d['name'] for d in r['dirs']], ['site_a', 'site_b'])
    r = self.c.get(f'/api/fs/list?path={self.audio / "site_b"}').json()
    self.assertEqual(r['n_audio_files'], 1 + 0 + 1)  # 2 .wav (one corrupt), notes.txt ignored
    self.assertEqual(self.c.get('/api/fs/list?path=/no/such/dir').status_code, 404)

  def test_scan_and_check_errors_are_readable(self):
    r = self.c.post('/api/embed/scan', json={'base_path': str(self.root / 'missing')})
    self.assertEqual(r.status_code, 400)
    self.assertIn('Folder not found', r.json()['detail'])
    r = self.c.post('/api/embed/check', json={'db_path': '', 'model_key': 'perch_v2',
                                              'dataset_name': 'x'})
    self.assertIn('Choose a folder', r.json()['detail'])

  def test_embed_then_label(self):
    db = self.root / 'new_db'
    job = self.start(db).json()
    job = self.wait(job['id'])
    self.assertEqual(job['status'], 'done', job)
    self.assertEqual(job['result']['windows_in_db'], 160)
    self.assertEqual(job['result']['files_without_embeddings'], ['site_b/20240808_110000.wav'])
    # The new DB opens and can be prepared for labelling.
    self.assertEqual(self.c.post('/api/open', json={'path': str(db)}).status_code, 200)
    s = self.c.post('/api/migrate').json()
    self.assertTrue(s['studio_ready'])
    self.assertEqual(s['n_windows'], 160)
    self.assertEqual(s['deployments'], ['site_a', 'site_b'])
    self.assertEqual(s['window_s'], 1.0)  # placeholder model's window

  def test_embedding_into_open_db_closes_and_reopens_it(self):
    db = self.root / 'db'
    self.wait(self.start(db).json()['id'])
    self.c.post('/api/open', json={'path': str(db)})
    self.c.post('/api/migrate')
    (self.audio / 'site_c').mkdir()
    import shutil
    shutil.copy(self.audio / 'site_a' / '20240808_095018.wav',
                self.audio / 'site_c' / '20240809_095018.wav')
    job = self.wait(self.start(db).json()['id'])
    self.assertEqual(job['status'], 'done', job)
    self.assertEqual(job['result']['chunks_skipped'], 4)    # old audio not redone
    self.assertEqual(job['result']['chunks_embedded'], 3)   # the new 130 s file
    s = self.c.get('/api/status').json()
    self.assertTrue(s['studio_ready'])                      # reopened afterwards
    self.assertEqual(s['n_windows'], 290)

  def test_adding_a_dataset_keeps_labels(self):
    from perch_hoplite.db import datatypes as interface
    db = self.root / 'db'
    self.wait(self.start(db).json()['id'])
    self.c.post('/api/open', json={'path': str(db)})
    self.c.post('/api/migrate')
    studio = self.app.state.studio
    with studio.lock:
      rec = studio.db.get_all_recordings()[0].id
      studio.db.insert_annotation(rec, [5.0, 6.0], 'ant', interface.LabelType.POSITIVE, 'tester')
      studio.db.commit()
    more = self.root / 'more_audio'
    te.make_audio(more)
    scan = self.c.post('/api/embed/scan', json={'base_path': str(more)}).json()
    chk = self.c.post('/api/embed/check', json={'db_path': str(db), 'model_key': 'placeholder',
                                                'dataset_name': 'river', 'base_path': str(more)}).json()
    self.assertIn('ADDED', chk['message'])
    self.assertNotIn('warn', chk)
    job = self.wait(self.c.post('/api/embed/start', json={
        'base_path': str(more), 'file_glob': scan['file_glob'], 'dataset_name': 'river',
        'model_key': 'placeholder', 'db_path': str(db), 'n_chunks': scan['n_chunks']}).json()['id'])
    self.assertEqual(job['status'], 'done', job)
    s = self.c.get('/api/status').json()
    self.assertTrue(s['studio_ready'])
    self.assertEqual(s['n_windows'], 320)
    with studio.lock:
      anns = studio.db.get_all_annotations()
    self.assertEqual([(a.label, a.label_type) for a in anns], [('ant', interface.LabelType.POSITIVE)])

  def test_same_dataset_name_from_another_folder_is_warned(self):
    db = self.root / 'db'
    self.wait(self.start(db).json()['id'])
    chk = self.c.post('/api/embed/check', json={
        'db_path': str(db), 'model_key': 'placeholder', 'dataset_name': 'soil',
        'base_path': str(self.root / 'elsewhere')}).json()
    self.assertTrue(chk['warn'])
    self.assertIn('MOVED', chk['message'])
    same = self.c.post('/api/embed/check', json={
        'db_path': str(db), 'model_key': 'placeholder', 'dataset_name': 'soil',
        'base_path': str(self.audio)}).json()
    self.assertNotIn('warn', same)
    self.assertIn('already has "soil"', same['message'])

  def test_new_name_for_an_already_embedded_folder_is_warned(self):
    db = self.root / 'db'
    self.wait(self.start(db).json()['id'])
    for folder in (self.audio, self.audio / 'site_a', self.root):
      chk = self.c.post('/api/embed/check', json={
          'db_path': str(db), 'model_key': 'placeholder', 'dataset_name': 'soil2',
          'base_path': str(folder)}).json()
      self.assertTrue(chk.get('warn'), folder)
      self.assertIn('a second time', chk['message'])
    other = self.root / 'other'
    other.mkdir()
    chk = self.c.post('/api/embed/check', json={
        'db_path': str(db), 'model_key': 'placeholder', 'dataset_name': 'soil2',
        'base_path': str(other)}).json()
    self.assertNotIn('warn', chk)

  def test_in_use_marker_from_another_studio(self):
    import json, os, socket, subprocess, sys
    db = self.root / 'db'
    self.wait(self.start(db).json()['id'])
    self.assertFalse((db / embedding.IN_USE_MARKER).exists())   # removed after the run
    # Another Studio process (a live one) is embedding into it.
    other = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    self.addCleanup(other.kill)
    info = {'pid': other.pid, 'host': socket.gethostname(), 'dataset': 'x', 'started': 'now'}
    (db / embedding.IN_USE_MARKER).write_text('note\n---\n' + json.dumps(info))
    r = self.c.post('/api/open', json={'path': str(db)})
    self.assertEqual(r.status_code, 409)
    self.assertIn('another Perch Hoplite Studio', r.json()['detail'])
    r = self.c.post('/api/embed/check', json={'db_path': str(db), 'model_key': 'placeholder',
                                              'dataset_name': 'soil'})
    self.assertEqual(r.status_code, 400)
    self.assertEqual(self.start(db).status_code, 400)
    # That process ended without cleaning up (crash): the marker is ignored.
    other.kill(); other.wait()
    self.assertEqual(self.c.post('/api/open', json={'path': str(db)}).status_code, 200)
    job = self.wait(self.start(db).json()['id'])
    self.assertEqual(job['status'], 'done', job)
    self.assertFalse((db / embedding.IN_USE_MARKER).exists())

  def test_marker_exists_while_embedding(self):
    db = self.root / 'db'
    seen = []
    orig = embedding.StudioEmbedWorker.process_all
    def spy(worker, *a, **k):
      seen.append((db / embedding.IN_USE_MARKER).read_text())
      return orig(worker, *a, **k)
    with mock.patch.object(embedding.StudioEmbedWorker, 'process_all', spy):
      self.wait(self.start(db).json()['id'])
    self.assertIn('Do not open it in a notebook', seen[0])
    self.assertFalse((db / embedding.IN_USE_MARKER).exists())

  def test_folder_entries_without_data_do_not_trigger_warnings(self):
    # A run started under a mistyped name and stopped at once leaves only an
    # audio-folder entry (as on a real WSL database): no warning about it.
    import json, sqlite3
    db = self.root / 'db'
    self.wait(self.start(db).json()['id'])
    con = sqlite3.connect(db / 'hoplite.sqlite')
    row = con.execute("SELECT value FROM hoplite_metadata WHERE key='audio_sources'").fetchone()
    sources = json.loads(row[0])
    ghost = dict(sources['audio_globs'][0], dataset_name='soil_db')
    sources['audio_globs'].append(ghost)
    con.execute("UPDATE hoplite_metadata SET value=? WHERE key='audio_sources'", (json.dumps(sources),))
    con.commit(); con.close()
    same = self.c.post('/api/embed/check', json={'db_path': str(db), 'model_key': 'placeholder',
                                                 'dataset_name': 'soil', 'base_path': str(self.audio)}).json()
    self.assertNotIn('warn', same)                                # the real name: no false warning
    self.assertIn('already has "soil"', same['message'])
    other = self.root / 'other'
    other.mkdir()
    ghost_name = self.c.post('/api/embed/check', json={'db_path': str(db), 'model_key': 'placeholder',
                                                       'dataset_name': 'soil_db', 'base_path': str(other)}).json()
    self.assertNotIn('warn', ghost_name)                          # nothing was embedded as soil_db
    real_warn = self.c.post('/api/embed/check', json={'db_path': str(db), 'model_key': 'placeholder',
                                                      'dataset_name': 'soil2', 'base_path': str(self.audio)}).json()
    self.assertTrue(real_warn['warn'])                            # real overlaps are still caught
    self.assertIn('"soil"', real_warn['message'])

  def test_only_one_job_and_no_opening_while_embedding(self):
    db = self.root / 'busy_db'
    gate = {'go': False}
    real_run = embedding.run_embedding

    def slow_run(*a, **k):
      while not gate['go']:
        time.sleep(0.02)
      return real_run(*a, **k)

    with mock.patch.object(embedding, 'run_embedding', slow_run):
      job = self.start(db).json()
      r = self.start(self.root / 'other_db')
      self.assertIn('already running', r.json()['detail'])
      (db / 'hoplite.sqlite').parent.mkdir(parents=True, exist_ok=True)
      (db / 'hoplite.sqlite').touch()
      r = self.c.post('/api/open', json={'path': str(db)})
      self.assertEqual(r.status_code, 409)
      self.assertIn('being embedded', r.json()['detail'])
      (db / 'hoplite.sqlite').unlink()  # only there to exercise the guard
      gate['go'] = True
      self.wait(job['id'])

  def test_stop(self):
    db = self.root / 'stop_db'
    job = self.start(db).json()
    self.c.post(f"/api/jobs/{job['id']}/cancel")
    job = self.wait(job['id'])
    self.assertEqual(job['status'], 'done')
    self.assertTrue(job['result']['stopped'])
    self.assertIn('continue where it stopped', job['message'])


if __name__ == '__main__':
  unittest.main()
