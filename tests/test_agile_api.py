"""End-to-end tests of the Agile-modelling API with a fake embedding model."""

import csv
import io
import pathlib
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from ml_collections import config_dict
from perch_hoplite.db import sqlite_usearch_impl

from hoplite_studio import server

DIM = 8
SR = 48000


def make_project(root: pathlib.Path):
  """2 recordings x 8 windows. Windows at 0-5 s and 20-25 s 'contain ant':
  their embeddings point along dimension 0; others along dimension 1."""
  audio_dir = root / 'audio'
  audio_dir.mkdir(parents=True)
  t = np.arange(40 * SR) / SR
  for name in ('a.wav', 'b.wav'):
    sf.write(audio_dir / name, 0.05 * np.sin(2 * np.pi * 2000 * t), SR)
  db = sqlite_usearch_impl.SQLiteUSearchDB.create(
      db_path=str(root / 'db'), usearch_cfg=sqlite_usearch_impl.get_default_usearch_config(DIM))
  sources = config_dict.ConfigDict()
  sources.audio_globs = [{'dataset_name': 't', 'base_path': str(audio_dir), 'file_glob': '*.wav'}]
  db.insert_metadata('audio_sources', sources)
  mc = config_dict.ConfigDict()
  mc.model_key = 'fake'
  mc.embedding_dim = DIM
  mc.model_config = config_dict.ConfigDict({'window_size_s': 5.0, 'sample_rate': 32000})
  db.insert_metadata('model_config', mc)
  dep = db.insert_deployment(name='site', project='p')
  rng = np.random.default_rng(0)
  recs, wins = [], {}
  for name in ('a.wav', 'b.wav'):
    rec = db.insert_recording(filename=name, deployment_id=dep)
    recs.append(rec)
    for s in range(0, 40, 5):
      direction = 0 if s in (0, 20) else 1
      emb = 0.1 * rng.normal(size=DIM) + 3.0 * np.eye(DIM)[direction]
      wins[(rec, s)] = db.insert_window(rec, [float(s), s + 5.0], emb.astype(np.float32))
  db.commit()
  return root / 'db', recs, wins


class FakeModel:
  """Embeds every clip as 'ant' (dimension 0)."""
  sample_rate = 32000

  def embed(self, audio):
    return types.SimpleNamespace(embeddings=(3.0 * np.eye(DIM)[0])[None, None, :])


class AgileApiTest(unittest.TestCase):

  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.root = pathlib.Path(self.tmp.name)
    self.db_dir, self.recs, self.wins = make_project(self.root)
    app = server.create_app(db_path=str(self.db_dir))
    self.studio = app.state.studio
    self.studio.model.set(FakeModel(), 'fake model')
    self.c = TestClient(app)
    r = self.c.post('/api/migrate')
    self.assertEqual(r.status_code, 200, r.text)

  def tearDown(self):
    self.tmp.cleanup()

  # -- helpers --

  def search(self, query, **kw):
    body = {'query': query, 'target_label': 'wind', 'annotator': 'amina', 'n': 4, **kw}
    r = self.c.post('/api/agile/search', json=body)
    self.assertEqual(r.status_code, 200, r.text)
    return r.json()

  def answer(self, rec, s, answer, label='wind', annotator='amina'):
    r = self.c.post('/api/review/quick', json={
        'recording_id': rec, 'start_s': s, 'end_s': s + 5.0, 'annotator': annotator,
        'label': label, 'answer': answer})
    self.assertEqual(r.status_code, 200, r.text)

  def rows(self, rec, s):
    return self.c.get(f'/api/segment?recording_id={rec}&start_s={s}&end_s={s + 5}').json()['rows']

  def upload(self, name='query.wav'):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(SR * 8, np.float32), SR, format='WAV')
    r = self.c.post(f'/api/agile/query_audio?filename={name}', content=buf.getvalue())
    return r

  # -- query clips --

  def test_upload_play_and_spectrogram(self):
    r = self.upload()
    self.assertEqual(r.status_code, 200, r.text)
    q = r.json()
    self.assertAlmostEqual(q['duration_s'], 8.0, places=2)
    a = self.c.get(f"/api/agile/query_audio/{q['query_id']}/audio?start_s=0&end_s=8")
    self.assertEqual(a.status_code, 200)
    self.assertEqual(sf.info(io.BytesIO(a.content)).samplerate, SR)
    s = self.c.get(f"/api/agile/query_audio/{q['query_id']}/spectrogram?start_s=0&end_s=5")
    self.assertEqual(s.content[:4], b'\x89PNG')

  def test_choose_file_uses_it_in_place(self):
    clip = self.root / 'my_seeds' / 'lion roar.wav'
    clip.parent.mkdir()
    sf.write(clip, np.zeros(SR * 6, np.float32), SR)
    r = self.c.post('/api/agile/query_file', json={'path': str(clip)})
    self.assertEqual(r.status_code, 200, r.text)
    info = r.json()
    self.assertEqual(info['path'], str(clip.resolve()))
    self.assertAlmostEqual(info['duration_s'], 6.0, places=2)
    again = self.c.post('/api/agile/query_file', json={'path': str(clip)}).json()
    self.assertEqual(again['query_id'], info['query_id'])        # same file, same id
    self.assertFalse((self.db_dir / 'studio_queries').exists())  # nothing copied
    res = self.search({'kind': 'audio', 'query_id': info['query_id'], 'start_s': 0}, thorough=True)
    self.assertTrue(res['results'])
    r = self.c.post('/api/agile/query_file', json={'path': str(self.root / 'missing.wav')})
    self.assertIn('File not found', r.json()['detail'])
    (self.root / 'notes.txt').write_text('x')
    r = self.c.post('/api/agile/query_file', json={'path': str(self.root / 'notes.txt')})
    self.assertIn('not a supported audio file', r.json()['detail'])

  def test_uploads_are_temporary_and_outside_the_db(self):
    info = self.upload().json()
    p = pathlib.Path(info['path'])
    self.assertTrue(p.exists())
    self.assertNotIn(str(self.db_dir), str(p))
    self.assertFalse((self.db_dir / 'studio_queries').exists())
    tmp_dir = p.parent
    self.studio.queries._tmp.cleanup()   # what happens when Studio stops  # pylint: disable=protected-access
    self.assertFalse(tmp_dir.exists())

  def test_upload_rejects_non_audio(self):
    r = self.c.post('/api/agile/query_audio?filename=notes.txt', content=b'hello')
    self.assertEqual(r.status_code, 400)
    self.assertIn('not a supported audio file', r.json()['detail'])

  def test_bad_query_id_is_rejected(self):
    r = self.c.get('/api/agile/query_audio/..%2F..%2Fetc%2Fpasswd/audio')
    self.assertIn(r.status_code, (400, 404))

  # -- search --

  def test_audio_query_finds_ant_windows_first(self):
    qid = self.upload().json()['query_id']
    res = self.search({'kind': 'audio', 'query_id': qid, 'start_s': 1.0}, thorough=True)
    top = {(r['recording_id'], r['start_s']) for r in res['results']}
    want = {(rec, s) for rec in self.recs for s in (0.0, 20.0)}
    self.assertEqual(top, want)
    self.assertIn('fake model', res['query'])
    self.assertIsNone(res['results'][0]['answer'])

  def test_segment_query(self):
    res = self.search({'kind': 'segment', 'recording_id': self.recs[0],
                       'start_s': 20.0, 'end_s': 25.0}, thorough=True)
    self.assertIn((self.recs[0], 20.0), {(r['recording_id'], r['start_s']) for r in res['results']})

  def test_centroid_query_needs_positives(self):
    r = self.c.post('/api/agile/search', json={
        'query': {'kind': 'centroid', 'label': 'wind'}, 'target_label': 'wind'})
    self.assertEqual(r.status_code, 400)
    self.assertIn('No windows are labelled "yes"', r.json()['detail'])
    self.answer(self.recs[0], 0.0, 'yes')
    res = self.search({'kind': 'centroid', 'label': 'wind'}, hide_labelled=False, thorough=True)
    self.assertIn('average of 1', res['query'])

  def test_hide_labelled(self):
    qid = self.upload().json()['query_id']
    q = {'kind': 'audio', 'query_id': qid, 'start_s': 0}
    self.answer(self.recs[0], 0.0, 'yes')
    res = self.search(q, thorough=True)
    self.assertNotIn((self.recs[0], 0.0), {(r['recording_id'], r['start_s']) for r in res['results']})
    self.assertEqual(res['hidden_already_labelled'], 1)
    res = self.search(q, thorough=True, hide_labelled=False)
    first = [r for r in res['results'] if (r['recording_id'], r['start_s']) == (self.recs[0], 0.0)]
    self.assertEqual(first[0]['answer'], 'yes')

  def test_target_sampling(self):
    qid = self.upload().json()['query_id']
    q = {'kind': 'audio', 'query_id': qid, 'start_s': 0}
    ant = {(rec, s) for rec in self.recs for s in (0.0, 20.0)}
    # Ant windows score ~9, others ~0. Target 0 -> non-ant windows only.
    res = self.search(q, target_score=0.0, n=6, hide_labelled=False)
    got = {(r['recording_id'], r['start_s']) for r in res['results']}
    self.assertEqual(len(got), 6)
    self.assertFalse(got & ant)
    self.assertTrue(all(abs(r['score']) < 2 for r in res['results']))  # real scores
    self.assertIn('closest to 0', res['query'])
    scores = [r['score'] for r in res['results']]
    self.assertEqual(scores, sorted(scores, reverse=True))  # most similar first, like Hoplite
    res = self.search(q, target_score=9.0, n=4, hide_labelled=False)
    self.assertEqual({(r['recording_id'], r['start_s']) for r in res['results']}, ant)

  def test_random_sample_differs_between_runs(self):
    # Like the notebook: no fixed seed, so each review samples anew.
    from unittest import mock
    from perch_hoplite.db import brutalism
    seen = []
    real = brutalism.brute_search
    def spy(*a, **k):
      seen.append(k.get('rng_seed'))
      return real(*a, **k)
    with mock.patch.object(brutalism, 'brute_search', spy):
      self.search({'kind': 'segment', 'recording_id': self.recs[0], 'start_s': 0, 'end_s': 5},
                  target_score=0.0, hide_labelled=False)
    self.assertEqual(seen, [None])

  def test_score_distribution(self):
    qid = self.upload().json()['query_id']
    d = self.c.post('/api/agile/score_distribution', json={
        'query': {'kind': 'audio', 'query_id': qid, 'start_s': 0}}).json()
    self.assertEqual(d['kind'], 'similarity')
    self.assertEqual(sum(d['counts']), 16)         # all 16 windows (< 2048)
    self.assertEqual(len(d['edges']), len(d['counts']) + 1)
    self.assertGreater(d['top'], 7)                # an ant window
    self.assertLessEqual(d['min'], d['percentiles']['50'])
    r = self.c.post('/api/agile/score_distribution', json={})
    self.assertEqual(r.status_code, 400)

  def test_unknown_target_label(self):
    r = self.c.post('/api/agile/search', json={
        'query': {'kind': 'centroid', 'label': 'wind'}, 'target_label': 'wnd'})
    self.assertEqual(r.status_code, 400)

  # -- quick answers keep details --

  def test_quick_answer_keeps_details(self):
    rec = self.recs[0]
    r = self.c.post('/api/review', json={
        'recording_id': rec, 'start_s': 0.0, 'end_s': 5.0, 'annotator': 'amina',
        'target': {'label': 'wind', 'answer': 'yes', 'calls': [{'start': 1, 'end': 2}]},
        'others': [{'label': 'rain', 'note': 'light'}], 'exhaustive': True, 'note': 'seg note'})
    self.assertEqual(r.status_code, 200, r.text)
    self.answer(rec, 0.0, 'unsure')   # keeps call times, changes answer
    rows = {(x['label'], x['answer'], x['start']) for x in self.rows(rec, 0.0)}
    self.assertEqual(rows, {('wind', 'unsure', 1.0), ('rain', 'yes', None)})
    self.answer(rec, 0.0, 'no')       # "no" drops the call times
    rows = self.rows(rec, 0.0)
    self.assertEqual({(x['label'], x['answer'], x['start']) for x in rows},
                     {('wind', 'no', None), ('rain', 'yes', None)})
    self.assertTrue(all(x['exhaustive'] for x in rows))
    self.assertEqual({x['segment_note'] for x in rows}, {'seg note'})
    self.assertEqual([x['note'] for x in rows if x['label'] == 'rain'], ['light'])

  def test_statuses(self):
    self.answer(self.recs[0], 0.0, 'no')
    self.answer(self.recs[0], 5.0, 'yes', annotator='gabe')
    r = self.c.post('/api/agile/statuses', json={
        'label': 'wind', 'annotator': 'amina', 'segments': [
            {'recording_id': self.recs[0], 'start_s': 0.0, 'end_s': 5.0},
            {'recording_id': self.recs[0], 'start_s': 5.0, 'end_s': 10.0}]}).json()
    self.assertEqual(r[0]['answer'], 'no')
    self.assertIsNone(r[1]['answer'])
    self.assertTrue(r[1]['reviewed_by_others'])

  # -- training, classifier review, inference --

  def label_all(self):
    for rec in self.recs:
      for s in range(0, 40, 5):
        self.answer(rec, float(s), 'yes' if s in (0, 20) else 'no')

  def test_train_review_and_inference(self):
    self.label_all()
    summary = {x['label']: x for x in self.c.get('/api/agile/label_summary').json()}
    self.assertEqual(summary['wind']['positive'], 4)
    self.assertEqual(summary['wind']['negative'], 12)

    # Toy 8-dim embeddings start far from the answer; give training room.
    r = self.c.post('/api/agile/train', json={'labels': ['wind'], 'name': 'wind test',
                                              'num_steps': 300, 'learning_rate': 0.01})
    self.assertEqual(r.status_code, 200, r.text)
    rep = r.json()
    cid = rep['id']
    self.assertIn('metrics', rep)
    self.assertEqual([c['id'] for c in self.c.get('/api/agile/classifiers').json()], [cid])

    for mode in ('top', 'borderline', 'target'):
      with self.subTest(mode=mode):
        r = self.c.post('/api/agile/classifier_search', json={
            'classifier_id': cid, 'label': 'wind', 'mode': mode, 'n': 4,
            'annotator': 'amina', 'hide_labelled': False})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(r.json()['results']), 4)
    # Margin sampling at a chosen logit, on a random sample of segments.
    r = self.c.post('/api/agile/classifier_search', json={
        'classifier_id': cid, 'label': 'wind', 'mode': 'target', 'target_logit': -3.0,
        'sample_size': 10, 'n': 3, 'hide_labelled': False}).json()
    self.assertIn('logit near -3', r['query'])
    self.assertIn('searched a random 10 segments', r['query'])
    self.assertNotIn('segments segments', r['query'])
    self.assertEqual(len(r['results']), 3)
    self.assertTrue(all(x['start_s'] not in (0.0, 20.0) for x in r['results']))  # "no" side
    d = self.c.post('/api/agile/score_distribution', json={
        'classifier_id': cid, 'label': 'wind'}).json()
    self.assertEqual(d['kind'], 'logit')
    self.assertGreater(d['top'], 0)
    top = self.c.post('/api/agile/classifier_search', json={
        'classifier_id': cid, 'label': 'wind', 'mode': 'top', 'n': 4,
        'hide_labelled': False}).json()['results']
    self.assertEqual({r['start_s'] for r in top}, {0.0, 20.0})

    job = self.c.post('/api/agile/inference', json={'classifier_id': cid, 'threshold': 0.0}).json()
    for _ in range(100):
      job = self.c.get(f"/api/jobs/{job['id']}").json()
      if job['status'] != 'running':
        break
      time.sleep(0.05)
    self.assertEqual(job['status'], 'done', job)
    self.assertEqual(job['result']['windows_scored'], 16)
    f = self.c.get(f"/api/agile/inference_file/{job['result']['filename']}")
    rows = list(csv.DictReader(io.StringIO(f.text)))
    self.assertEqual({(r['filename'], float(r['window_start_s'])) for r in rows},
                     {(n, s) for n in ('a.wav', 'b.wav') for s in (0.0, 20.0)})
    self.assertEqual(rows[0]['display_name'], 'Wind')
    self.assertEqual(rows[0]['deployment'], 'site')

  def test_same_name_replaces_only_when_confirmed(self):
    self.label_all()
    body = {'labels': ['wind'], 'name': 'Wind model', 'num_steps': 20}
    first = self.c.post('/api/agile/train', json=body)
    self.assertEqual(first.json()['id'], 'Wind_model')
    with mock.patch('hoplite_studio.training.train', side_effect=AssertionError('should not train')):
      again = self.c.post('/api/agile/train', json=body)     # refused BEFORE training
    self.assertEqual(again.status_code, 409)
    self.assertIn('already exists', again.json()['detail'])
    replaced = self.c.post('/api/agile/train', json={**body, 'overwrite': True})
    self.assertEqual(replaced.status_code, 200)
    other = self.c.post('/api/agile/train', json={**body, 'name': 'Wind model 2'})
    ids = [c['id'] for c in self.c.get('/api/agile/classifiers').json()]
    self.assertEqual(sorted(ids), ['Wind_model', 'Wind_model_2'])
    self.assertEqual(ids[0], 'Wind_model_2')                 # newest first

  def wait_job(self, job_id):
    for _ in range(200):
      job = self.c.get(f'/api/jobs/{job_id}').json()
      if job['status'] != 'running':
        return job
      time.sleep(0.05)
    self.fail('job did not finish')

  def test_inference_csv_names_and_runs(self):
    self.label_all()
    cid = self.c.post('/api/agile/train', json={'labels': ['wind'], 'name': 'w', 'num_steps': 300,
                                               'learning_rate': 0.01}).json()['id']
    name = self.c.get(f'/api/agile/inference_default_name?classifier_id={cid}&threshold=2').json()['filename']
    self.assertRegex(name, r'^w_thr2_\d{4}-\d\d-\d\d_\d{4}\.csv$')
    job = self.wait_job(self.c.post('/api/agile/inference', json={
        'classifier_id': cid, 'threshold': 0.0, 'filename': 'my run'}).json()['id'])
    self.assertEqual(job['result']['filename'], 'my_run.csv')
    r = self.c.post('/api/agile/inference', json={'classifier_id': cid, 'filename': 'my_run.csv'})
    self.assertEqual(r.status_code, 409)                    # refused before running
    self.assertIn('already exists', r.json()['detail'])
    job = self.wait_job(self.c.post('/api/agile/inference', json={
        'classifier_id': cid, 'threshold': 5.0, 'filename': 'my_run.csv', 'overwrite': True}).json()['id'])
    self.assertEqual(job['status'], 'done')
    job = self.wait_job(self.c.post('/api/agile/inference', json={
        'classifier_id': cid, 'filename': '../../escape'}).json()['id'])
    self.assertEqual(job['result']['filename'], 'escape.csv')   # stays in studio_inference/
    runs = {x['filename']: x for x in self.c.get('/api/agile/inference_runs').json()}
    self.assertEqual(set(runs), {'my_run.csv', 'escape.csv'})
    self.assertEqual(runs['my_run.csv']['threshold'], 5.0)     # the replacement's summary
    self.assertEqual(runs['my_run.csv']['classifier_id'], cid)
    self.assertIn('wind', runs['my_run.csv']['detections'])
    self.assertTrue(runs['my_run.csv']['path'].endswith('studio_inference/my_run.csv'))

  def test_train_errors_are_readable(self):
    r = self.c.post('/api/agile/train', json={'labels': ['wind']})
    self.assertEqual(r.status_code, 400)
    self.assertIn('no "yes" examples', r.json()['detail'])
    r = self.c.post('/api/agile/train', json={'labels': []})
    self.assertIn('Tick at least one', r.json()['detail'])

  def test_parallel_requests_do_not_collide(self):
    # Browsers fire several requests at once; Hoplite's DB has ONE shared
    # sqlite cursor, so any unlocked access fails with "Recursive use of
    # cursors". Hammer a mix of endpoints from several threads.
    import concurrent.futures
    rec = self.recs[0]
    calls = [
        lambda: self.c.get('/api/status'),
        lambda: self.c.get('/api/agile/label_summary'),
        lambda: self.c.get('/api/agile/classifiers'),
        lambda: self.c.get(f'/api/segment?recording_id={rec}&start_s=0&end_s=5'),
        lambda: self.c.post('/api/agile/statuses', json={'label': 'wind', 'annotator': 'x',
            'segments': [{'recording_id': rec, 'start_s': 0, 'end_s': 5}]}),
        lambda: self.c.post('/api/review/quick', json={'recording_id': rec, 'start_s': 5.0,
            'end_s': 10.0, 'annotator': 'p', 'label': 'wind', 'answer': 'yes'}),
        lambda: self.c.post('/api/agile/search', json={'query': {'kind': 'segment',
            'recording_id': rec, 'start_s': 0, 'end_s': 5}, 'target_label': 'wind'}),
    ]
    ex = concurrent.futures.ThreadPoolExecutor(8)
    futures = [ex.submit(calls[i % len(calls)]) for i in range(140)]
    try:
      # Unlocked access can also DEADLOCK instead of erroring: time out so the
      # test reports a failure rather than hanging forever.
      done, pending = concurrent.futures.wait(futures, timeout=60)
      self.assertFalse(pending, f'{len(pending)} requests hung (DB deadlock?)')
      codes = [f.result().status_code for f in done]
    finally:
      ex.shutdown(wait=False, cancel_futures=True)
    self.assertEqual(set(codes), {200}, codes)

  def test_inference_file_path_traversal_blocked(self):
    r = self.c.get('/api/agile/inference_file/..%2F..%2Fhoplite.sqlite')
    self.assertEqual(r.status_code, 404)


if __name__ == '__main__':
  unittest.main()
