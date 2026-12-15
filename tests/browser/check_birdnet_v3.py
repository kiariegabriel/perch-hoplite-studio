"""Browser check: embed with BirdNET 3.0, open the database, search with a clip.

Run a test server first, e.g. (CPU only):
  CUDA_VISIBLE_DEVICES= hoplite-studio serve --port 8799 --no-browser
then:
  BASE=/path/to/audio QUERY=/path/to/example.wav DB=/path/to/scratch/bn3_db \
    python tests/browser/check_birdnet_v3.py
"""
import os
import time
from playwright.sync_api import sync_playwright

URL = os.environ.get('URL', 'http://localhost:8799/')
BASE = os.environ.get('BASE', '/path/to/your/audio')
QUERY = os.environ.get('QUERY', '/path/to/an/example_clip.wav')
DB = os.environ.get('DB', '/path/to/scratch/birdnet_v3_db')
errors = []; T = time.time()
def log(*a): print(f'[{time.time()-T:5.1f}s]', *a, flush=True)

with sync_playwright() as p:
  b = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True)
  page = b.new_page(viewport={'width': 1300, 'height': 1000})
  page.on('pageerror', lambda e: errors.append('pageerror: ' + str(e)))
  page.on('console', lambda m: m.type == 'error' and errors.append('console: ' + m.text))
  page.on('dialog', lambda d: d.accept())
  page.on('response', lambda r: r.status >= 400 and errors.append(
      f'HTTP {r.status} {r.request.method} {r.url.split("/", 3)[-1][:80]} {(r.request.post_data or "")[:160]}'))
  page.goto(URL); page.evaluate('localStorage.clear()'); page.reload()
  page.fill('#annotator', 'claude_test')
  page.click('.tab[data-tab=embed]')
  page.wait_for_selector('#em-models label')
  log('models:', [t.split('\n')[0] for t in page.locator('#em-models label').all_inner_texts()])
  page.check('input[name=em-model][value="birdnet_v3.0"]')
  log('banner:', page.inner_text('#em-gpu'))
  # One natural change event (fill + Tab). Filling and also dispatching
  # 'change' scans twice, and the second scan's suggested database path can
  # land in the middle of the next fill.
  page.fill('#em-base', BASE); page.press('#em-base', 'Tab')
  page.wait_for_selector('#em-scan-result:not([hidden])', timeout=60000)
  page.wait_for_load_state('networkidle')
  log('scan:', page.inner_text('#em-scan-result p >> nth=0'))
  page.fill('#em-dataset', 'bn3_check'); page.press('#em-dataset', 'Tab')
  page.fill('#em-db', DB); page.press('#em-db', 'Tab')
  page.wait_for_load_state('networkidle')
  page.wait_for_function("document.getElementById('em-check-msg').textContent.includes(%r)" % DB,
                         timeout=10000)
  log('check:', page.inner_text('#em-check-msg'))
  # Never embed anywhere but the scratch DB.
  assert page.input_value('#em-db') == DB, page.input_value('#em-db')
  assert DB in page.inner_text('#em-check-msg'), page.inner_text('#em-check-msg')
  page.click('#em-start')
  page.wait_for_selector('#em-job-card:not([hidden])')
  phases = set()
  for _ in range(1200):
    msg = page.inner_text('#em-job-msg')
    phases.add(msg.split('…')[0][:60])
    if msg.startswith('✓') or page.locator('#em-job-result p').count():
      break
    page.wait_for_timeout(500)
  log('phases seen:', sorted(phases))
  log('result:', page.inner_text('#em-job-msg'), '|', page.inner_text('#em-job-result p >> nth=0'))
  page.screenshot(path='shots/bn3_1_embedded.png', full_page=True)
  log('buttons:', [t for t in page.locator('#em-job-result button, #em-job-result a').all_inner_texts()])
  page.locator('#em-job-result button, #em-job-result a', has_text='Open').first.click()
  # Wait for THIS database (another one may have been open before).
  page.wait_for_function('document.getElementById("db-path").value === %r' % DB, timeout=60000)
  page.wait_for_load_state('networkidle')
  if page.is_visible('#migrate-box'):   # a new database is prepared for labels first
    page.click('#migrate')
  page.wait_for_selector('#db-toolbar:not([hidden])', timeout=60000)
  log('toolbar:', page.inner_text('#db-toolbar').replace('\n', ' ')[:150])
  page.click('.tab[data-tab=agile]'); page.wait_for_selector('#agile-query-card:not([hidden])')
  page.click('#ag-choose-file'); page.wait_for_selector('#fs-modal:not([hidden])')
  page.wait_for_load_state('networkidle')
  for _ in range(20):   # the chooser may still be loading its first folder
    if page.input_value('#fs-path') == os.path.dirname(QUERY) and page.locator('#fs-list li.file').count():
      break
    page.fill('#fs-path', os.path.dirname(QUERY)); page.click('#fs-go')
    page.wait_for_timeout(500)
  log('chooser lists:', page.locator('#fs-list li').count(), 'items, files:',
      page.locator('#fs-list li.file').count())
  page.wait_for_selector('#fs-list li.file')
  page.locator('#fs-list li.file', has_text=os.path.basename(QUERY)).click()
  page.wait_for_selector('#ag-clip:not([hidden])', timeout=60000)
  log('query clip:', page.inner_text('#ag-clip-info'))
  page.locator('#agile-query-card .combo input').first.click()
  page.keyboard.type('biophony', delay=10); page.keyboard.press('Enter')
  t = time.time()
  page.click('#ag-search'); page.wait_for_selector('#agile-results-card:not([hidden])', timeout=300000)
  log(f'search ({time.time()-t:.1f}s):', page.inner_text('#ag-results-desc')[:120])
  page.wait_for_function("document.getElementById('audio').src.startsWith('blob:')", timeout=60000)
  log('top results:', [t.replace('\n', ' ')[:70] for t in page.locator('#ag-list li').all_inner_texts()[:10]])
  log('player clock:', page.inner_text('#seg-count'))
  page.screenshot(path='shots/bn3_2_search.png', full_page=False)
  b.close()
# Expected: the form first suggests a database next to the audio folder; if
# that one was made with another model, /api/embed/check refuses it (400).
errors = [e for e in errors if 'api/embed/check' not in e and 'status of 400' not in e]
print('errors:', errors or 'none')
