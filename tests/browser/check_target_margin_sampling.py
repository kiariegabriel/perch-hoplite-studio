import re
from playwright.sync_api import sync_playwright
def score_of(t):
  return float(next(x for x in t.split('\n') if re.fullmatch(r'-?\d+\.\d\d', x.strip())))
errors = []
with sync_playwright() as p:
  b = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True)
  page = b.new_page(viewport={'width': 1300, 'height': 1000})
  page.on('pageerror', lambda e: errors.append(str(e)))
  page.on('response', lambda r: r.status >= 400 and errors.append(f'HTTP {r.status} {r.url[-60:]}'))
  page.goto('http://localhost:8766/'); page.evaluate('localStorage.clear()'); page.reload()
  page.fill('#annotator', 'claude_test')
  page.click('.tab[data-tab=agile]'); page.wait_for_selector('#agile-query-card:not([hidden])')
  page.locator('#agile-query-card .combo input').first.click(); page.keyboard.type('ant stridulation 3', delay=10); page.keyboard.press('Enter')
  page.set_input_files('#ag-file', 'ant_query_26s.wav'); page.wait_for_selector('#ag-clip:not([hidden])')
  page.eval_on_selector('#ag-slider', "el => { el.value = 9; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); }")
  page.check('input[name=ag-mode][value=target]')
  page.wait_for_selector('#ag-hist svg', timeout=120000); page.wait_for_timeout(500)
  print('default target:', page.input_value('#ag-target-score'), '|', page.inner_text('#ag-target-hint'))
  print('slider range:', page.get_attribute('#ag-target-slider', 'min'), '→', page.get_attribute('#ag-target-slider', 'max'))
  page.locator('#ag-target-box').screenshot(path='shots/s1_query_hist.png')
  page.fill('#ag-target-score', '12'); page.dispatch_event('#ag-target-score', 'change'); page.wait_for_timeout(200)
  print('target 12:', page.inner_text('#ag-target-hint'))
  page.click('#ag-search'); page.wait_for_selector('#agile-results-card:not([hidden])', timeout=120000)
  scores = [score_of(t) for t in page.locator('#ag-list li').all_inner_texts()]
  print('results:', page.inner_text('#ag-results-desc')[:90], '| n', len(scores), '| score range %.2f–%.2f' % (min(scores), max(scores)))
  print('message:', page.inner_text('#ag-search-msg'))
  # Classifier side
  page.locator('#agile-train-card').scroll_into_view_if_needed()
  page.wait_for_selector('#ag-labels tr')
  page.fill('#ag-clf-name', 'sampling ui test'); page.click('#ag-train')
  page.wait_for_selector('#ag-train-report table', timeout=120000)
  page.wait_for_selector('#ag-clf-hist svg', timeout=60000)
  page.locator('#agile-train-card').screenshot(path='shots/s2_clf_hist.png')
  page.fill('#ag-logit', '-2'); page.click('text=Review options'); page.fill('#ag-sample', '50000')
  page.click('#ag-review-border')
  page.wait_for_function("document.getElementById('ag-results-desc').textContent.includes('logit near -2')", timeout=60000)
  scores = [score_of(t) for t in page.locator('#ag-list li').all_inner_texts()]
  print('margin results:', page.inner_text('#ag-results-desc')[:110], '| logits %.2f–%.2f' % (min(scores), max(scores)))
  b.close()
print('errors:', errors or 'none')
