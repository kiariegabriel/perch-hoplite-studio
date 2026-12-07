from playwright.sync_api import sync_playwright
with sync_playwright() as p:
  b = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True)
  page = b.new_page(viewport={'width': 1300, 'height': 1000}); errs = []
  page.on('pageerror', lambda e: errs.append(str(e)))
  reqs = []
  page.on('request', lambda r: 'label_summary' in r.url or 'review/quick' in r.url and reqs.append(r.url.split('8766')[1][:40]))
  page.on('request', lambda r: 'label_summary' in r.url and reqs.append(r.url.split('8766')[1][:40]))
  page.goto('http://localhost:8766/'); page.evaluate('localStorage.clear()'); page.reload()
  page.fill('#annotator', 'claude_test')
  page.click('.tab[data-tab=agile]'); page.wait_for_selector('#agile-query-card:not([hidden])')
  page.locator('#agile-query-card .combo input').first.click(); page.keyboard.type('wind', delay=10); page.keyboard.press('Enter')
  page.check('input[name=ag-src][value=centroid]'); page.click('#ag-search')
  page.wait_for_timeout(4000); print('search message:', repr(page.inner_text('#ag-search-msg')), '| target:', page.locator('#agile-query-card .combo input').first.input_value())
  page.wait_for_selector('#agile-results-card:not([hidden])', timeout=60000)
  row = lambda: [' '.join(t.split()) for t in page.locator('#ag-labels tr').all_inner_texts() if 'Wind' in t]
  print('before answering:', row())
  page.click('#ag-view-grid'); page.wait_for_selector('.gcard')
  page.locator('.gcard').nth(3).locator('button[data-answer=no]').click()
  n_before = len(reqs)
  page.wait_for_timeout(3000)
  print('requests after click:', reqs[n_before:])
  print('after one "No" (no reload):', row())
  print('errors:', errs or 'none'); b.close()
