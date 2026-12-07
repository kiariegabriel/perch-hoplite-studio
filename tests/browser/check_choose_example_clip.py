from playwright.sync_api import sync_playwright
SEEDS = '/path/to/scratch'
with sync_playwright() as p:
  b = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True)
  page = b.new_page(viewport={'width': 1300, 'height': 1000}); errs = []
  page.on('pageerror', lambda e: errs.append(str(e)))
  page.goto('http://localhost:8766/'); page.evaluate('localStorage.clear()'); page.reload()
  page.click('.tab[data-tab=agile]'); page.wait_for_selector('#agile-query-card:not([hidden])')
  page.click('#ag-choose-file'); page.wait_for_selector('#fs-modal:not([hidden])')
  print('"Use this folder" hidden in file mode:', page.is_hidden('#fs-choose'))
  page.fill('#fs-path', SEEDS); page.click('#fs-go')
  page.wait_for_selector('#fs-list li.file')
  print('files listed:', [t for t in page.locator('#fs-list li.file').all_inner_texts()][:4])
  page.locator('#fs-list li.file', has_text='ant_query_26s.wav').click()
  page.wait_for_selector('#ag-clip:not([hidden])', timeout=60000)
  print('chosen:', page.inner_text('#ag-file-name'), '|', page.inner_text('#ag-clip-info'))
  page.locator('#agile-query-card .combo input').first.click(); page.keyboard.type('ant stridulation 3', delay=10); page.keyboard.press('Enter')
  page.click('#ag-search'); page.wait_for_selector('#agile-results-card:not([hidden])', timeout=120000)
  print('search:', page.inner_text('#ag-results-desc')[:80])
  page.reload(); page.click('.tab[data-tab=agile]'); page.click('#ag-choose-file'); page.wait_for_selector('#fs-list li')
  print('browser reopens in last folder:', page.input_value('#fs-path'))
  page.locator('#agile-query-card').screenshot(path='shots/f1_choose.png') if False else None
  b.close()
print('errors:', errs or 'none')
