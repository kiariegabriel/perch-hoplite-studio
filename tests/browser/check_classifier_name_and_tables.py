from playwright.sync_api import sync_playwright
with sync_playwright() as p:
  b = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True)
  page = b.new_page(viewport={'width': 1400, 'height': 1000}); errs = []; dialogs = []
  page.on('pageerror', lambda e: errs.append(str(e)))
  page.on('dialog', lambda d: (dialogs.append(d.message.split('\n')[0]), d.accept()))
  page.goto('http://localhost:8766/'); page.evaluate('localStorage.clear()'); page.reload()
  page.click('.tab[data-tab=agile]'); page.wait_for_selector('#agile-query-card:not([hidden])')
  page.locator('#agile-query-card .combo input').first.click(); page.keyboard.type('ant stridulation 3', delay=10); page.keyboard.press('Enter')
  page.wait_for_selector('#ag-labels tr input:checked')
  page.fill('#ag-clf-name', 'name test')
  page.click('#ag-train'); page.wait_for_function("document.getElementById('ag-train-msg').textContent.startsWith('Saved')", timeout=120000)
  print('1st:', page.inner_text('#ag-train-msg'))
  page.click('#ag-train'); page.wait_for_function("document.getElementById('ag-train-msg').textContent.includes('replaced')", timeout=120000)
  print('dialog:', dialogs, '| 2nd:', page.inner_text('#ag-train-msg'))
  print('classifier list:', page.locator('#ag-clf option').all_inner_texts())
  def cols(sel):  # x-centre of header vs first data cell, per numeric column
    return page.evaluate(f"""() => {{ const t = document.querySelector('{sel}');
      const hs = [...t.querySelectorAll('thead th, tr:first-child th')]; const r = t.querySelector('tbody tr');
      return [...r.children].map((td, i) => hs[i] ? [hs[i].textContent.trim().slice(0,14), Math.round(hs[i].getBoundingClientRect().right - td.getBoundingClientRect().right)] : null).filter(Boolean); }}""")
  print('labels table (header right edge - cell right edge):', cols('.labels-table'))
  print('report table:', cols('#ag-train-report table'))
  page.locator('#agile-train-card').screenshot(path='shots/t1_tables.png')
  b.close()
print('errors:', errs or 'none')
