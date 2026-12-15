# Manual check of the database toolbar: Studio on a COPY of a database, --port 8799.
import sys
from playwright.sync_api import sync_playwright
other = sys.argv[1]
errs = []
with sync_playwright() as p:
  b = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True)
  pg = b.new_page(viewport={'width': 1300, 'height': 800})
  pg.on('pageerror', lambda e: errs.append(str(e)))
  pg.goto('http://127.0.0.1:8799/'); pg.evaluate("localStorage.clear()"); pg.reload(); pg.wait_for_timeout(800)
  print('TOOLBAR:', pg.inner_text('#db-toolbar').replace('\n', ' | '), '| card hidden:', pg.is_hidden('#db-card'))
  pg.screenshot(path='shot_toolbar.png')
  # open another DB by typing it into the details card (to build a recent list)
  pg.click('#dbt-menu-btn'); pg.click('#dbt-details')
  print('CARD shown:', pg.is_visible('#db-card'), '| close row:', pg.is_visible('#db-full-close'))
  pg.fill('#db-path', other); pg.click('#open-db'); pg.wait_for_timeout(1200)
  print('NOW:', pg.inner_text('#db-summary-name'), '| card hidden:', pg.is_hidden('#db-card'))
  pg.click('#dbt-menu-btn'); pg.wait_for_timeout(200)
  print('MENU:', pg.inner_text('#dbt-menu').replace('\n', ' | '))
  pg.screenshot(path='shot_menu.png')
  pg.click('#dbt-recent button'); pg.wait_for_timeout(1200)
  print('BACK TO:', pg.inner_text('#db-summary-name'))
  pg.click('#dbt-collapse'); pg.wait_for_timeout(200)
  print('COLLAPSED actions visible:', pg.is_visible('#db-species'), '| height:', pg.evaluate("document.querySelector('#db-toolbar').offsetHeight"))
  pg.screenshot(path='shot_collapsed.png')
  pg.reload(); pg.wait_for_timeout(800)
  print('STAYS COLLAPSED after reload:', 'collapsed' in pg.get_attribute('#db-toolbar', 'class'))
  pg.click('#dbt-collapse')
  pg.mouse.wheel(0, 2000); pg.wait_for_timeout(300)
  print('STICKY top after scroll:', pg.evaluate("document.querySelector('#db-toolbar').getBoundingClientRect().top"))
  pg.click('#db-species'); print('species panel:', pg.is_visible('#list-modal')); pg.click('#list-close')
  pg.click('#db-clear'); print('clear panel:', pg.is_visible('#clear-modal')); pg.click('#clear-close')
  # bad path shows the card with the error
  pg.click('#dbt-menu-btn'); pg.click('#dbt-details'); pg.fill('#db-path', '/nope'); pg.click('#open-db'); pg.wait_for_timeout(500)
  print('BAD PATH msg:', pg.inner_text('#db-status')[:80])
  b.close()
print('JS ERRORS:', errs)
