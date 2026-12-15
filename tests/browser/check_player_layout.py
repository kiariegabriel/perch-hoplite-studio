from playwright.sync_api import sync_playwright
errs = []
with sync_playwright() as p:
  b = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True)
  pg = b.new_page(viewport={'width': 1300, 'height': 950})
  pg.on('pageerror', lambda e: errs.append(str(e)))
  pg.goto('http://127.0.0.1:8799/'); pg.wait_for_timeout(600)
  pg.fill('#annotator', 'tester')
  pg.click('button[data-tab="label"]'); pg.check('input[name="source"][value="random"]')
  pg.click('#start'); pg.wait_for_selector('#review-view:not([hidden])'); pg.wait_for_timeout(1500)
  y = lambda sel: round(pg.locator(sel).bounding_box()['y'])
  print('y: view-row', y('.view-row'), '| spectrogram', y('#viz'), '| play', y('#play'), '| answers', y('#target-card') if pg.is_visible('#target-card') else '-')
  pg.click('#play'); pg.wait_for_timeout(1200); print('clock after play:', pg.inner_text('#clock'))
  pg.uncheck('#show-spec'); pg.wait_for_timeout(300); print('play y without spectrogram:', y('#play'))
  pg.check('#show-spec'); pg.wait_for_timeout(800)
  pg.screenshot(path='shot_player.png')
  b.close()
print('JS ERRORS:', errs)
