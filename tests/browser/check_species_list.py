# Manual check: run a Studio on a COPY of a small database with --port 8799 first.
# It adds the example list, a Striped Hyena entry and a Leopard to that copy's species list.
from playwright.sync_api import sync_playwright
errs = []
with sync_playwright() as p:
  b = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True)
  pg = b.new_page(viewport={'width': 1300, 'height': 950})
  pg.on('pageerror', lambda e: errs.append(str(e)))
  pg.goto('http://127.0.0.1:8799/'); pg.wait_for_timeout(800)
  # 1. Species list -> example list preview -> apply
  pg.click('#db-species'); pg.click('#list-example'); pg.wait_for_selector('#list-preview p')
  print('PREVIEW:', pg.inner_text('#list-preview p'))
  pg.screenshot(path='shot_list_preview.png')
  print('APPLY BTN:', pg.inner_text('#list-apply'))
  pg.click('#list-apply'); pg.wait_for_selector('#list-preview .msg.ok')
  print('APPLIED:', pg.inner_text('#list-preview .msg.ok'), '|', pg.inner_text('#list-info'))
  pg.click('#list-close')
  # 2. Review tab: type an unknown species in the target combo
  pg.click('button[data-tab="label"]'); pg.wait_for_timeout(300)
  pg.check('input[name="source"][value="random"]')
  inp = pg.locator('#tab-label .combo input').first
  inp.click(); inp.type('Striped Hyena', delay=20); pg.wait_for_timeout(600)
  print('SUGGESTIONS:', [t.strip() for t in pg.locator('#tab-label .suggestions li').all_inner_texts()])
  pg.screenshot(path='shot_combo.png')
  pg.locator('#tab-label .suggestions li.add-new').dispatch_event('mousedown'); pg.wait_for_selector('#sound-modal:not([hidden])')
  print('FORM common/sci:', pg.input_value('#sound-common'), '|', pg.input_value('#sound-sci'))
  pg.fill('#sound-sci', 'hyaena  hyaena'); pg.wait_for_timeout(700)
  print('SAVED AS:', pg.inner_text('#sound-id'), '| add enabled:', pg.is_enabled('#sound-add'))
  print('SIMILAR:', pg.inner_text('#sound-similar').replace('\n', ' / ')[:300])
  pg.screenshot(path='shot_add_form.png')
  # duplicate check: switch sci to Crocuta crocuta
  pg.fill('#sound-sci', 'Crocuta crocuta'); pg.wait_for_timeout(700)
  print('DUP ERR:', pg.inner_text('#sound-errors'), '| add enabled:', pg.is_enabled('#sound-add'))
  pg.fill('#sound-sci', 'Hyaena hyaena'); pg.fill('#sound-aliases', 'fisi milia'); pg.wait_for_timeout(700)
  pg.click('#sound-add'); pg.wait_for_selector('#sound-modal', state='hidden')
  print('COMBO NOW:', inp.input_value(), '| invalid:', 'invalid' in (inp.get_attribute('class') or ''))
  print('SEARCH milia:', pg.evaluate("fetch('/api/labels/search?q=milia').then(r=>r.json()).then(j=>j.map(x=>x.label))"))
  # 3. upload a BirdNET labels file
  pg.click('#db-species')
  open("/tmp/Labels.txt","w").write('Panthera pardus_Leopard\nCrocuta crocuta_Spotted Hyaena\nbad line\n')
  pg.set_input_files("#list-file", "/tmp/Labels.txt"); pg.wait_for_selector('#list-preview p')
  print('FILE PREVIEW:', pg.inner_text('#list-preview').replace('\n', ' / ')[:400])
  pg.screenshot(path='shot_file_preview.png')
  b.close()
print('JS ERRORS:', errs)
