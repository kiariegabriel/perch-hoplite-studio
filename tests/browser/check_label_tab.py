"""Drive the Perch Hoplite Studio GUI in headless Chrome and report problems."""
import sys
from playwright.sync_api import sync_playwright

OUT = sys.argv[1]
errors = []

with sync_playwright() as p:
  b = p.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True,
                        args=['--autoplay-policy=no-user-gesture-required'])
  page = b.new_page(viewport={'width': 1280, 'height': 1100})
  page.on('console', lambda m: m.type == 'error' and errors.append('console: ' + m.text))
  page.on('pageerror', lambda e: errors.append('pageerror: ' + str(e)))

  page.goto('http://localhost:8765/')
  page.click('.tab[data-tab=label]')  # the Review tab
  page.wait_for_selector('#queue-card:not([hidden])')
  page.fill('#annotator', 'claude_test')
  page.screenshot(path=f'{OUT}/1_setup.png', full_page=True)

  page.select_option('#q-label', 'ant_stridulation_type_3')
  page.click('#start')
  page.wait_for_selector('#review-view:not([hidden])')
  page.wait_for_function("document.getElementById('audio').src.startsWith('blob:')")
  print('segment header:', page.inner_text('#seg-count'), '|', page.inner_text('#seg-where'))
  print('target question:', page.inner_text('#target-card h3'))
  print('prefilled answer (from gabe? should be none for claude_test):',
        page.eval_on_selector_all('.answer.selected', 'els => els.map(e => e.dataset.answer)'))
  print('other annotators box:', page.inner_text('#others-reviews').replace('\n', ' | ')[:160])

  # Playback advances the clock
  page.click('#play')
  page.wait_for_timeout(1200)
  page.click('#play')
  print('clock after ~1.2 s of play:', page.inner_text('#clock'))

  # Keyboard: Y answers yes; S/E mark on the active call row
  page.click('body', position={'x': 5, 'y': 5})
  page.keyboard.press('y')
  print('after Y key, calls box visible:', page.is_visible('#calls-box'))
  page.fill('#calls .entry input.time >> nth=0', '1.2')
  page.fill('#calls .entry input.time >> nth=1', '2.9')

  # Add another species via search
  page.click('#add-other')
  page.keyboard.type('gust', delay=15)   # fast typist...
  page.keyboard.press('Enter')           # ...presses Enter immediately
  page.wait_for_timeout(400)
  print('chosen species shown as:', page.input_value('#others .combo input'))
  page.fill('#others .entry input.time >> nth=0', '0')
  page.fill('#others .entry input.time >> nth=1', '5')
  page.fill('#others .entry input.note', 'strong gusts')

  page.check('#show-spec')
  page.wait_for_function("document.getElementById('spec').complete && document.getElementById('spec').naturalWidth > 0")
  print('bands drawn:', page.eval_on_selector_all('#bands .band', 'els => els.map(e => e.className + " " + e.style.left + " w=" + e.style.width)'))
  page.screenshot(path=f'{OUT}/2_review_filled.png', full_page=True)

  # Validation: bad end time
  page.fill('#calls .entry input.time >> nth=1', '0.5')
  page.click('#save')
  page.wait_for_function("document.getElementById('save-msg').textContent.length > 0")
  print('validation message:', page.inner_text('#save-msg'))
  page.screenshot(path=f'{OUT}/3_validation.png', full_page=True)

  # Misspelled species
  page.fill('#calls .entry input.time >> nth=1', '2.9')
  page.click('#add-other')
  page.keyboard.type('Wnd')
  page.click('#seg-note')
  page.click('#save')
  page.wait_for_timeout(300)
  print('misspelt species message:', page.inner_text('#save-msg'))
  page.click('#others .entry >> nth=1 >> button[title=Remove]')
  print('active-row dashed lines:', page.eval_on_selector_all('#marks .mark', 'els => els.length'))

  # Save -> next segment
  first = page.inner_text('#seg-count')
  page.click('#save')
  page.wait_for_function(f"document.getElementById('seg-count').textContent !== {first!r}")
  print('after save:', page.inner_text('#seg-count'), '|', page.inner_text('#seg-saved'))

  # Previous -> prefilled from DB
  page.click('#prev')
  page.wait_for_function(f"document.getElementById('seg-count').textContent === {first!r}")
  page.wait_for_timeout(300)
  print('reloaded answer:', page.eval_on_selector_all('.answer.selected', 'els => els.map(e => e.dataset.answer)'))
  print('reloaded call times:', page.eval_on_selector_all('#calls input.time', 'els => els.map(e => e.value)'))
  print('reloaded other species:', page.eval_on_selector_all('#others .combo input', 'els => els.map(e => e.value)'),
        page.eval_on_selector_all('#others input.note', 'els => els.map(e => e.value)'))
  page.screenshot(path=f'{OUT}/4_reloaded.png', full_page=True)
  b.close()

print('JS errors:', errors or 'none')
