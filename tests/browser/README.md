# Browser checks (manual)

End-to-end checks that drive the real GUI in headless Chrome. They catch what
the unit tests cannot: JavaScript syntax errors, timing races between
requests, and layout problems (they save screenshots to `shots/`).

**They write to the database they run against** (annotator `claude_test`)
and contain paths from the machine they were written on: run them only
against a *test copy*, and edit the paths at the top first.

```bash
uv venv /tmp/pwenv && uv pip install --python /tmp/pwenv/bin/python playwright
hoplite-studio serve --no-browser --db /path/to/TEST_COPY_db   # in another terminal
/tmp/pwenv/bin/python tests/browser/check_label_tab.py shots
```

Afterwards remove the test rows:
`sqlite3 TEST_COPY_db/hoplite.sqlite "delete from annotations where provenance='claude_test'"`.
