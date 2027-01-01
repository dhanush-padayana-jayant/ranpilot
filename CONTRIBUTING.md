# Contributing

1. Run `pip install -r requirements.txt` then `pytest -q`. All 17 tests should pass before and after your change.
2. Pick a workstream from `ROADMAP.md` and open an issue first so the work does not overlap.
3. Keep the no-look-ahead rule: tools must never expose `y_1h`, `y_24h` or `is_anomaly`. `test_tools_never_expose_hidden_truth` and `test_decisions_do_not_depend_on_hidden_truth` guard this.
4. Report results as they are, including negative ones. Do not describe something as tested against a real model or real network data unless it was.
5. The repo is flat (files at the top level) because it was first published through the web uploader; a package restructure is on the roadmap and is a good first change.
