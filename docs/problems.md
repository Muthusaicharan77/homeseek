# Problems and attempted fixes

Every problem met while building, with each attempted fix and its result.

## 2026-12-27: CI failed on Python 3.9

- Problem: the 3.9 job on `ubuntu-latest` (run 52107983107) stopped in `actions/setup-python`:
  "The version '3.9' with architecture 'x64' was not found for Ubuntu 26.04." The 3.12 job passed.
- Tried: pinned the runner to `ubuntu-24.04` (commit f34607a).
- Result: fixed. Run 52108072704 passed on 3.9 and 3.12.

## 2026-12-27: pytest 9.2.0 does not install on Python 3.9

- Problem: the pinned `pytest==9.2.0` requires Python >= 3.10 (PyPI `requires_python`). Found by
  checking PyPI before the first install.
- Tried: environment-marker pins in `pyproject.toml`: `pytest==9.2.0` from Python 3.10,
  `pytest==8.4.2` below.
- Result: fixed. CI installs 8.4.2 on 3.9 and 9.2.0 on 3.12, and the tests pass on both.
