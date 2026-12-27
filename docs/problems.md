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

## 2026-12-27: a moved object was ranked below its old position

- Problem: an object seen again elsewhere after being reported missing has the same appearance as
  its old entry, so both have the same cosine similarity, and `SemanticMemory.rank` left the old
  one (lower id, confidence 0.5) first. Found by
  `test_seen_elsewhere_after_missing_is_new_top_ranked_instance`.
- Tried: order equal similarities by confidence, then last sighting. Similarities are compared to
  9 decimals, so rounding noise between averaged embeddings does not decide the order.
- Result: fixed for equal similarity. Confidence does not enter the similarity itself: an old entry
  whose similarity is clearly higher still ranks first until it is stale.

## 2026-12-27: a missed candidate would be picked again at once

- Problem: `SemanticMemory.rank` orders by similarity, and one `report_missing` leaves an entry
  ranked (confidence 0.5, not stale). A search that only reported the miss would drive back to the
  same empty spot until the entry went stale. Found while designing `homeseek/search.py`.
- Tried: the searcher remembers when it missed each instance and skips it until memory shows a
  newer observation (see the decisions entry of the same date).
- Result: fixed; covered by `test_moved_target_marked_missing_and_search_resumes` and
  `test_missed_candidate_reconsidered_after_new_observation`.
