from __future__ import annotations

import numpy as np
import pytest

from homeseek.memory import Detection, MemoryConfig, SemanticMemory

E_BLUE = np.array([1.0, 0.0, 0.0])
E_BLACK = np.array([0.5, np.sqrt(3) / 2, 0.0])  # cos(E_BLUE, E_BLACK) = 0.5


def det(category, position, embedding, t, score=0.9):
    return Detection(category, np.array(position, dtype=float), embedding.copy(), score, t)


def test_same_object_seen_twice_is_one_instance():
    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [1, 0, 0], E_BLUE, t=0))
    b = m.add(det("backpack", [1.2, 0, 0], E_BLUE, t=1))
    assert a == b and m.get(a).n_obs == 2
    assert m.get(a).last_seen == 1
    np.testing.assert_allclose(m.get(a).position, [1.1, 0, 0])  # running mean


def test_embedding_is_normalised_mean_of_all_observations():
    m = SemanticMemory(MemoryConfig(assoc_sim=0.4))
    for t, e in enumerate([E_BLUE, E_BLUE, E_BLACK]):
        a = m.add(det("backpack", [1, 0, 0], e, t=t))
    mean = (2 * E_BLUE + E_BLACK) / 3
    np.testing.assert_allclose(m.get(a).embedding, mean / np.linalg.norm(mean))


def test_lookalikes_close_together_stay_separate():  # Review Focus 2
    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [1.0, 0, 0], E_BLUE, t=0))
    b = m.add(det("backpack", [1.4, 0, 0], E_BLACK, t=0))
    assert a != b and len(m.instances()) == 2


def test_different_category_or_far_away_is_not_associated():
    m = SemanticMemory(MemoryConfig())
    ids = [
        m.add(det("backpack", [0, 0, 0], E_BLUE, t=0)),
        m.add(det("suitcase", [0, 0, 0], E_BLUE, t=1)),
        m.add(det("backpack", [0.6, 0, 0], E_BLUE, t=2)),
    ]
    assert ids == [0, 1, 2]


def test_closest_matching_instance_wins():
    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [0.0, 0, 0], E_BLUE, t=0))
    b = m.add(det("backpack", [0.8, 0, 0], E_BLUE, t=0))
    assert a != b
    assert m.add(det("backpack", [0.45, 0, 0], E_BLUE, t=1)) == b


def test_rank_prefers_matching_appearance():
    m = SemanticMemory(MemoryConfig())
    black = m.add(det("backpack", [0, 0, 0], E_BLACK, t=0))
    blue = m.add(det("backpack", [2, 0, 0], E_BLUE, t=0))
    ranked = m.rank(3.0 * E_BLUE)  # cosine, so the query's length does not matter
    assert [i for i, _ in ranked] == [blue, black]
    np.testing.assert_allclose([s for _, s in ranked], [1.0, 0.5])


def test_rank_filters_by_category():
    m = SemanticMemory(MemoryConfig())
    m.add(det("suitcase", [0, 0, 0], E_BLUE, t=0))
    bag = m.add(det("backpack", [2, 0, 0], E_BLACK, t=0))
    assert [i for i, _ in m.rank(E_BLUE, category="backpack")] == [bag]
    assert m.rank(E_BLUE, category="chair") == []


def test_missing_three_times_makes_stale_and_unranked():
    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [0, 0, 0], E_BLUE, t=0))
    m.report_missing(a, t=1)
    m.report_missing(a, t=2)
    assert m.get(a).confidence == 0.25 and not m.get(a).stale
    assert [i for i, _ in m.rank(E_BLUE)] == [a]
    m.report_missing(a, t=3)
    assert m.get(a).confidence == 0.125 and m.get(a).stale
    assert m.rank(E_BLUE) == []


def test_seen_again_after_missing_resets_confidence():
    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [0, 0, 0], E_BLUE, t=0))
    m.report_missing(a, t=1)
    assert m.add(det("backpack", [0, 0, 0], E_BLUE, t=2)) == a
    assert m.get(a).confidence == 1.0


def test_stale_instance_is_not_associated_again():
    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [0, 0, 0], E_BLUE, t=0))
    for t in (1, 2, 3):
        m.report_missing(a, t=t)
    b = m.add(det("backpack", [0, 0, 0], E_BLUE, t=4))
    assert b != a and m.get(a).stale and not m.get(b).stale


def test_seen_elsewhere_after_missing_is_new_top_ranked_instance():
    m = SemanticMemory(MemoryConfig())
    old = m.add(det("backpack", [0, 0, 0], E_BLUE, t=0))
    m.report_missing(old, t=1)
    new = m.add(det("backpack", [4, 0, 0], E_BLUE, t=2))
    assert new != old
    assert m.get(old).confidence == 0.5 and m.get(new).confidence == 1.0
    assert [i for i, _ in m.rank(E_BLUE)] == [new, old]


def test_unknown_id_raises_key_error():
    m = SemanticMemory(MemoryConfig())
    with pytest.raises(KeyError):
        m.get(0)
    with pytest.raises(KeyError):
        m.report_missing(0, t=0)


def test_callers_cannot_mutate_memory_state():
    m = SemanticMemory(MemoryConfig())
    d = det("backpack", [1, 0, 0], E_BLUE, t=0)
    a = m.add(d)
    d.position[0] = 9.0
    d.embedding[0] = 9.0
    for seen in (m.get(a), m.instances()[0]):
        seen.position[0] = 7.0
        seen.embedding[0] = 7.0
        seen.stale = True
    kept = m.get(a)
    np.testing.assert_array_equal(kept.position, [1, 0, 0])
    np.testing.assert_array_equal(kept.embedding, E_BLUE)
    assert not kept.stale


def test_equal_similarity_up_to_rounding_is_ordered_by_confidence():
    m = SemanticMemory(MemoryConfig())
    e = np.array([0.1, 0.7, 0.3])
    e /= np.linalg.norm(e)
    for t in range(3):
        old = m.add(det("backpack", [0, 0, 0], e, t=t))
    m.report_missing(old, t=3)
    new = m.add(det("backpack", [4, 0, 0], e, t=4))
    assert [i for i, _ in m.rank(e)] == [new, old]


# Correction state lives in memory (last_missed, distractor flag, correction log).


def test_report_missing_sets_last_missed_and_logs_the_correction():
    from homeseek.memory import Correction

    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [0, 0, 0], E_BLUE, t=0))
    assert m.get(a).last_missed is None and m.corrections() == []
    m.report_missing(a, t=1.5)
    assert m.get(a).last_missed == 1.5
    assert m.corrections() == [Correction(a, 1.5, "missed")]


def test_correction_log_records_stale_and_is_a_copy():
    from homeseek.memory import Correction

    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [0, 0, 0], E_BLUE, t=0))
    for t in (1, 2, 3):
        m.report_missing(a, t=t)
    log = m.corrections()
    assert [c.kind for c in log] == ["missed", "missed", "missed", "stale"]
    assert log[-1] == Correction(a, 3, "stale")
    log.clear()
    assert len(m.corrections()) == 4


def test_rank_can_skip_instances_missed_since_last_seen():
    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [0, 0, 0], E_BLUE, t=0))
    b = m.add(det("backpack", [3, 0, 0], E_BLACK, t=0))
    m.report_missing(a, t=1)
    assert [i for i, _ in m.rank(E_BLUE)] == [a, b]
    assert [i for i, _ in m.rank(E_BLUE, exclude_missed=True)] == [b]
    m.add(det("backpack", [0, 0, 0], E_BLUE, t=2))  # seen again after the miss
    assert [i for i, _ in m.rank(E_BLUE, exclude_missed=True)] == [a, b]


def test_report_distractor_flags_logs_and_keeps_confidence():
    from homeseek.memory import Correction

    m = SemanticMemory(MemoryConfig())
    a = m.add(det("backpack", [0, 0, 0], E_BLUE, t=0))
    m.report_distractor(a, t=4)
    inst = m.get(a)
    assert inst.distractor and inst.confidence == 1.0 and inst.last_missed is None
    assert m.corrections() == [Correction(a, 4, "distractor")]
    assert [i for i, _ in m.rank(E_BLUE)] == [a]
    assert m.rank(E_BLUE, exclude_distractors=True) == []
    m.add(det("backpack", [0, 0, 0], E_BLUE, t=5))  # seeing it again does not clear the flag
    assert m.rank(E_BLUE, exclude_distractors=True) == []


@pytest.mark.parametrize(
    "embedding", [np.zeros(3), np.array([np.nan, 0.0, 0.0]), np.array([np.inf, 1.0, 0.0])]
)
def test_zero_or_non_finite_embeddings_raise(embedding):
    m = SemanticMemory(MemoryConfig())
    with pytest.raises(ValueError, match="embedding"):
        m.add(det("backpack", [0, 0, 0], embedding, t=0))
    assert m.instances() == []
    m.add(det("backpack", [0, 0, 0], E_BLUE, t=0))
    with pytest.raises(ValueError, match="embedding"):
        m.rank(embedding)


def test_semantic_memory_satisfies_memory_view():
    from homeseek.memory import MemoryView

    m: MemoryView = SemanticMemory(MemoryConfig())
    for name in ("rank", "get", "report_missing", "report_distractor", "corrections"):
        assert callable(getattr(m, name))
