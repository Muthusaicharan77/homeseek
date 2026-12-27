import numpy as np
import pytest

from homeseek.episode import Pose2D
from homeseek.memory import Detection, MemoryConfig, SemanticMemory
from homeseek.search import Frontier, SearchConfig, Searcher, State

E_BLUE = np.array([1.0, 0.0, 0.0])
E_LOOKALIKE = np.array([0.8, 0.6, 0.0])  # cosine 0.8 to E_BLUE: a candidate, but not the target
E_OTHER = np.array([0.0, 0.0, 1.0])  # cosine 0.0 to E_BLUE
ROBOT = Pose2D(0.0, 0.0, 0.0)


def see(memory, position, embedding=E_BLUE, t=0.0, category="backpack"):
    return memory.add(Detection(category, np.array(position, dtype=float), embedding, 0.9, t))


def searcher(memory, **cfg):
    return Searcher(memory, E_BLUE, "backpack", SearchConfig(**cfg))


def frontier(x, y=0.0, value=0.5):
    return Frontier(np.array([x, y, 0.0]), value)


def visit(s, verify_score, t, frontiers=()):
    """Drive to the current candidate and give the close-up verdict at time t."""
    assert s.step(ROBOT, list(frontiers), False, None, t)[0] is State.GOTO_CANDIDATE
    assert s.step(ROBOT, list(frontiers), True, None, t)[0] is State.VERIFY
    return s.step(ROBOT, list(frontiers), True, verify_score, t)


def test_explores_best_frontier_when_memory_empty():
    s = searcher(SemanticMemory(MemoryConfig()))
    st, goal = s.step(ROBOT, [frontier(5.0, value=0.1), frontier(6.0, value=0.9)], False, None, 0)
    assert st is State.EXPLORE and s.candidate_id is None
    assert goal.shape == (2,) and goal[0] == 6.0


def test_frontier_distance_is_from_the_robot():
    s = searcher(SemanticMemory(MemoryConfig()))
    _, goal = s.step(Pose2D(10.0, 0.0, 0.0), [frontier(1.0), frontier(9.0)], False, None, 0)
    assert goal[0] == 9.0


def test_no_memory_no_frontiers_fails():
    s = searcher(SemanticMemory(MemoryConfig()))
    st, goal = s.step(ROBOT, [], False, None, 0)
    assert st is State.FAILED and goal is None


def test_failed_is_terminal():
    memory = SemanticMemory(MemoryConfig())
    s = searcher(memory)
    s.step(ROBOT, [], False, None, 0)
    see(memory, [2, 0, 0], t=1.0)
    st, goal = s.step(ROBOT, [frontier(5.0)], True, 0.9, 1)
    assert st is State.FAILED and goal is None


def test_goes_to_matching_candidate_then_done_on_verify():
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 3, 0.5])
    s = searcher(memory)

    st, goal = s.step(ROBOT, [frontier(5.0, value=0.9)], False, None, 1)
    assert st is State.GOTO_CANDIDATE and s.candidate_id == iid
    np.testing.assert_array_equal(goal, [2.0, 3.0])

    st, goal = s.step(ROBOT, [], True, None, 2)
    assert st is State.VERIFY
    np.testing.assert_array_equal(goal, [2.0, 3.0])

    st, goal = s.step(ROBOT, [], True, 0.9, 3)
    assert st is State.DONE and s.candidate_id == iid
    np.testing.assert_array_equal(goal, [2.0, 3.0])


def test_done_is_terminal():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0])
    s = searcher(memory)
    visit(s, 0.9, 1)
    st, goal = s.step(ROBOT, [], True, None, 2)
    assert st is State.DONE
    np.testing.assert_array_equal(goal, [2.0, 0.0])
    assert memory.get(s.candidate_id).confidence == 1.0


def test_verify_score_is_ignored_outside_verify():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0])
    s = searcher(memory)
    assert s.step(ROBOT, [], False, 0.99, 0)[0] is State.GOTO_CANDIDATE
    assert s.step(ROBOT, [], False, 0.99, 1)[0] is State.GOTO_CANDIDATE
    assert s.step(ROBOT, [], True, 0.0, 2)[0] is State.VERIFY
    assert s.step(ROBOT, [], True, 0.9, 3)[0] is State.DONE


def test_weak_match_and_wrong_category_are_not_candidates():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0], E_OTHER)
    see(memory, [3, 0, 0], E_BLUE, category="suitcase")
    st, _ = searcher(memory).step(ROBOT, [frontier(5.0)], False, None, 0)
    assert st is State.EXPLORE


def test_distractor_rejected_on_verify_and_search_resumes():
    memory = SemanticMemory(MemoryConfig())
    distractor = see(memory, [2, 0, 0], E_LOOKALIKE)
    s = searcher(memory)

    st, goal = visit(s, 0.4, 1, [frontier(5.0)])
    assert st is State.EXPLORE and s.candidate_id is None and goal[0] == 5.0
    assert memory.get(distractor).confidence == 1.0  # report_missing was not called

    see(memory, [2, 0, 0], E_LOOKALIKE, t=9.0)  # a new observation does not bring it back
    assert s.step(ROBOT, [frontier(5.0)], False, None, 10)[0] is State.EXPLORE


def test_distractor_rejected_goes_to_next_candidate():
    memory = SemanticMemory(MemoryConfig())
    first = see(memory, [2, 0, 0], E_BLUE)
    second = see(memory, [4, 0, 0], E_LOOKALIKE)
    s = searcher(memory)

    st, goal = visit(s, 0.4, 1)
    assert st is State.GOTO_CANDIDATE and s.candidate_id == second != first
    np.testing.assert_array_equal(goal, [4.0, 0.0])


def test_moved_target_marked_missing_and_search_resumes():
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    s = searcher(memory)

    st, goal = visit(s, None, 1, [frontier(5.0, value=0.1), frontier(6.0, value=0.9)])
    assert st is State.EXPLORE and s.candidate_id is None and goal[0] == 6.0
    assert memory.get(iid).confidence == 0.5 and not memory.get(iid).stale
    assert s.step(ROBOT, [frontier(5.0)], False, None, 2)[0] is State.EXPLORE


def test_missed_candidate_reconsidered_after_new_observation():
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    s = searcher(memory)
    visit(s, None, 1, [frontier(5.0)])

    assert see(memory, [2, 0, 0], t=2.0) == iid
    st, goal = s.step(ROBOT, [frontier(5.0)], False, None, 3)
    assert st is State.GOTO_CANDIDATE and s.candidate_id == iid
    np.testing.assert_array_equal(goal, [2.0, 0.0])


def test_missed_last_candidate_without_frontiers_fails():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0])
    st, goal = visit(searcher(memory), None, 1)
    assert st is State.FAILED and goal is None


@pytest.mark.parametrize("max_visits", [1, 3])
def test_gives_up_on_candidate_after_max_visits(max_visits):
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    s = searcher(memory, max_candidate_visits=max_visits)

    for n in range(max_visits):
        st, _ = visit(s, None, 2 * n + 1, [frontier(5.0)])
        assert st is State.EXPLORE
        assert see(memory, [2, 0, 0], t=2 * n + 2) == iid  # seen again: not stale

    assert not memory.get(iid).stale
    st, _ = s.step(ROBOT, [frontier(5.0)], False, None, 99)
    assert st is State.EXPLORE and s.candidate_id is None
