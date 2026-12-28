from __future__ import annotations

import numpy as np
import pytest

from homeseek.episode import Pose2D
from homeseek.memory import Detection, MemoryConfig, SemanticMemory
from homeseek.search import Frontier, SearchConfig, Searcher, Sighting, State, Verdict

E_BLUE = np.array([1.0, 0.0, 0.0])
E_LOOKALIKE = np.array([0.8, 0.6, 0.0])  # cosine 0.8 to E_BLUE: a candidate, but not the target
E_OTHER = np.array([0.0, 0.0, 1.0])  # cosine 0.0 to E_BLUE
ROBOT = Pose2D(0.0, 0.0, 0.0)
MATCH = Verdict(Sighting.SEEN, 0.9)  # the candidate's own instance, seen up close, is the target
WRONG = Verdict(Sighting.SEEN, 0.4)  # the candidate's own instance is there but not the target
GONE = Verdict(Sighting.NOT_SEEN)  # nothing associated with the candidate's instance
WAIT = Verdict(Sighting.PENDING)


def see(memory, position, embedding=E_BLUE, t=0.0, category="backpack"):
    return memory.add(Detection(category, np.array(position, dtype=float), embedding, 0.9, t))


def searcher(memory, **cfg):
    return Searcher(memory, E_BLUE, "backpack", SearchConfig(**cfg))


def frontier(x, y=0.0, value=0.5):
    return Frontier(np.array([x, y, 0.0]), value)


def visit(s, verdict, t, frontiers=()):
    """Drive to the current candidate and give the close-up verdict at time t."""
    assert s.step(ROBOT, list(frontiers), False, None, t)[0] is State.GOTO_CANDIDATE
    assert s.step(ROBOT, list(frontiers), True, None, t)[0] is State.VERIFY
    return s.step(ROBOT, list(frontiers), True, verdict, t)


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
    st, goal = s.step(ROBOT, [frontier(5.0)], True, MATCH, 1)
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

    st, goal = s.step(ROBOT, [], True, MATCH, 3)
    assert st is State.DONE and s.candidate_id == iid
    np.testing.assert_array_equal(goal, [2.0, 3.0])


def test_done_is_terminal():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0])
    s = searcher(memory)
    visit(s, MATCH, 1)
    st, goal = s.step(ROBOT, [], True, None, 2)
    assert st is State.DONE
    np.testing.assert_array_equal(goal, [2.0, 0.0])
    assert memory.get(s.candidate_id).confidence == 1.0


def test_verdict_is_ignored_outside_verify():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0])
    s = searcher(memory)
    assert s.step(ROBOT, [], False, MATCH, 0)[0] is State.GOTO_CANDIDATE
    assert s.step(ROBOT, [], False, MATCH, 1)[0] is State.GOTO_CANDIDATE
    assert s.step(ROBOT, [], True, WRONG, 2)[0] is State.VERIFY
    assert s.step(ROBOT, [], True, MATCH, 3)[0] is State.DONE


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

    st, goal = visit(s, WRONG, 1, [frontier(5.0)])
    assert st is State.EXPLORE and s.candidate_id is None and goal[0] == 5.0
    assert memory.get(distractor).confidence == 1.0  # report_missing was not called
    assert memory.get(distractor).distractor

    see(memory, [2, 0, 0], E_LOOKALIKE, t=9.0)  # a new observation does not bring it back
    assert s.step(ROBOT, [frontier(5.0)], False, None, 10)[0] is State.EXPLORE


def test_distractor_rejected_goes_to_next_candidate():
    memory = SemanticMemory(MemoryConfig())
    first = see(memory, [2, 0, 0], E_BLUE)
    second = see(memory, [4, 0, 0], E_LOOKALIKE)
    s = searcher(memory)

    st, goal = visit(s, WRONG, 1)
    assert st is State.GOTO_CANDIDATE and s.candidate_id == second != first
    np.testing.assert_array_equal(goal, [4.0, 0.0])


def test_moved_target_marked_missing_and_search_resumes():
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    s = searcher(memory)

    st, goal = visit(
        s, GONE, 1, [frontier(5.0, value=0.1), frontier(6.0, value=0.9)]
    )
    assert st is State.EXPLORE and s.candidate_id is None and goal[0] == 6.0
    assert memory.get(iid).confidence == 0.5 and not memory.get(iid).stale
    assert s.step(ROBOT, [frontier(5.0)], False, None, 2)[0] is State.EXPLORE


def test_missed_candidate_reconsidered_after_new_observation():
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    s = searcher(memory)
    visit(s, GONE, 1, [frontier(5.0)])

    assert see(memory, [2, 0, 0], t=2.0) == iid
    st, goal = s.step(ROBOT, [frontier(5.0)], False, None, 3)
    assert st is State.GOTO_CANDIDATE and s.candidate_id == iid
    np.testing.assert_array_equal(goal, [2.0, 0.0])


def test_missed_last_candidate_without_frontiers_fails():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0])
    st, goal = visit(searcher(memory), GONE, 1)
    assert st is State.FAILED and goal is None


@pytest.mark.parametrize("max_visits", [1, 3])
def test_gives_up_on_candidate_after_max_visits(max_visits):
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    s = searcher(memory, max_candidate_visits=max_visits)

    for n in range(max_visits):
        st, _ = visit(s, GONE, 2 * n + 1, [frontier(5.0)])
        assert st is State.EXPLORE
        assert see(memory, [2, 0, 0], t=2 * n + 2) == iid  # seen again: not stale

    assert not memory.get(iid).stale
    st, _ = s.step(ROBOT, [frontier(5.0)], False, None, 99)
    assert st is State.EXPLORE and s.candidate_id is None


# Close-up verdicts are about the candidate's own instance (I3).


def test_moved_target_with_distractor_at_old_place_blames_the_target_not_the_distractor():
    from homeseek.memory import Correction

    memory = SemanticMemory(MemoryConfig())
    target = see(memory, [2, 0, 0])
    s = searcher(memory)
    assert s.step(ROBOT, [frontier(5.0)], False, None, 1)[0] is State.GOTO_CANDIDATE
    assert s.step(ROBOT, [frontier(5.0)], True, None, 2)[0] is State.VERIFY
    # the close-up sees a different-looking object at the old place: memory makes it a new
    # instance, so nothing was associated with the target's instance
    other = see(memory, [2, 0, 0], E_OTHER, t=3.0)
    assert other != target
    st, _ = s.step(ROBOT, [frontier(5.0)], True, GONE, 3)
    assert st is State.EXPLORE
    assert memory.corrections() == [Correction(target, 3, "missed")]
    assert memory.get(target).confidence == 0.5 and not memory.get(target).distractor
    assert memory.get(other).confidence == 1.0 and not memory.get(other).distractor


def test_wrong_verdict_marks_a_distractor_in_memory_without_a_miss():
    from homeseek.memory import Correction

    memory = SemanticMemory(MemoryConfig())
    lookalike = see(memory, [2, 0, 0], E_LOOKALIKE)
    visit(searcher(memory), WRONG, 4, [frontier(5.0)])
    assert memory.corrections() == [Correction(lookalike, 4, "distractor")]
    assert memory.get(lookalike).last_missed is None


def test_pending_verdict_stays_in_verify_then_counts_as_not_seen():
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    s = searcher(memory, max_verify_steps=3)
    assert s.step(ROBOT, [frontier(5.0)], False, None, 0)[0] is State.GOTO_CANDIDATE
    assert s.step(ROBOT, [frontier(5.0)], True, None, 1)[0] is State.VERIFY
    for t in (2, 3):
        st, goal = s.step(ROBOT, [frontier(5.0)], True, WAIT, t)
        assert st is State.VERIFY
        np.testing.assert_array_equal(goal, [2.0, 0.0])
    st, _ = s.step(ROBOT, [frontier(5.0)], True, None, 4)  # None in VERIFY is pending too
    assert st is State.EXPLORE
    assert memory.get(iid).last_missed == 4 and memory.get(iid).confidence == 0.5


def test_pending_then_match_is_done():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0])
    s = searcher(memory)
    s.step(ROBOT, [], False, None, 0)
    s.step(ROBOT, [], True, None, 1)
    assert s.step(ROBOT, [], True, WAIT, 2)[0] is State.VERIFY
    assert s.step(ROBOT, [], True, MATCH, 3)[0] is State.DONE


@pytest.mark.parametrize("score", [float("nan"), float("inf"), None])
def test_seen_verdict_needs_a_finite_score(score):
    with pytest.raises(ValueError):
        Verdict(Sighting.SEEN, score)


def test_score_only_with_seen():
    with pytest.raises(ValueError):
        Verdict(Sighting.NOT_SEEN, 0.5)


def test_a_bare_number_as_verdict_is_rejected():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0])
    s = searcher(memory)
    with pytest.raises(TypeError):
        s.step(ROBOT, [], False, 0.9, 0)


# Correction state is read from memory (I4).


def test_second_searcher_on_the_same_memory_skips_the_missed_instance():
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    visit(searcher(memory), GONE, 1, [frontier(5.0)])
    s2 = searcher(memory)
    assert s2.step(ROBOT, [frontier(5.0)], False, None, 2)[0] is State.EXPLORE
    see(memory, [2, 0, 0], t=3.0)
    assert s2.step(ROBOT, [frontier(5.0)], False, None, 4)[0] is State.GOTO_CANDIDATE
    assert s2.candidate_id == iid


def test_second_searcher_skips_a_distractor():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0], E_LOOKALIKE)
    visit(searcher(memory), WRONG, 1, [frontier(5.0)])
    assert searcher(memory).step(ROBOT, [frontier(5.0)], False, None, 2)[0] is State.EXPLORE


def test_stale_candidate_is_never_chosen():
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    for t in (1, 2, 3):
        memory.report_missing(iid, t)
    assert memory.get(iid).stale
    assert searcher(memory).step(ROBOT, [frontier(5.0)], False, None, 4)[0] is State.EXPLORE


# A goal the robot cannot reach (I2).


def test_unreachable_candidate_counts_a_visit_and_is_skipped_until_seen_again():
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    s = searcher(memory)
    assert s.step(ROBOT, [frontier(5.0)], False, None, 1)[0] is State.GOTO_CANDIDATE
    st, goal = s.step(ROBOT, [frontier(5.0)], False, None, 2, goal_failed=True)
    assert st is State.EXPLORE and goal[0] == 5.0
    inst = memory.get(iid)
    assert inst.confidence == 1.0 and inst.last_missed is None  # not evidence it is gone
    assert memory.corrections() == []
    assert s.step(ROBOT, [frontier(5.0)], False, None, 3)[0] is State.EXPLORE
    see(memory, [2, 0, 0], t=4.0)
    assert s.step(ROBOT, [frontier(5.0)], False, None, 5)[0] is State.GOTO_CANDIDATE


def test_unreachable_candidate_visits_reach_the_limit():
    memory = SemanticMemory(MemoryConfig())
    iid = see(memory, [2, 0, 0])
    s = searcher(memory, max_candidate_visits=2)
    for n in range(2):
        assert s.step(ROBOT, [frontier(5.0)], False, None, 2 * n)[0] is State.GOTO_CANDIDATE
        s.step(ROBOT, [frontier(5.0)], False, None, 2 * n, goal_failed=True)
        see(memory, [2, 0, 0], t=2 * n + 1.0)
    assert s.step(ROBOT, [frontier(5.0)], False, None, 9)[0] is State.EXPLORE
    assert memory.get(iid).confidence == 1.0


def test_unreachable_last_candidate_without_frontiers_fails():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0])
    s = searcher(memory)
    s.step(ROBOT, [], False, None, 0)
    st, goal = s.step(ROBOT, [], False, None, 1, goal_failed=True)
    assert st is State.FAILED and goal is None


def test_failed_frontier_is_blacklisted_for_the_rest_of_the_search():
    s = searcher(SemanticMemory(MemoryConfig()))
    near_best = [frontier(6.0, value=0.9), frontier(5.0, value=0.1)]
    assert s.step(ROBOT, near_best, False, None, 0)[1][0] == 6.0
    st, goal = s.step(ROBOT, near_best, False, None, 1, goal_failed=True)
    assert st is State.EXPLORE and goal[0] == 5.0
    # the same frontier, re-detected a little off its old position, stays blacklisted
    moved = [frontier(6.1, 0.05, value=0.9), frontier(5.0, value=0.1)]
    assert s.step(ROBOT, moved, False, None, 2)[1][0] == 5.0


def test_all_frontiers_failed_and_no_candidate_fails():
    s = searcher(SemanticMemory(MemoryConfig()))
    s.step(ROBOT, [frontier(6.0)], False, None, 0)
    st, goal = s.step(ROBOT, [frontier(6.0)], False, None, 1, goal_failed=True)
    assert st is State.FAILED and goal is None


def test_goal_failed_is_ignored_in_verify():
    memory = SemanticMemory(MemoryConfig())
    see(memory, [2, 0, 0])
    s = searcher(memory)
    s.step(ROBOT, [], False, None, 0)
    s.step(ROBOT, [], True, None, 1)
    assert s.step(ROBOT, [], True, MATCH, 2, goal_failed=True)[0] is State.DONE
