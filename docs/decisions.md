# Decisions

## 2026-12-26

- Navigation, simulation only, no hardware.
- Language-guided object search with memory correction.
- Simulator: Habitat-sim with HSSD scenes; ROS 2 as the robot software.
- Local planners: own PPO policy, NavDP / X-NavDP zero-shot and Nav2 as the core (A); own RL
  post-training of NavDP as a second stage (B).
- Access to NavDP and SAM 3 requested.
- No deadline; quality first.

## 2026-12-27

- People walking through the homes are included.
- Search targets one particular described object, with look-alike distractors.

## Design calls (2026-12-26 to 2026-12-27)

- Generated appearance descriptions are checked by the author on a sample.
- People are Habitat 3.0 humanoids, with a fallback to moving bodies if their licence does not
  permit this use.
- Repository name: `homeseek`.
- Planner benchmark and PPO run directly in habitat-lab; full search, correction and demo run
  through the ROS 2 stack.
- If the original NavDP checkpoint cannot be obtained, the NavDP zero-shot arm is dropped and
  stage B starts from the X-NavDP weights.
- Order of work: the feasibility notebook first (a few GPU-hours), then Pi-side work (ROS 2
  packages, mapper and search logic on recorded data, CI), heavy training after that.
- CI pins pytest 8.4.2 on Python below 3.10, because pytest 9.2.0 needs Python 3.10; 9.2.0
  elsewhere.

## 2026-12-27: CI

- CI runs on `ubuntu-24.04`, not `ubuntu-latest`, because `ubuntu-latest` (26.04) has no Python 3.9
  build.

## 2026-12-27: search state machine

- A candidate that is not there at the close-up is reported missing to memory, counts as a visit
  and is not chosen again until memory has an observation newer than the miss. Memory ranks by
  similarity, so without this the same entry would be picked again at once.
- A candidate that is there but looks wrong is a distractor: excluded for good, and not reported
  missing.
- An instance that reaches `max_candidate_visits` (3) misses is never chosen again, even after
  new observations.
