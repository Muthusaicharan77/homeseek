"""The committed pilot episodes match the committed catalogue (CI, no Habitat).

The episodes are generated from the catalogue's attributes; after the catalogue changes (the
author's check) they must be generated again, and this test says so.
"""

import json
from pathlib import Path

import pytest

from homeseek.catalog import description, load_catalog
from homeseek.episode import load_episodes
from homeseek.tools.make_episodes import catalog_sha256

ROOT = Path(__file__).parents[1]
EPISODES = ROOT / "data" / "episodes" / "pilot.jsonl"
META = ROOT / "data" / "episodes" / "pilot.meta.json"
CATALOG = ROOT / "data" / "glasses" / "catalog.json"


@pytest.fixture(scope="module")
def meta():
    return json.loads(META.read_text())


def test_meta_names_the_catalogue_the_episodes_came_from(meta):
    assert meta["catalog_sha256"] == catalog_sha256(CATALOG), (
        "catalogue changed: re-run python -m homeseek.tools.make_episodes")
    for key in ("hssd_revision", "generator_commit", "open_doors", "remove_scene_glasses",
                "position", "seed", "episodes"):
        assert key in meta


def test_queries_and_descriptions_match_the_catalogue(meta):
    catalog = {m.model_id: m for m in load_catalog(CATALOG)}
    episodes = load_episodes(EPISODES)
    assert len(episodes) == meta["episodes"]
    for e in episodes:
        assert e.query == description(catalog[e.target.model_id]), e.episode_id
        for p in [e.target, *e.distractors]:
            assert p.description == description(catalog[p.model_id]), e.episode_id
            assert p.category == "glasses"
        # a look-alike never reads like the target
        assert all(d.description != e.query for d in e.distractors), e.episode_id
