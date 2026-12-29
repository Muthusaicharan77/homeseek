import hashlib

from homeseek.episode import Episode, MoveEvent, ObjectPlacement, Pose2D
from homeseek.hssd import HSSD_REVISION
from homeseek.tools.make_episodes import catalog_sha256, episode_meta, new_stats, summarise


def episode(i, split, k, moved, near=False):
    p = ObjectPlacement("target", "m", "glasses", "the black round full-rim glasses",
                        (1.0, 2.0, 0.7), 0.0)
    ds = [ObjectPlacement(f"distractor_{j}", "n", "glasses", "d", (1.0, 3.0, 0.7), 0.0)
          for j in range(k)]
    move = MoveEvent("after_first_seen", (5.0, 2.0, 0.5), 1.0, near) if moved else None
    return Episode(f"e{i}", f"h{split}", split, Pose2D(0, 0, 0), p.description, p, ds, move,
                   [], i)


def test_summary_counts_per_split_and_home():
    eps = [episode(0, "train", 1, False), episode(1, "train", 3, True, near=True),
           episode(2, "train", 3, False), episode(3, "test", 2, True)]
    a = {**new_stats(), "split": "train", "episodes": 3, "skipped": 2, "attempts": 10,
         "placed": 8, "target_furniture": ["table", "bed", "table"],
         "moved_furniture": ["counter"]}
    b = {**new_stats(), "split": "test", "episodes": 1, "attempts": 4, "placed": 4,
         "target_furniture": ["couch"], "moved_furniture": ["bed"]}
    s = summarise(eps, {"htrain": a, "htest": b})
    train = s["splits"]["train"]
    assert train["episodes"] == 3 and train["skipped"] == 2 and train["homes"] == 1
    assert train["moved_share"] == 0.333
    assert train["distractor_near_old"] == 1
    assert s["splits"]["test"]["distractor_near_old"] == 0
    assert train["distractors"] == {"1": 1, "3": 2}
    assert train["target_furniture"] == {"bed": 1, "table": 2}
    assert s["splits"]["test"]["moved_share"] == 1.0
    assert s["splits"]["val"] == {"homes": 0, "episodes": 0, "moved_share": None,
                                  "distractor_near_old": 0, "distractors": {},
                                  "target_furniture": {}, "skipped": 0}
    assert s["homes"]["htrain"]["placement_success"] == 0.8
    assert s["homes"]["htest"]["moved_to_furniture"] == {"bed": 1}


def test_meta_records_how_the_episodes_were_made(tmp_path):
    cat = tmp_path / "catalog.json"
    cat.write_bytes(b"[]\n")
    meta = episode_meta(cat, seed=2, commit="abc", open_doors=True, remove_scene_glasses=True)
    assert meta["catalog_sha256"] == catalog_sha256(cat) == hashlib.sha256(b"[]\n").hexdigest()
    assert meta["generator_commit"] == "abc" and meta["seed"] == 2
    assert meta["open_doors"] is True and meta["remove_scene_glasses"] is True
    assert meta["hssd_revision"] == HSSD_REVISION
    assert "bottom centre" in meta["position"]
