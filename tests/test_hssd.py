import hashlib
import json
import random
import sys
import types

import pytest

from homeseek.hssd import (
    HSSD_REPO,
    HSSD_REVISION,
    ObjectIndex,
    download_objects,
    download_scenes,
    list_scene_ids,
    pick_pilot,
    scene_files,
    scene_split,
)

IDS = [f"{100000000 + 7 * i}_{170000000 + i}" for i in range(200)]

# header copied from HSSD's semantics/objects.csv; the rows are made up
CSV = (
    "id,name,wnsynsetkey,up,front,foundIn,hasMultipleObjects,support,dims,aligned.dims,"
    "simClusterIds,floorplanner-category-tags,isArticulatable,main_wnsynsetkey,main_category,"
    "super_category\n"
    'aaa,"Desk, oak",table.n.02,"0,0,-1","0,1,0",office,false,horizontal,,"1.2,0.7,0.6",,'
    '"Tables,Office",False,table.n.02,table,furniture\n'
    'bbb,Side Table,table.n.02,,,living room,false,,,"0.4,0.5,0.4",,Tables,False,'
    "table.n.02,table,furniture\n"
    'ccc,,candlestick.n.01,,,living room,false,,,"0.1,0.1,0.1",,Accessories,False,,,\n'
)

REPO_FILES = [
    "hssd-hab.scene_dataset_config.json",
    "semantics/hssd-hab_semantic_lexicon.json",
    "scenes/s1.scene_instance.json", "scenes/s2.scene_instance.json",
    "stages/s1.glb", "stages/s2.glb",
    "objects/a/abc.glb", "objects/a/abc.object_config.json", "objects/d/def.glb",
    "objects/z/zzz.glb",
]


def test_scene_split_follows_the_sha1_rule_and_gives_all_splits():
    splits = [scene_split(s) for s in IDS]
    assert splits == [scene_split(s) for s in IDS]
    for scene_id, split in zip(IDS, splits):
        r = int(hashlib.sha1(scene_id.encode()).hexdigest(), 16) % 10
        assert split == ("test" if r in (0, 1) else "val" if r == 2 else "train")
    assert set(splits) == {"train", "val", "test"}
    assert 0.12 <= splits.count("test") / len(splits) <= 0.28


def test_pick_pilot_takes_lowest_hashes_per_split_whatever_the_order():
    got = pick_pilot(IDS)
    shuffled = list(IDS)
    random.Random(3).shuffle(shuffled)
    assert pick_pilot(shuffled) == got
    for split, n in (("train", 6), ("val", 2), ("test", 2)):
        members = sorted((s for s in IDS if scene_split(s) == split),
                         key=lambda s: hashlib.sha1(s.encode()).hexdigest())
        assert [s for s in got if scene_split(s) == split] == members[:n]
    assert len(got) == 10


def test_object_index_reads_hssd_csv(tmp_path):
    path = tmp_path / "objects.csv"
    path.write_text(CSV, encoding="utf-8")
    index = ObjectIndex.from_csv(path)
    assert index.category("aaa") == "table"
    assert index.name("aaa") == "Desk, oak"
    assert index.category("ccc") is None and index.name("ccc") is None
    assert index.category("nope") is None and index.name("nope") is None
    assert index.ids_with_category("table") == ["aaa", "bbb"]
    assert index.ids_with_category("bed") == []


def test_scene_files_takes_stage_and_only_the_scene_objects():
    files = [
        "hssd-hab.scene_dataset_config.json",
        "stages/s1.glb", "stages/s1.stage_config.json", "stages/s10.glb",
        "objects/a/abc.glb", "objects/a/abc.collider.glb", "objects/a/abc.object_config.json",
        "objects/a/abcd.glb",
        "objects/decomposed/def/def_part_1.glb",
        "objects/openings/224-1.glb", "objects/openings/224-10.glb",
    ]
    scene = {"stage_instance": {"template_name": "stages/s1"},
             "object_instances": [{"template_name": n} for n in ("abc", "def", "224-1", "abc")]}
    got = scene_files(files, scene, "s1")
    assert "stages/s10.glb" not in got and "objects/a/abcd.glb" not in got
    assert "objects/openings/224-10.glb" not in got
    for f in ("stages/s1.glb", "stages/s1.stage_config.json", "objects/a/abc.glb",
              "objects/a/abc.collider.glb", "objects/decomposed/def/def_part_1.glb",
              "objects/openings/224-1.glb", "scenes/s1.scene_instance.json"):
        assert f in got


def test_scene_files_include_the_object_index():
    """Home reads main categories (doors, eyeglasses) from semantics/objects.csv."""
    scene = {"stage_instance": {"template_name": "stages/s1"}, "object_instances": []}
    assert "semantics/objects.csv" in scene_files([], scene, "s1")


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    """A stand-in for huggingface_hub that "downloads" 1000 bytes per repo file, no network."""
    scenes = {"s1": ["abc"], "s2": ["abc", "def"]}
    calls = []

    def write(local_dir, name):
        path = local_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.startswith("scenes/"):
            sid = name.split("/")[1].split(".")[0]
            text = json.dumps({"stage_instance": {"template_name": f"stages/{sid}"},
                               "object_instances": [{"template_name": n} for n in scenes[sid]]})
            path.write_text(text.ljust(1000))
        else:
            path.write_bytes(b"x" * 1000)
        return str(path)

    def hf_hub_download(repo, filename, *, repo_type, revision, local_dir, token):
        calls.append((repo, revision))
        cache = type(tmp_path)(local_dir) / ".cache" / "huggingface"
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "big").write_bytes(b"x" * 500_000)
        return write(type(tmp_path)(local_dir), filename)

    class HfApi:
        def list_repo_files(self, repo, *, repo_type, revision, token):
            calls.append((repo, revision))
            return list(REPO_FILES)

    fake = types.SimpleNamespace(HfApi=HfApi, hf_hub_download=hf_hub_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    yield calls
    assert calls and set(calls) == {(HSSD_REPO, HSSD_REVISION)}


def test_list_scene_ids(fake_hub):
    assert list_scene_ids() == ["s1", "s2"]


def test_download_scenes_counts_the_wanted_files_without_the_cache(fake_hub, tmp_path):
    info = download_scenes(["s1", "s2"], tmp_path)
    # config, lexicon, object index, 2 scene jsons, 2 stages, abc (2 files), def
    assert info == {"scenes": 2, "files": 10, "mb": 0.0}
    assert (tmp_path / "semantics/objects.csv").exists()
    assert (tmp_path / "objects/d/def.glb").exists()
    assert not (tmp_path / "objects/z/zzz.glb").exists()


def test_download_objects_takes_only_those_models(fake_hub, tmp_path):
    info = download_objects(["abc"], tmp_path)
    assert info == {"models": 1, "files": 2, "mb": 0.0}
    assert not (tmp_path / "objects/d/def.glb").exists()


def test_download_objects_rejects_an_unknown_model(fake_hub, tmp_path):
    with pytest.raises(ValueError, match="nope"):
        download_objects(["abc", "nope"], tmp_path)


class TooMany(Exception):
    response = types.SimpleNamespace(status_code=429)


def wrapped():
    """How hf_hub_download reports a 429 on its HEAD request: only the cause has the response."""
    error = OSError("cannot find the requested files in the local cache")
    error.__cause__ = TooMany()
    return error


@pytest.mark.parametrize("make_error", [TooMany, wrapped])
def test_download_waits_and_retries_when_rate_limited(fake_hub, tmp_path, monkeypatch,
                                                      make_error):
    hub = sys.modules["huggingface_hub"]
    real, waits, failed = hub.hf_hub_download, [], []

    def limited_once(repo, filename, **kwargs):
        if not failed:
            failed.append(filename)
            raise make_error()
        return real(repo, filename, **kwargs)

    monkeypatch.setattr(hub, "hf_hub_download", limited_once)
    monkeypatch.setattr("homeseek.hssd.time.sleep", waits.append)
    assert download_objects(["abc"], tmp_path)["files"] == 2
    assert waits == [300]


def test_listing_the_repo_retries_when_rate_limited(fake_hub, monkeypatch):
    hub = sys.modules["huggingface_hub"]
    real, waits, failed = hub.HfApi.list_repo_files, [], []

    def limited_once(self, repo, **kwargs):
        if not failed:
            failed.append(repo)
            raise TooMany()
        return real(self, repo, **kwargs)

    monkeypatch.setattr(hub.HfApi, "list_repo_files", limited_once)
    monkeypatch.setattr("homeseek.hssd.time.sleep", waits.append)
    assert list_scene_ids() == ["s1", "s2"]
    assert waits == [300]


def test_feasibility_probe_uses_the_shared_hssd_code():
    from homeseek.feasibility import habitat_probe

    assert habitat_probe.scene_files is scene_files
    assert habitat_probe.HSSD_REVISION == HSSD_REVISION
