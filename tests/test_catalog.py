import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from homeseek.catalog import (
    ATTRIBUTES,
    CatalogFormatError,
    GlassesModel,
    description,
    distractors_for,
    load_catalog,
    model_path,
    save_catalog,
)


def model(model_id="a", colour="black", shape="rectangular", frame="full-rim", lens="clear",
          source="objaverse", licence="CC-BY-4.0"):
    return GlassesModel(model_id, source, licence, "someone", "https://example.org/a", 0.14,
                        {"frame_colour": colour, "shape": shape, "frame": frame, "lens": lens},
                        False)


@pytest.mark.parametrize("m,text", [
    (model(), "the black rectangular full-rim glasses"),
    (model(colour="gold", shape="aviator", frame="half-rim", lens="tinted"),
     "the gold aviator half-rim sunglasses"),
    (model(colour="tortoiseshell", shape="cat-eye"), "the tortoiseshell cat-eye full-rim glasses"),
    (model(colour="clear", shape="round", frame="rimless"), "the clear round rimless glasses"),
])
def test_description(m, text):
    assert description(m) == text


def test_round_trip(tmp_path):
    models = [model(), model("b", colour="red"),
              model("b-blue", colour="blue", source="tint:b")]
    save_catalog(tmp_path / "c.json", models)
    assert load_catalog(tmp_path / "c.json") == models


def write(tmp_path, *records):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(list(records)))
    return path


def record(**changes):
    return {**asdict(model("m1")), **changes}


def attributes(**changes):
    return {**model().attributes, **changes}


@pytest.mark.parametrize("bad,field", [
    (record(licence="CC-BY-NC-4.0"), "licence"),
    (record(licence="CC-BY-NC-4.0 (HSSD)"), "licence"),  # HSSD's licence on an Objaverse model
    (record(source="hssd"), "licence"),
    (record(source="kaggle"), "source"),
    (record(attributes=attributes(frame_colour="pink")), "attributes.frame_colour"),
    (record(attributes={k: v for k, v in attributes().items() if k != "lens"}),
     "attributes.lens"),
    (record(attributes=attributes(material="metal")), "attributes.material"),
    ({k: v for k, v in record().items() if k != "author"}, "author"),
    (record(extra=1), "extra"),
    (record(width_m="0.14"), "width_m"),
    (record(width_m=0), "width_m"),
    (record(checked="no"), "checked"),
    (record(author=""), "author"),
])
def test_loader_names_model_and_field(tmp_path, bad, field):
    with pytest.raises(CatalogFormatError) as error:
        load_catalog(write(tmp_path, bad))
    assert "m1" in str(error.value) and field in str(error.value)


@pytest.mark.parametrize("changes,field", [
    ({"source": "tint:nothing"}, "source"),
    ({"licence": "CC0-1.0"}, "licence"),
    ({"author": "another"}, "author"),
])
def test_tint_variants_inherit_from_their_base(tmp_path, changes, field):
    variant = {**asdict(model("m2", colour="red", source="tint:m1")), **changes}
    with pytest.raises(CatalogFormatError, match=field) as error:
        load_catalog(write(tmp_path, record(), variant))
    assert "m2" in str(error.value)


def test_duplicate_ids_are_refused(tmp_path):
    with pytest.raises(CatalogFormatError, match="m1"):
        load_catalog(write(tmp_path, record(), record()))
    with pytest.raises(CatalogFormatError, match="model_id"):
        save_catalog(tmp_path / "c.json", [model(), model()])


def test_distractors_never_share_the_description_and_look_alikes_come_first():
    target = model("t")
    same = model("same")
    one = [model("one-colour", colour="red"), model("one-shape", shape="round"),
           model("one-lens", lens="tinted")]
    far = [model("two", colour="red", shape="round"),
           model("four", colour="gold", shape="oval", frame="rimless", lens="tinted")]
    pool = [target, same, *far, *one]
    for seed in range(20):
        rng = random.Random(seed)
        got = [m.model_id for m in distractors_for(target, pool, 4, rng)]
        assert set(got[:3]) == {m.model_id for m in one}
        assert got[3] in {"two", "four"}
    everything = distractors_for(target, pool, 10, np.random.default_rng(0))
    assert sorted(m.model_id for m in everything) == sorted(m.model_id for m in one + far)
    assert distractors_for(target, pool, 0, random.Random(0)) == []


def test_distractors_are_random_but_independent_of_pool_order():
    target = model("t")
    pool = [model(c, colour=c) for c in ATTRIBUTES["frame_colour"] if c != "black"]

    def pick(models, seed):
        return [m.model_id for m in distractors_for(target, models, 2, random.Random(seed))]

    assert pick(pool, 3) == pick(pool[::-1], 3)
    assert len({tuple(pick(pool, seed)) for seed in range(20)}) > 3


def test_model_path():
    root = Path("/g")
    assert model_path(model("a"), root) == root / "objaverse" / "a.glb"
    hssd = model("h", source="hssd", licence="CC-BY-NC-4.0 (HSSD)")
    assert model_path(hssd, root) == root / "hssd" / "h.glb"
    assert model_path(replace(hssd, source="tint:x"), root) == root / "tinted" / "h.glb"


def test_the_committed_catalogue_is_varied_enough():
    models = load_catalog(Path(__file__).parents[1] / "data" / "glasses" / "catalog.json")
    descriptions = {description(m) for m in models}
    assert len(descriptions) >= 12
    assert sum(d.endswith("sunglasses") for d in descriptions) >= 3
