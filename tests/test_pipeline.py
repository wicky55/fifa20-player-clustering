"""Tests for the parts most likely to break silently."""
import numpy as np
import pandas as pd

from src.data_loader import parse_positional_rating, resolve_schema
from src.features import (normalise_height, normalise_weight, split_work_rate,
                          primary_position, row_standardise, parse_money)


def test_positional_rating_parses_modifiers():
    s = pd.Series(["88+2", "88-1", "88", "90+3"])
    assert parse_positional_rating(s).tolist() == [90, 87, 88, 93]


def test_positional_rating_keeps_missing_as_nan():
    """A missing rating must NOT become 0 -- that silently drags means down."""
    out = parse_positional_rating(pd.Series(["88+2", None, ""]))
    assert out.isna().sum() == 2


def test_height_not_double_converted():
    """Centimetres in must be centimetres out; x2.54 would give 460 cm players."""
    cm = pd.Series([180, 175, 190, 185])
    assert abs(normalise_height(cm).mean() - cm.mean()) < 0.01
    inches = pd.Series([71, 69, 75, 73])
    assert 175 < normalise_height(inches).mean() < 190


def test_weight_pounds_detected():
    assert abs(normalise_weight(pd.Series(["159lbs", "170lbs"])).mean() - 74.6) < 1.0
    assert abs(normalise_weight(pd.Series([72, 78])).mean() - 75.0) < 0.1


def test_work_rate_split_and_encoded():
    att, dfn = split_work_rate(pd.Series(["High/ Medium", "Low/High"]))
    assert att.tolist() == [1.0, 0.0] and dfn.tolist() == [0.5, 1.0]


def test_primary_position_takes_first():
    assert primary_position(pd.Series(["RW, ST, CF", "GK"])).tolist() == ["RW", "GK"]


def test_money_shorthand():
    v = parse_money(pd.Series(["€67.5M", "€565K", "€0"]))
    assert v.tolist() == [67500000.0, 565000.0, 0.0]


def test_row_standardise_removes_player_level():
    """Two players with the same SHAPE but different levels must coincide."""
    X = pd.DataFrame({"a": [50, 80], "b": [60, 90], "c": [70, 100]})
    R = row_standardise(X)
    assert np.allclose(R.iloc[0].values, R.iloc[1].values, atol=1e-5)


def test_schema_resolver_handles_both_conventions():
    snake = ["attacking_finishing", "movement_agility", "short_name", "age"]
    camel = ["Finishing", "Agility", "Name", "Age"]
    for cols in (snake, camel):
        m, _ = resolve_schema(cols)
        assert "Finishing" in m.values() and "Agility" in m.values()
