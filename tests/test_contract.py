"""Контрактные тесты входа (stage-3.2): валидация паспорта по пиннутой
копии JSON Schema, явный отказ на чужую версию схемы, битые свечи."""

import pytest
from pydantic import ValidationError

from engine_bt.models import (
    DSL_SCHEMA_VERSIONS,
    CandleData,
    TaskRejected,
    load_pinned_schema,
    validate_passport,
)

PASSPORT = {
    "schema_version": "1",
    "instrument": "SBER",
    "timeframe": "1d",
    "period": {"from": "2015-01-01", "to": "2016-01-01"},
    "capital": 1_000_000.0,
    "entry": {"op": "cross_above", "left": {"sma": 20}, "right": {"sma": 50}},
    "exit": {"op": "cross_below", "left": {"sma": 20}, "right": {"sma": 50}},
    "position": {"mode": "percent", "percent": 100.0},
    "execution": {"signal_at": "close", "fill_at": "next_open"},
}


def test_pinned_schema_is_dsl_v2():
    """Схема v2 (веха M11 монорепы): читает паспорта v1 и v2 — обе версии
    в перечне, новые возможности v2 в свойствах."""
    schema = load_pinned_schema()
    assert schema["properties"]["schema_version"]["enum"] == ["1", "2"]
    assert schema["properties"]["timeframe"]["const"] == "1d"
    assert schema["properties"]["side"]["enum"] == ["long", "short"]
    assert schema["properties"]["leverage"]["maximum"] == 4.0
    assert "AndRule" in schema["$defs"]
    # строгая схема: неизвестных полей нет
    assert schema.get("additionalProperties") is False


def test_doc_example_passport_validates():
    validate_passport(PASSPORT)


def test_v2_passport_validates():
    v2 = dict(PASSPORT)
    v2["schema_version"] = "2"
    v2["side"] = "short"
    v2["leverage"] = 2.0
    validate_passport(v2)


def test_wrong_schema_version_is_explicit_rejection():
    bad = dict(PASSPORT)
    bad["schema_version"] = "3"
    with pytest.raises(TaskRejected, match="schema_version"):
        validate_passport(bad)
    # и вообще чужой формат строки
    bad2 = dict(PASSPORT)
    bad2["schema_version"] = "dsl-99"
    with pytest.raises(TaskRejected, match="schema_version"):
        validate_passport(bad2)


def test_unknown_field_rejected_by_pinned_schema():
    bad = dict(PASSPORT)
    bad["stop_loss_pct"] = 2.0
    with pytest.raises(TaskRejected, match="stop_loss_pct"):
        validate_passport(bad)


def test_negative_window_rejected_by_pinned_schema():
    bad = dict(PASSPORT)
    bad["entry"] = {"op": "cross_above",
                    "left": {"sma": 0}, "right": {"sma": 50}}
    with pytest.raises(TaskRejected):
        validate_passport(bad)


def test_period_order_rejected():
    # порядок периода схема не переносит (pydantic-валидатор не входит
    # в JSON Schema) — явная проверка в validate_passport
    bad = dict(PASSPORT)
    bad["period"] = {"from": "2016-01-01", "to": "2015-01-01"}
    with pytest.raises(TaskRejected, match="позже конца"):
        validate_passport(bad)


# --- свечи -------------------------------------------------------------------


def _candles(**overrides) -> dict:
    dates = ["2015-01-05", "2015-01-06", "2015-01-07"]
    base = {
        "dates": dates, "open": [100.0] * 3, "high": [100.0] * 3,
        "low": [100.0] * 3, "close": [100.0] * 3, "volume": [1000.0] * 3,
    }
    base.update(overrides)
    return base


def test_candles_valid():
    data = CandleData.model_validate(_candles())
    assert len(data.dates) == 3


def test_candles_misaligned_columns_rejected():
    # pydantic оборачивает TaskRejected из валидатора в ValidationError;
    # run_task сводит её обратно к TaskRejected (тесты runner'а)
    with pytest.raises(ValidationError, match="разной длины"):
        CandleData.model_validate(_candles(close=[100.0, 100.0]))


def test_candles_zero_volume_rejected():
    with pytest.raises(ValidationError, match="неликвиден"):
        CandleData.model_validate(_candles(volume=[1000.0, 0.0, 1000.0]))


def test_candles_bad_price_rejected():
    with pytest.raises(ValidationError):
        CandleData.model_validate(_candles(open=[100.0, -5.0, 100.0]))


def test_schema_versions_match_pinned():
    """Схема v2 (веха M11 монорепы): движок исполняет паспорта v1 и v2."""
    assert DSL_SCHEMA_VERSIONS == ("1", "2")
