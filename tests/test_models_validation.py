"""Валидация колонки объёма задачи (правило объёма, arch §5; этап 6.4):
None/NaN у всех баров — индекс, проходит; смешанная колонка или
неположительное значение — отказ (на уровне модели — ValidationError
pydantic, через run_task — TaskRejected: тест в test_compiler_rules);
None → NaN в bt-фрейме.
"""

import math

import pytest
from pydantic import ValidationError

from engine_bt.engine_bt import _candles_frame
from engine_bt.models import BacktestTask, CandleData


def _candles(**overrides) -> dict:
    n = 5
    base = {
        "dates": [f"2024-01-0{day}" for day in range(1, n + 1)],
        "open": [100.0] * n, "high": [100.0] * n, "low": [100.0] * n,
        "close": [100.0] * n, "volume": [1000.0] * n,
    }
    base.update(overrides)
    return base


def test_stock_volume_positive_passes():
    assert CandleData.model_validate(_candles()) is not None


def test_index_volume_all_none_passes():
    """Сигнатура индекса: объём None у всех баров — валидная задача."""
    candles = _candles(volume=[None] * 5)
    data = CandleData.model_validate(candles)
    assert all(v is None for v in data.volume)


def test_index_volume_all_nan_passes():
    # NaN в JSON-задаче (Python json допускает NaN) = значение отсутствует
    candles = _candles(volume=[float("nan")] * 5)
    data = CandleData.model_validate(candles)
    assert all(math.isnan(v) for v in data.volume)  # все NaN


def test_mixed_volume_rejected():
    candles = _candles(volume=[1000.0, 1000.0, None, 1000.0, 1000.0])
    with pytest.raises(ValidationError, match="смешанная колонка объёма"):
        CandleData.model_validate(candles)


def test_nonpositive_volume_rejected():
    candles = _candles(volume=[1000.0] * 4 + [0.0])
    with pytest.raises(ValidationError, match="неликвиден"):
        CandleData.model_validate(candles)


def test_none_becomes_nan_in_bt_frame():
    """None → np.nan в колонке Volume bt-фрейма (одно решение для всех
    случаев; bt 0.6.6 объём в расчёте не использует)."""
    task = BacktestTask.model_validate({
        "schema_version": "task-v1",
        "user_id": "tester",
        "passport": {"schema_version": "1"},
        "candles": _candles(volume=[None] * 5),
        "key_rate": [{"date": "2024-01-0" + str(i), "annual_rate_pct": 16.0}
                     for i in range(1, 6)],
        # блок дивидендов обязателен при cash-паспорте (умолчание DSL)
        "dividends": {"tax_rate": 0.13, "events": []},
    })
    frame = _candles_frame(task)
    assert frame["Volume"].isna().all()
    assert frame["Volume"].dtype == float


def test_duplicate_dates_rejected():
    """Дубли торгового дня — отказ до расчёла (ревью M2, п. 4.6):
    отсортированность дубли пропускает, уникальность — нет."""
    candles = _candles(dates=["2024-01-01", "2024-01-01",
                              "2024-01-02", "2024-01-03", "2024-01-04"])
    with pytest.raises(ValidationError, match="дубли даты"):
        CandleData.model_validate(candles)
