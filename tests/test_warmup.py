"""Прогрев с запасом истории (веха M9 монорепо, этап 2): блок `warmup` —
бары строго до периода. Индикаторы считаются по всему ряду, приказы
подаются только с начала периода, результат (кривая капитала, сигналы)
срезан по периоду. Ожидания — вручную по эталонному ряду sma_cross_300
(те же даты пересечений, что в независимой матрице тестов монорепо)."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from engine_bt.engine_bt import TaskRejected, run_task
from engine_bt.models import BacktestTask
from tests.test_compiler_rules import _task, load

SMA_CROSS = ({"op": "cross_above", "left": {"sma": 20}, "right": {"sma": 50}},
             {"op": "cross_below", "left": {"sma": 20}, "right": {"sma": 50}})
PERIOD_BARS = 100  # период — последние 100 баров ряда (2015-10-12…2016-02-26)

WARM_TRADES = [
    # (вход, выход, размер) — с историей видно пересечение 29.10, которого
    # без прогрева нет (SMA-50 определена только с 50-го бара периода)
    ("2015-10-29", "2015-11-26", 882),
    ("2015-12-24", "2016-01-21", 674),
    ("2016-02-18", "2016-02-26", 515),
]


def _block(row: pd.DataFrame) -> dict:
    return {
        "dates": row.index.strftime("%Y-%m-%d").tolist(),
        "open": row["open"].tolist(), "high": row["high"].tolist(),
        "low": row["low"].tolist(), "close": row["close"].tolist(),
        "volume": row["volume"].tolist(),
    }


def _warmup_task(depth: int, row: pd.DataFrame | None = None,
                 rules=SMA_CROSS, **passport_overrides) -> dict:
    """Период — последние PERIOD_BARS баров, прогрев — `depth` баров до него."""
    row = load("sma_cross_300") if row is None else row
    boundary = len(row) - PERIOD_BARS
    period, warmup = row.iloc[boundary:], row.iloc[boundary - depth:boundary]
    task = _task(period, *rules)
    task["passport"].update({
        "period": {"from": period.index[0].date().isoformat(),
                   "to": period.index[-1].date().isoformat()},
        **passport_overrides,
    })
    if depth:
        task["warmup"] = _block(warmup)
    return task


@pytest.mark.parametrize("depth", [50, 100, 150])
def test_warmup_depth_does_not_change_sma_results(depth):
    """Скользящим окнам хватает минимума: греть 50 (окно SMA 50), 100 или
    150 баров — результат тот же."""
    result = run_task(_warmup_task(depth))
    assert [(t["entry_date"], t["exit_date"], t["quantity"]) for t in result["trades"]] == WARM_TRADES
    assert result["equity_curve"][-1]["equity"] == pytest.approx(52_733.25, abs=0.01)
    assert result["metrics"]["trades_count"] == 3


def test_warmup_result_covers_period_only():
    """Кривая и сигналы — только период: бары прогрева в результат не
    попадают, первая точка — капитал без позиции."""
    result = run_task(_warmup_task(100))
    dates = [point["date"] for point in result["equity_curve"]]
    assert dates[0] == "2015-10-12" and dates[-1] == "2016-02-26"
    assert len(dates) == len(result["bar_signals"]) == PERIOD_BARS
    assert result["equity_curve"][0]["equity"] == pytest.approx(100_000.0)
    assert result["bar_signals"][0]["position"] == 0
    # «купить и держать» — вход в первый день периода
    assert result["metrics"]["buyhold_return"] == pytest.approx(0.023465, abs=1e-6)


def test_warmup_sees_signals_lost_without_history():
    """Без прогрева SMA-50 определена с 50-го бара периода: пересечение
    29.10 потеряно, сделок две; с прогревом — три."""
    cold = run_task(_warmup_task(0))
    assert [(t["entry_date"], t["exit_date"]) for t in cold["trades"]] == [
        ("2015-12-24", "2016-01-21"), ("2016-02-18", "2016-02-26"),
    ]
    warm = run_task(_warmup_task(50))
    assert [t["entry_date"] for t in warm["trades"]] == [t[0] for t in WARM_TRADES]
    assert [bar["date"] for bar in warm["bar_signals"] if bar["entry_signal"]] == [
        "2015-10-28", "2015-12-23", "2016-02-17",
    ]


def test_warmup_matches_the_tail_of_the_full_run():
    """Прогрев не меняет расчёт — только границу торговли: на длинном
    периоде те же три сделки (даты совпадают; размеры меньше — капитал
    длинного прогона уже прошёл четыре убыточные сделки)."""
    row = load("sma_cross_300")
    full = run_task(_task(row, *SMA_CROSS))
    inside = [t for t in full["trades"] if t["entry_date"] >= "2015-10-12"]
    warm = run_task(_warmup_task(100))
    assert [(t["entry_date"], t["exit_date"]) for t in inside] == [
        (t["entry_date"], t["exit_date"]) for t in warm["trades"]
    ]


def test_no_orders_before_period_even_when_signal_fires():
    """Порог цены ниже всех закрытий ряда — сигнал горит на каждом баре,
    в прогреве в том числе: в прогреве приказа нет; сигнал первого бара
    периода исполняется на открытии второго."""
    task = _warmup_task(60, rules=(
        {"op": "threshold_above", "operand": {"price": "close"}, "threshold": 50.0},
        {"op": "threshold_below", "operand": {"price": "close"}, "threshold": 1.0},
    ))
    result = run_task(task)
    first = result["equity_curve"][0]["date"]
    assert result["bar_signals"][0]["entry_signal"] is True
    assert result["bar_signals"][0]["position"] == 0
    assert result["bar_signals"][1]["position"] > 0
    assert result["orders"][0]["signal_date"] == first
    assert result["trades"][0]["entry_date"] == result["equity_curve"][1]["date"]
    assert all(order["signal_date"] >= first for order in result["orders"])


def test_index_warmup_keeps_null_volume():
    """Индекс: объём None в обоих блоках (правило объёма)."""
    row = load("index_sma_300")
    task = _warmup_task(100, row)
    task["candles"]["volume"] = [None] * PERIOD_BARS
    task["warmup"]["volume"] = [None] * 100
    result = run_task(task)
    assert [(t["entry_date"], t["exit_date"]) for t in result["trades"]] == [
        (t[0], t[1]) for t in WARM_TRADES
    ]


@pytest.mark.parametrize("case", ["overlap", "into_period", "volume", "empty"])
def test_warmup_outside_its_boundary_is_rejected(case):
    task = _warmup_task(50)
    if case == "overlap":  # последний бар прогрева совпадает с первой свечой
        task["warmup"]["dates"][-1] = task["candles"]["dates"][0]
    elif case == "into_period":  # прогрев заходит на начало периода паспорта
        task["passport"]["period"]["from"] = task["warmup"]["dates"][-1]
    elif case == "volume":  # индекс против акции
        task["warmup"]["volume"] = [None] * 50
    else:
        task["warmup"] = {"dates": [], "open": [], "high": [], "low": [],
                          "close": [], "volume": []}
    with pytest.raises(TaskRejected):
        run_task(task)


def test_task_without_warmup_parses_as_before():
    task = _warmup_task(0)
    assert BacktestTask.model_validate(task).warmup is None
    task["warmup"] = None
    assert BacktestTask.model_validate(task).warmup is None


def test_task_without_key_rate_rejected():
    """Ряд ключевой ставки ЦБ обязателен (веха M9 монорепо, этап 6, Р3):
    Sharpe без безрисковой ставки не считается — задача без блока
    отвергается, молчаливого rf=0 нет."""
    task = _warmup_task(0)
    del task["key_rate"]
    with pytest.raises(ValidationError, match="key_rate"):
        BacktestTask.model_validate(task)


def test_warmup_gives_long_window_its_history():
    """Длинное окно (этап 7 вехи M9): цене, пересекающей свою SMA-200,
    нужно 200 баров истории — прогрев даёт их до периода. В периоде из
    100 баров три сделки (входы 14.10, 09.12, 03.02); без прогрева SMA-200
    в периоде не определена — сигналов нет вовсе. Ожидания — независимый
    расчёт по конвенциям монорепы (tests/reference.py)."""
    rules = ({"op": "cross_above", "left": {"price": "close"}, "right": {"sma": 200}},
             {"op": "cross_below", "left": {"price": "close"}, "right": {"sma": 200}})
    task = _warmup_task(200, rules=rules)
    assert len(task["warmup"]["dates"]) == 200
    result = run_task(task)
    assert [(t["entry_date"], t["quantity"], t["exit_date"]) for t in result["trades"]] == [
        ("2015-10-14", 955, "2015-11-11"),
        ("2015-12-09", 871, "2016-01-06"),
        ("2016-02-03", 793, "2016-02-26"),
    ]
    assert result["equity_curve"][-1]["equity"] == pytest.approx(81_257.08, abs=0.01)
    assert result["metrics"]["exposure"] == pytest.approx(0.57, abs=1e-6)
    assert [o["signal_date"] for o in result["orders"] if o["kind"] == "entry"] == [
        "2015-10-13", "2015-12-08", "2016-02-02",
    ]
    assert all(o["signal_date"] >= "2015-10-12" for o in result["orders"])
    cold = run_task(_warmup_task(0, rules=rules))
    assert cold["trades"] == [] and cold["orders"] == []
