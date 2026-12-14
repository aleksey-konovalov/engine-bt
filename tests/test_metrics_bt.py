"""Метрики bt-половины (веха M9 монорепо, этап 7 — эталоны и сверка
движков): те же ручные значения, что в тестах метрик векторной половины
(tests/test_metrics_vector.py монорепы), посчитанные калькулятором, а не
кодом metrics_bt. До этапа 7 формула Шарпа по ключевой ставке (этап 6) и
семантика «нет оценки» (этап 3) держались в engine-bt только гейтом
монорепы; здесь — собственные эталоны половины.

Разброс дат и значений — одни и те же числа в обеих половинах: кривая
[1000, 1100, 990, 1089] при капитале 1000 — лог-доходности ln(1.1),
ln(0.9), ln(1.1); выборочная σ × √252 = 1.8391773034; Sharpe при
постоянной ставке 16 % = 3.8070428984, со сменой 16 → 18 % на последний
день = 3.8041701390; CAGR = 1.089^(252/4) − 1 = 214.1574679.
"""

from __future__ import annotations

import math
from datetime import date

import pandas as pd
import pytest

from engine_bt.engine_bt import run_task
from engine_bt.metrics_bt import (
    buyhold_return,
    cagr,
    compute_all,
    exposure,
    max_drawdown,
    sharpe,
    total_return,
    volatility,
    win_rate,
)
from tests.test_compiler_rules import _task, load

EQUITY = [1000.0, 1100.0, 990.0, 1089.0]
CAPITAL = 1000.0
SHARPE_DATES = [
    date(2024, 1, 2), date(2024, 1, 3),
    date(2024, 1, 4), date(2024, 1, 5),
]
FLAT_RATE = {day: 16.0 for day in SHARPE_DATES}


def _curve(equity=EQUITY) -> list[tuple[date, float]]:
    return list(zip(SHARPE_DATES, equity, strict=True))


# --- формулы: ручные значения -------------------------------------------------


def test_total_return_hand_computed():
    assert total_return(EQUITY, CAPITAL) == pytest.approx(0.089)
    assert total_return([], CAPITAL) == 0.0


def test_cagr_hand_computed():
    assert cagr(EQUITY, CAPITAL) == pytest.approx(214.1574679, rel=1e-6)


def test_max_drawdown_hand_computed():
    # пик 1100 (индекс 1), дно 990 (индекс 2): 990/1100 - 1 = -0.1
    assert max_drawdown(EQUITY) == (pytest.approx(-0.1), 1, 2)
    assert max_drawdown([1.0, 2.0, 3.0])[:1] == (0.0,)


def test_volatility_hand_computed():
    assert volatility(EQUITY) == pytest.approx(1.8391773034, rel=1e-6)
    assert volatility([100.0, 100.0]) == 0.0


def test_sharpe_hand_computed_with_key_rate():
    """Шарп по ключевой ставке ЦБ: ставка дня/252 вычитается из дневной
    лог-доходности; постоянная ставка смещает только среднее, смена внутри
    окна — и среднее, и σ."""
    assert sharpe(_curve(), FLAT_RATE) == pytest.approx(3.8070428984, rel=1e-6)
    shifted = {**FLAT_RATE, SHARPE_DATES[3]: 18.0}
    assert sharpe(_curve(), shifted) == pytest.approx(3.8041701390, rel=1e-6)


def test_sharpe_excess_formula_exact():
    """Точный расчёт на короткой кривой: E=[100, 101, 100.5], ставка 12,5 %."""
    curve = [
        (date(2024, 2, 1), 100.0), (date(2024, 2, 2), 101.0),
        (date(2024, 2, 5), 100.5),
    ]
    daily = 12.5 / 100 / 252
    excess = [math.log(1.01) - daily, math.log(100.5 / 101) - daily]
    mean = sum(excess) / 2
    expected = mean / math.sqrt(sum((x - mean) ** 2 for x in excess)) * math.sqrt(252)
    assert sharpe(curve, {day: 12.5 for day, _ in curve}) == pytest.approx(
        expected, rel=1e-12,
    )


def test_sharpe_no_estimate_without_dispersion():
    """Кривая постоянна (на практике 0 сделок) или точек мало — «нет
    оценки» (None), не ноль и не бесконечность."""
    flat = _curve([100.0] * 4)
    assert sharpe(flat, FLAT_RATE) is None
    assert sharpe(_curve()[:1], FLAT_RATE) is None


def test_sharpe_no_estimate_on_flat_equity_even_when_key_rate_changes():
    """Оценки нет, когда у доходностей самой стратегии нет разброса, —
    независимо от смены ставки внутри окна (этап 7 вехи M9: прежде у
    постоянной кривой избыточная доходность шумила от одной смены ставки,
    и на реальном ряде ЦБ 2024 стратегия без сделок получала Sharpe
    −26,3)."""
    flat = _curve([100.0] * 4)
    assert sharpe(flat, {**FLAT_RATE, SHARPE_DATES[3]: 18.0}) is None
    rising = {day: 16.0 + 2.0 * i for i, day in enumerate(SHARPE_DATES)}
    assert sharpe(flat, rising) is None


def test_sharpe_requires_rate_for_every_return_day():
    """Торговый день без ставки — отказ с датой, не молчаливый пропуск."""
    with pytest.raises(ValueError, match="2024-01-05"):
        sharpe(_curve(), {day: 16.0 for day in SHARPE_DATES[:-1]})


def test_win_rate_and_exposure_hand_computed():
    assert win_rate([100.0, -50.0, 10.0]) == pytest.approx(2 / 3)
    assert win_rate([]) is None            # сделок нет — оценивать нечего
    assert exposure([0, 0, 100, 100, 100, 100, 0, 0, 0, 0]) == pytest.approx(0.4)
    assert exposure([]) == 0.0


def test_compute_all_reports_dates_and_none():
    """Сборка метрик: даты просадки — из кривой; без сделок win rate и
    Sharpe — None, даты просадки постоянной кривой — её первый день."""
    metrics = compute_all(_curve(), [100.0, -50.0, 10.0], [0, 10, 10, 0],
                          CAPITAL, 0.05, FLAT_RATE)
    assert metrics["drawdown_start"] == "2024-01-03"
    assert metrics["drawdown_end"] == "2024-01-04"
    assert metrics["buyhold_diff"] == pytest.approx(0.089 - 0.05)
    assert metrics["sharpe"] == pytest.approx(3.8070428984, rel=1e-6)

    flat = compute_all(_curve([100.0] * 4), [], [0, 0, 0, 0], 100.0, 0.01, FLAT_RATE)
    assert flat["win_rate"] is None and flat["sharpe"] is None
    assert (flat["drawdown_start"], flat["drawdown_end"]) == ("2024-01-02", "2024-01-02")
    assert (flat["trades_count"], flat["total_return"], flat["exposure"]) == (0, 0.0, 0.0)


# --- «купить и держать» с гэпами ----------------------------------------------


def test_buyhold_with_gap_and_symmetric_costs_hand_computed():
    """Ступень 100 → 105 за период (ночной гэп 5 %): вход по первому
    открытию 100 × 1,0005, выход по последнему закрытию 105 × 0,9995,
    комиссия 10 б.п. на обеих ногах. Ручной расчёт: издержки входа
    вычитаются из капитала до расчёта количества — 998 бумаг,
    итог 104 683,12 → +4,6831 %."""
    assert buyhold_return(100_000.0, 100.0, 105.0, 1, 0.0005, 0.001) == pytest.approx(
        0.046831175, abs=1e-9,
    )
    # лот 10 и нулевые издержки: 1000 бумаг → ровно +5 %
    assert buyhold_return(100_000.0, 100.0, 105.0, 10, 0.0, 0.0) == pytest.approx(0.05)
    # капитала нет на лот — покупки нет, доходность нулевая
    assert buyhold_return(500.0, 100.0, 105.0, 10, 0.0, 0.0) == 0.0


def _gapped_row() -> pd.DataFrame:
    """8 баров с ночными гэпами и open ≠ close (тот же ряд, что в
    tests/test_crosscheck.py монорепы)."""
    idx = pd.bdate_range("2015-01-05", periods=8)
    return pd.DataFrame({
        "open": [100, 100, 100, 100, 104, 103, 103, 103],
        "high": [104, 104, 104, 104, 105, 104, 104, 104],
        "low": [99, 99, 99, 99, 99, 102, 102, 102],
        "close": [100, 100, 100, 103, 100, 103, 103, 103],
        "volume": 1000,
    }, index=idx)


GAP_PASSPORT = {
    "entry": {"op": "threshold_above", "operand": {"price": "close"}, "threshold": 102},
    "exit": {"op": "threshold_below", "operand": {"price": "close"}, "threshold": 102},
    "costs": {"commission_bp": 0, "slippage_bp": 200},
    "position": {"mode": "shares", "shares": 10},
}


def test_buyhold_on_gapped_row_with_sell_slippage():
    """Ряд с гэпами, проскальзывание 200 б.п.: «купить и держать» — 980
    бумаг по 102, выход по 100,94 → −1,0388 %; те же числа, что у
    векторной половины (test_sell_slippage_on_rule_exit_and_period_end_
    crosscheck). Выходы стратегии — по правилу и концом периода — тоже с
    проскальзыванием продажи."""
    result = run_task(_task(_gapped_row(), GAP_PASSPORT["entry"], GAP_PASSPORT["exit"],
                            costs=GAP_PASSPORT["costs"], position=GAP_PASSPORT["position"]))
    idx = _gapped_row().index
    assert [(t["entry_date"], t["exit_date"]) for t in result["trades"]] == [
        (idx[4].date().isoformat(), idx[5].date().isoformat()),
        (idx[6].date().isoformat(), idx[7].date().isoformat()),
    ]
    assert [(t["entry_price"], t["exit_price"]) for t in result["trades"]] == [
        (pytest.approx(106.08), pytest.approx(100.94)),
        (pytest.approx(105.06), pytest.approx(100.94)),
    ]
    assert result["metrics"]["buyhold_return"] == pytest.approx(-0.010388, abs=1e-6)
    assert [o["reason"] for o in result["orders"]] == [None, None, None, "period_end"]


def test_run_without_trades_has_no_estimate():
    """Ступень без сигнала входа: сделок нет — win rate и Sharpe равны None,
    «купить и держать» на гэпе — ручное +4,6831 %."""
    row = load("boundary_step_10")
    task = _task(row, entry={"op": "threshold_above", "operand": {"price": "close"},
                             "threshold": 106.0},
                 costs={"commission_bp": 10.0, "slippage_bp": 5.0})
    result = run_task(task)
    metrics = result["metrics"]
    assert metrics["trades_count"] == 0
    assert metrics["win_rate"] is None and metrics["sharpe"] is None
    assert (metrics["total_return"], metrics["exposure"], metrics["volatility"]) == (0.0, 0.0, 0.0)
    assert metrics["buyhold_return"] == pytest.approx(0.046831175, abs=1e-9)
