"""Стоп по касанию внутри дня (решение владельца 2026-12-14, веха M9,
этап 5): минимум свечи коснулся уровня «цена входа × (1 − percent/100)» —
выход в тот же день по уровню, а если открытие уже ниже уровня (гэп) — по
открытию. bt-механика: стоп проверяет брокер после исполнения приказов
открытия (`BudgetBroker._process_stop_touch`); библиотечный стоп-приказ не
годится — ему нужен уровень при подаче, а здесь уровень — процент от цены
входа, известной только на открытии. Ожидания посчитаны вручную и зеркальны
векторной половине (test_engine_vector.py монорепо); равенство половин на
тех же кейсах проверяет tests/test_crosscheck.py монорепо.

Сигнал входа в DSL — правило, а не ручная матрица: здесь «закрытие выше
100,5» на плоском ряде 100 даёт только бар с закрытием 101 (первый бар
ряда сигнала не даёт — bt начинает со второго); вход — открытие следующего
бара, 100. Стоп 5 % → уровень 95.
"""

import pandas as pd
import pytest

from engine_bt.engine_bt import run_task
from tests.test_compiler_rules import _task

DAYS = pd.bdate_range("2015-01-05", periods=8)
STOP = {"op": "stop", "percent": 5.0}
TEN_SHARES = {"mode": "shares", "shares": 10}
FLAT = (100.0, 100.0, 100.0, 100.0)
ENTRY_CLOSE = {"op": "threshold_above", "operand": {"price": "close"},
               "threshold": 100.5}
# правило по максимуму свечи: бар, поднявшийся до 101 и упавший до 94,
# сигнализирует и после падения — нужно для приоритета выхода
ENTRY_HIGH = {"op": "threshold_above", "operand": {"price": "high"},
              "threshold": 100.5}


def _bar(spec) -> tuple:
    """(open, close), (open, close, low) или (open, close, low, high) →
    полная четвёрка; без явного экстремума свеча кончается на открытии и
    закрытии."""
    open_, close, *rest = spec
    low = rest[0] if len(rest) >= 1 else min(open_, close)
    high = rest[1] if len(rest) >= 2 else max(open_, close)
    return (open_, close, low, high)


def _row(bars: dict | None = None, entries=(1,), *, drop=None,
         entry=ENTRY_CLOSE) -> pd.DataFrame:
    """8 плоских баров 100; `bars` — {номер бара: (open, close[, low[, high]])};
    бары `entries` получают сигнал входа (правило `entry` на них истинно);
    `drop` — номер бара без свечи."""
    bars = {i: _bar(spec) for i, spec in (bars or {}).items()}
    for i in entries:
        open_, close, low, high = bars.get(i, FLAT)
        if entry is ENTRY_CLOSE:
            close, high = max(close, 101.0), max(high, 101.0)
        else:
            high = max(high, 101.0)
        bars[i] = (open_, close, low, high)
    kept = [i for i in range(8) if i != drop]
    frame = pd.DataFrame(
        [bars.get(i, FLAT) for i in kept],
        columns=["open", "close", "low", "high"],
        index=pd.DatetimeIndex([DAYS[i] for i in kept]),
    )
    frame["volume"] = 1000.0
    return frame


def _run(row, entry=ENTRY_CLOSE, exit_=STOP, **overrides):
    return run_task(_task(row, entry, exit_, position=TEN_SHARES, **overrides))


def test_stop_day_without_touch():
    """Минимум 95,01 выше уровня — стоп не срабатывает; закрытие — концом
    периода, сигналов выхода нет."""
    res = _run(_row({3: (100.0, 96.0, 95.01)}))
    assert not any(bar["exit_signal"] for bar in res["bar_signals"])
    assert res["trades"][0]["exit_date"] == DAYS[-1].date().isoformat()
    assert res["orders"][-1]["reason"] == "period_end"


def test_stop_touch_exactly_at_level_fires_same_day():
    """Касание ровно в уровень (минимум 95): срабатывает — сравнение
    нестрогое; выход в тот же день по уровню, капитал дня — без позиции."""
    res = _run(_row({3: (100.0, 96.0, 95.0)}))
    trade = res["trades"][0]
    day = DAYS[3].date().isoformat()
    assert res["bar_signals"][3]["exit_signal"] is True
    assert res["bar_signals"][3]["position"] == 0
    assert trade["exit_date"] == day
    assert trade["exit_price"] == pytest.approx(95.0)
    assert trade["pnl"] == pytest.approx(-50.0)
    assert res["equity_curve"][3]["equity"] == pytest.approx(99_950.0)
    # журнал: причина stop_touch, день решения = день исполнения
    assert res["orders"][-1] == {
        "kind": "exit", "side": "sell", "signal_date": day,
        "exec_date": day, "status": "executed", "quantity": 10,
        "price": pytest.approx(95.0), "reason": "stop_touch",
        "exit_on_ex_date": False,
        "planned_quantity": None, "ref_close": None, "open_price": None,
        "budget": None, "cost": None, "cash": None,
    }


@pytest.mark.parametrize("low", [94.99, 90.0])
def test_stop_penetration_fills_at_level_not_at_extreme(low):
    """Прокол уровня с возвратом: выход по уровню — не по минимуму и не по
    закрытию."""
    res = _run(_row({3: (100.0, 96.0, low)}))
    trade = res["trades"][0]
    assert trade["exit_date"] == DAYS[3].date().isoformat()
    assert trade["exit_price"] == pytest.approx(95.0)
    assert trade["pnl"] == pytest.approx(-50.0)


@pytest.mark.parametrize("high", [94.0, 95.0])
def test_stop_gap_open_fills_at_open(high):
    """Открытие ниже уровня (гэп через стоп): выход по открытию — хуже
    уровня; максимум свечи, коснувшийся уровня снизу, цену не улучшает."""
    res = _run(_row({3: (92.0, 94.0, 90.0, high)}))
    trade = res["trades"][0]
    assert trade["exit_date"] == DAYS[3].date().isoformat()
    assert trade["exit_price"] == pytest.approx(92.0)
    assert trade["pnl"] == pytest.approx(-80.0)
    assert res["equity_curve"][-1]["equity"] == pytest.approx(99_920.0)


def test_stop_on_entry_day():
    """Стоп в день входа: робот ставит стоп сразу после покупки на открытии
    — минимум дня коснулся уровня, вход и выход в один день."""
    res = _run(_row({2: (100.0, 97.0, 94.0)}))
    trade = res["trades"][0]
    assert trade["entry_date"] == trade["exit_date"] == DAYS[2].date().isoformat()
    assert trade["entry_price"] == 100.0 and trade["exit_price"] == 95.0
    assert res["bar_signals"][2]["exit_signal"] is True
    assert res["bar_signals"][2]["position"] == 0
    assert res["metrics"]["exposure"] == pytest.approx(0.0)


def test_stop_without_position():
    """Сигналов входа нет — стопу нечего проверять: сделок и сигналов
    выхода нет."""
    res = _run(_row(entries=()))
    assert res["trades"] == []
    assert not any(bar["exit_signal"] for bar in res["bar_signals"])


def test_stop_after_reentry_level_comes_from_new_trade():
    """После повторного входа уровень считается от новой сделки: второй
    вход по 80 → уровень 76; день с минимумом 78 стоп не задевает, минимум
    75,5 — задевает, выход по уровню 76."""
    res = _run(_row({3: (100.0, 96.0, 94.5), 6: (80.0, 78.0),
                     7: (77.0, 76.0, 75.5)}, entries=(1, 5)))
    assert len(res["trades"]) == 2
    assert res["trades"][0]["exit_date"] == DAYS[3].date().isoformat()
    assert res["trades"][0]["exit_price"] == 95.0
    second = res["trades"][1]
    assert second["entry_date"] == DAYS[6].date().isoformat()
    assert second["entry_price"] == 80.0
    assert res["bar_signals"][6]["exit_signal"] is False
    assert second["exit_date"] == DAYS[7].date().isoformat()
    assert second["exit_price"] == pytest.approx(76.0)


def test_stop_level_from_slipped_entry_and_sell_slippage():
    """Уровень — от фактической цены входа с проскальзыванием: вход 100 ×
    1,02 = 102 → уровень 96,9 (минимум 96 его касается, сырой уровень 95 —
    нет); продажа дешевле на ту же долю: 96,9 × 0,98 = 94,962."""
    slipped = {"commission_bp": 0.0, "slippage_bp": 200.0}
    res = _run(_row({3: (100.0, 97.0, 96.0)}), costs=slipped)
    trade = res["trades"][0]
    assert trade["entry_price"] == pytest.approx(102.0)
    assert trade["exit_date"] == DAYS[3].date().isoformat()
    assert trade["exit_price"] == pytest.approx(96.9 * 0.98)
    assert trade["pnl"] == pytest.approx((96.9 * 0.98 - 102.0) * 10)
    assert res["orders"][-1]["price"] == pytest.approx(96.9 * 0.98)
    # контроль: минимум 97 уровня 96,9 не касается — стоп молчит
    quiet = _run(_row({3: (100.0, 97.0, 97.0)}), costs=slipped)
    assert not any(bar["exit_signal"] for bar in quiet["bar_signals"])


def test_stop_commission_on_both_legs():
    """Комиссия выхода по стопу — от суммы исполнения: 10 × 95 × 1 % = 9,5
    плюс входная 10 × 100 × 1 % = 10."""
    res = _run(_row({3: (100.0, 96.0, 94.0)}),
               costs={"commission_bp": 100.0, "slippage_bp": 0.0})
    trade = res["trades"][0]
    assert trade["commission"] == pytest.approx(19.5)
    assert trade["pnl"] == pytest.approx(-50.0 - 19.5)


def test_stop_exit_priority():
    """Приоритет выхода (конвенция 3): в день срабатывания стопа сигнал
    входа на закрытии этого дня сгорает — одна сделка (правило входа — по
    максимуму свечи: бар 3 поднялся до 101 и упал до 94)."""
    res = run_task(_task(
        _row({3: (100.0, 94.0, 94.0, 101.0)}, entries=(1, 3), entry=ENTRY_HIGH),
        ENTRY_HIGH, STOP, position=TEN_SHARES,
    ))
    assert res["bar_signals"][3]["entry_signal"] is True
    assert res["bar_signals"][3]["exit_signal"] is True
    assert len(res["trades"]) == 1
    assert res["trades"][0]["exit_date"] == DAYS[3].date().isoformat()
    assert all(bar["position"] == 0 for bar in res["bar_signals"][3:])


def test_stop_missing_bar_day_has_no_touch():
    """День без свечи: цены нет — касание не проверяется, сигнала выхода
    нет; гэп на первом дне с ценой исполняет стоп по открытию."""
    row = _row({3: (100.0, 96.0, 96.0), 5: (90.0, 90.0)}, drop=4)
    task = _task(row, ENTRY_CLOSE, STOP, position=TEN_SHARES)
    calendar = DAYS.strftime("%Y-%m-%d").tolist()
    task["calendar"] = calendar
    task["key_rate"] = [{"date": day, "annual_rate_pct": 16.0}
                        for day in calendar]
    res = run_task(task)
    assert res["bar_signals"][3]["exit_signal"] is False
    assert res["bar_signals"][4]["exit_signal"] is False
    assert res["bar_signals"][4]["position"] == 10
    assert res["equity_curve"][4]["equity"] == pytest.approx(99_960.0)  # отметка 96
    trade = res["trades"][0]
    assert trade["exit_date"] == DAYS[5].date().isoformat()
    assert trade["exit_price"] == 90.0


def test_stop_on_last_bar_fills_at_level():
    """Стоп в последний бар: выход по уровню в этот же день, а не закрытием
    конца периода (94); записи «конец периода» нет."""
    res = _run(_row({7: (100.0, 94.0, 94.0)}))
    assert res["bar_signals"][-1]["exit_signal"] is True
    assert res["bar_signals"][-1]["position"] == 0
    trade = res["trades"][0]
    assert trade["exit_date"] == DAYS[-1].date().isoformat()
    assert trade["exit_price"] == 95.0
    assert res["orders"][-1]["reason"] == "stop_touch"
    assert len(res["trades"]) == 1
    assert res["equity_curve"][-1]["equity"] == pytest.approx(99_950.0)


def test_stop_smaller_than_slippage_stops_out_on_entry_day():
    """Вырожденный паспорт: стоп 0,1 % меньше проскальзывания 5 % — уровень
    (105 × 0,999 = 104,895) выше рынка, сделка закрывается в день входа по
    открытой 100 × 0,95 = 95. Правило то же: min(уровень, открытие)."""
    res = _run(_row(), exit_={"op": "stop", "percent": 0.1},
               costs={"commission_bp": 0.0, "slippage_bp": 500.0})
    trade = res["trades"][0]
    assert trade["entry_date"] == trade["exit_date"] == DAYS[2].date().isoformat()
    assert trade["exit_price"] == pytest.approx(95.0)
