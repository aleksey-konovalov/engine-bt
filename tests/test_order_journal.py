"""Журнал приказов (решение владельца 2026-12-14, веха M9): каждый приказ
стратегии — с исходом; неисполненный виден с причиной и числами, сигнал не
сгорает молча. Ожидания посчитаны вручную и зеркальны векторной половине
(test_engine_vector.py монорепо); равенство журналов двух половин на
эталонных рядах проверяет gate."""

import pandas as pd
import pytest

from engine_bt.engine_bt import run_task
from tests.test_compiler_rules import _gap_up_row, _task, load


def test_journal_entry_exit_and_period_end_on_reference_row():
    """sma_cross_300: 7 сделок — 7 исполненных входов и 7 выходов, у
    последнего причина «конец периода»; даты и размеры журнала совпадают
    со сделками."""
    row = load("sma_cross_300")
    task = _task(row, entry={"op": "cross_above",
                             "left": {"sma": 20}, "right": {"sma": 50}},
                 exit_={"op": "cross_below",
                        "left": {"sma": 20}, "right": {"sma": 50}})
    result = run_task(task)
    orders, trades = result["orders"], result["trades"]
    entries = [o for o in orders if o["kind"] == "entry"]
    exits = [o for o in orders if o["kind"] == "exit"]
    assert len(orders) == 14 and all(o["status"] == "executed" for o in orders)
    assert [(o["exec_date"], o["quantity"], o["price"])
            for o in entries] == [
        (t["entry_date"], t["quantity"], t["entry_price"]) for t in trades]
    assert [o["exec_date"] for o in exits] == [t["exit_date"] for t in trades]
    assert exits[-1]["reason"] == "period_end"
    assert all(o["reason"] is None for o in exits[:-1])
    # цена записи выхода — цена исполнения (издержки ряда нулевые: сырое
    # открытие или закрытие конца периода)
    assert [o["price"] for o in exits] == [t["exit_price"] for t in trades]
    # сигнал входа на день раньше исполнения
    first = entries[0]
    assert first["signal_date"] == "2015-03-18"
    assert first["exec_date"] == "2015-03-19"
    assert first["side"] == "buy" and exits[0]["side"] == "sell"
    # у выхода нет полей входа
    assert exits[0]["budget"] is None and exits[0]["ref_close"] is None


def test_budget_below_lot_is_cancelled_with_numbers():
    """Процентный режим, бюджета нет на лот: капитал 1000, percent 5 →
    бюджет 50, бумага стоит 100 — приказ отменён, в журнале стоимость лота,
    бюджет и капитал."""
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 position={"mode": "percent", "percent": 5.0})
    task["passport"]["capital"] = 1000.0
    result = run_task(task)
    assert result["trades"] == []
    first = result["orders"][0]
    assert first["status"] == "cancelled"
    assert first["reason"] == "budget_below_lot"
    assert first["signal_date"] == "2015-01-06"
    assert first["exec_date"] == "2015-01-07"
    assert first["quantity"] == 0 and first["price"] is None
    assert first["budget"] == pytest.approx(50.0)   # 1000 × 5 / 100
    assert first["cost"] == pytest.approx(100.0)    # лот 1 × 100
    assert first["cash"] == pytest.approx(1000.0)
    assert first["open_price"] == pytest.approx(100.0)
    assert first["planned_quantity"] == 0           # и по закрытию лота нет


def test_shares_below_lot_is_cancelled_before_placement():
    """Штучный режим меньше лота: 5 бумаг при лоте 10 — приказа нет,
    отмена записана в день сигнала (до открытия дело не дошло)."""
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 position={"mode": "shares", "shares": 5}, lot_size=10)
    result = run_task(task)
    assert result["trades"] == []
    assert len(result["orders"]) == 9   # сигнал на каждом баре со второго
    first = result["orders"][0]
    assert first["status"] == "cancelled"
    assert first["reason"] == "size_below_lot"
    assert first["signal_date"] == "2015-01-06" and first["exec_date"] is None
    assert first["open_price"] is None and first["cost"] is None
    assert first["planned_quantity"] == 5 and first["budget"] is None


def test_last_day_entry_is_expired():
    """Сигнал входа в последний день: приказа к исполнению нет — запись
    «не исполнен» без даты исполнения; расчётный размер виден."""
    idx = pd.bdate_range("2015-01-05", periods=6)
    close = [100.0] * 5 + [105.0]
    row = pd.DataFrame({"open": close, "high": close, "low": close,
                        "close": close, "volume": 1000.0}, index=idx)
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 104.0})
    result = run_task(task)
    assert result["trades"] == []
    assert result["bar_signals"][-1]["entry_signal"] is True
    assert result["orders"] == [{
        "kind": "entry", "side": "buy",
        "signal_date": idx[-1].date().isoformat(), "exec_date": None,
        "status": "expired", "quantity": 0, "price": None, "reason": None,
        "planned_quantity": 952, "ref_close": 105.0, "open_price": None,
        "budget": 100_000.0, "cost": None, "cash": 100_000.0,
        "exit_on_ex_date": False,
    }]


def test_journal_exit_signal_date_is_the_signal_bar():
    """Выход по правилу: день решения — бар сигнала, исполнение — открытие
    следующего бара (издержки нулевые — сырая цена)."""
    row = _gap_up_row()
    # выход по порогу: close 90 < 95 впервые на баре 4 — исполнение bar 5
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 104.0},
                 exit_={"op": "threshold_below",
                        "operand": {"price": "close"}, "threshold": 95.0})
    result = run_task(task)
    exit_order = next(o for o in result["orders"] if o["kind"] == "exit")
    assert exit_order["signal_date"] == "2015-01-09"
    assert exit_order["exec_date"] == "2015-01-12"
    assert exit_order["price"] == pytest.approx(90.0)
    assert exit_order["quantity"] == 400 and exit_order["reason"] is None


def test_journal_is_deterministic():
    """Ст. VI: повтор той же задачи — тот же журнал."""
    row = load("sma_cross_300")
    task = _task(row, entry={"op": "cross_above",
                             "left": {"sma": 20}, "right": {"sma": 50}},
                 exit_={"op": "cross_below",
                        "left": {"sma": 20}, "right": {"sma": 50}})
    assert run_task(task)["orders"] == run_task(task)["orders"]


@pytest.mark.parametrize("name", ["commission_lot_10", "uptrend_20"])
def test_journal_entry_orders_follow_flat_entry_signals(name):
    """Порог ниже цены даёт сигнал входа на каждом баре, но приказ
    подаётся только вне позиции: после первого входа сигналы приказа не
    создают — в журнале одна запись входа, и она исполнена."""
    row = load(name)
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0})
    result = run_task(task)
    entries = [o for o in result["orders"] if o["kind"] == "entry"]
    assert [o["signal_date"] for o in entries] == [row.index[1].date().isoformat()]
    assert entries[0]["status"] == "executed"
    assert all(b["entry_signal"] for b in result["bar_signals"][1:])


def test_order_cost_uses_execution_price_commission():
    """Дефект ревью вехи M9 монорепы (§2.6): размер, резерв и журнал брали
    комиссию от сырой цены, а фактическое списание — от цены исполнения:
    приказ 10 бумаг по 101 ₽ проходил проверку при капитале 1020 ₽
    (журнал: 1020), а стоил 1020,10 — капитал уходил в минус. Одна формула:
    floor(1020 / (100 × 1,01 × 1,01)) = 9 бумаг, стоимость в журнале равна
    фактическим деньгам приказа."""
    row = pd.DataFrame(
        [(100.0, 101.0, 99.0, 100.0, 10_000.0)] * 10,
        columns=["open", "high", "low", "close", "volume"],
        index=pd.bdate_range("2015-01-05", periods=10),
    )
    task = _task(
        row,
        entry={"op": "threshold_above", "operand": {"price": "close"},
               "threshold": 50.0},
        costs={"commission_bp": 100.0, "slippage_bp": 100.0},
    )
    task["passport"]["capital"] = 1020.0
    result = run_task(task)
    (trade,) = result["trades"]
    assert trade["entry_date"] == "2015-01-07"  # сигнал b1 закрытия → вход b2
    assert trade["quantity"] == 9
    assert trade["entry_price"] == pytest.approx(101.0)
    entry_order = result["orders"][0]
    assert entry_order["status"] == "executed"
    # журнал и фактические деньги приказа — до копейки
    assert entry_order["cost"] == pytest.approx(9 * 101.0 * 1.01)
    assert entry_order["cost"] <= 1020.0
