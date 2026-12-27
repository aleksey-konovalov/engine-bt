"""Плата за заём и приказ без средств (веха M11, правки по ревью
2026-12-27, зеркально test_m11_v2_path.py монорепы):

- Spec 7 — раннее закрытие (выход по сигналу на открытии или стопом внутри
  дня) обязано взять хвост платы за календарные дни с последней отметки:
  пятница → понедельник — три дня позиции, четверг → пятница — один;
  выход в день входа — ноль.
- Spec 6 — сигнал входа при неположительном капитале не строит
  отрицательный бюджет: отмена no_funds с фактическим знаковым остатком,
  прогон не падает.
"""

import pandas as pd
import pytest

from engine_bt.engine_bt import run_task
from tests.test_compiler_rules import _task

DAYS = pd.bdate_range("2015-01-05", periods=8)
"""Пн 5 … Ср 14 января; бар 3 — четверг 8-го, бар 4 — пятница 9-го,
бар 5 — понедельник 12-го: интервал бар 4 → бар 5 — три календарных дня
с открытой позицией."""

STOP = {"op": "stop", "percent": 5.0}
TEN_SHARES = {"mode": "shares", "shares": 10}
ENTRY_CLOSE = {"op": "threshold_above", "operand": {"price": "close"},
               "threshold": 100.5}
EXIT_NEVER = {"op": "threshold_above", "operand": {"price": "close"},
              "threshold": 10_000.0}
EXIT_NEXT_CLOSE = {"op": "threshold_above", "operand": {"price": "close"},
                   "threshold": 101.5}
"""Правило выхода для сигнала в следующий бар: у бара сигнала выхода
закрытие 102 — выше 101.5, у бара входа — 101, ниже порога: сигнал входа
не гасится приоритетом выхода вне позиции (конвенция 3, bt делает return
и без позиции)."""


def _row(bars: dict | None = None, entries=(3,)) -> pd.DataFrame:
    """8 плоских баров 100; `bars` — {номер: (open, close[, low[, high]])};
    бары `entries` получают сигнал входа (закрытие 101)."""
    flat = (100.0, 100.0, 100.0, 100.0)
    specs = {i: flat for i in range(8)}
    for i, spec in (bars or {}).items():
        open_, close, *rest = spec
        low = rest[0] if len(rest) >= 1 else min(open_, close)
        high = rest[1] if len(rest) >= 2 else max(open_, close)
        specs[i] = (open_, close, low, high)
    for i in entries:
        open_, close, low, high = specs[i]
        specs[i] = (open_, max(close, 101.0), low, max(high, 101.0))
    frame = pd.DataFrame(
        [specs[i] for i in range(8)],
        columns=["open", "close", "low", "high"],
        index=DAYS,
    )
    frame["volume"] = 1000.0
    return frame


def _run(row, entry=ENTRY_CLOSE, exit_=None, **overrides):
    return run_task(_task(row, entry, exit_ or EXIT_NEVER,
                          position=TEN_SHARES, **overrides))


def test_signal_exit_friday_to_monday_pays_three_days():
    """Spec 7: вход в пятницу (сигнал четверга), выход по сигналу в
    пятницу — исполнение в понедельник: плата за три дня позиции
    (закрытие пятницы — 1 день, хвост за выходные — 2), не за один."""
    row = _row({3: (100.0, 101.0), 4: (100.0, 102.0)})
    res = _run(row, exit_=EXIT_NEXT_CLOSE, side="short")
    trade = res["trades"][0]
    assert trade["entry_date"] == DAYS[4].date().isoformat()
    assert trade["exit_date"] == DAYS[5].date().isoformat()
    rate = 19.0 / 100.0 / 365.0
    # закрытие пятницы 102 (бар сигнала выхода) — 1 день; хвост до
    # понедельника — 2 дня по цене закрытия сделки (открытие 100)
    assert trade["borrow_fees"] == pytest.approx(
        trade["quantity"] * 102.0 * rate + trade["quantity"] * 100.0 * rate * 2,
    )


def test_thursday_to_friday_pays_one_day():
    """Spec 7, контроль: соседний выход четверг → пятница — один день;
    однократное начисление за первый день сохраняется (хвост нулевой)."""
    row = _row({2: (100.0, 101.0), 3: (100.0, 102.0)})
    res = _run(row, exit_=EXIT_NEXT_CLOSE, side="short")
    trade = res["trades"][0]
    assert trade["entry_date"] == DAYS[3].date().isoformat()
    assert trade["exit_date"] == DAYS[4].date().isoformat()
    rate = 19.0 / 100.0 / 365.0
    # один день по закрытию четверга 102 (бар сигнала выхода)
    assert trade["borrow_fees"] == pytest.approx(trade["quantity"] * 102.0 * rate)


def test_stop_exit_monday_pays_three_days():
    """Spec 7: стоп, коснувшийся в понедельник, — хвост за выходные
    по долгу на цене закрытия сделки (уровень стопа выше цены входа)."""
    row = _row({3: (100.0, 101.0), 5: (100.0, 100.0, 100.0, 106.0)})
    res = _run(row, exit_=STOP, side="short")
    trade = res["trades"][0]
    assert trade["entry_date"] == DAYS[4].date().isoformat()
    assert trade["exit_date"] == DAYS[5].date().isoformat()
    rate = 19.0 / 100.0 / 365.0
    level = trade["entry_price"] * 1.05
    assert trade["borrow_fees"] == pytest.approx(
        trade["quantity"] * 100.0 * rate + trade["quantity"] * level * rate * 2,
    )


def test_stop_on_entry_day_pays_nothing():
    """Spec 7: выход стопом в день входа — отметки не было, начисления
    нет."""
    row = _row({1: (100.0, 101.0), 2: (100.0, 96.0, 94.0, 106.0)})
    res = _run(row, exit_=STOP, side="short")
    trade = res["trades"][0]
    assert trade["entry_date"] == trade["exit_date"] == DAYS[2].date().isoformat()
    assert trade["borrow_fees"] == pytest.approx(0.0)


def test_no_funds_signal_is_cancelled_and_run_survives():
    """Spec 6: после убыточного стоп-выхода капитал отрицательный; сигнал
    входа не строит отрицательный бюджет — отмена no_funds со знаковым
    остатком, прогон и журнал живы."""
    gap = {i: (130.0, 130.0, 129.0, 131.0) for i in range(3, 8)}
    gap[1] = (100.0, 101.0)
    row = _row(gap)
    res = run_task(_task(
        row, ENTRY_CLOSE, STOP, position={"mode": "percent", "percent": 100.0},
        side="short", leverage=4.0, capital=1000.0,
    ))
    trades = res["trades"]
    assert trades and trades[0]["exit_date"] == DAYS[3].date().isoformat()
    assert res["equity_curve"][-1]["equity"] < 0, "предусловие: минус"
    no_funds = [o for o in res["orders"] if o.get("reason") == "no_funds"]
    assert len(no_funds) >= 1, "сигналы при минусе отменены, а не исполнены"
    for order in no_funds:
        assert order["status"] == "cancelled"
        assert order["exec_date"] is None and order["budget"] is None
        assert order["cash"] is not None and order["cash"] < 0
    assert not any(
        o["status"] == "executed" and o["signal_date"] in {
            DAYS[i].date().isoformat() for i in range(4, 8)
        } for o in res["orders"] if o["kind"] == "entry"
    )
