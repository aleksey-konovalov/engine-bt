"""Тесты компилятора DSL → Strategy (stage-3.3): каждый оператор DSL v1
компилируется и исполняется; неизвестное правило — явный отказ; конвенции
исполнения (next open, издержки, прогрев, границы) зеркальны векторной
половине (те же ожидания, что в tests monorepo)."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from engine_bt.engine_bt import run_task
from engine_bt.models import TaskRejected

SYNTHETIC = Path(__file__).resolve().parent / "synthetic"

BASE_PASSPORT = {
    "schema_version": "1",
    "instrument": "SBER",
    "timeframe": "1d",
    "period": {"from": "2015-01-01", "to": "2016-12-31"},
    "capital": 100_000.0,
    "position": {"mode": "percent", "percent": 100.0},
    "costs": {"commission_bp": 0.0, "slippage_bp": 0.0},
    "lot_size": 1,
}


def _task(row: pd.DataFrame, entry: dict, exit_: dict | None = None,
          **overrides) -> dict:
    passport = dict(BASE_PASSPORT)
    passport["entry"] = entry
    if exit_:
        passport["exit"] = exit_
    passport.update(overrides)
    actions = passport.get("corporate_actions") or {}
    dividends = (
        {} if actions.get("dividends", "cash") == "off"
        else {"dividends": {"tax_rate": 0.13, "events": []}}
    )
    return {
        "schema_version": "task-v1",
        "user_id": "tester",
        "passport": passport,
        "candles": {
            "dates": row.index.strftime("%Y-%m-%d").tolist(),
            "open": row["open"].tolist(), "high": row["high"].tolist(),
            "low": row["low"].tolist(), "close": row["close"].tolist(),
            "volume": row["volume"].tolist(),
        },
        # ряд ключевой ставки ЦБ — обязателен (веха M9, этап 6): Sharpe
        # без безрисковой ставки не считается; тестам — константа
        "key_rate": [
            {"date": day, "annual_rate_pct": 16.0}
            for day in row.index.strftime("%Y-%m-%d").tolist()
        ],
        # блок дивидендов обязателен при режиме cash паспорта (умолчание
        # DSL, веха M9 монорепы, этап 8): тесты прочей механики идут без
        # событий; паспорт с dividends: off блока не несёт
        **dividends,
    }


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(SYNTHETIC / f"{name}.csv", index_col="date",
                       parse_dates=True)


# --- каждый оператор компилируется (stage-3.3) -------------------------------

@pytest.mark.parametrize("operand", [
    {"sma": 5}, {"ema": 5}, {"rsi": 14}, {"momentum": 5},
    {"channel": {"window": 5, "band": "upper"}},
    {"price": "close"}, {"const": 100.0},
])
def test_every_operand_compiles_and_runs(operand):
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": operand, "threshold": 1e9})
    result = run_task(task)   # порог недостижим — сделок нет, но прогон ок
    assert result["metrics"]["trades_count"] == 0


def test_unknown_rule_is_explicit_rejection():
    # неизвестный op отвергается раньше компилятора — пиннутой схемой
    # (Literal), добраться до компилятора можно только с валидным op
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "cross_inside",
                             "left": {"sma": 2}, "right": {"sma": 3}})
    with pytest.raises((TaskRejected,), match="валидацию"):
        run_task(task)


def test_unknown_indicator_is_explicit_rejection():
    # неизвестный индикатор отвергается схемой (один ключ из белого списка)
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"ichimoku": 9}, "threshold": 50.0})
    with pytest.raises(TaskRejected, match="валидацию"):
        run_task(task)


def test_channel_upper_compiles_and_executes():
    # канал Дончиана: прорыв верхней полосы за 3 бара — валидный оператор
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "cross_above",
                             "left": {"price": "close"},
                             "right": {"channel": {"window": 3,
                                                   "band": "lower"}}})
    result = run_task(task)   # flat-ряд: close == lower полоса, входа нет
    assert result["metrics"]["trades_count"] == 0


def test_stop_in_entry_rejected():
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "stop", "percent": 5.0})
    with pytest.raises(TaskRejected, match="стоп в правиле входа"):
        run_task(task)


# --- конвенции исполнения (зеркало этапа 2.4) --------------------------------

def test_entry_executes_next_open_threshold():
    # порог строго ниже цены: сигнал каждый день со второго бара;
    # вход по открытию ТРЕТЬЕГО бара (сигнал второго бара исполняется
    # на открытии третьего)
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0})
    result = run_task(task)
    assert result["trades"][0]["entry_date"] == "2015-01-07"
    assert result["trades"][0]["entry_price"] == pytest.approx(100.0)


def test_threshold_strict_inequality_on_boundary():
    # порог ровно по цене: закрытие == порог не даёт сигнала (строгое >)
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 100.0})
    result = run_task(task)
    assert result["trades"] == []
    task["passport"]["entry"]["threshold"] = 99.999
    result2 = run_task(task)
    assert len(result2["trades"]) == 1


def test_first_bar_signal_is_not_generated():
    # сигнал закрытия первого бара не генерируется (bt стартует со второго);
    # порог, выполняющийся на каждом баре, даёт вход только с третьего
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 1.0})
    result = run_task(task)
    assert result["bar_signals"][0]["entry_signal"] is False
    assert result["trades"][0]["entry_date"] == "2015-01-07"


def test_last_bar_signal_not_executed():
    # сигнал последнего бара записан, но следующего открытия нет — нового
    # входа он не даёт; открытая на конец периода позиция закрывается
    # по последнему закрытию (правило 6), остаток последнего бара — 0
    # (ревью M2, п. 3.2). percent 90 сохранён как параметр ряда; запас
    # против отмены при гэпе больше не нужен — размер считается по
    # открытию исполнения (редакция 2026-12-14)
    row = load("uptrend_20")
    last_close = float(row["close"].iloc[-2])
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"},
                             "threshold": last_close - 1.0},
                 position={"mode": "percent", "percent": 90.0})
    result = run_task(task)
    # сигнал бара 19 записан, но исполнения нет: сделка одна, её выход —
    # принудительное закрытие конца периода, не открытие несуществующего
    # следующего бара
    assert result["bar_signals"][-1]["entry_signal"] is True
    assert result["metrics"]["trades_count"] == 1
    assert result["trades"][0]["exit_date"] == \
        row.index[-1].date().isoformat()
    assert result["trades"][0]["exit_price"] == pytest.approx(
        float(row["close"].iloc[-1])
    )
    assert result["bar_signals"][-1]["position"] == 0


def test_stop_rule_exits_on_touch_day():
    # стоп 5% на падающем ряде (195, 190, … шаг 5): цикл «вход по порогу
    # 1.0 (всегда истин) -> касание уровня -> выход в тот же день -> вход».
    # Бары ряда плоские (открытие = закрытию = минимуму), поэтому день
    # касания всегда открывается уже ниже уровня — выход по открытию, хуже
    # уровня (выход ровно по уровню показывают test_stop_touch.py на барах с
    # явными минимумами). Первый вход — открытие бара 2 (185), уровень
    # 175,75: бар 3 (180) не касается, бар 4 открывается ниже уровня (175).
    # Сигнал входа бара касания сгорает (приоритет выхода), следующий вход —
    # бар 6 (165), его уровень 156,75 задевает бар 8 (155). Последняя
    # сделка уровня не касается (минимум 100 выше 99,75) и закрывается
    # концом периода по последнему закрытию
    row = load("uptrend_20").iloc[::-1].reset_index(drop=True)
    row.index = pd.bdate_range("2015-01-05", periods=len(row))
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 1.0},
                 exit_={"op": "stop", "percent": 5.0})
    result = run_task(task)
    trades = result["trades"]
    first = trades[0]
    assert first["entry_date"] == row.index[2].date().isoformat()
    assert first["entry_price"] == pytest.approx(185.0)
    assert first["exit_date"] == row.index[4].date().isoformat()
    assert first["exit_price"] == pytest.approx(175.0)  # < уровня 175,75
    assert trades[1]["entry_date"] == row.index[6].date().isoformat()
    assert trades[1]["exit_date"] == row.index[8].date().isoformat()
    for t in trades[:-1]:
        assert t["exit_date"] > t["entry_date"]
        assert t["exit_price"] < t["entry_price"] * 0.95
        assert t["exit_price"] == row["low"].loc[pd.Timestamp(t["exit_date"])]
    stops = [o for o in result["orders"] if o["reason"] == "stop_touch"]
    assert len(stops) == len(trades) - 1
    assert all(o["signal_date"] == o["exec_date"] for o in stops)
    last_date = row.index[-1].strftime("%Y-%m-%d")
    tail = trades[-1]
    assert tail["exit_date"] == last_date  # закрытие конца периода


def test_commission_and_slippage_bt_semantics():
    # симметричные издержки (веха M9, этап 5): spread ухудшает вход И выход
    # на одну долю, комиссия каждой ноги — от суммы её исполнения.
    # flat 100: вход по 100 × 1,005 = 100,5, закрытие конца периода —
    # по 100 × 0,995 = 99,5
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 costs={"commission_bp": 100.0, "slippage_bp": 50.0})
    result = run_task(task)
    trade = result["trades"][0]
    assert trade["entry_price"] == pytest.approx(100.5)  # 100*(1+0.005)
    assert trade["exit_price"] == pytest.approx(99.5)    # 100*(1-0.005)
    qty = trade["quantity"]
    # вход: 985*100.5*0.01 = 989.925; выход: 985*99.5*0.01 = 980.075
    assert trade["commission"] == pytest.approx(qty * 100.5 * 0.01
                                                + qty * 99.5 * 0.01)


def test_percent_sizing_from_execution_open():
    # размер от ОТКРЫТИЯ бара исполнения (конвенция 5, редакция
    # 2026-12-14): на flat-ряде close == open следующего бара, поэтому
    # значение то же — отличие показывает uptrend-тест ниже
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 costs={"commission_bp": 100.0, "slippage_bp": 50.0})
    result = run_task(task)
    # close сигнала = 100: eff = 100*1.015 = 101.5 -> floor(100000/101.5) = 985
    assert result["trades"][0]["quantity"] == 985


def test_size_reference_is_execution_open_not_signal_close():
    # референс — open бара исполнения, не close бара сигнала (решение
    # владельца 2026-12-14, веха M9): uptrend 100+5i, сигнал бара 1 (close
    # 105), исполнение по open бара 2 (110); издержки 100/50 б.п., percent
    # 90: eff = 110*1.015 = 111.65 -> floor(90000/111.65) = 806
    # (расчёт от close сигнала давал floor(90000/106.575) = 844)
    row = load("uptrend_20")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 104.0},
                 position={"mode": "percent", "percent": 90.0},
                 costs={"commission_bp": 100.0, "slippage_bp": 50.0})
    result = run_task(task)
    assert result["trades"][0]["entry_price"] == pytest.approx(110.55)  # slip
    assert result["trades"][0]["quantity"] == 806


def test_evenly_divisible_budget_full_size():
    # идеально делящийся бюджет: eps-срез снят обеими половинами —
    # floor(100000/100) = 1000 ровно (раньше терялась 1 бумага)
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0})
    result = run_task(task)
    assert result["trades"][0]["quantity"] == 1000


def test_lot_multiplicity_in_percent_mode():
    # лот 3 в percent-режиме: floor(10000/100) = 100 -> floor к лотам = 99
    # (лот паспорта применяется bt-половиной, как и векторной)
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0})
    task["passport"]["capital"] = 10_000.0
    task["passport"]["lot_size"] = 3
    result = run_task(task)
    assert result["trades"][0]["quantity"] == 99


def _gap_up_row() -> pd.DataFrame:
    """6 баров с гэпом вверх на баре исполнения: сигнал только на баре 3
    (close 105 > порог 104), исполнение — по open бара 4 (250, гэп вверх
    с 105). Сигнал после гэпа нет (close 90 < порога)."""
    dates = pd.bdate_range("2015-01-05", periods=6)
    opens = [100.0, 100.0, 100.0, 105.0, 250.0, 90.0]
    closes = [100.0, 100.0, 100.0, 105.0, 90.0, 90.0]
    return pd.DataFrame(
        {
            "open": opens,
            "high": [max(o, c) + 0.5 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 0.5 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0] * 6,
        },
        index=dates,
    )


def test_gap_up_buys_max_lots_at_open():
    """Гэп вверх между close сигнала и ценой исполнения (решение владельца
    2026-12-14, веха M9): бюджет 100 000 покупает по открытию 250 максимум
    лотов — floor(100000/250) = 400 бумаг; прежняя редакция считала 952
    бумаг от close 105, и брокер отменял приказ целиком — вход терялся.
    Выхода по правилу нет — закрытие конца периода по последнему закрытию
    90: pnl = (90 − 250) × 400 = −64 000."""
    task = _task(_gap_up_row(), entry={"op": "threshold_above",
                                       "operand": {"price": "close"},
                                       "threshold": 104.0})
    result = run_task(task)
    trade = result["trades"][0]
    assert trade["entry_date"] == "2015-01-09"
    assert trade["entry_price"] == pytest.approx(250.0)
    assert trade["quantity"] == 400
    assert trade["pnl"] == pytest.approx(-64_000.0)
    assert result["bar_signals"][3]["entry_signal"] is True
    assert result["bar_signals"][4]["position"] == 400
    # журнал: приказ исполнен с размером по открытию; расчёт по закрытию
    # сигнала (952) виден рядом — разница объяснима, а не потеряна
    assert result["orders"][0] == {
        "kind": "entry", "side": "buy",
        "signal_date": "2015-01-08", "exec_date": "2015-01-09",
        "status": "executed", "quantity": 400, "price": 250.0,
        "reason": None, "planned_quantity": 952, "ref_close": 105.0,
        "open_price": 250.0, "budget": 100_000.0, "cost": 100_000.0,
        "cash": 100_000.0, "exit_on_ex_date": False,
    }
    assert result["orders"][1]["reason"] == "period_end"


def test_gap_up_cancels_entry_shares_mode():
    """Штучный режим: размер задан паспортом, гэп вверх делает приказ
    неисполнимым — shares 960 при капитале 100 000, исполнение по open 250
    (240 000 > 100 000). Приказ отменён, и это видно в журнале с числами."""
    task = _task(_gap_up_row(), entry={"op": "threshold_above",
                                       "operand": {"price": "close"},
                                       "threshold": 104.0},
                 position={"mode": "shares", "shares": 960})
    result = run_task(task)
    assert result["trades"] == []
    assert all(point["equity"] == pytest.approx(100_000.0)
               for point in result["equity_curve"])
    assert result["orders"] == [{
        "kind": "entry", "side": "buy",
        "signal_date": "2015-01-08", "exec_date": "2015-01-09",
        "status": "cancelled", "quantity": 0, "price": None,
        "reason": "insufficient_funds", "planned_quantity": 960,
        "ref_close": 105.0, "open_price": 250.0, "budget": None,
        "cost": 240_000.0, "cash": 100_000.0, "exit_on_ex_date": False,
    }]


def test_shares_sizing_floors_to_lots():
    # фиксированный размер 105 бумаг, лот 10 -> 100 (floor к лотам)
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 position={"mode": "shares", "shares": 105}, lot_size=10)
    result = run_task(task)
    assert result["trades"][0]["quantity"] == 100


def _freed_capital_row() -> pd.DataFrame:
    """12 баров, open ≠ close: вход close > 104, выход close < 96 — три
    сделки подряд, между входами убыток и прибыль (тот же ряд, что в
    tests/verify_goldens.py монорепы)."""
    bars = [
        (100.0, 101.0, 99.0, 100.0),
        (100.0, 106.0, 99.0, 105.0),   # сигнал входа
        (110.0, 111.0, 95.0, 95.0),    # вход по 110 → убыток; сигнал выхода
        (90.0, 92.0, 89.0, 91.0),      # выход по 90
        (91.0, 93.0, 90.0, 92.0),
        (92.0, 106.0, 91.0, 105.0),    # сигнал входа
        (80.0, 81.0, 70.0, 71.0),      # вход по 80 → прибыль; сигнал выхода
        (120.0, 121.0, 119.0, 120.0),  # выход по 120; снова сигнал входа
        (100.0, 101.0, 99.0, 100.0),   # вход по 100 — на освободившийся капитал
        (101.0, 102.0, 100.0, 101.0),
        (103.0, 104.0, 102.0, 103.0),
        (104.0, 105.0, 103.0, 104.0),  # конец периода
    ]
    columns = list(zip(*bars, strict=True))
    return pd.DataFrame(
        {"open": columns[0], "high": columns[1], "low": columns[2],
         "close": columns[3], "volume": 1000.0},
        index=pd.bdate_range("2015-01-05", periods=12),
    )


def test_percent_reentry_is_sized_on_freed_capital():
    """Несколько входов, капитал освободился (этап 7 вехи M9): после
    убытка первой сделки капитал 81 820, после прибыли второй — 122 700;
    размеры входов считаются от капитала по факту, а не от стартового:
    909 → 1022 → 1227 бумаг. Ожидания посчитаны вручную (издержки нулевые,
    лот 1); те же числа — в tests/test_reference_crosscheck.py монорепы."""
    row = _freed_capital_row()
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 104.0},
                 exit_={"op": "threshold_below",
                        "operand": {"price": "close"}, "threshold": 96.0})
    result = run_task(task)
    idx = row.index
    assert [(t["entry_date"], t["exit_date"]) for t in result["trades"]] == [
        (idx[a].date().isoformat(), idx[b].date().isoformat()) for a, b in ((2, 3), (6, 7), (8, 11))
    ]
    assert [t["quantity"] for t in result["trades"]] == [909, 1022, 1227]
    assert [t["entry_price"] for t in result["trades"]] == pytest.approx([110.0, 80.0, 100.0])
    assert [t["exit_price"] for t in result["trades"]] == pytest.approx([90.0, 120.0, 104.0])
    assert [t["pnl"] for t in result["trades"]] == pytest.approx([-18_180.0, 40_880.0, 4_908.0])
    assert result["equity_curve"][-1]["equity"] == pytest.approx(127_608.0)
    # журнал: капитал без позиции у каждого входа — по факту после сделок
    entries = [o for o in result["orders"] if o["kind"] == "entry"]
    assert [o["cash"] for o in entries] == pytest.approx([100_000.0, 81_820.0, 122_700.0])
    assert [o["quantity"] for o in entries] == [909, 1022, 1227]


def test_exit_signal_burns_entry_when_flat():
    # приоритет выхода (конвенция 3) — вход сгорает и вне позиции:
    # одновременные сигналы выхода и входа не открывают сделку (return
    # после сигнала выхода; зеркально test_engine_vector монорепо)
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 exit_={"op": "threshold_below",
                        "operand": {"price": "close"}, "threshold": 101.0})
    result = run_task(task)
    assert result["trades"] == []


def test_insufficient_funds_cancels_entry():
    # фиксированный размер превышает капитал: приказ отменяется — синхронно
    # с векторной проверкой; отмена видна в журнале с числами
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 position={"mode": "shares", "shares": 10_000}, lot_size=1)
    task["passport"]["capital"] = 100.0
    result = run_task(task)
    assert result["trades"] == []
    # каждый приказ не исполнен: отмены по нехватке средств и последняя
    # запись «не исполнен» (сигнал в последний день)
    assert {o["status"] for o in result["orders"]} == {"cancelled", "expired"}
    first = result["orders"][0]
    assert first["reason"] == "insufficient_funds"
    assert first["cost"] == pytest.approx(1_000_000.0)  # 10 000 × 100
    assert first["cash"] == pytest.approx(100.0)


# --- эталонные ряды (stage-3.5) ----------------------------------------------


def test_reference_warmup_no_early_signals():
    # прогрев SMA50: первые сигналы не раньше бара 50
    row = load("sma_cross_300")
    task = _task(row, entry={"op": "cross_above",
                             "left": {"sma": 20}, "right": {"sma": 50}},
                 exit_={"op": "cross_below",
                        "left": {"sma": 20}, "right": {"sma": 50}})
    result = run_task(task)
    assert result["trades"][0]["entry_date"] == "2015-03-19"  # бар 52+1


def test_reference_sma_cross_run_answers():
    # те же захардкоженные ответы, что у векторной половины монорепо;
    # перезаведены под размер от открытия бара исполнения (решение
    # владельца 2026-12-14, веха M9): независимый расчёт по правилам
    # конвенций даёт 882 и 674 бумаг (было 875 и 670 от close сигнала)
    row = load("sma_cross_300")
    task = _task(row, entry={"op": "cross_above",
                             "left": {"sma": 20}, "right": {"sma": 50}},
                 exit_={"op": "cross_below",
                        "left": {"sma": 20}, "right": {"sma": 50}})
    result = run_task(task)
    m = result["metrics"]
    assert m["trades_count"] == 7
    assert result["trades"][0]["quantity"] == 882
    assert result["trades"][1]["quantity"] == 674
    assert m["total_return"] == pytest.approx(-0.819852, abs=1e-5)
    assert m["buyhold_return"] == pytest.approx(0.023465, abs=1e-5)
    # 126/300: последняя сделка закрывается концом периода, день закрытия
    # больше не «в рынке» (ревью M2, п. 3.2; было 127/300)
    assert m["exposure"] == pytest.approx(0.42, abs=1e-5)


def test_reference_uptrend_answers():
    # порог 104: close бара 1 (105) > 104 — сигнал бара 1, вход по
    # открытию бара 2 (110); размер от открытия исполнения:
    # floor(90000/110) = 818 (редакция 2026-12-14; от close было 857)
    row = load("uptrend_20")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 104.0},
                 position={"mode": "percent", "percent": 90.0})
    result = run_task(task)
    m = result["metrics"]
    assert m["trades_count"] == 1
    assert result["trades"][0]["entry_date"] == "2015-01-07"
    assert result["trades"][0]["entry_price"] == pytest.approx(110.0)
    assert result["trades"][0]["quantity"] == 818
    assert m["buyhold_return"] == pytest.approx(0.95, abs=1e-5)


def test_reference_zero_volume_rejected():
    row = load("zero_volume_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 1.0})
    with pytest.raises(TaskRejected, match="неликвиден"):
        run_task(task)


def test_reference_index_answers():
    """Эталонный индексный ряд (этап 6.4): объём null у всех баров —
    сигнатура индекса; тот же ценовой путь, что sma_cross_300, — те же
    захардкоженные ответы (bt 0.6.6 объём в расчёте не использует; размер
    от открытия исполнения — редакция 2026-12-14)."""
    row = load("index_sma_300")
    task = _task(row, entry={"op": "cross_above",
                             "left": {"sma": 20}, "right": {"sma": 50}},
                 exit_={"op": "cross_below",
                        "left": {"sma": 20}, "right": {"sma": 50}})
    task["candles"]["volume"] = [None] * len(row)
    result = run_task(task)
    m = result["metrics"]
    assert m["trades_count"] == 7
    assert result["trades"][0]["quantity"] == 882
    assert m["total_return"] == pytest.approx(-0.819852, abs=1e-5)
    assert m["buyhold_return"] == pytest.approx(0.023465, abs=1e-5)


def test_reference_index_no_trades():
    # flat-индекс: SMA 20/50 совпадают — пересечений нет, сделок нет
    row = load("index_flat_10")
    task = _task(row, entry={"op": "cross_above",
                             "left": {"sma": 20}, "right": {"sma": 50}},
                 exit_={"op": "cross_below",
                        "left": {"sma": 20}, "right": {"sma": 50}})
    task["candles"]["volume"] = [None] * len(row)
    result = run_task(task)
    assert result["metrics"]["trades_count"] == 0


def test_reference_mixed_volume_rejected():
    # смешанная колонка (часть значений есть, часть null) — явный отказ
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 1.0})
    task["candles"]["volume"][3] = None
    with pytest.raises(TaskRejected, match="смешанная колонка объёма"):
        run_task(task)


def test_repeat_same_task_same_result():
    row = load("sma_cross_300")
    task = _task(row, entry={"op": "cross_above",
                             "left": {"sma": 20}, "right": {"sma": 50}},
                 exit_={"op": "cross_below",
                        "left": {"sma": 20}, "right": {"sma": 50}})
    a = run_task(task)
    b = run_task(task)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# --- runner: контракт subprocess (stage-3.4) ---------------------------------


def test_runner_reads_task_from_file():
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0})
    tmp = Path("tests/_task_tmp.json")
    tmp.write_text(json.dumps(task), encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "engine_bt.runner", "--file", str(tmp)],
            check=False, capture_output=True, text=True, cwd=".",
        )
        assert proc.returncode == 0, proc.stderr
        result = json.loads(proc.stdout)
        assert result["engine"] == "engine-bt"
        assert result["user_id"] == "tester"
        assert result["crosscheck"]["status"] == "pending"
    finally:
        tmp.unlink(missing_ok=True)


def test_runner_rejects_wrong_version_via_exit_code():
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0})
    task["passport"]["schema_version"] = "7"
    tmp = Path("tests/_task_bad.json")
    tmp.write_text(json.dumps(task), encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "engine_bt.runner", "--file", str(tmp)],
            check=False, capture_output=True, text=True, cwd=".",
        )
        assert proc.returncode == 2
        assert "schema_version" in json.loads(proc.stdout)["error"]
    finally:
        tmp.unlink(missing_ok=True)


# --- правки по ревью приёмки M2 (2026-12-02) ----------------------------------


@pytest.mark.parametrize("percent,expected", [
    (29.0, 290), (57.0, 570), (58.0, 580), (100.0, 1000),
])
def test_percent_order_keeps_exact_budget(percent, expected):
    """Порядок денежных операций (ревью M2, п. 3.1): бюджет =
    (капитал × percent) / 100 — умножение вперёд деления. Прежний порядок
    «percent/100 → × капитал» давал 28999.999… на 29 %, двойной floor
    оставлял 280 вместо 290 бумаг (лот 10)."""
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 position={"mode": "percent", "percent": percent},
                 lot_size=10)
    result = run_task(task)
    assert result["trades"][0]["quantity"] == expected


def test_percent_budget_below_lot_boundary_buys_no_extra_lot():
    """Контроль границы лота (ревью M2, п. 3.1): бюджет 28 950 (28,95 %)
    → floor 289 бумаг → 280 к лотам 10 — лишний лот не покупается."""
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 position={"mode": "percent", "percent": 28.95},
                 lot_size=10)
    result = run_task(task)
    assert result["trades"][0]["quantity"] == 280


@pytest.mark.parametrize("operand", [{"ema": 50}, {"rsi": 14}, {"sma": 50}])
def test_indicator_warmup_no_early_signal_short_row(operand):
    """Прогрев индикаторов (ревью M2, п. 3.3): на 10 барах по 100 истории
    меньше окна — значений индикатора нет, сигнала нет; прежде EMA выдавала
    значение со второго бара, а RSI при нулевом убытке сразу становилась
    100. SMA(50) — контроль: всегда без сделок."""
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": operand, "threshold": 90.0})
    result = run_task(task)
    assert result["trades"] == []
    assert not any(signal["entry_signal"] for signal in result["bar_signals"])


@pytest.mark.parametrize("operand,first_bar", [
    ({"ema": 10}, 9), ({"rsi": 14}, 14),
])
def test_indicator_first_signal_not_before_warmup(operand, first_bar):
    """Длинный ряд: первый сигнал — не раньше полного окна индикатора
    (ревью M2, п. 3.3). EMA(10) — первое значение на 10-м баре (индекс 9),
    RSI(14) — на 15-м (индекс 14: первый diff — NaN, окно копит с него);
    исполнение — открытие следующего бара. percent 90 — запас против
    отмены приказа при гэпе вверх растущего ряда."""
    row = load("uptrend_20")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": operand, "threshold": 90.0},
                 position={"mode": "percent", "percent": 90.0})
    result = run_task(task)
    signals = result["bar_signals"]
    assert not any(signal["entry_signal"] for signal in signals[:first_bar])
    assert signals[first_bar]["entry_signal"] is True
    assert result["trades"][0]["entry_date"] == \
        row.index[first_bar + 1].date().isoformat()


def test_unknown_task_version_rejected():
    """Чужая версия конверта — явный отказ, как у монорепо (ревью M2,
    п. 4.3): task-v9 не исполняется молча."""
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0})
    task["schema_version"] = "task-v9"
    with pytest.raises(TaskRejected, match="несовпадение schema_version"):
        run_task(task)


def test_missing_costs_defaults_match_explicit():
    """Паспорт без costs — умолчания DSL 10/5 б.п. (ревью M2, п. 4.3):
    результат равен паспорту с явно записанными умолчаниями."""
    row = load("commission_lot_10")
    entry = {"op": "threshold_above",
             "operand": {"price": "close"}, "threshold": 99.0}
    task = _task(row, entry=entry,
                 costs={"commission_bp": 10.0, "slippage_bp": 5.0})
    result_explicit = run_task(task)
    task_default = _task(row, entry=entry)
    del task_default["passport"]["costs"]
    result_default = run_task(task_default)
    assert json.dumps(result_default, sort_keys=True) == \
        json.dumps(result_explicit, sort_keys=True)


def test_commission_999_bp_runs_1000_bp_rejected():
    """Верхняя граница комиссии (ревью M2, п. 4.4): контракт DSL — строго
    < 1000 б.п., решение владельца 2026-12-02 совместило границу
    с исполнимым пределом библиотеки backtesting 0.6.6. Граница живёт
    в пиннутой схеме (exclusiveMaximum): 999 б.п. — результат; 1000 б.п. —
    отказ на валидации паспорта, не падение с пустым stdout."""
    row = load("commission_lot_10")
    entry = {"op": "threshold_above",
             "operand": {"price": "close"}, "threshold": 99.0}
    task = _task(row, entry=entry, costs={"commission_bp": 999.0,
                                          "slippage_bp": 0.0})
    result = run_task(task)
    assert result["metrics"]["trades_count"] == 1

    task_edge = _task(row, entry=entry,
                      costs={"commission_bp": 1000.0, "slippage_bp": 0.0})
    with pytest.raises(TaskRejected, match="пиннутой схеме"):
        run_task(task_edge)


def test_runner_commission_1000_bp_is_json_rejection_not_crash():
    """Внешний CLI на 1000 б.п. (за границей контракта): код 2 и
    JSON-ошибка в stdout — отказ валидации паспорта по пиннутой схеме
    (прежде — AssertionError библиотеки, код 1, пустой stdout)."""
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 costs={"commission_bp": 1000.0, "slippage_bp": 0.0})
    tmp = Path("tests/_task_commission.json")
    tmp.write_text(json.dumps(task), encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "engine_bt.runner", "--file", str(tmp)],
            check=False, capture_output=True, text=True, cwd=".",
        )
        assert proc.returncode == 2
        assert "пиннутой схеме" in json.loads(proc.stdout)["error"]
    finally:
        tmp.unlink(missing_ok=True)


def test_duplicate_dates_rejected_before_run():
    """Дубли торгового дня — явный отказ до расчёта (ревью M2, п. 4.6):
    прежде отсортированные дубли проходили и ломали исполнение."""
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0})
    dates = task["candles"]["dates"]
    dates[1] = dates[0]
    with pytest.raises(TaskRejected, match="дубли даты"):
        run_task(task)


def _stop_gap_row() -> pd.DataFrame:
    """Ряд с гэпом через уровень стопа: вход по порогу (close 110 бара 3,
    исполнение open 115 бара 4), затем обрыв — бар 6 (90) уровня 86,25 ещё
    не касается, бар 7 открывается ниже уровня (85) — выход по открытию,
    худшая цена против уровня."""
    dates = pd.bdate_range("2015-01-05", periods=9)
    opens = [100.0, 100.0, 100.0, 110.0, 115.0, 120.0, 90.0, 85.0, 50.0]
    closes = [100.0, 100.0, 100.0, 110.0, 115.0, 120.0, 90.0, 85.0, 80.0]
    return pd.DataFrame(
        {
            "open": opens,
            "high": [max(o, c) + 0.5 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 0.5 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0] * 9,
        },
        index=dates,
    )


def test_stop_gap_through_level_exits_at_open():
    """Гэп через стоп (стоп по касанию, этап 5 вехи M9): уровень
    115 × 0,75 = 86,25; бар 6 (минимум 89,5) его не касается, бар 7
    открывается ниже уровня — выход в этот же день по открытию 85, а не по
    уровню и не по закрытию. percent 90; размер считается по открытию
    исполнения 115 (редакция 2026-12-14)."""
    row = _stop_gap_row()
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 104.0},
                 exit_={"op": "stop", "percent": 25.0},
                 position={"mode": "percent", "percent": 90.0})
    result = run_task(task)
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    # сигнал бара 3 (close 110 > 104), вход бар 4 по open 115; размер от
    # открытия исполнения: floor(90000/115) = 782
    assert trade["entry_date"] == row.index[4].date().isoformat()
    assert trade["entry_price"] == pytest.approx(115.0)
    assert trade["quantity"] == 782
    stop_level = 115.0 * (1.0 - 25.0 / 100.0)
    assert result["bar_signals"][6]["exit_signal"] is False
    assert result["bar_signals"][7]["exit_signal"] is True
    assert trade["exit_date"] == row.index[7].date().isoformat()
    assert trade["exit_price"] == pytest.approx(85.0)
    assert trade["exit_price"] < stop_level
    stop = result["orders"][-1]
    assert (stop["reason"], stop["quantity"], stop["price"]) == (
        "stop_touch", 782, pytest.approx(85.0),
    )
    assert stop["signal_date"] == stop["exec_date"] == trade["exit_date"]


def _changing_lots(sizes, **overrides):
    frame = pd.DataFrame(
        {k: [100.0] * len(sizes) for k in ("open", "high", "low", "close", "volume")},
        index=pd.bdate_range("2015-03-02", periods=len(sizes)),
    )
    task = _task(
        frame, {"op": "threshold_above", "operand": {"price": "close"}, "threshold": 50},
        capital=1500.0, lot_size=sizes[-1], **overrides,
    )
    task["lot_sizes"] = dict(zip(task["candles"]["dates"], sizes, strict=True))
    return task


def test_dated_entry():
    result = run_task(_changing_lots([10, 10, 1, 1, 1]))
    assert result["orders"][0]["planned_quantity"] == 10
    assert result["trades"][0]["quantity"] == 15
    small = run_task(_changing_lots([10, 10, 1, 1, 1], position={"mode": "shares", "shares": 5}))
    assert small["trades"][0]["quantity"] == 5


def test_dated_reinvest():
    task = _changing_lots([10, 10, 10, 10, 1])
    task["dividends"] = {"tax_rate": 0, "events": [{"date": "2015-03-05", "amount": 15}]}
    result = run_task(task)
    assert result["trades"][0]["quantity"] == 11
    assert result["trades"][0]["reinvested"] == 1
    assert result["metrics"]["buyhold_return"] == pytest.approx(0.1)


def test_dated_odd_lot_refuses():
    with pytest.raises(TaskRejected, match="2015-03-05.*остаток 5"):
        run_task(_changing_lots([1, 1, 1, 10, 10]))


@pytest.mark.parametrize("error", ["missing", "invalid", "end", "extra"])
def test_dated_lot_validation(error):
    task = _changing_lots([10, 10, 1, 1, 1])
    lots = task["lot_sizes"]
    if error == "missing":
        del lots["2015-03-02"]
    elif error == "invalid":
        lots["2015-03-02"] = True
    elif error == "end":
        lots["2015-03-06"] = 10
    else:
        lots["2015-03-07"] = 1
    with pytest.raises(TaskRejected, match="lot_sizes"):
        run_task(task)
