"""Конечное состояние (правило 6 конвенций, END_OF_DATA_CLOSE): позиция,
открытая на конец данных, закрывается по ПОСЛЕДНЕМУ ЗАКРЫТИЮ как всякая
продажа — с проскальзыванием против позиции и комиссией выхода (этап 5
вехи M9, симметричные издержки; прежде выход был по сырой цене с одной
комиссией). Умолчание bt 0.6.6 (finalize_trades=True) закрывало по
открытию последнего бара — против конвенции и векторной половины (факт
2026-11-26, синтетика open==close маскировала); обёртка закрывает сама:
finalize_trades=False + синтетический выход. Эталонный ряд — open≠close на
каждом баре, ожидания посчитаны вручную."""

import pandas as pd
import pytest

from engine_bt.engine_bt import TaskRejected, run_task

COMMISSION_BP = 10  # 0.1 % оборота

BASE_PASSPORT = {
    "schema_version": "1",
    "instrument": "SBER",
    "timeframe": "1d",
    "period": {"from": "2024-01-01", "to": "2024-02-15"},
    "capital": 100_000.0,
    # percent 98, а не 100: параметр эталона ряда (размер считается по
    # открытию исполнения — конвенция 5, редакция 2026-12-14, — и запас
    # против гэпа больше не нужен); эти тесты — про конечное состояние
    # (правило 6), не про размер приказа
    "position": {"mode": "percent", "percent": 98.0},
    "costs": {"commission_bp": COMMISSION_BP, "slippage_bp": 0.0},
    "lot_size": 1,
}

ENTRY = {"op": "threshold_above", "operand": {"price": "close"},
         "threshold": 100.0}
EXIT = {"op": "threshold_below", "operand": {"price": "close"},
        "threshold": 100.0}


def _row(falls_back: bool) -> pd.DataFrame:
    """20 торговых дней, open≠close: закрытия 95 (9 баров) → 105 (6),
    при falls_back — снова 95 (5); открытия — предыдущее закрытие + 1
    (гэп вверх). Вход по закрытию 105 (первый такой бар 2024-01-12)
    исполняется по открытому 106 (2024-01-15). Сигнал выхода (закрытие
    ниже 100) на отрезке 105 не горит, после возврата к 95 (2024-01-22)
    исполняется по открытому 96 (2024-01-23) — до конца данных."""
    dates = pd.bdate_range("2024-01-01", periods=20)
    closes = [95.0] * 9 + [105.0] * 6
    closes += [95.0] * 5 if falls_back else [105.0] * 5
    opens = [100.0] + [closes[i - 1] + 1.0 for i in range(1, 20)]
    frame = pd.DataFrame(
        {
            "open": opens,
            "high": [max(o, c) + 0.5 for o, c in zip(opens, closes)],
            "low": [min(o, c) - 0.5 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [1000.0] * 20,
        },
        index=dates,
    )
    return frame


def _task(row: pd.DataFrame, entry: dict, exit_: dict | None = None) -> dict:
    passport = dict(BASE_PASSPORT)
    passport["entry"] = entry
    if exit_:
        passport["exit"] = exit_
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
        # ряд ключевой ставки ЦБ — обязателен (веха M9 монорепо, этап 6)
        "key_rate": [
            {"date": day, "annual_rate_pct": 16.0}
            for day in row.index.strftime("%Y-%m-%d").tolist()
        ],
        # блок дивидендов обязателен при режиме cash паспорта (умолчание
        # DSL, веха M9 монорепы, этап 8); тесты прочей механики — без событий
        "dividends": {"tax_rate": 0.13, "events": []},
    }


def test_open_position_closes_at_last_close():
    """Вход без правила выхода → позиция на конец периода закрывается
    по последнему закрытию (105.0), не по открытию последнего бара."""
    result = run_task(_task(_row(falls_back=False), ENTRY))
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    row = _row(falls_back=False)
    entry_price, qty = trade["entry_price"], trade["quantity"]
    # вход — на следующий день после первого закрытия 105, по открытому 106
    assert trade["entry_date"] == row.index[10].date().isoformat()
    assert entry_price == pytest.approx(106.0)  # spread = 0
    # конечное состояние: выход по последнему закрытию, сырая цена
    assert trade["exit_date"] == row.index[-1].date().isoformat()
    assert trade["exit_price"] == pytest.approx(105.0)
    fee_in = COMMISSION_BP / 10_000 * entry_price * qty
    fee_out = COMMISSION_BP / 10_000 * 105.0 * qty
    assert trade["commission"] == pytest.approx(fee_in + fee_out)
    assert trade["pnl"] == pytest.approx((105.0 - entry_price) * qty
                                         - fee_in - fee_out)
    # финальная точка кривой — после закрытия: остаток кэша + выход минус
    # комиссия выхода
    cash_left = 100_000.0 - entry_price * qty - fee_in
    final_equity = cash_left + 105.0 * qty - fee_out
    assert result["equity_curve"][-1]["equity"] == pytest.approx(final_equity)
    # метрики считаются по СКОРРЕКТИРОВАННОЙ кривой (после закрытия)
    assert result["metrics"]["total_return"] == pytest.approx(
        final_equity / 100_000.0 - 1.0
    )
    # ревью M2, п. 3.2: принудительное закрытие входит в итог дня —
    # последняя строка сигналов несёт позицию 0 (контракт BarSignal.position:
    # «по итогам дня»); экспозиция по тем же позициям — день закрытия не
    # «в рынке» (позиции баров 10..18 из 20 → 0.45), единое правило
    # с обычным выходом
    assert result["bar_signals"][-1]["position"] == 0
    assert result["metrics"]["exposure"] == pytest.approx(0.45)


def test_natural_exit_is_not_touched():
    """Выход по правилу до конца данных остаётся как исполнен: цена
    выхода — ОТКРЫТИЕ бара исполнения (96.0, 2024-01-23; проскальзывание
    здесь нулевое), синтетического закрытия по последнему бару нет."""
    result = run_task(_task(_row(falls_back=True), ENTRY, EXIT))
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    row = _row(falls_back=True)
    qty = trade["quantity"]
    assert trade["entry_date"] == row.index[10].date().isoformat()
    assert trade["entry_price"] == pytest.approx(106.0)
    assert trade["exit_date"] == row.index[16].date().isoformat()
    assert trade["exit_price"] == pytest.approx(96.0)
    fee_in = COMMISSION_BP / 10_000 * 106.0 * qty
    fee_out = COMMISSION_BP / 10_000 * 96.0 * qty
    assert trade["commission"] == pytest.approx(fee_in + fee_out)
    assert trade["pnl"] == pytest.approx((96.0 - 106.0) * qty
                                         - fee_in - fee_out)


def test_zero_costs_end_state_exact():
    """Без издержек выход = последнее закрытие, pnl = (close − open)·qty —
    ровно как в векторной половине при нулевых комиссиях."""
    row = _row(falls_back=False)
    task = _task(row, ENTRY)
    task["passport"]["costs"] = {"commission_bp": 0.0, "slippage_bp": 0.0}
    result = run_task(task)
    trade = result["trades"][0]
    qty = trade["quantity"]
    assert trade["entry_price"] == pytest.approx(106.0)
    assert trade["exit_date"] == row.index[-1].date().isoformat()
    assert trade["exit_price"] == pytest.approx(105.0)
    assert trade["commission"] == pytest.approx(0.0)
    assert trade["pnl"] == pytest.approx((105.0 - 106.0) * qty)
    cash_left = 100_000.0 - 106.0 * qty
    assert result["equity_curve"][-1]["equity"] == pytest.approx(
        cash_left + 105.0 * qty
    )


def test_end_state_with_sell_slippage():
    """Конец периода с проскальзыванием 50 б.п.: вход по 106 × 1,005,
    выход по последнему закрытию 105 × 0,995 = 104,475 — как всякая
    продажа; комиссия выхода — от суммы исполнения; финальная точка кривой
    — после продажи (ревью M2, п. 3.2)."""
    task = _task(_row(falls_back=False), ENTRY)
    task["passport"]["costs"] = {"commission_bp": COMMISSION_BP,
                                 "slippage_bp": 50.0}
    result = run_task(task)
    trade = result["trades"][0]
    qty, entry_price = trade["quantity"], trade["entry_price"]
    assert entry_price == pytest.approx(106.0 * 1.005)
    exit_price = 105.0 * 0.995
    assert trade["exit_price"] == pytest.approx(exit_price)
    fee_in = COMMISSION_BP / 10_000 * entry_price * qty
    fee_out = COMMISSION_BP / 10_000 * exit_price * qty
    assert trade["commission"] == pytest.approx(fee_in + fee_out)
    assert trade["pnl"] == pytest.approx((exit_price - entry_price) * qty
                                         - fee_in - fee_out)
    cash_left = 100_000.0 - entry_price * qty - fee_in
    final_equity = cash_left + exit_price * qty - fee_out
    assert result["equity_curve"][-1]["equity"] == pytest.approx(final_equity)
    assert result["metrics"]["total_return"] == pytest.approx(
        final_equity / 100_000.0 - 1.0
    )


def test_calendar_gaps_carry_marks_without_candles():
    row = _row(falls_back=False)
    calendar = row.index.strftime("%Y-%m-%d").tolist()
    calendar.append("2024-01-29")
    row = row.drop(row.index[12])
    task = _task(row, ENTRY)
    # ось исполнения = календарь: ряд ставки обязан его покрывать целиком
    task["key_rate"] = [{"date": day, "annual_rate_pct": 16.0}
                        for day in calendar]

    result = run_task({**task, "calendar": calendar})

    assert [point["date"] for point in result["equity_curve"]] == calendar
    gap = result["bar_signals"][12]
    assert not gap["entry_signal"] and not gap["exit_signal"]
    assert gap["position"] > 0
    assert result["equity_curve"][12]["equity"] == result["equity_curve"][11]["equity"]
    assert result["trades"][0]["exit_date"] == calendar[-2]
    assert result["bar_signals"][-1]["position"] == 0
    assert result["metrics"]["exposure"] == pytest.approx(9 / 21)


@pytest.mark.parametrize("encoding", ["null", "timestamp", "datetime", "compact"])
def test_calendar_requires_iso_date_strings(encoding):
    row = _row(falls_back=False)
    dates = row.index
    calendar = {
        "null": None,
        "timestamp": [int(day.timestamp()) for day in dates],
        "datetime": [day.isoformat() for day in dates],
        "compact": dates.strftime("%Y%m%d").tolist(),
    }[encoding]
    with pytest.raises(TaskRejected, match="календар"):
        run_task({**_task(row, ENTRY), "calendar": calendar})
