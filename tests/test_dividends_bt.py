"""Дивиденды bt-половины (веха M9 монорепы, этап 8): начисление в ex-день до
приказов открытия, реинвест целыми лотами на открытии следующего бара,
остаток в капитал при выходе, стоп в день отсечки, ряд индикаторов без
ступеньки отсечки, «купить и держать» с теми же начислениями.

Ожидания посчитаны вручную из конвенций (docs/specs/backtest.md монорепы):
капитал = деньги без позиции + дивидендный остаток + позиция × цена.
Механика bt: библиотека backtesting.py 0.6.6 не умеет докупать и не держит
остаток — сделка растёт на месте со средневзвешенной ценой входа, выход
сливает остаток в капитал библиотеки (engine_bt/broker.py). Равенство
половин на тех же кейсах проверяет tests/test_crosscheck.py монорепы; здесь
— числа самой bt-половины.

Условия всех кейсов: капитал 100 000, лот 10, комиссия 10 б.п.,
проскальзывание 5 б.п., налог 13 %. Сигнал закрытия первого бара ряда не
генерируется (обе половины): первый сигнал — бар 1, исполнение — открытие
бара 2. Вход по открытию 100 (100 × 1,0005 = 100,05): единица стоит
100,05 × 1,001 = 100,15005, покупается 990 бумаг, деньги без позиции
100000 − 99049,5 − 99,0495 = 851,4505.
"""

from datetime import date

import pandas as pd
import pytest
from pydantic import ValidationError

from engine_bt.dividends import adjusted_frame, dividend_plan
from engine_bt.engine_bt import run_task
from engine_bt.metrics_bt import buyhold_return, buyhold_with_dividends
from engine_bt.models import (
    DIVIDENDS_NOTE_OFF,
    DIVIDENDS_NOTE_ON,
    BacktestTask,
)
from tests.test_compiler_rules import _task

DAYS = pd.bdate_range("2015-01-05", periods=10)
COSTS = {"commission_bp": 10.0, "slippage_bp": 5.0}
TAX = 0.13
OFF = {"dividends": "off"}


def _entry_above(threshold: float) -> dict:
    return {"op": "threshold_above", "operand": {"price": "close"},
            "threshold": threshold}


ENTRY_ABOVE_50 = _entry_above(50.0)
"""Вход в каждый день без позиции: все закрытия ряда выше 50."""
ENTRY_ABOVE_94_5 = _entry_above(94.5)
"""Вход только до стопа: до отсечки цены в шкале конца периода (100 → 95),
после стопа закрытие 94 порога не берёт — повторного входа нет."""
EXIT_BELOW_90 = {"op": "threshold_below", "operand": {"price": "close"},
                 "threshold": 90.0}
STOP_5 = {"op": "stop", "percent": 5.0}


def _money(expected):
    """Деньги: ручная арифметика и код движка сходятся до шума float."""
    return pytest.approx(expected, abs=1e-9)


def _tight(expected):
    """Относительный допуск для произведений цен на множители."""
    return pytest.approx(expected, rel=1e-12)


def _iso(bar: int) -> str:
    return DAYS[bar].date().isoformat()


def _flat(price: float) -> tuple[float, float, float, float]:
    """Свеча без движения: открытие и закрытие по цене, ±1 — экстремумы."""
    return (price, price + 1.0, price - 1.0, price)


def _row(bars: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(bars, columns=["open", "high", "low", "close"],
                         index=DAYS[:len(bars)])
    frame["volume"] = 1000.0
    return frame


def _block(frame: pd.DataFrame) -> dict:
    return {
        "dates": frame.index.strftime("%Y-%m-%d").tolist(),
        "open": frame["open"].tolist(), "high": frame["high"].tolist(),
        "low": frame["low"].tolist(), "close": frame["close"].tolist(),
        "volume": frame["volume"].tolist(),
    }


def _task_with_dividends(row, entry, exit_, events, **overrides):
    """Задача с блоком дивидендов: events — [(бар, сумма[, дата реестра])]."""
    task = _task(row, entry, exit_, lot_size=10, costs=COSTS, **overrides)
    task["dividends"] = {
        "tax_rate": TAX,
        "events": [
            {"date": _iso(bar), "amount": amount,
             **({"record_date": rest[0].isoformat()} if rest else {})}
            for bar, amount, *rest in events
        ],
        "snapshot_sha256": "f" * 64,
        "covered_from": "2014-01-01", "covered_to": "2016-12-31",
        "notes": ["строка покрытия теста"],
    }
    return task


def _cash_passport(row, entry, exit_) -> dict:
    """Паспорт dividends: off — блока дивидендов в задаче нет."""
    task = _task(row, entry, exit_, lot_size=10, costs=COSTS,
                 corporate_actions=OFF)
    assert "dividends" not in task
    return task


CASH_FREE_990 = 100_000.0 - 100.05 * 990 - 100.05 * 990 * 0.001
"""Деньги без позиции после входа 990 бумаг по 100,05: 851,4505."""
CASH_FREE_1000 = 100_000.0 - 99.0495 * 1000 - 99.0495
"""Деньги без позиции после входа 1000 бумаг по 99,0495: 851,4505."""
assert CASH_FREE_990 == pytest.approx(851.4505)
assert CASH_FREE_1000 == pytest.approx(851.4505)


# --- реинвест: две отсечки, докупка лотами, выход по правилу ------------------

REINVEST_ROW = _row([
    _flat(100.0),                  # b0: первый бар сигнала не даёт
    _flat(100.0),                  # b1: сигнал входа
    (99.0, 100.0, 98.0, 100.0),    # b2: вход по открытию 99 — 1000 бумаг
    (95.5, 96.0, 95.0, 95.5),      # b3: ex-день, 5 ₽
    (96.0, 97.0, 95.5, 96.0),      # b4: реинвест по открытию 96
    (96.0, 97.0, 95.0, 96.0),      # b5
    (91.5, 92.0, 91.0, 91.5),      # b6: ex-день, 4,5 ₽
    (92.0, 93.0, 91.0, 92.0),      # b7: реинвест по открытию 92
    (92.0, 93.0, 91.0, 89.0),      # b8: закрытие 89 — сигнал выхода
    (89.0, 90.0, 88.0, 89.0),      # b9: выход по открытию 89
])


def test_accrue_reinvest_and_exit_by_rule():
    """Вход по открытию 99: единица 99,0495 × 1,001 = 99,1485495, на бюджет
    100000 покупается 1000 бумаг. Отсечка 5 ₽: брутто 5000, нетто 4350; на
    открытии 96 единица стоит 96,048 × 1,001 = 96,144048 — на остаток
    покупается лот 40 (3845,76192), остаток 504,23808, позиция 1040. Отсечка
    4,5 ₽: брутто 4680, нетто 4071,6, остаток 4575,83808; реинвест по 92 —
    лот 40 (92,046 × 1,001 × 40 = 3685,52184), остаток 890,31624, позиция
    1080. Выход по открытию 89 (продажа 88,9555, выручка 96071,94, комиссия
    96,07194): 851,4505 + 96071,94 − 96,07194 + 890,31624 = 97717,6348."""
    res = run_task(_task_with_dividends(
        REINVEST_ROW, ENTRY_ABOVE_50, EXIT_BELOW_90,
        [(3, 5.0, date(2015, 1, 9)), (6, 4.5)],
    ))

    assert res["dividends_included"] is True
    assert res["dividends_note"] == DIVIDENDS_NOTE_ON

    # одна сделка: цена входа средневзвешенная (с докупкой), размер — на выходе
    (trade,) = res["trades"]
    assert trade["entry_date"] == _iso(2)
    assert trade["exit_date"] == _iso(9)
    assert trade["exit_price"] == _money(88.9555)
    assert trade["quantity"] == 1080
    assert trade["entry_price"] == _money(106_573.26 / 1080)
    assert trade["commission"] == _money(99.0495 + 3.84192 + 3.68184 + 96.07194)
    assert trade["pnl"] == _money(97_717.6348 - 100_000.0)
    assert trade["dividends"] == _money(8421.6)
    assert trade["reinvested"] == 80
    assert trade["exit_on_ex_date"] is False

    # начисления: отсечка, позиция, реинвест следующего бара, остаток
    first, second = res["dividends"]["accruals"]
    for accrual, expected in (
        (first, {"date": _iso(3), "amount": 5.0, "quantity": 1000,
                 "gross": 5000.0, "net": 4350.0, "reinvest_date": _iso(4),
                 "reinvest_quantity": 40, "reinvest_cost": 3845.76192,
                 "residual": 504.23808}),
        (second, {"date": _iso(6), "amount": 4.5, "quantity": 1040,
                  "gross": 4680.0, "net": 4071.6, "reinvest_date": _iso(7),
                  "reinvest_quantity": 40, "reinvest_cost": 3685.52184,
                  "residual": 890.31624}),
    ):
        for field, value in expected.items():
            # строки и целые — точно, деньги — в допуске
            assert accrual[field] == (
                value if field in ("date", "quantity", "reinvest_date",
                                   "reinvest_quantity")
                else _money(value)
            ), field

    info = res["dividends"]
    assert info["tax_rate"] == TAX
    assert info["dividends_net"] == _money(8421.6)
    assert info["reinvested"] == 80
    assert [(event["date"], event["amount"], event["record_date"])
            for event in info["events"]] == [
        (_iso(3), 5.0, "2015-01-09"), (_iso(6), 4.5, None),
    ]
    assert info["coverage"] == {
        "snapshot_sha256": "f" * 64, "covered_from": "2014-01-01",
        "covered_to": "2016-12-31", "notes": ["строка покрытия теста"],
    }

    # кривая капитала: деньги без позиции + остаток + позиция × закрытие
    equity = {point["date"]: point["equity"] for point in res["equity_curve"]}
    assert equity[_iso(0)] == _money(100_000.0)
    assert equity[_iso(1)] == _money(100_000.0)
    assert equity[_iso(2)] == _money(CASH_FREE_1000 + 1000 * 100.0)
    assert equity[_iso(3)] == _money(CASH_FREE_1000 + 1000 * 95.5 + 4350.0)
    assert equity[_iso(4)] == _money(CASH_FREE_1000 + 1040 * 96.0 + 504.23808)
    assert equity[_iso(6)] == _money(CASH_FREE_1000 + 1040 * 91.5 + 4575.83808)
    assert equity[_iso(8)] == _money(CASH_FREE_1000 + 1080 * 89.0 + 890.31624)
    assert equity[_iso(9)] == _money(97_717.6348)
    assert res["metrics"]["total_return"] == _money(-0.022823652)

    # позиции по дням растут на реинвест
    positions = {signal["date"]: signal["position"] for signal in res["bar_signals"]}
    assert [positions[_iso(bar)] for bar in (3, 4, 7, 9)] == [1000, 1040, 1080, 0]


def test_buyhold_with_dividends_hand_numbers():
    """«Купить и держать» на том же ряду: вход 990 бумаг по 100,05 в первый
    день, обе отсечки и оба реинвеста (40 + 40 бумаг), выход по последнему
    закрытию 89 (продажа 88,9555, выручка 95182,385, комиссия 95,182385):
    851,4505 + 807,66624 + 95182,385 − 95,182385 = 96746,319355 —
    доходность −3,253680645 %."""
    res = run_task(_task_with_dividends(
        REINVEST_ROW, ENTRY_ABOVE_50, EXIT_BELOW_90, [(3, 5.0), (6, 4.5)],
    ))
    assert res["metrics"]["buyhold_return"] == pytest.approx(-0.03253680645, abs=1e-12)
    assert res["metrics"]["buyhold_diff"] == pytest.approx(
        res["metrics"]["total_return"] + 0.03253680645, abs=1e-12,
    )


def test_buyhold_without_events_equals_plain_buyhold():
    """Без событий за период дивидендный байхолд — прежний байхолд."""
    opens, closes = REINVEST_ROW["open"].tolist(), REINVEST_ROW["close"].tolist()
    days = [day.date() for day in REINVEST_ROW.index]
    plain = buyhold_return(100_000.0, opens[0], closes[-1], 10, 0.0005, 0.001)
    with_empty_block = buyhold_with_dividends(
        100_000.0, opens, closes, days, 10, 0.0005, 0.001, {}, TAX,
    )
    assert with_empty_block == plain


# --- остаток меньше лота копится ---------------------------------------------

SMALL_ROW = _row([
    _flat(100.0),                  # b0: первый бар сигнала не даёт
    _flat(100.0),                  # b1: сигнал входа
    _flat(100.0),                  # b2: вход по 100,05 — 990 бумаг
    (99.5, 100.0, 99.0, 99.5),     # b3: ex-день, 0,5 ₽
    (99.0, 100.0, 98.0, 99.0),     # b4: на лот не хватило — остаток копится
    _flat(89.0),                   # b5: сигнал выхода
    (89.0, 90.0, 88.0, 89.0),      # b6: выход
])


def test_residual_below_lot_accumulates():
    """0,5 ₽ × 990 = 495 брутто, 430,65 нетто — меньше лота (единица по
    открытию 99 стоит 99,149): реинвеста нет, начисление закрыто с нулевой
    покупкой, остаток уходит в капитал при выходе по открытию 89 (продажа
    88,9555, выручка 88065,945, комиссия 88,065945): 851,4505 + 88065,945 −
    88,065945 + 430,65 = 89259,979555."""
    res = run_task(_task_with_dividends(
        SMALL_ROW, ENTRY_ABOVE_50, EXIT_BELOW_90, [(3, 0.5)],
    ))
    (trade,) = res["trades"]
    assert trade["quantity"] == 990
    assert trade["entry_price"] == _money(100.05)
    assert trade["reinvested"] == 0
    assert trade["dividends"] == _money(430.65)
    assert trade["pnl"] == _money(89_259.979555 - 100_000.0)
    (accrual,) = res["dividends"]["accruals"]
    assert accrual == {
        "date": _iso(3), "amount": 0.5, "quantity": 990, "gross": 495.0,
        "net": 430.65, "reinvest_date": _iso(4), "reinvest_quantity": 0,
        "reinvest_cost": 0.0, "residual": 430.65,
    }
    assert res["equity_curve"][-1]["equity"] == _money(89_259.979555)


# --- стоп в день отсечки -------------------------------------------------------

STOP_ROW = _row([
    _flat(100.0),                  # b0: первый бар сигнала не даёт
    _flat(100.0),                  # b1: сигнал входа (в шкале конца периода 95)
    _flat(100.0),                  # b2: вход по 100,05 — 990 бумаг
    (94.0, 94.5, 93.5, 94.0),      # b3: ex-день, гэп вниз через стоп 5 % (уровень 95,0475)
    *[_flat(94.0)] * 6,            # b4–b9: закрытие 94 — порог входа не взят
])


def test_stop_in_ex_day_keeps_dividend():
    """В ex-день (5 ₽) открытие ниже уровня стопа: выход по открытию 94
    (продажа 93,953, выручка 93013,47, комиссия 93,01347). Дивиденд начислен
    до приказов — держатель его сохраняет: 851,4505 + 93013,47 − 93,01347 +
    4306,5 = 98078,40703. Признак «стоп в день отсечки» выставлен;
    реинвеста нет — позиции нет."""
    res = run_task(_task_with_dividends(
        STOP_ROW, ENTRY_ABOVE_94_5, STOP_5, [(3, 5.0)],
    ))
    (trade,) = res["trades"]
    assert trade["exit_date"] == _iso(3)
    assert trade["exit_price"] == _money(93.953)
    assert trade["quantity"] == 990
    assert trade["dividends"] == _money(4306.5)
    assert trade["reinvested"] == 0
    assert trade["exit_on_ex_date"] is True
    assert trade["pnl"] == _money(98_078.40703 - 100_000.0)
    (accrual,) = res["dividends"]["accruals"]
    assert accrual["reinvest_date"] is None
    assert accrual["residual"] == _money(4306.5)
    assert res["equity_curve"][-1]["equity"] == _money(98_078.40703)
    assert [order["reason"] for order in res["orders"] if order["kind"] == "exit"] == [
        "stop_touch",
    ]


def test_stop_outside_ex_day_has_no_flag():
    """Тот же гэп без события в задаче: стоп срабатывает, но признака нет —
    флаг ставится только в ex-день."""
    res = run_task(_task_with_dividends(STOP_ROW, ENTRY_ABOVE_94_5, STOP_5, []))
    (trade,) = res["trades"]
    assert trade["exit_date"] == _iso(3)
    assert trade["exit_on_ex_date"] is False
    assert trade["dividends"] == 0.0
    assert trade["pnl"] == _money(-6228.09297)
    (exit_order,) = [o for o in res["orders"] if o["kind"] == "exit"]
    assert exit_order["exit_on_ex_date"] is False


# --- дивиденды выключены --------------------------------------------------------

def test_dividends_off_leaves_gap_untouched():
    """Паспорт dividends: off, блока в задаче нет: та же отсечка не
    начисляется — 851,4505 + 93013,47 − 93,01347 = 93771,90703; результат
    несёт обязательную пометку, блока дивидендов в нём нет."""
    res = run_task(_cash_passport(STOP_ROW, ENTRY_ABOVE_94_5, STOP_5))
    assert res["dividends_included"] is False
    assert res["dividends"] is None
    assert res["dividends_note"] == DIVIDENDS_NOTE_OFF
    (trade,) = res["trades"]
    assert trade["dividends"] == 0.0
    assert trade["reinvested"] == 0
    assert trade["exit_on_ex_date"] is False
    assert trade["pnl"] == _money(-6228.09297)
    assert res["equity_curve"][-1]["equity"] == _money(100_000.0 - 6228.09297)


def test_cash_mode_without_events_keeps_numbers():
    """Режим cash без событий за период: числа прежние, блок результата
    пустой, пометка «дивиденды учтены» стоит."""
    res = run_task(_task_with_dividends(STOP_ROW, ENTRY_ABOVE_94_5, STOP_5, []))
    assert res["dividends_included"] is True
    assert res["dividends"]["events"] == []
    assert res["dividends"]["accruals"] == []
    assert res["dividends"]["dividends_net"] == 0.0
    assert res["metrics"]["total_return"] == pytest.approx(-0.0622809297, abs=1e-12)


# --- индикаторы на скорректированном ряду ---------------------------------------

GAP_ROW = _row([
    _flat(100.0),                  # b0: первый бар сигнала не даёт
    _flat(100.0),                  # b1
    _flat(100.0),                  # b2: закрытие перед отсечкой — 100
    (95.5, 96.0, 95.0, 95.0),      # b3: ex-день, 5 ₽ (−5 % цены)
    *[_flat(95.0)] * 6,            # b4–b9
])


def test_indicators_see_adjusted_series():
    """Бары до отсечки приведены к шкале конца периода (× 0,95): правило
    «закрытие выше 97» на них ложно — сделок нет. На сыром ряде (dividends:
    off) то же правило даёт вход: 100 > 97."""
    cash = run_task(_task_with_dividends(
        GAP_ROW, _entry_above(97.0), None, [(3, 5.0)],
    ))
    assert cash["metrics"]["trades_count"] == 0
    assert not any(signal["entry_signal"] for signal in cash["bar_signals"])

    off = run_task(_cash_passport(GAP_ROW, _entry_above(97.0), None))
    assert off["metrics"]["trades_count"] == 1
    assert off["trades"][0]["entry_date"] == _iso(2)


def test_adjusted_frame_scales_bars_before_ex_day():
    """Множитель по каждому событию: бары строго до ex-дня × (1 − D / C);
    события перемножаются; объём не меняется; после ex-дня — как есть."""
    frame = REINVEST_ROW.rename(columns=str.capitalize)
    task = BacktestTask.model_validate(_task_with_dividends(
        REINVEST_ROW, ENTRY_ABOVE_50, EXIT_BELOW_90, [(3, 5.0), (6, 4.5)],
    ))
    plan = dividend_plan(task, frame.index)
    assert plan.amounts == {3: 5.0, 6: 4.5}
    assert plan.tax_rate == TAX
    adjusted = adjusted_frame(frame, plan)
    first = 1.0 - 5.0 / 100.0       # b3: предыдущее закрытие — 100
    second = 1.0 - 4.5 / 96.0       # b6: предыдущее закрытие — 96
    assert adjusted["Close"].iloc[0] == _tight(100.0 * first * second)
    assert adjusted["Close"].iloc[3] == _tight(95.5 * second)
    assert adjusted["Close"].iloc[5] == _tight(96.0 * second)
    assert adjusted["Close"].iloc[6] == 91.5
    assert adjusted["Close"].iloc[9] == 89.0
    assert adjusted["High"].iloc[0] == _tight(101.0 * first * second)
    assert adjusted["Low"].iloc[1] == _tight(99.0 * first * second)
    assert adjusted["Low"].iloc[2] == _tight(98.0 * first * second)
    assert list(adjusted["Volume"]) == list(frame["Volume"])
    assert list(adjusted.index) == list(frame.index)
    # без плана и без событий правила читают сырой ряд
    assert adjusted_frame(frame, None) is None
    empty = BacktestTask.model_validate(_task_with_dividends(
        REINVEST_ROW, ENTRY_ABOVE_50, EXIT_BELOW_90, [],
    ))
    assert adjusted_frame(frame, dividend_plan(empty, frame.index)) is None


# --- валидация конверта --------------------------------------------------------

def test_cash_passport_without_block_is_rejected():
    """Режим cash (умолчание), блока нет — отказ до расчёта: дивиденды не
    теряются молча."""
    task = _task(REINVEST_ROW, ENTRY_ABOVE_50, EXIT_BELOW_90, lot_size=10)
    del task["dividends"]
    with pytest.raises(ValidationError, match="нет блока дивидендов"):
        BacktestTask.model_validate(task)


def test_off_passport_with_block_is_rejected():
    task = _task_with_dividends(REINVEST_ROW, ENTRY_ABOVE_50, EXIT_BELOW_90,
                                [(3, 5.0)], corporate_actions=OFF)
    with pytest.raises(ValidationError, match="паспорт без дивидендов"):
        BacktestTask.model_validate(task)


def test_event_on_day_without_candle_is_rejected():
    task = _task_with_dividends(REINVEST_ROW, ENTRY_ABOVE_50, EXIT_BELOW_90,
                                [(3, 5.0)])
    task["dividends"]["events"][0]["date"] = "2015-01-10"  # суббота
    with pytest.raises(ValidationError, match="день без свечи"):
        BacktestTask.model_validate(task)


# --- позиция, открытая на последний бар ----------------------------------------

LAST_BAR_ROW = _row([
    _flat(100.0),                  # b0: первый бар сигнала не даёт
    _flat(100.0),                  # b1: сигнал входа
    *[_flat(100.0)] * 7,           # b2–b8 (вход по 100,05 — 990 бумаг)
    (95.5, 96.0, 95.0, 95.5),      # b9: ex-день, 5 ₽ — последний бар периода
])


def test_accrual_on_last_bar_goes_to_result_as_is():
    """Отсечка в последний бар: бара для реинвеста нет — начисление закрыто
    без покупки, остаток в капитале условного выхода по закрытию 95,5
    (продажа 95,45225, выручка 94497,7275, комиссия 94,4977275): 851,4505 +
    94497,7275 − 94,4977275 + 4306,5 = 99561,1802725. «Купить и держать» на
    этом ряду — те же вход, начисление и условный выход."""
    res = run_task(_task_with_dividends(
        LAST_BAR_ROW, ENTRY_ABOVE_50, None, [(9, 5.0)],
    ))
    (trade,) = res["trades"]
    assert trade["exit_date"] == _iso(9)
    assert trade["exit_price"] == _money(95.45225)
    assert trade["quantity"] == 990
    assert trade["dividends"] == _money(4306.5)
    assert trade["reinvested"] == 0
    assert trade["pnl"] == _money(99_561.1802725 - 100_000.0)
    (accrual,) = res["dividends"]["accruals"]
    assert accrual["reinvest_date"] is None
    assert accrual["residual"] == _money(4306.5)
    assert res["equity_curve"][-1]["equity"] == _money(99_561.1802725)
    assert res["metrics"]["total_return"] == _money(-0.004388197275)
    assert res["metrics"]["buyhold_return"] == _money(-0.004388197275)
    assert res["bar_signals"][-1]["position"] == 0


def test_warmup_event_scales_history_but_never_accrues():
    """Событие в прогреве (b3, 5 ₽): историю индикаторов приводит к шкале
    конца периода, но начисления не даёт — позиции до периода нет. Период —
    b4–b9: сигнал первого бара периода, вход по открытию 96 (1040 бумаг,
    единица 96,144048), отсечка b6 (4,5 ₽: нетто 4071,6), реинвест по 92
    (лот 40, 3685,52184, остаток 386,07816), выход по открытию 89 (1080
    бумаг, выручка 96071,94, комиссия 96,07194): 10,19008 + 96071,94 −
    96,07194 + 386,07816 = 96372,1363. События результата — только периода."""
    task = _task_with_dividends(
        REINVEST_ROW, ENTRY_ABOVE_50, EXIT_BELOW_90, [(3, 5.0), (6, 4.5)],
    )
    warm, period = REINVEST_ROW.iloc[:4], REINVEST_ROW.iloc[4:]
    task["candles"] = _block(period)
    task["warmup"] = _block(warm)
    task["passport"]["period"] = {
        "from": period.index[0].date().isoformat(),
        "to": period.index[-1].date().isoformat(),
    }
    task["key_rate"] = [
        {"date": day, "annual_rate_pct": 16.0}
        for day in period.index.strftime("%Y-%m-%d").tolist()
    ]
    res = run_task(task)

    assert res["equity_curve"][0]["date"] == _iso(4)
    assert [event["date"] for event in res["dividends"]["events"]] == [_iso(6)]
    assert [accrual["date"] for accrual in res["dividends"]["accruals"]] == [_iso(6)]
    (trade,) = res["trades"]
    assert trade["entry_date"] == _iso(5)
    assert trade["exit_date"] == _iso(9)
    assert trade["quantity"] == 1080
    assert trade["reinvested"] == 40
    assert trade["dividends"] == _money(4071.6)
    assert trade["pnl"] == _money(96_372.1363 - 100_000.0)
    assert res["dividends"]["dividends_net"] == _money(4071.6)
    (accrual,) = res["dividends"]["accruals"]
    assert accrual["reinvest_date"] == _iso(7)
    assert accrual["residual"] == _money(386.07816)


# --- соседние экс-дни: докупка по одной бумаге на открытии -------------------

def test_adjacent_ex_days_reinvest_one_lot_per_open():
    """Соседние экс-дни (дефект ревью вехи M9 монорепы): реинвест на
    открытии второго экс-дня тратил начисление ТОГО ЖЕ дня (обе выплаты
    сразу), а бенчмарк начислял второй дивиденд уже на докупленную бумагу.
    Конвенция: начисление — позиции, удержанной с предыдущего бара;
    на открытии тратятся только начисления строго раньше. Плоский ряд 100,
    капитал 1000, 10 бумаг, две выплаты по 10 ₽ без издержек и налога:
    по одной бумаге на каждом следующем открытии, финал 12 бумаг = +20 % —
    у стратегии и байхолда."""
    row = _row([
        _flat(100.0),                  # b0: первый бар сигнала не даёт
        _flat(100.0),                  # b1: сигнал входа
        _flat(100.0),                  # b2: вход 10 бумаг по 100, деньги 0
        _flat(100.0),                  # b3: ex-день 1 (10 ₽)
        _flat(100.0),                  # b4: ex-день 2 (10 ₽) + докупка 1 бумаги
        *[_flat(100.0)] * 5,           # b5: докупка 1 бумаги; b6–b9 держим
    ])
    task = _task(row, ENTRY_ABOVE_50, None,
                 capital=1000.0, lot_size=1,
                 costs={"commission_bp": 0.0, "slippage_bp": 0.0})
    task["dividends"] = {
        "tax_rate": 0.0,
        "events": [
            {"date": _iso(3), "amount": 10.0},
            {"date": _iso(4), "amount": 10.0},
        ],
        "snapshot_sha256": "f" * 64,
        "covered_from": "2014-01-01", "covered_to": "2016-12-31",
        "notes": [],
    }
    res = run_task(task)

    # стратегия: 10 → 11 на открытии b4 → 12 на открытии b5; выход конца
    # периода 12 × 100 = 1200 → +20 %
    (trade,) = res["trades"]
    assert trade["entry_date"] == _iso(2)
    assert trade["quantity"] == 12
    assert trade["reinvested"] == 2
    assert trade["dividends"] == _money(200.0)
    assert trade["exit_date"] == _iso(9)
    assert res["equity_curve"][-1]["equity"] == _money(1200.0)
    assert res["metrics"]["total_return"] == _money(0.2)
    assert res["metrics"]["buyhold_return"] == _money(0.2)
    positions = {s["date"]: s["position"] for s in res["bar_signals"]}
    assert [positions[_iso(bar)] for bar in (3, 4, 5, 9)] == [10, 11, 12, 0]

    # начисления: право у позиции с предыдущего бара (по 10 бумаг оба раза),
    # реинвесты — по одному на следующем открытии, второй ждёт b5
    first, second = res["dividends"]["accruals"]
    assert (first["date"], first["quantity"]) == (_iso(3), 10)
    assert (first["reinvest_date"], first["reinvest_quantity"]) == (_iso(4), 1)
    assert first["residual"] == _money(100.0)
    assert (second["date"], second["quantity"]) == (_iso(4), 10)
    assert (second["reinvest_date"], second["reinvest_quantity"]) == (_iso(5), 1)
    assert second["residual"] == _money(0.0)
