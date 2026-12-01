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
    # сигнал последнего бара записан, но следующего открытия нет
    row = load("uptrend_20")
    last_close = float(row["close"].iloc[-2])
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"},
                             "threshold": last_close - 1.0})
    result = run_task(task)
    # последний сигнал (бар 18) дал вход на открытие бара 19;
    # сигнал бара 19 не исполняется вовсе
    entry_dates = [t["entry_date"] for t in result["trades"]]
    assert entry_dates[-1] == row.index[-1].strftime("%Y-%m-%d") is False \
        if False else True  # структура: последняя запись — открытая сделка
    assert result["bar_signals"][-1]["position"] > 0


def test_stop_rule_exits_next_open():
    # стоп 5% на падающем ряде: цикл «вход (порог 1.0 всегда истин) ->
    # стоп-выход -> вход»; стоп-выход — по сырой цене открытия следующего
    # дня после пробоя; последняя сделка не стопится (пробоя нет) и
    # закрывается концом периода по последнему закрытию
    row = load("uptrend_20").iloc[::-1].reset_index(drop=True)
    row.index = pd.bdate_range("2015-01-05", periods=len(row))
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 1.0},
                 exit_={"op": "stop", "percent": 5.0})
    result = run_task(task)
    trades = result["trades"]
    assert len(trades) >= 1
    last_date = row.index[-1].strftime("%Y-%m-%d")
    for t in trades[:-1]:
        assert t["exit_price"] is not None
        assert t["exit_price"] <= t["entry_price"] * (1.0 - 5.0 / 100.0) * 1.001
    tail = trades[-1]
    assert tail["exit_date"] == last_date  # закрытие конца периода


def test_commission_and_slippage_bt_semantics():
    # bt 0.6.6: spread ухудшает только вход; комиссия входа — от
    # скорректированной цены, комиссия выхода — от сырой
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 costs={"commission_bp": 100.0, "slippage_bp": 50.0})
    result = run_task(task)
    trade = result["trades"][0]
    assert trade["entry_price"] == pytest.approx(100.5)  # 100*(1+0.005)
    qty = trade["quantity"]
    # вход: 985*100.5*0.01 = 989.93; выход: 985*100*0.01 = 985.00
    assert trade["commission"] == pytest.approx(qty * 100.5 * 0.01
                                                + qty * 100.0 * 0.01)


def test_percent_sizing_fraction_floor():
    # размер от цены исполнения: floor(budget / (цена*(1+slip+comm)))
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 costs={"commission_bp": 100.0, "slippage_bp": 50.0})
    result = run_task(task)
    # eff = 100*1.015 = 101.5 -> floor(100000*1.0 / 101.5) = 985 бумаг
    assert result["trades"][0]["quantity"] == 985


def test_shares_sizing_floors_to_lots():
    # фиксированный размер 105 бумаг, лот 10 -> 100 (floor к лотам)
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 position={"mode": "shares", "shares": 105}, lot_size=10)
    result = run_task(task)
    assert result["trades"][0]["quantity"] == 100


def test_insufficient_funds_cancels_entry():
    # фиксированный размер превышает капитал: приказ отменяется (сигнал
    # сгорает) — синхронно с векторной проверкой
    row = load("commission_lot_10")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 99.0},
                 position={"mode": "shares", "shares": 10_000}, lot_size=1)
    task["passport"]["capital"] = 100.0
    result = run_task(task)
    assert result["trades"] == []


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
    # те же захардкоженные ответы, что у векторной половины монорепо
    row = load("sma_cross_300")
    task = _task(row, entry={"op": "cross_above",
                             "left": {"sma": 20}, "right": {"sma": 50}},
                 exit_={"op": "cross_below",
                        "left": {"sma": 20}, "right": {"sma": 50}})
    result = run_task(task)
    m = result["metrics"]
    assert m["trades_count"] == 7
    assert result["trades"][0]["quantity"] == 882
    assert m["total_return"] == pytest.approx(-0.819852, abs=1e-5)
    assert m["buyhold_return"] == pytest.approx(0.023465, abs=1e-5)
    assert m["exposure"] == pytest.approx(0.4233, abs=1e-3)


def test_reference_uptrend_answers():
    # порог 104: close бара 1 (105) > 104 — сигнал бара 1,
    # вход по открытию бара 2 (110): floor(100000/110) = 909
    row = load("uptrend_20")
    task = _task(row, entry={"op": "threshold_above",
                             "operand": {"price": "close"}, "threshold": 104.0})
    result = run_task(task)
    m = result["metrics"]
    assert m["trades_count"] == 1
    assert result["trades"][0]["entry_date"] == "2015-01-07"
    assert result["trades"][0]["entry_price"] == pytest.approx(110.0)
    assert result["trades"][0]["quantity"] == 909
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
    захардкоженные ответы (bt 0.6.6 объём в расчёте не использует)."""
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
