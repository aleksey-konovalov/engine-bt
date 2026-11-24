"""Обёртка backtesting.py: задача JSON → прогон → результат JSON.

Точка входа исполнения задачи бэктеста (репетиция контракта очереди):
валидация входа по пиннутой схеме, компиляция Strategy, прогон bt со
сверочными параметрами (комиссия и spread из б.п. паспорта), сбор сделок,
кривой капитала, сигналов и метрик в формат результата монорепо.

bt-семантика издержек (проверена прогоном 0.6.6): spread ухудшает цену
входа (buy: open*(1+spread)), выход по сырой цене; комиссия — доля оборота
на обеих ногах. Векторная половина воспроизводит ту же семантику, поэтому
цены сделок обеих половин сходятся точно (ст. V).
"""

from __future__ import annotations

import pandas as pd
from pydantic import ValidationError

from engine_bt.compiler_bt import compile_strategy
from engine_bt.metrics_bt import buyhold_return as bh_return
from engine_bt.metrics_bt import compute_all
from engine_bt.models import (
    BacktestResult,
    BacktestTask,
    TaskRejected,
    Trade,
    validate_passport,
)


def _candles_frame(task: BacktestTask) -> pd.DataFrame:
    data = task.candles
    index = pd.DatetimeIndex(pd.to_datetime(data.dates))
    return pd.DataFrame(
        {
            "Open": data.open,
            "High": data.high,
            "Low": data.low,
            "Close": data.close,
            "Volume": data.volume,
        },
        index=index,
    )


def run_task(task_payload: dict) -> dict:
    """Исполнить задачу бэктеста и вернуть результат в формате контракта.

    Ошибки входа (pydantic-валидация, чужая версия схемы, битые свечи)
    сводятся к TaskRejected — явному отказу задачи."""
    try:
        task = BacktestTask.model_validate(task_payload)
    except ValidationError as exc:
        raise TaskRejected(
            f"задача не прошла структурную валидацию: {exc}"
        ) from exc
    validate_passport(task.passport)
    frame = _candles_frame(task)

    from backtesting import Backtest

    strategy_class = compile_strategy(task.passport)
    commission = task.passport["costs"]["commission_bp"] / 10_000.0
    spread = task.passport["costs"]["slippage_bp"] / 10_000.0
    capital = float(task.passport["capital"])
    lot = int(task.passport.get("lot_size", 1))

    bt = Backtest(
        frame, strategy_class, cash=capital, commission=commission,
        spread=spread, margin=1.0, trade_on_close=False, hedging=False,
        exclusive_orders=True, finalize_trades=True,
    )
    stats = bt.run()
    strategy = stats["_strategy"]
    collector: pd.DataFrame = strategy.collector.full_series()

    trades = [
        Trade(
            entry_date=row.EntryTime.date().isoformat(),
            entry_price=float(row.EntryPrice),
            exit_date=row.ExitTime.date().isoformat() if row.ExitTime else None,
            exit_price=float(row.ExitPrice) if row.ExitPrice else None,
            quantity=int(abs(row.Size)),
            commission=float(row.Commission) if row.Commission == row.Commission else 0.0,
            pnl=float(row.PnL),
        )
        for row in stats["_trades"].itertuples()
    ]

    equity = stats["_equity_curve"]["Equity"]
    equity_curve = [
        {"date": ts.date().isoformat(), "equity": float(value)}
        for ts, value in equity.items()
    ]
    bar_signals = [
        {
            "date": ts.date().isoformat(),
            "entry_signal": bool(row.entry),
            "exit_signal": bool(row.exit),
            "position": int(row.position),
        }
        for ts, row in zip(equity.index, collector.itertuples(), strict=True)
    ]

    positions = [int(row.position) for row in collector.itertuples()]
    first_open = float(frame["Open"].iloc[0])
    last_close = float(frame["Close"].iloc[-1])
    buyhold = bh_return(capital, first_open, last_close, lot, spread, commission)
    metrics = compute_all(
        equity_curve=[(ts.date(), float(v)) for ts, v in equity.items()],
        trade_pnls=[float(t.pnl) for t in trades],
        positions=positions,
        capital=capital,
        buyhold=buyhold,
    )

    result = BacktestResult(
        user_id=task.user_id,
        data_slice_version=task.data_slice_version,
        trades=trades,
        equity_curve=equity_curve,
        bar_signals=bar_signals,
        metrics=metrics,
    )
    return result.model_dump()


__all__ = ["TaskRejected", "run_task"]
