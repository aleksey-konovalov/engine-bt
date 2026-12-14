"""Дивиденды bt-половины (веха M9 монорепы, этап 8) — конвенции расчёта.

Тот же текст конвенций, что у векторной половины и независимого расчёта
монорепы (docs/specs/backtest.md), написанный отдельно: расхождение ловят
Verification Gate и трёхсторонняя сверка, а не общая ошибка. Здесь — ряд
индикаторов и план брокера; начисление и реинвест исполняет брокер
(`engine_bt/broker.py`), «купить и держать» — `engine_bt/metrics_bt.py`.

- Индикаторы считаются по дивиденд-скорректированному ряду: для события
  (ex-день t, сумма D) все бары строго до t умножаются на `1 − D / C`, где
  C — сырое закрытие бара перед t ряда «прогрев + период»; события
  перемножаются, объём не меняется. Сделки, бюджет, стоп и кривая капитала
  — по сырым ценам: библиотека работает с сырым рядом, скорректированный
  ряд видят только правила стратегии (`compile_strategy`).
- События задачи назначаются на бары ряда по дате: ex-день обязан быть
  днём свечи (проверяет `BacktestTask`).
"""

from __future__ import annotations

import math

import pandas as pd

from engine_bt.broker import DividendPlan
from engine_bt.models import BacktestTask

PRICE_COLUMNS = ("Open", "High", "Low", "Close")


def dividend_plan(task: BacktestTask, index: pd.DatetimeIndex) -> DividendPlan | None:
    """Блок дивидендов задачи → план брокера: ex-день → номер бара ряда
    `index` («прогрев + период»). Нет блока (паспорт `dividends: off`) —
    None, дивиденды выключены."""
    block = task.dividends
    if block is None:
        return None
    positions = {ts.date(): position for position, ts in enumerate(index)}
    return DividendPlan(
        amounts={positions[event.date]: event.amount for event in block.events},
        tax_rate=block.tax_rate,
    )


def adjusted_frame(frame: pd.DataFrame, plan: DividendPlan | None) -> pd.DataFrame | None:
    """Ряд индикаторов: сырые цены × множитель — бары до ex-дня в шкале
    конца периода (последняя цена не меняется). Ex-день без предыдущего
    бара или с дивидендом не меньше цены в поправку не входит. Без событий
    — None: правила читают сырой ряд как есть."""
    if plan is None or not plan.amounts:
        return None
    factor = pd.Series(1.0, index=frame.index)
    closes = frame["Close"]
    for position in sorted(plan.amounts):
        amount = plan.amounts[position]
        if position == 0:
            continue
        previous = float(closes.iloc[position - 1])
        if not math.isfinite(previous) or previous <= 0 or amount >= previous:
            continue
        factor.iloc[:position] *= 1.0 - amount / previous
    adjusted = frame.copy()
    for column in PRICE_COLUMNS:
        adjusted[column] = frame[column] * factor
    return adjusted


__all__ = ["adjusted_frame", "dividend_plan"]
