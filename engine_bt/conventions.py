"""Конвенции исполнения bt-половины — зеркало конвенций монорепо
(services/backtest/backtest/conventions.py), независимая копия без импорта
чужого кода (ст. I, II): расхождение ловят эталонные тесты и сверка (gate).
Добавляются только правила, которых требует bt-половина: стоп по касанию
(веха M9, этап 5) и плата за заём (веха M11 монорепы, решения Д3, Д7 в
decisions.md вехи M11).
"""

from __future__ import annotations

# --- плата за заём (веха M11 монорепы) ----------------------------------------

BASIS_POINTS = 10_000.0

BORROW_SPREAD_BP = 300.0
"""Спред брокера над ключевой ставкой ЦБ в плате за заём, б.п. годовых
(решение Д3 в decisions.md вехи M11 монорепы) — то же значение, что в
конвенциях монорепо; расхождение ловит сверка."""

BORROW_DAYS_IN_YEAR = 365.0
"""Календарных дней в году для платы за заём: заём платит и за выходные."""


def borrow_rate_annual(key_rate_pct: float) -> float:
    """Годовая ставка платы за заём в долях: (ключевая ставка + спред)/100."""
    spread_pct = BORROW_SPREAD_BP / BASIS_POINTS * 100.0
    return (key_rate_pct + spread_pct) / 100.0


def borrow_fee(debt: float, key_rate_pct: float, calendar_days: int) -> float:
    """Плата за заём за интервал: долг × годовая ставка / 365 × календарные
    дни. Долг ≤ 0 — платы нет."""
    if debt <= 0 or calendar_days <= 0:
        return 0.0
    return debt * borrow_rate_annual(key_rate_pct) / BORROW_DAYS_IN_YEAR * calendar_days


# --- стоп по касанию (веха M9, этап 5; шорт — веха M11) ------------------------


def stop_level(entry_price: float, percent: float, side: str) -> float:
    """Уровень стопа от фактической цены входа: лонг — цена входа ×
    (1 − percent/100), шорт — цена входа × (1 + percent/100)."""
    if side == "long":
        return entry_price * (1.0 - percent / 100.0)
    if side == "short":
        return entry_price * (1.0 + percent / 100.0)
    raise ValueError(f"неизвестная сторона позиции: {side!r}")


def stop_touched(side: str, high: float, low: float, level: float) -> bool:
    """Коснулся ли экстремум свечи уровня стопа: лонг — минимум low ≤
    уровень, шорт — максимум high ≥ уровень. Нестрогое сравнение."""
    if side == "long":
        return low <= level
    if side == "short":
        return high >= level
    raise ValueError(f"неизвестная сторона позиции: {side!r}")


def stop_fill_raw(side: str, level: float, open_price: float) -> float:
    """Сырая цена исполнения стопа в день касания: по уровню; открытие дня
    уже за уровнем (гэп) — по открытию, оно хуже уровня. Проскальзывание
    против позиции применяется в `_reduce_trade`."""
    if side == "long":
        return min(level, open_price)
    if side == "short":
        return max(level, open_price)
    raise ValueError(f"неизвестная сторона позиции: {side!r}")


__all__ = [
    "BORROW_DAYS_IN_YEAR",
    "BORROW_SPREAD_BP",
    "borrow_fee",
    "borrow_rate_annual",
    "stop_fill_raw",
    "stop_level",
    "stop_touched",
]
