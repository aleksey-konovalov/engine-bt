"""Метрики bt-половины — независимая реализация формул раздела 5.

Формулы совпадают с векторной половиной по определению (единый список
метрик roadmap M2), но написаны отдельно: две реализации одной формулы
защищают от общей ошибки понимания — расхождение ловит Verification Gate
(3.4). Аннуализация — 252 торговых дня (стартовая константа, к калибровке).
Метрики считаются из кривой капитала bt и сделок bt — числа bt-движка,
не библиотечные статистики (статистики bt используется для самопроверки).
"""

from __future__ import annotations

import itertools
import math
from datetime import date

from engine_bt.models import TaskRejected

ANNUALIZATION_DAYS = 252


def log_returns(equity: list[float]) -> list[float]:
    return [
        math.log(cur / prev)
        for prev, cur in itertools.pairwise(equity)
        if prev > 0 and cur > 0
    ]


def total_return(equity: list[float], capital: float) -> float:
    if not equity or capital <= 0:
        return 0.0
    return equity[-1] / capital - 1.0


def cagr(equity: list[float], capital: float) -> float:
    if len(equity) < 2 or capital <= 0 or equity[0] <= 0:
        return 0.0
    years = len(equity) / ANNUALIZATION_DAYS
    if equity[-1] <= 0:
        return -1.0
    return (equity[-1] / capital) ** (1.0 / years) - 1.0


def max_drawdown(equity: list[float]) -> tuple[float, int, int]:
    """(просадка, индекс пика, индекс дна); (0.0, 0, 0) для пустой/растущей."""
    if not equity:
        return 0.0, 0, 0
    peak = equity[0]
    peak_i = 0
    worst, worst_peak, worst_trough = 0.0, 0, 0
    for i, value in enumerate(equity):
        if value > peak:
            peak, peak_i = value, i
        if peak > 0:
            dd = value / peak - 1.0
            if dd < worst:
                worst, worst_peak, worst_trough = dd, peak_i, i
    return worst, worst_peak, worst_trough


def volatility(equity: list[float]) -> float:
    rets = log_returns(equity)
    if len(rets) < 2:
        return 0.0
    mean = sum(rets) / len(rets)
    var = sum((x - mean) ** 2 for x in rets) / (len(rets) - 1)
    return math.sqrt(var) * math.sqrt(ANNUALIZATION_DAYS)


def sharpe(
    equity_curve: list[tuple[date, float]], key_rate: dict[date, float],
) -> float | None:
    """Sharpe по избыточным доходностям (веха M9 монорепо, этап 6, Р3) —
    формула зеркальна vector-половине монорепо, расхождение ловит гейт:
    безрисковая — ключевая ставка ЦБ на день (годовая, %; key_rate:
    дата → проценты), дневная — ставка/252;
    excess_i = ln(E_i/E_{i-1}) − rate(date_i)/100/252;
    mean/std (ddof=1) × √252. Оценки нет (None, этап 3), когда у доходностей
    САМОЙ стратегии нет разброса (<2 точек или кривая капитала постоянная
    — на практике 0 сделок), независимо от смены ключевой ставки внутри
    окна (этап 7 вехи M9: прежде у постоянной кривой избыточная доходность
    «шумела» от одной смены ставки и стратегия без сделок получала Sharpe
    −26,3 на реальном ряде ЦБ), не ноль."""
    returns: list[float] = []
    excess: list[float] = []
    for (prev_day, prev), (cur_day, cur) in itertools.pairwise(equity_curve):
        if prev > 0 and cur > 0:
            try:
                rate = key_rate[cur_day]
            except KeyError as exc:
                raise ValueError(
                    f"ряд ключевой ставки не покрывает день {cur_day.isoformat()}"
                ) from exc
            log_return = math.log(cur / prev)
            returns.append(log_return)
            excess.append(log_return - rate / 100.0 / ANNUALIZATION_DAYS)
    if len(returns) < 2 or _sample_std(returns) == 0:
        return None
    std = _sample_std(excess)
    return None if std == 0 else (
        sum(excess) / len(excess) / std * math.sqrt(ANNUALIZATION_DAYS)
    )


def _sample_std(values: list[float]) -> float:
    """Выборочное стандартное отклонение (ddof=1)."""
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(var)


def win_rate(pnls: list[float]) -> float | None:
    if not pnls:
        return None
    return sum(1 for p in pnls if p > 0) / len(pnls)


def exposure(positions: list[int]) -> float:
    """Доля дней с ненулевой позицией; позиция со знаком (веха M11):
    и лонг, и шорт — «в рынке». Зеркало backtest.metrics.exposure."""
    if not positions:
        return 0.0
    return sum(1 for p in positions if p != 0) / len(positions)


def buyhold_return(capital: float, first_open: float, last_close: float,
                   lot: int, spread: float, commission: float) -> float:
    """«Купить и держать»: сопоставимые издержки — вход по первому
    открытию и условный выход по последнему закрытию, оба с симметричным
    проскальзыванием (веха M9, этап 5) и комиссией от суммы исполнения;
    floor до лотов, как у стратегии."""
    if first_open <= 0 or capital <= 0:
        return 0.0
    fill = first_open * (1.0 + spread)
    qty = int(capital / (fill * (1.0 + commission)) // lot) * lot
    if qty <= 0:
        return 0.0
    cash = capital - qty * fill - qty * fill * commission
    exit_fill = last_close * (1.0 - spread)
    end = cash + qty * exit_fill - qty * exit_fill * commission
    return end / capital - 1.0


def buyhold_with_dividends(capital: float, opens: list[float],
                           closes: list[float], days: list[date], lot: int,
                           spread: float, commission: float,
                           amounts: dict[date, float], tax_rate: float,
                           lots: dict[str, int] | None = None,
                           ) -> float:
    """«Купить и держать» с дивидендами (веха M9 монорепы, этап 8) — те же
    условия, что у стратегии: вход в первый день на максимум лотов с
    издержками, позиции с предыдущего бара в ex-день начисляется
    `сумма × количество × (1 − ставка налога)` — ДО докупки: покупка на
    открытии права на дивиденд этого дня не имеет (соседние экс-дни,
    дефект ревью вехи M9), остаток реинвестируется целыми лотами на
    открытии следующего бара — тратя только начисления строго раньше этого
    открытия, по стоимости единицы приказа входа, условный выход по
    последнему закрытию. amounts — события периода (день свечи → сумма на
    акцию до налога). Без событий — та же кривая, что `buyhold_return`."""
    if lots:
        lot = lots[days[0].isoformat()]
    first_open = opens[0]
    if first_open <= 0 or capital <= 0:
        return 0.0
    fill = first_open * (1.0 + spread)
    qty = int(capital / (fill * (1.0 + commission)) // lot) * lot
    if qty <= 0:
        return 0.0
    cash = capital - qty * fill - qty * fill * commission
    pool = 0.0
    pending: list[tuple[date, float]] = []
    for position, day in enumerate(days):
        if lots:
            lot = lots[day.isoformat()]
            if qty % lot:
                raise TaskRejected(
                    f"{day}: купить и держать, лот {lot}, непродаваемый остаток {qty % lot}"
                )
        if position > 0 and day in amounts:
            # начисление — до докупки: право у позиции с предыдущего бара
            net = amounts[day] * qty * (1.0 - tax_rate)
            pool += net
            pending.append((day, net))
        if pending and pending[0][0] < day:
            # реинвест на открытии этого бара — из начислений строго раньше
            unit = opens[position] * (1.0 + spread) * (1.0 + commission)
            available = pool - sum(
                net for accrual_day, net in pending if accrual_day >= day
            )
            extra = max(int(available // unit) // lot * lot, 0)
            while extra > 0 and extra * unit > available:
                extra -= lot
            pool -= extra * unit
            pending = [
                (accrual_day, net) for accrual_day, net in pending
                if accrual_day >= day
            ]
            qty += extra
    exit_fill = closes[-1] * (1.0 - spread)
    end = cash + pool + qty * exit_fill - qty * exit_fill * commission
    return end / capital - 1.0


def compute_all(equity_curve: list[tuple[date, float]],
                trade_pnls: list[float], positions: list[int],
                capital: float, buyhold: float,
                key_rate: dict[date, float]) -> dict[str, float | int | str | None]:
    """Метрики результата; sharpe/win_rate — None без данных (этап 3 вехи
    M9 монорепо): гейт сверяет None против None как равные. key_rate —
    ряд ключевой ставки ЦБ (дата → годовые проценты, этап 6): без него
    Sharpe не считается — ValueError."""
    eq = [e for _, e in equity_curve]
    dd, dd_start, dd_end = max_drawdown(eq)
    total = total_return(eq, capital)
    return {
        "total_return": total,
        "cagr": cagr(eq, capital),
        "max_drawdown": dd,
        "drawdown_start": equity_curve[dd_start][0].isoformat()
        if len(eq) > dd_start >= 0 else None,
        "drawdown_end": equity_curve[dd_end][0].isoformat()
        if len(eq) > dd_end >= 0 else None,
        "volatility": volatility(eq),
        "sharpe": sharpe(equity_curve, key_rate),
        "trades_count": len(trade_pnls),
        "win_rate": win_rate(trade_pnls),
        "exposure": exposure(positions),
        "buyhold_return": buyhold,
        "buyhold_diff": total - buyhold,
    }


__all__ = [
    "ANNUALIZATION_DAYS", "buyhold_return", "buyhold_with_dividends", "compute_all",
]
