"""Компилятор DSL → Strategy: тот же набор конструкций, что в DSL v1,
конвенции исполнения воспроизводятся здесь (исполнение по следующему
открытию, издержки в б.п., прогрев индикаторов, округление размера).
Неизвестное правило — явный отказ, не имитация понимания (ст. IV).

bt-механика сама даёт конвенцию «сигнал по закрытию t → исполнение по
открытию t+1»: приказ из `next()` исполняется брокером на открытии
следующего бара. Первый `next()` приходит на втором баре (библиотека
начинает прогон с бара 1) — сигнал закрытия первого бара не генерируется;
то же правило воспроизводит векторная половина (синхронизация половин).

Размер позиции (решение агента 2026-11-25 — к калибровке владельцем):
- percent — fraction-размер bt: количество = floor(доля маржи / (цена
  исполнения * (1 + spread + комиссия))) целых бумаг в момент исполнения;
- shares — floor(штук / лот) * лот целыми юнитами; при нехватке средств
  брокер отменяет приказ (векторная половина делает ту же проверку).
Лоты: библиотека округляет до целых бумаг — кратность лотам реализуется
передачей размера, кратного лотам (для percent-режима кратность
обеспечивается лотами = 1 в сверочных прогонах v1).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from backtesting import Strategy

from engine_bt.models import TaskRejected

SUPPORTED_INDICATORS = ("sma", "ema", "rsi", "momentum", "channel",
                        "price", "const")
SUPPORTED_RULES = ("cross_above", "cross_below",
                   "threshold_above", "threshold_below", "stop")
PRICE_FIELDS = {"open": "Open", "high": "High", "low": "Low", "close": "Close"}
FRACTION_EPS = 1e-9
"""Синхронный с векторной половиной срез бюджета: fraction bt строго < 1
(1.0 библиотека трактует как «1 юнит»); на идеально делящихся бюджетах
обе половины теряют 1 бумагу (~0.1%) — цена совместимости."""


class SignalCollector:
    """Сбор сигналов и позиции по барам (side-effect `next()`); бары до
    первого `next()` пост-обработка заполняет пустыми сигналами."""

    def __init__(self, index: pd.DatetimeIndex) -> None:
        self.index = index
        self.rows: list[tuple[bool, bool, int]] = []

    def add(self, entry: bool, exit_: bool, position: int) -> None:
        self.rows.append((entry, exit_, position))

    def full_series(self) -> pd.DataFrame:
        missing = len(self.index) - len(self.rows)
        if missing < 0:  # защита от двойного прогона
            raise TaskRejected("сигналов собрано больше, чем баров")
        prefix = [(False, False, 0)] * missing
        data = prefix + self.rows
        return pd.DataFrame(
            {
                "entry": [r[0] for r in data],
                "exit": [r[1] for r in data],
                "position": [r[2] for r in data],
            },
            index=self.index,
        )


def _operand_series(data, operand: dict[str, Any]) -> pd.Series:
    """Операнд DSL → Series значений по барам (форма — ровно один ключ).

    data — `Strategy.data`: колонки Open/High/Low/Close и индекс.
    """
    keys = set(operand.keys())
    if len(keys) != 1:
        raise TaskRejected(f"операнд должен иметь ровно один ключ: {operand}")
    kind, value = next(iter(operand.items()))
    close = pd.Series(data.Close, index=data.index)
    if kind == "sma":
        return close.rolling(int(value)).mean()
    if kind == "ema":
        return close.ewm(span=int(value), adjust=False).mean()
    if kind == "rsi":
        return _rsi(close, int(value))
    if kind == "momentum":
        return (close / close.shift(int(value)) - 1.0) * 100.0
    if kind == "channel":
        window = int(value["window"])
        source = pd.Series(data.High, index=data.index) \
            if value["band"] == "upper" \
            else pd.Series(data.Low, index=data.index)
        return source.rolling(window).max() \
            if value["band"] == "upper" else source.rolling(window).min()
    if kind == "price":
        if value not in PRICE_FIELDS:
            raise TaskRejected(f"неизвестное ценовое поле {value!r}")
        return pd.Series(getattr(data, PRICE_FIELDS[value]), index=data.index)
    if kind == "const":
        return pd.Series(float(value), index=data.index)
    raise TaskRejected(
        f"неизвестный оператор индикатора {kind!r} — явный отказ "
        f"(поддерживаются: {', '.join(SUPPORTED_INDICATORS)})"
    )


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False).mean()
    loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / window, adjust=False).mean()
    rs = gain / loss.where(loss != 0.0, other=float("nan"))
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.where(loss != 0.0, other=100.0)


def _rule_signals(data, entry_rule: dict[str, Any] | None,
                  exit_rule: dict[str, Any] | None,
                  index: pd.DatetimeIndex,
                  ) -> tuple[pd.Series, pd.Series, str | None]:
    """Формальная семантика операторов DSL v1 (без stop — он в next()).

    cross_above(A, B): prev(A) <= prev(B) и cur(A) > cur(B); ниже —
    зеркально; threshold_above(A, x): cur(A) > x; threshold_below: cur(A) < x.
    """
    if entry_rule is None:
        raise TaskRejected("паспорт без правила входа не исполняется")
    entry_kind = entry_rule["op"]
    exit_kind = exit_rule["op"] if exit_rule else None
    for kind in (entry_kind, exit_kind):
        if kind and kind not in SUPPORTED_RULES:
            raise TaskRejected(
                f"неизвестное правило {kind!r} — явный отказ "
                f"(поддерживаются: {', '.join(SUPPORTED_RULES)})"
            )
    if entry_kind == "stop":
        raise TaskRejected("стоп в правиле входа не поддерживается")

    def rule_series(rule: dict[str, Any]) -> pd.Series:
        kind = rule["op"]
        if kind in ("cross_above", "cross_below"):
            left = _operand_series(data, rule["left"])
            right = _operand_series(data, rule["right"])
            if kind == "cross_above":
                return (left.shift(1) <= right.shift(1)) & (left > right)
            return (left.shift(1) >= right.shift(1)) & (left < right)
        # threshold_above / threshold_below
        operand = _operand_series(data, rule["operand"])
        threshold = float(rule["threshold"])
        if kind == "threshold_above":
            return operand > threshold
        return operand < threshold

    entry = rule_series(entry_rule).fillna(False).astype(bool)
    exit_series = (
        rule_series(exit_rule).fillna(False).astype(bool)
        if exit_rule and exit_kind != "stop"
        else pd.Series(False, index=index)
    )
    return entry, exit_series, (exit_kind if exit_rule else None)


def compile_strategy(passport: dict[str, Any]) -> type[Strategy]:
    """Паспорт DSL (валидированный) → класс Strategy для backtesting.py.

    Класс собирается детерминированным кодом из паспорта — не код от LLM
    (ст. IV); исполнение правил — в `next()`, сигналы — side-effect.
    """

    class CompiledStrategy(Strategy):
        def init(self) -> None:
            self.collector = SignalCollector(self.data.index)
            self._entry, self._exit, self._exit_kind = _rule_signals(
                self.data, passport["entry"], passport.get("exit"),
                self.data.index,
            )
            sizing = passport["position"]
            # fraction строго < 1 — семантика bt (1.0 трактуется как
            # «1 юнит»); срез синхронен с векторной половиной
            self._pct = (sizing["percent"] / 100.0 * (1.0 - FRACTION_EPS)
                         if sizing["mode"] == "percent" else None)
            self._shares = (
                sizing["shares"] if sizing["mode"] == "shares" else None
            )
            lot = int(passport.get("lot_size", 1))
            self._lot = max(lot, 1)
            self._stop_percent = (
                passport["exit"]["percent"]
                if passport.get("exit") and passport["exit"]["op"] == "stop"
                else None
            )

        def _next_size(self) -> float:
            if self._pct is not None:
                return self._pct  # fraction — bt считает юниты сам
            qty = (self._shares // self._lot) * self._lot
            return max(qty, 0)

        def next(self) -> None:
            i = len(self.data) - 1
            entry_signal = bool(self._entry.iloc[i])
            exit_signal = bool(self._exit.iloc[i])
            # стоп-выход: закрытие <= цена входа * (1 - percent/100) —
            # сигнал закрытия этого бара, исполнение по открытию t+1
            if (self._stop_percent is not None and self.position.size > 0
                    and any(
                        self.data.Close[-1]
                        <= t.entry_price * (1.0 - self._stop_percent / 100.0)
                        for t in self.trades
                    )):
                exit_signal = True
            self.collector.add(entry_signal, exit_signal,
                               int(self.position.size))
            if exit_signal:
                if self.position.size > 0:
                    self.position.close()
                return
            if entry_signal and self.position.size == 0:
                size = self._next_size()
                if size > 0:
                    self.buy(size=size)

    return CompiledStrategy


__all__ = ["SignalCollector", "compile_strategy"]
