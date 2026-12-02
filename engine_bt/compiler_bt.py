"""Компилятор DSL → Strategy: тот же набор конструкций, что в DSL v1,
конвенции исполнения воспроизводятся здесь (исполнение по следующему
открытию, издержки в б.п., прогрев индикаторов, округление размера).
Неизвестное правило — явный отказ, не имитация понимания (ст. IV).

bt-механика сама даёт конвенцию «сигнал по закрытию t → исполнение по
открытию t+1»: приказ из `next()` исполняется брокером на открытии
следующего бара. Первый `next()` приходит на втором баре (библиотека
начинает прогон с бара 1) — сигнал закрытия первого бара не генерируется;
то же правило воспроизводит векторная половина (синхронизация половин).

Размер позиции (новая редакция конвенции 5 — решение владельца
2026-12-01, выравнивание семантики половин; прежнее решение агента
2026-11-25 «fraction + eps-срез — к калибровке» снято подтверждением):
- размер считается от ЗАКРЫТИЯ бара сигнала t (цена решения, наблюдаема
  к моменту приказа): percent — round_lots(floor(капитал без позиции ×
  percent/100 / (close_t × (1 + (slip + комиссия)/10000))), лот);
  shares — floor(штук) к лотам паспорта, как было;
- приказ несёт ЯВНЫЙ целочисленный размер `buy(size=N)` — fraction-путь
  библиотеки не используется (eps-срез бюджета существовал ради него и
  снят обеими половинами);
- исполнение — по открытию следующего бара с ценой; нехватка средств
  (гэп close_t → цена исполнения) отменяет приказ брокером bt
  (backtesting.py:1006: размер × (цена входа с проскальзыванием +
  комиссия от сырой цены открытия) > доступная маржа) — та же проверка
  в векторной половине, сигнал сгорает в обеих (для обоих режимов
  позиции); библиотека backtesting.py не трогается.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
from backtesting import Strategy

from engine_bt.models import TaskRejected

SUPPORTED_INDICATORS = ("sma", "ema", "rsi", "momentum", "channel",
                        "price", "const")
SUPPORTED_RULES = ("cross_above", "cross_below",
                   "threshold_above", "threshold_below", "stop")
PRICE_FIELDS = {"open": "Open", "high": "High", "low": "Low", "close": "Close"}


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
        # прогрев: значения до полного окна — NaN, сигнала нет (ревью M2,
        # п. 3.3); ewm рекурсивен от первого бара, min_periods гасит
        # значения до window наблюдений
        return close.ewm(
            span=int(value), adjust=False, min_periods=int(value)
        ).mean()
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
    """RSI с прогревом (ревью M2, п. 3.3): до window наблюдений усреднения
    gain/loss — NaN, значение индикатора отсутствует (нулевой убыток
    в прогреве не считается «RSI = 100»); после прогрева нулевой убыток
    даёт RSI 100 — стандартная семантика Wilder."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(
        alpha=1.0 / window, adjust=False, min_periods=window
    ).mean()
    loss = (-delta).clip(lower=0.0).ewm(
        alpha=1.0 / window, adjust=False, min_periods=window
    ).mean()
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
            # доля капитала без позиции; размер считается в next() от
            # закрытия сигнального бара (конвенция 5, редакция 2026-12-01);
            # percent хранится «сырым» — двоичная дробь percent/100
            # до умножения на капитал теряет точность (29 % → 289.99…,
            # двойной floor оставлял 280 вместо 290 бумаг — ревью M2, п.
            # 3.1); порядок фиксирован: (капитал × percent) / 100,
            # как в векторной половине (engine_vector._entry_quantity)
            self._pct = (
                float(sizing["percent"])
                if sizing["mode"] == "percent" else None
            )
            self._shares = (
                sizing["shares"] if sizing["mode"] == "shares" else None
            )
            costs = passport["costs"]
            self._cost_rate = (
                (costs["slippage_bp"] + costs["commission_bp"]) / 10_000.0
            )
            lot = int(passport.get("lot_size", 1))
            self._lot = max(lot, 1)
            self._stop_percent = (
                passport["exit"]["percent"]
                if passport.get("exit") and passport["exit"]["op"] == "stop"
                else None
            )

        def _next_size(self) -> int:
            """Размер входа от закрытия ТЕКУЩЕГО (сигнального) бара.

            percent — round_lots(floor(капитал без позиции × percent /
            (close_t × (1 + slip + комиссия))), лот паспорта); shares —
            floor к лотам паспорта. Приказ с этим целым размером исполняет
            брокер на открытии следующего бара; нехватка средств отменяет
            приказ (проверка брокера bt — синхронна с векторной половиной).
            """
            if self._pct is not None:
                # (капитал × percent) / 100 — умножение вперёд деления:
                # 100000 × 29 и 2900000/100 точны в двоичном float,
                # budget = 29000.0 ровно (не 28999.999…, ревью M2 п. 3.1)
                budget = self.equity * self._pct / 100.0
                eff = float(self.data.Close[-1]) * (1.0 + self._cost_rate)
                return max(math.floor(budget / eff) // self._lot
                           * self._lot, 0)
            return max((self._shares // self._lot) * self._lot, 0)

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
