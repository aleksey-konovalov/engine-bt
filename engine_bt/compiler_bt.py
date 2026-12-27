"""Компилятор DSL → Strategy: тот же набор конструкций, что в DSL v1,
конвенции исполнения воспроизводятся здесь (исполнение по следующему
открытию, издержки в б.п., прогрев индикаторов, округление размера).
Неизвестное правило — явный отказ, не имитация понимания (ст. IV).

bt-механика сама даёт конвенцию «сигнал по закрытию t → исполнение по
открытию t+1»: приказ из `next()` исполняется брокером на открытии
следующего бара. Первый `next()` приходит на втором баре (библиотека
начинает прогон с бара 1) — сигнал закрытия первого бара не генерируется;
то же правило воспроизводит векторная половина (синхронизация половин).

Прогрев с запасом истории (веха M9 монорепо, этап 2): бары до периода
поступают отдельным блоком задачи и идут в ряд данных впереди свечей
периода — индикаторы на первом баре периода уже определены. До начала
периода стратегия приказов не подаёт (`trade_from`): сделки, кривая
капитала и сигналы — только внутри периода. Сигнал первого бара периода
возможен, если у него есть предыдущий бар; без прогрева первый бар ряда
(он же первый бар периода) сигнала не даёт — как прежде.

Размер позиции (редакция 2026-12-14 — решение владельца, веха M9;
заменила редакцию 2026-12-01 «размер от закрытия бара сигнала»):
- percent-режим: приказ несёт бюджет — капитал без позиции × percent / 100
  (умножение вперёд деления: двоичная дробь percent/100 до умножения теряла
  лот, 29 % давало 280 вместо 290 бумаг); размер вычисляет брокер в момент
  исполнения по фактическому открытию целевого дня — максимум лотов:
  round_lots(floor(бюджет / (open × (1 + slip + комиссия)/10000)), лот);
  fraction-путь библиотеки не используется (он не округляет к лотам);
- shares-режим: floor(штук) к лотам паспорта, приказ несёт явный размер
  `buy(size=N)`, как было;
- каждый приказ пишется в журнал с исходом (брокер, `engine_bt/broker.py`):
  бюджета нет на один лот или стоимости не хватило — приказ отменён с
  причиной и числами, сигнал не сгорает молча.

Стоп по касанию (решение владельца 2026-12-14, веха M9, этап 5): правило
`stop(p)` — единственное, что исполняется не на следующем открытии. Уровень
считается от фактической цены входа, поэтому проверяет его брокер после
исполнения приказов открытия (`BudgetBroker._process_stop_touch`): минимум
свечи коснулся уровня — сделка закрывается в тот же бар. Стратегия не
проверяет стоп по закрытию; её дело — пометить день касания сигналом
выхода (`broker.stop_touch_bar`) и не подавать вход на этом закрытии
(приоритет выхода, конвенция 3).

Дивиденды (веха M9 монорепы, этап 8): правила читают дивиденд-скорректированный
ряд (`engine_bt.dividends.adjusted_frame`) — бары до ex-дня приведены к шкале
конца периода, и отсечка не выглядит для индикатора обвалом; сырой ряд
остаётся у библиотеки — по нему исполняются приказы, считается бюджет, стоп
и кривая капитала.

Составное правило И и шорт (веха M11 монорепы, решения Д1, Д9 в
decisions.md вехи M11): И («and») — сигнал на баре, где истинны все условия;
`side: "short"` — вход продаёт без позиции (`sell`), выход откупает
(`position.close()`), позиции в сборщике сигналов со знаком.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from backtesting import Strategy

from engine_bt.broker import size_for_budget
from engine_bt.models import TaskRejected

SUPPORTED_INDICATORS = ("sma", "ema", "rsi", "momentum", "channel",
                        "price", "const")
SUPPORTED_RULES = ("cross_above", "cross_below",
                   "threshold_above", "threshold_below", "stop", "and")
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

    data — ряд цен: `Strategy.data` библиотеки (колонки Open/High/Low/Close
    и индекс) либо дивиденд-скорректированный DataFrame той же формы.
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
        if kind == "and":
            # И условий (веха M11): истинность всех детей на том же баре;
            # состав детей ограничен схемой (cross/threshold, без стопа)
            series = None
            for child in rule["all"]:
                child_signal = rule_series(child)
                series = child_signal if series is None else series & child_signal
            return series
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


def compile_strategy(passport: dict[str, Any],
                     indicator_frame: pd.DataFrame | None = None,
                     ) -> type[Strategy]:
    """Паспорт DSL (валидированный) → класс Strategy для backtesting.py.

    Класс собирается детерминированным кодом из паспорта — не код от LLM
    (ст. IV); исполнение правил — в `next()`, сигналы — side-effect.
    Приказы подаются с бара начала периода паспорта (`trade_from`): бары
    раньше него — прогрев индикаторов.

    `indicator_frame` — дивиденд-скорректированный ряд цен (веха M9 монорепы,
    этап 8): правила читают его вместо сырого ряда библиотеки — отсечка не
    выглядит для индикатора обвалом. Исполнение, бюджет, стоп и кривая
    капитала остаются на сырых ценах (`data`). None — правила читают сырой
    ряд (дивиденды выключены или событий нет)."""
    trade_from = pd.Timestamp(passport["period"]["from"])

    class CompiledStrategy(Strategy):
        def init(self) -> None:
            self.collector = SignalCollector(self.data.index)
            # правила видят скорректированный ряд, когда он задан
            source = self.data if indicator_frame is None else indicator_frame
            self._entry, self._exit, self._exit_kind = _rule_signals(
                source, passport["entry"], passport.get("exit"),
                self.data.index,
            )
            sizing = passport["position"]
            # доля капитала без позиции; бюджет приказа считается в next()
            # от капитала на закрытии сигнального бара, а размер — брокером
            # на открытии следующего (конвенция 5, редакция 2026-12-14);
            # percent хранится «сырым» — двоичная дробь percent/100
            # до умножения на капитал теряет точность (29 % → 289.99…,
            # двойной floor оставлял 280 вместо 290 бумаг — ревью M2, п.
            # 3.1); порядок фиксирован: (капитал × percent) / 100,
            # как в векторной половине (engine_vector._order_size)
            self._pct = (
                float(sizing["percent"])
                if sizing["mode"] == "percent" else None
            )
            self._shares = (
                sizing["shares"] if sizing["mode"] == "shares" else None
            )
            costs = passport["costs"]
            self._spread_rate = costs["slippage_bp"] / 10_000.0
            self._commission_rate = costs["commission_bp"] / 10_000.0
            # направление и плечо (веха M11): сторона входа и множитель
            # бюджета; умолчания совпадают с DSL v1 (long, без плеча)
            self._side = passport.get("side", "long")
            self._leverage = float(passport.get("leverage", 1.0))

        def _place_entry(self) -> None:
            """Приказ входа по закрытию текущего (сигнального) бара — через
            брокера (`BudgetBroker.place_entry`, он же ведёт журнал).

            percent — приказ «по бюджету»: бюджет = (капитал × percent) /
            100, размер вычислит брокер по открытию следующего бара; размер
            по закрытию уходит в журнал как расчётный. shares — явный
            целочисленный размер. Исполняет приказы библиотечный брокер на
            открытии следующего бара; отмена видна в журнале."""
            broker = self._broker
            close = float(self.data.Close[-1])
            cash = float(self.equity)
            day = self.data.index[-1].date()
            if cash <= 0:
                # Д4 (веха M11): капитал без позиции неположительный —
                # приказ с отрицательным бюджетом не строится; причина
                # и фактический знаковый остаток — в журнале (Spec 6 ревью
                # вехи M11 монорепы, синхронно с engine_vector)
                broker.journal.append({
                    "kind": "entry",
                    "side": "buy" if self._side == "long" else "sell",
                    "exec_date": None,
                    "status": "cancelled", "reason": "no_funds",
                    "quantity": 0, "price": None, "open_price": None,
                    "cost": None, "signal_date": day.isoformat(),
                    "ref_close": close, "cash": cash, "budget": None,
                    "planned_quantity": None,
                })
                return
            if self._pct is not None:
                # (капитал × percent) / 100 × плечо — умножение вперёд
                # деления: 100000 × 29 и 2900000/100 точны в двоичном
                # float, budget = 29000.0 ровно (не 28999.999…, ревью M2
                # п. 3.1); плечо — множитель бюджета (веха M11, решение Д2)
                budget = cash * self._pct / 100.0 * self._leverage
                broker.place_entry(
                    signal_date=day, ref_close=close, cash=cash,
                    size=None, budget=budget, side=self._side,
                    planned=size_for_budget(
                        budget, close, broker.current_lot,
                        self._spread_rate, self._commission_rate,
                    ),
                )
                return
            lot = broker.current_lot
            size = self._shares // lot * lot
            if not broker.variable_lot:
                # шорт несёт размер со знаком (веха M11); «меньше лота» —
                # по числу бумаг, не по знаку: -planned — валидный размер
                # шорта, ноль — реальный отказ штучного режима
                size = (size if self._side == "long" else -size) if size > 0 else 0
            else:
                size = None
            # справочный размер дня решения — число бумаг паспорта, без
            # округления к лотам
            broker.place_entry(
                signal_date=day, ref_close=close, cash=cash,
                size=size, budget=None, side=self._side, planned=self._shares,
            )

        def next(self) -> None:
            i = len(self.data) - 1
            if self.data.index[-1] < trade_from:
                # прогрев: правило на этом баре не исполняется, приказа нет;
                # строка сигналов заполняется пустой (префикс сборщика)
                return
            entry_signal = bool(self._entry.iloc[i])
            # стоп по касанию исполнен брокером внутри этого бара — день
            # касания несёт сигнал выхода; далее общий путь: позиция уже
            # закрыта, вход на этом закрытии не подаётся (конвенция 3)
            exit_signal = (bool(self._exit.iloc[i])
                           or self._broker.stop_touch_bar == i)
            self.collector.add(entry_signal, exit_signal,
                               int(self.position.size))
            if exit_signal:
                if self.position.size != 0:
                    # день решения — в журнал: библиотека создаёт приказ
                    # выхода сама (Trade.close), минуя new_order; у шорта
                    # размер отрицательный — закрывается так же (веха M11)
                    self._broker.note_exit(self.data.index[-1].date())
                    self.position.close()
                return
            if entry_signal and self.position.size == 0:
                self._place_entry()

    return CompiledStrategy


__all__ = ["SignalCollector", "compile_strategy"]
