"""Брокер с приказом «купить по бюджету» и журналом приказов.

Решение владельца 2026-12-14 (веха M9): размер позиции в percent-режиме
считается по фактическому открытию целевого дня, а каждый приказ, который
не смог исполниться, попадает в журнал с причиной и числами — сигнал больше
не «сгорает» молча. Прежняя редакция считала размер по закрытию бара
сигнала, и брокер библиотеки отменял приказ целиком, если акция открылась
выше запаса на комиссию и проскальзывание: при 100 % капитала на утреннем
гэпе терялась половина входов.

Библиотека backtesting.py 0.6.6 не правится: `Backtest.run` строит брокера
из `Backtest._broker`, и `BudgetBacktest` подставляет туда `BudgetBroker`.
Брокер добавляет к библиотечному пять вещей:
- приказ входа в percent-режиме (`BudgetOrder`) несёт бюджет, а не размер:
  `size` вычисляется на открытии целевого дня — как реальный приказ «купить
  на сумму»; маржу, комиссию и открытие сделки по-прежнему проверяет и
  делает библиотечный `_process_orders`;
- приказ, которому бюджета нет даже на один лот, снимается до вызова
  библиотеки (её проверка маржи делила бы комиссию на нулевой размер);
- каждый приказ пишется в `journal` с исходом: исполнен, отменён брокером
  из-за нехватки средств (штучный режим) или не дошёл до исполнения;
- выход из сделки несёт симметричное проскальзывание (веха M9, этап 5):
  библиотека применяет спред только ко входу («adjustment was already made
  when buying») и закрывает сделки по сырой цене; `_reduce_trade` — единая
  точка всякого выхода — применяет к ней библиотечный же `_adjusted_price`:
  продажа дешевле на спред, комиссия выхода — от суммы исполнения;
- стоп по касанию внутри дня (решение владельца 2026-12-14): после
  исполнения приказов открытия `_process_stop_touch` проверяет минимум
  свечи против уровня «цена входа × (1 − percent/100)» и закрывает сделку
  в тот же бар — по уровню, а при открытии ниже уровня (гэп) — по
  открытию. Библиотечный стоп-приказ (`Trade.sl`) не подходит: ему нужен
  уровень при подаче, а здесь уровень — процент от цены входа, которая
  известен только на открытии;
- дивиденды (веха M9 монорепы, этап 8 — решение владельца): в ex-день
  сделка, открытая раньше этого бара, получает нетто-дивиденд в остаток
  (`_accrue_dividend` — до приказов открытия: продажа на открытии ex-дня
  право сохраняет); на открытии следующего бара остаток докупает целые лоты
  (`_reinvest`) — сделка увеличивается на месте, цена входа становится
  средневзвешенной, от неё считает стоп. Капитал библиотеки 0.6.6 —
  «cash + нереализованная прибыль»: цена входа из cash не списывается,
  выход приносит `trade.pl − комиссия`. Докупленные бумаги входят в эту
  модель только прибылью над средневзвешенной ценой, поэтому капитал по
  конвенции (остаток + стоимость докупленных бумаг по цене входа)
  библиотеке не виден: выход сливает в капитал библиотеки ту же величину
  `dividend_delta`, а обёртка правит кривую капитала по барам на
  `dividend_delta_by_bar` и дополняет PnL сделки нетто-дивидендами сделки
  целиком — стоимость докупки уже вычтена библиотекой (средневзвешенная
  цена и пересчитанная на закрытии комиссия входа).

Сведения дня решения хранятся на самом приказе (`Order.intent`), а не
в словаре по id: id освобождённого объекта интерпретатор переиспользует.
Приказы выхода библиотека создаёт сама, минуя `new_order` (`Trade.close`),
поэтому их день решения стратегия сообщает брокеру явным `note_exit`.

Формула размера и порядок операций — те же, что в векторной половине
(`engine_vector._order_size` монорепо): бюджет считается «капитал ×
percent / 100» (умножение вперёд деления), расхождение ловит gate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from functools import partial

from backtesting.backtesting import Backtest, Order, Trade, _Broker

from engine_bt.conventions import borrow_fee, stop_fill_raw, stop_level, stop_touched
from engine_bt.models import TaskRejected


def _order_side_label(order_or_side: BudgetOrder | Order | float) -> str:
    """Сторона приказа для журнала: лонг покупает, шорт продаёт (веха M11)."""
    size = (
        order_or_side.size
        if hasattr(order_or_side, "size") else order_or_side
    )
    return "buy" if size >= 0 else "sell"


@dataclass(frozen=True)
class OrderSizing:
    """Параметры приказа «по бюджету»: лот паспорта, ставки проскальзывания
    и комиссии (доли от суммы исполнения). Долю капитала приказ приносит с
    собой — она известна стратегии в день решения."""

    lot: int
    spread_rate: float
    commission_rate: float
    lots: dict[str, int] | None = None

    @property
    def cost_rate(self) -> float:
        """Совокупная ставка издержек против сырой цены — для справочных
        расчётов; база размера и резерва — `_unit_cost` (комиссия от цены
        исполнения, дефект ревью вехи M9 монорепы)."""
        return (1.0 + self.spread_rate) * (1.0 + self.commission_rate) - 1.0


def size_for_budget(budget: float, price: float, lot: int,
                    spread_rate: float, commission_rate: float) -> int:
    """Максимум лотов, которые бюджет покупает по цене `price`: делим
    бюджет на стоимость единицы приказа — цена с проскальзыванием плюс
    комиссия от суммы исполнения (та же база, что фактическое списание;
    прежде комиссия бралась от сырой цены, и приказ мог пройти проверку
    бюджета, но превысить капитал — дефект ревью вехи M9 монорепы)."""
    if budget <= 0:
        return 0
    unit = price * (1.0 + spread_rate) * (1.0 + commission_rate)
    return max(math.floor(budget / unit) // lot * lot, 0)


@dataclass(frozen=True)
class DividendPlan:
    """Дивиденды задачи для брокера: ex-день (номер бара ряда данных) →
    сумма на акцию до налога; ставка налога — доля."""

    amounts: dict[int, float]
    tax_rate: float


class BudgetOrder(Order):
    """Рыночный приказ входа «купить/продать по бюджету»: размер становится
    известен только на открытии целевого дня — его назначает брокер перед
    исполнением (`BudgetBroker._resolve_budget_orders`). Сторона приказа —
    направление входа стратегии: лонг покупает, шорт продаёт (веха M11)."""

    _size: float = 0.0

    def __init__(self, broker: BudgetBroker, budget: float | None,
                 side: float = 1.0) -> None:
        super().__init__(broker, side)  # знак — сторона; размер до открытия неизвестен
        self.budget = budget

    @property
    def size(self) -> float:
        return self._size

    @size.setter
    def size(self, value: float) -> None:
        self._size = float(value)


class BudgetBroker(_Broker):
    """Брокер библиотеки с приказом «по бюджету» и журналом приказов.
    Строится `BudgetBacktest`; стратегия подаёт вход через `place_entry`.
    С вехи M11 монорепы ведёт плату за заём и шорт (решения Д1–Д11 в
    decisions.md вехи M11 монорепы): шорт — продажа без позиции, стоп
    зеркальный, плата за заём на закрытии дня, маржин-коллы отключены."""

    def __init__(self, *, sizing: OrderSizing,
                 stop_percent: float | None = None,
                 dividends: DividendPlan | None = None,
                 key_rate: dict[date, float] | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._lot = sizing.lot
        self._sizing = sizing
        self.variable_lot = bool(sizing.lots and len(set(sizing.lots.values())) > 1)
        self._stop_percent = stop_percent
        """Процент стопа от цены входа (правило `stop(p)` паспорта); None —
        стопа в паспорте нет."""
        self._dividends = dividends
        """План дивидендов задачи; None — дивиденды отключены."""
        self._key_rate = key_rate or {}
        """Ряд ключевой ставки ЦБ (дата → годовые проценты): база ставки
        платы за заём (решение Д3, веха M11)."""
        self._borrow_last_day: date | None = None
        """Последний день начисления платы за заём текущей сделки:
        календарные дни считаются между барами с ценой."""
        self._loan = 0.0
        """Денежный заём лонга с плечом (веха M11, решение Д3): стоимость
        покупки сверх собственных средств на входе; фиксирован при открытии
        сделки и растёт только начисленной платой за заём — эквивалент
        отрицательного cash векторной половины (библиотека cash не
        одалживает: списывает комиссию, а стоимость позиции держит в
        сделке). У шорта долг — стоимость бумаг по mark, не здесь."""
        self._deal_borrow = 0.0
        """Плата за заём текущей сделки — уходит в её запись (нетто)."""
        self.dividend_accruals: list[dict] = []
        """Закрытые записи начислений — форма DividendAccrual контракта."""
        self.dividend_deals: list[dict] = []
        """Сделки с дивидендами: бар входа, нетто, реинвест, признак стопа в
        ex-день — обёртка дополняет ими библиотечную таблицу сделок.
        У шорта `net` — выплаченный дивиденд со знаком минус."""
        self.dividend_total_net = 0.0
        self.dividend_total_reinvested = 0
        self.dividend_delta_by_bar: dict[int, float] = {}
        """Поправка кривой капитала библиотеки по барам (`dividend_delta`)."""
        self._div_pending: list[dict] = []
        """Начисления ex-дней, ждущие реинвеста на открытии следующего бара."""
        self._div_pool = 0.0
        self._div_bought = 0.0
        self._deal_net = 0.0
        self._deal_reinvested = 0
        self.journal: list[dict] = []
        self.stop_touch_bar: int | None = None
        """Номер бара последнего срабатывания стопа по касанию; None — не
        срабатывал. Стратегия читает его в `next()`: день касания несёт
        сигнал выхода."""
        self._exit_signal_date: str | None = None
        """День решения приказа выхода, который стратегия подала последним:
        библиотека создаёт этот приказ без вызова `new_order`."""

    # --- подача приказов ----------------------------------------------------

    def place_entry(self, *, signal_date: date, ref_close: float, cash: float,
                    size: int | None, budget: float | None,
                    planned: int, side: str = "long") -> Order | None:
        """Приказ входа, поданный по закрытию бара сигнала. `size=None` —
        процентный режим: приказ «по бюджету», размер вычислит брокер на
        открытии; иначе явный размер (штучный режим, у шорта со знаком
        минус). Размер меньше лота — приказ не подаётся, отмена пишется
        в журнал сразу."""
        context = {
            "signal_date": signal_date.isoformat(), "ref_close": ref_close,
            "cash": cash, "budget": budget, "planned_quantity": planned,
        }
        order_side = 1.0 if side == "long" else -1.0
        if size is not None and size == 0:
            self.journal.append({
                "kind": "entry", "side": "buy" if side == "long" else "sell",
                "exec_date": None,
                "status": "cancelled", "reason": "size_below_lot",
                "quantity": 0, "price": None, "open_price": None, "cost": None,
                **context,
            })
            return None
        order = (
            self._enqueue_budget_order(budget, order_side)
            if size is None else super().new_order(size)
        )
        order.intent = context  # type: ignore[attr-defined]
        return order

    def note_exit(self, signal_date: date) -> None:
        """Стратегия подала выход (`position.close()`) по сигналу этого дня."""
        self._exit_signal_date = signal_date.isoformat()

    def _enqueue_budget_order(self, budget: float | None,
                              side: float = 1.0) -> BudgetOrder:
        """Как библиотечный `new_order` для самостоятельного рыночного
        приказа: при exclusive_orders новый приказ снимает прочие
        неконтингентные и закрывает открытые сделки."""
        order = BudgetOrder(self, budget, side)
        if self._exclusive_orders:
            for other in self.orders:
                if not other.is_contingent:
                    other.cancel()
            for trade in self.trades:
                trade.close()
        self.orders.append(order)
        return order

    # --- исполнение ---------------------------------------------------------

    @property
    def current_lot(self) -> int:
        return self._lot

    def next(self) -> None:
        """Шаг бара (переопределение библиотечного `Broker.next`, веха M11):
        то же исполнение приказов на открытии и запись equity, но (1) плата
        за заём начисляется по закрытию бара и (2) ликвидация при
        equity ≤ 0 отключена — маржин-коллы не моделируются (решение Д4
        в decisions.md вехи M11), капитал может уйти в минус и прогон
        продолжается по тем же формулам."""
        self.__dict__.pop(
            type(self)._position_unrealized_pl.func.__name__, None,
        )
        i = self._i = len(self._data) - 1
        self._process_orders()
        self._accrue_borrow_fee()
        self._equity[i] = self.equity

    def _accrue_borrow_fee(self) -> None:
        """Плата за заём по закрытию бара (решение Д3, веха M11): шорт —
        на полную стоимость позиции, лонг с плечом — на денежный заём
        (`_loan`, эквивалент отрицательного cash векторной половины);
        ставка = ключевая ставка дня + спред брокера, за календарные дни
        с предыдущего бара начисления. Списывается из cash (кривая
        капитала видит плату) и копится на сделку — обёртка дополнит ей
        PnL; плата увеличивает заём — проценты на проценты, как в
        векторной половине."""
        if not self.trades:
            self._deal_borrow = 0.0
            self._borrow_last_day = None
            self._loan = 0.0
            return
        trade = self.trades[0]
        mark = float(self._data._current_value("Close"))
        debt = (
            abs(int(trade.size)) * mark if trade.size < 0 else self._loan
        )
        if debt <= 0:
            return
        day = self._today()
        days = 1 if self._borrow_last_day is None \
            else (day - self._borrow_last_day).days
        try:
            rate_pct = self._key_rate[day]
        except KeyError as exc:
            raise TaskRejected(
                f"ряд ключевой ставки не покрывает день {day.isoformat()} "
                f"(плата за заём, веха M11)"
            ) from exc
        fee = borrow_fee(debt, rate_pct, days)
        self._cash -= fee
        self._deal_borrow += fee
        self._loan += fee if trade.size > 0 else 0.0
        self._borrow_last_day = day

    def _accrue_borrow_remaining(self, mark: float) -> None:
        """Хвост платы за заём при раннем закрытии сделки (Spec 7 ревью
        вехи M11 монорепы, синхронно с engine_vector._charge_borrow
        remaining=True): закрытие по сигналу на открытии или стопом внутри
        бара случается ДО начисления за этот бар — заём за прошедшие
        календарные дни с последней отметки (кроме уже начисленного дня
        отметки) не должен пропадать; у сделки без единой отметки (выход
        в день входа) начисления нет. Оценка долга — по цене закрытия
        сделки; ставка — ключевая ставка дня закрытия."""
        if not self.trades:
            return
        trade = self.trades[0]
        debt = abs(int(trade.size)) * mark if trade.size < 0 else self._loan
        if debt <= 0 or self._borrow_last_day is None:
            return
        day = self._today()
        days = (day - self._borrow_last_day).days - 1
        if days <= 0:
            return
        try:
            rate_pct = self._key_rate[day]
        except KeyError as exc:
            raise TaskRejected(
                f"ряд ключевой ставки не покрывает день {day.isoformat()} "
                f"(плата за заём, веха M11)"
            ) from exc
        fee = borrow_fee(debt, rate_pct, days)
        self._cash -= fee
        self._deal_borrow += fee
        self._loan += fee if trade.size > 0 else 0.0

    def _open_trade(self, price: float, size: int,
                    sl: float | None, tp: float | None,
                    time_index: int, tag: object) -> None:
        """Открытие сделки (переопределение библиотечного): у лонга с
        плечом фиксируется денежный заём — стоимость покупки сверх
        собственных средств брокера на момент входа (веха M11); у шорта
        долг считается от стоимости бумаг, заёма денег нет."""
        cash_before = self._cash
        super()._open_trade(price, size, sl, tp, time_index, tag)
        if size > 0:
            cost = price * abs(size)
            fee = cost * self._commission_relative
            self._loan = max(0.0, cost + fee - cash_before)
        else:
            self._loan = 0.0
        self._borrow_last_day = None

    def _process_orders(self) -> None:
        if self._sizing.lots:
            day = self._today().isoformat()
            # У прогрева нет лотов и нет позиций. Все даты периода проверены моделью.
            if day in self._sizing.lots:
                self._lot = self._sizing.lots[day]
                for trade in self.trades:
                    rest = abs(int(trade.size)) % self._lot
                    if rest:
                        raise TaskRejected(
                            f"{day}: позиция {trade.size}, лот {self._lot}, "
                            f"непродаваемый остаток {rest}"
                        )
        open_price = float(self._data._current_value("Open"))
        self._accrue_dividend()
        self._resolve_budget_orders(open_price)
        queued = list(self.orders)
        super()._process_orders()
        self._log_outcomes(queued, open_price)
        self._reinvest(open_price)
        self._process_stop_touch(open_price)
        # кривая капитала библиотеки не знает остатка — обёртка правит точки
        self.dividend_delta_by_bar[self._i] = self.dividend_delta

    @property
    def dividend_delta(self) -> float:
        """Разница между капиталом конвенции (капитал без позиции + остаток
        + позиция × цена) и библиотечным капиталом: остаток плюс стоимость
        докупленных на дивиденды бумаг по цене входа."""
        return self._div_pool + self._div_bought

    def _accrue_dividend(self) -> None:
        """ex-день (веха M9 монорепы, этап 8): до исполнения приказов
        открытия сделка, открытая раньше этого бара, получает
        `сумма × размер × (1 − ставка налога)` в остаток. Шорт (веха M11,
        решение Д5) дивиденд ПЛАТИТ: gross списывается из cash целиком
        (налогового вычета нет), в записи сделки — со знаком минус;
        остаток и реинвест — механика лонга, у шорта не заводятся."""
        if self._dividends is None:
            return
        amount = self._dividends.amounts.get(self._i)
        if amount is None or not self.trades:
            return
        quantity = int(self.trades[0].size)
        if quantity < 0:
            paid = amount * (-quantity)
            self._cash -= paid
            self._deal_net -= paid
            return
        gross = amount * quantity
        net = gross * (1.0 - self._dividends.tax_rate)
        self._div_pool += net
        self._deal_net += net
        self._div_pending.append({
            "bar": self._i, "date": self._today(), "amount": amount,
            "quantity": quantity, "gross": gross, "net": net,
        })

    def _reinvest(self, open_price: float) -> None:
        """Открытие бара после ex-дня: на ДОСТУПНЫЙ остаток (начисления
        ex-дней строго раньше этого бара; начисление самого бара ждёт
        следующего — соседние экс-дни, дефект ревью вехи M9 монорепы)
        докупается максимум целых лотов той же бумаги по стоимости единицы
        приказа входа (цена с проскальзыванием + комиссия); позиции после
        приказов дня нет — остаток уже слит в капитал. Сделка увеличивается
        на месте: размер и средневзвешенная цена входа, от которой считает
        стоп. Созревшие начисления закрываются одной покупкой (размер и
        стоимость — в записи последней отсечки, у прочих нули); на лот не
        хватило — записи закрываются с нулевым реинвестом, остаток копится."""
        if self._dividends is None or not self._div_pending:
            return
        due = [a for a in self._div_pending if a["bar"] < self._i]
        if not due or not self.trades:
            return
        trade = self.trades[0]
        fill = self._adjusted_price(trade.size, open_price)
        unit = fill * (1.0 + self._commission_relative)
        available = self._div_pool - sum(
            a["net"] for a in self._div_pending if a["bar"] >= self._i
        )
        extra = max(int(available // unit) // self._lot * self._lot, 0)
        # страховка от шума float на границе лота: доступный остаток не
        # становится отрицательным
        while extra > 0 and extra * unit > available:
            extra -= self._lot
        if extra:
            total = trade.size + extra
            self._div_pool -= extra * unit
            self._trades_cache_clear()
            trade._replace(
                size=total,
                entry_price=(trade.entry_price * trade.size + fill * extra) / total,
            )
            self._div_bought += fill * extra
            self._deal_reinvested += extra
        self._close_pending(today=self._today(), quantity=extra,
                            cost=extra * unit, due=due)

    def _close_pending(self, *, today, quantity: int, cost: float,
                       due: list[dict] | None = None) -> None:
        """Созревшие начисления (`due`) закрываются записью реинвеста;
        несозревшие остаются ждать следующего открытия. Без `due` —
        закрываются все (конец сделки/прогона)."""
        closing = list(self._div_pending) if due is None else due
        last = closing[-1]
        for accrual in closing:
            self.dividend_accruals.append({
                "date": accrual["date"].isoformat(), "amount": accrual["amount"],
                "quantity": accrual["quantity"], "gross": accrual["gross"],
                "net": accrual["net"], "reinvest_date": today.isoformat(),
                "reinvest_quantity": quantity if accrual is last else 0,
                "reinvest_cost": cost if accrual is last else 0.0,
                "residual": self._div_pool,
            })
        if due is None:
            self._div_pending.clear()
        else:
            due_bars = {id(accrual) for accrual in due}
            self._div_pending = [
                accrual for accrual in self._div_pending
                if id(accrual) not in due_bars
            ]

    def _release_dividends(self, trade: Trade) -> None:
        """Сделка закрывается целиком: ожидающие начисления остаются в
        остатке как есть, остаток уходит в капитал библиотеки, запись
        сделки с дивидендами и платой за заём — для таблицы сделок
        обёртки. Плата за заём (веха M11) уже списана из cash, в PnL
        библиотеки её нет — обёртка вычитает её из PnL отдельно от
        нетто-дивидендов."""
        self._settle_pending()
        self._cash += self.dividend_delta
        self.dividend_total_net += self._deal_net
        self.dividend_total_reinvested += self._deal_reinvested
        self.dividend_deals.append({
            "entry_bar": trade.entry_bar, "exit_bar": self._i,
            "net": self._deal_net, "borrow": self._deal_borrow,
            "reinvested": self._deal_reinvested,
            "exit_on_ex_date": False,
        })
        self._div_pool = 0.0
        self._div_bought = 0.0
        self._deal_net = 0.0
        self._deal_reinvested = 0
        self._deal_borrow = 0.0
        self._borrow_last_day = None
        self._loan = 0.0

    def settle_open_dividends(self) -> tuple[float, float, int]:
        """После прогона: позиция, открытая на последнем баре, закрывается
        обёрткой по правилу конца периода — минуя брокера. Начисления ex-дня
        последнего бара (бара для реинвеста не было) закрываются как есть.
        Возвращает (нетто-дивиденды, плата за заём, реинвест) открытой
        сделки: обёртка прибавляет дивиденды и вычитает плату из PnL
        (плата уже списана из cash, веха M11)."""
        self._settle_pending()
        result = (self._deal_net, self._deal_borrow, self._deal_reinvested)
        self._deal_net = 0.0
        self._deal_borrow = 0.0
        self._borrow_last_day = None
        return result

    def _settle_pending(self) -> None:
        """Начисления, не дождавшиеся реинвеста, — в закрытые записи как
        есть: реинвеста не было, остаток после начисления — его нетто."""
        for accrual in self._div_pending:
            self.dividend_accruals.append({
                "date": accrual["date"].isoformat(), "amount": accrual["amount"],
                "quantity": accrual["quantity"], "gross": accrual["gross"],
                "net": accrual["net"], "reinvest_date": None,
                "reinvest_quantity": 0, "reinvest_cost": 0.0,
                "residual": accrual["net"],
            })
        self._div_pending.clear()

    def _reduce_trade(self, trade: Trade, price: float, size: float,
                      time_index: int) -> None:
        """Всякий выход из сделки — с симметричным проскальзыванием (веха
        M9, этап 5): та же доля против позиции, что у входа. Библиотека
        применяет `_adjusted_price` только к приказам открытия, выход она
        закрывает по сырой цене; здесь цена выхода проходит через ту же
        библиотечную функцию — продажа дешевле на спред, комиссия выхода —
        от суммы исполнения (`_close_trade` считает её от переданной цены).
        Зеркально векторной половине (engine_vector._close_position).
        Полное закрытие сливает дивидендный остаток в капитал (веха M9
        монорепы, этап 8). Полное закрытие раньше начисления за этот бар
        сначала берёт хвост платы за заём (Spec 7 ревью вехи M11)."""
        if trade.size + size == 0:
            self._accrue_borrow_remaining(price)
            self._release_dividends(trade)
        super()._reduce_trade(
            trade, self._adjusted_price(size, price), size, time_index,
        )

    def _process_stop_touch(self, open_price: float) -> None:
        """Стоп по касанию после исполнения приказов открытия (решение
        владельца 2026-12-14, веха M9, этап 5): у каждой открытой сделки
        уровень от цены входа — лонг `× (1 − percent/100)`, шорт
        `× (1 + percent/100)` (веха M11, решение Д7); экстремум против
        позиции (лонг — минимум, шорт — максимум) коснулся уровня — выход
        в этот же бар по уровню, а если открытие уже за уровнем (гэп
        через стоп) — по открытию. Сделка, открытая на открытии
        этого же бара, тоже проверяется: робот ставит стоп сразу после
        покупки. Выход идёт через `_reduce_trade` тем же путём, что выход
        по правилу, — с симметричным спредом; запись журнала — с причиной
        `stop_touch`, день решения и исполнения — день касания."""
        if self._stop_percent is None:
            return
        low = float(self._data._current_value("Low"))
        high = float(self._data._current_value("High"))
        for trade in list(self.trades):
            side = "long" if trade.size > 0 else "short"
            level = stop_level(trade.entry_price, self._stop_percent, side)
            if not stop_touched(side, high, low, level):
                continue
            raw = stop_fill_raw(side, level, open_price)
            quantity = abs(int(trade.size))
            self._reduce_trade(trade, raw, -trade.size, self._i)
            on_ex_date = (
                self._dividends is not None and self.dividend_deals
                and self._i in self._dividends.amounts
            )
            if on_ex_date:
                # стоп в день отсечки — признак возможного ложного
                # срабатывания (SP-3): сырой гэп отсечки триггерит стоп
                # держателя, который дивиденд получил
                self.dividend_deals[-1]["exit_on_ex_date"] = True
            self.stop_touch_bar = self._i
            today = self._today().isoformat()
            self.journal.append({
                "kind": "exit",
                "side": "sell" if side == "long" else "buy",
                "exec_date": today,
                "signal_date": today, "status": "executed",
                "reason": "stop_touch", "quantity": quantity,
                "price": float(trade.exit_price),
                "exit_on_ex_date": on_ex_date,
                "ref_close": None, "open_price": None, "cost": None,
                "budget": None, "cash": None, "planned_quantity": None,
            })

    def _resolve_budget_orders(self, open_price: float) -> None:
        """Размер приказа «по бюджету» — по фактическому открытию целевого
        дня. Бюджета нет на один лот — приказ снимается с записью в журнале;
        иначе приказ получает размер (у шорта со знаком минус, веха M11),
        который брокер библиотеки проверяет маржой и исполняет."""
        for order in list(self.orders):
            if not isinstance(order, BudgetOrder) or abs(order.size) > 0:
                continue
            if order.budget is None:
                # Штучный приказ округляется один раз, на открытии исполнения.
                planned = order.intent["planned_quantity"] // self._lot * self._lot
                size = planned if order.is_long else -planned
            else:
                size = size_for_budget(order.budget, open_price, self._lot,
                                       self._sizing.spread_rate,
                                       self._sizing.commission_rate)
                if not order.is_long:
                    size = -size
                while size != 0 and not self._affordable(size, open_price):
                    size += self._lot if order.is_long else -self._lot
            if size == 0:
                self.orders.remove(order)
                self.journal.append({
                    "kind": "entry",
                    "side": "buy" if order.is_long else "sell",
                    "exec_date": self._today().isoformat(),
                    "status": "cancelled",
                    "reason": "size_below_lot" if order.budget is None else "budget_below_lot",
                    "quantity": 0, "price": None, "open_price": open_price,
                    "cost": self._unit_cost(self._lot, open_price) * self._lot,
                    **order.intent,
                })
                continue
            order.size = size

    def _log_outcomes(self, queued: list[Order], open_price: float) -> None:
        """Приказы, обработанные библиотекой на этом открытии, — в журнал:
        исполненные берут размер и цену из сделок брокера, не поданные в
        сделку — отмена «нехватка средств»."""
        opened = [t for t in self.trades if t.entry_bar == self._i]
        closed = [t for t in self.closed_trades if t.exit_bar == self._i]
        for order in queued:
            if order in self.orders:
                continue  # контингентный — библиотека оставила в очереди
            today = self._today().isoformat()
            if order.parent_trade is not None:
                trade = closed[-1]
                self.journal.append({
                    "kind": "exit",
                    # сторона выхода: лонг продаёт, шорт откупает (веха M11)
                    "side": "sell" if trade.size > 0 else "buy",
                    "exec_date": today,
                    "status": "executed", "reason": None,
                    "signal_date": self._exit_signal_date,
                    "quantity": int(abs(trade.size)),
                    "price": float(trade.exit_price), "ref_close": None,
                    "open_price": None, "cost": None, "budget": None,
                    "cash": None, "planned_quantity": None,
                })
                continue
            if opened:
                trade = opened[-1]
                quantity = abs(int(trade.size))
                self.journal.append({
                    "kind": "entry",
                    "side": "buy" if trade.size > 0 else "sell",
                    "exec_date": today,
                    "status": "executed", "reason": None,
                    "quantity": quantity, "price": float(trade.entry_price),
                    "open_price": open_price,
                    "cost": self._unit_cost(quantity, open_price) * quantity,
                    **order.intent,
                })
                continue
            # библиотека сняла приказ: стоимости не хватило (штучный режим)
            quantity = int(abs(order.size))
            self.journal.append({
                "kind": "entry",
                "side": "buy" if order.is_long else "sell",
                "exec_date": today,
                "status": "cancelled", "reason": "insufficient_funds",
                "quantity": 0, "price": None, "open_price": open_price,
                "cost": self._unit_cost(quantity, open_price) * quantity,
                **order.intent,
            })

    def expire_pending(self) -> None:
        """После прогона: приказы входа, не дошедшие до исполнения (сигнал
        в последний день), — в журнал со статусом «не исполнен»; очередь
        очищается. Неисполненный выход не записывается: позицию закрывает
        обёртка по правилу конца периода — эта запись и есть его исход."""
        for order in list(self.orders):
            if order.parent_trade is None:
                self.journal.append({
                    "kind": "entry",
                    "side": "buy" if order.is_long else "sell",
                    "exec_date": None,
                    "status": "expired", "reason": None, "quantity": 0,
                    "price": None, "open_price": None, "cost": None,
                    **order.intent,
                })
            self.orders.remove(order)

    # --- вспомогательное ----------------------------------------------------

    def _today(self) -> date:
        return self._data.index[-1].date()

    def _unit_cost(self, size: int, price: float) -> float:
        """Стоимость одной бумаги приказа: цена исполнения (с проскальзыванием)
        плюс комиссия от суммы исполнения — та же база, что фактическое
        списание `_open_trade` (комиссия входа библиотека берёт от
        скорректированной цены). Прежде проверка резерва и журнал брали
        комиссию от сырой цены (формула маржи backtesting.py), и приказ мог
        пройти проверку, но превысить капитал — дефект ревью вехи M9
        монорепы; сверка с векторной половиной (`engine_vector._order_cost`)
        ловит расхождение."""
        return self._adjusted_price(size, price) * (1.0 + self._commission_relative)

    def _affordable(self, size: int, price: float) -> bool:
        """Помещается ли приказ в маржу — то же условие, по которому
        библиотека снимает приказ (нехватка средств)."""
        return abs(size) * self._unit_cost(size, price) \
            <= self.margin_available * self._leverage


class BudgetBacktest(Backtest):
    """`Backtest` с брокером `BudgetBroker`: точка подмены — `Backtest._broker`
    (partial), из которого `run()` строит брокера на данных прогона.
    `stop_percent` — процент стопа паспорта (правило `stop(p)`), брокер
    проверяет касание внутри бара; `key_rate` — ряд ставки ЦБ для платы
    за заём (веха M11 монорепы)."""

    def __init__(self, *args, sizing: OrderSizing,
                 stop_percent: float | None = None,
                 dividends: DividendPlan | None = None,
                 key_rate: dict[date, float] | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._broker = partial(
            BudgetBroker, **self._broker.keywords, sizing=sizing,
            stop_percent=stop_percent, dividends=dividends, key_rate=key_rate,
        )


__all__ = [
    "BudgetBacktest",
    "BudgetBroker",
    "BudgetOrder",
    "DividendPlan",
    "OrderSizing",
    "size_for_budget",
]
