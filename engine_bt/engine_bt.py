"""Обёртка backtesting.py: задача JSON → прогон → результат JSON.

Точка входа исполнения задачи бэктеста (репетиция контракта очереди):
валидация входа по пиннутой схеме, компиляция Strategy, прогон bt со
сверочными параметрами (комиссия и spread из б.п. паспорта), сбор сделок,
кривой капитала, сигналов и метрик в формат результата монорепо.

bt-семантика издержек (проверена прогоном 0.6.6): библиотека ухудшает
цену входа (buy: open*(1+spread)), выход закрывает по сырой цене. С вехи
M9 (этап 5) издержки симметричны: собственный брокер применяет spread
и к выходу (`BudgetBroker._reduce_trade`), комиссия — доля оборота на
обеих ногах. Векторная половина воспроизводит ту же семантику, поэтому
цены сделок обеих половин сходятся точно (ст. V).

Конечное состояние — правило 6 конвенций (END_OF_DATA_CLOSE): открытая
на конец периода позиция закрывается по ПОСЛЕДНЕМУ ЗАКРЫТИЮ как всякая
продажа — с проскальзыванием и комиссией выхода. Умолчание bt 0.6.6
(finalize_trades=True) закрывало по ОТКРЫТИЮ последнего бара — против
конвенции и векторной половины (факт 2026-11-26); обёртка закрывает
позицию сама (finalize_trades=False + синтетический выход) — правка
2026-12-01, решение владельца (правки engine-bt разрешены).

Журнал приказов (решение владельца 2026-12-14, веха M9): прогон идёт через
`BudgetBacktest` — брокер считает размер приказа «по бюджету» по
фактическому открытию целевого дня и ведёт журнал (engine_bt/broker.py);
обёртка дописывает в журнал неисполненные до конца периода приказы входа
и закрытие конца периода, затем сортирует записи по дню решения — тот же
порядок, что в векторной половине.

Стоп по касанию (решение владельца 2026-12-14, веха M9, этап 5): процент
стопа уходит брокеру (`stop_percent`), тот проверяет минимум свечи против
уровня после исполнения приказов открытия и закрывает сделку в тот же
бар с записью журнала `stop_touch`. Позиции, закрытой стопом в последний
бар, синтетическое закрытие конца периода уже не нужно.

Прогрев с запасом истории (веха M9, этап 2): блок `warmup` — бары строго
до периода. Обёртка ставит их впереди свечей периода в один ряд данных
backtesting.py (индикаторы — `Strategy.init` — считаются по всему ряду),
стратегия не подаёт приказов до начала периода (`compile_strategy`), а
кривая капитала и сигналы срезаются по периоду — результат той же формы,
что у векторной половины: ось — период.

Дивиденды (веха M9 монорепы, этап 8): блок `dividends` задачи — события
ex-дней с суммами до налога — назначается на бары ряда «прогрев + период»
и уходит брокеру (`DividendPlan`): начисление до приказов открытия ex-дня,
реинвест на открытии следующего бара (engine_bt/broker.py). Правила
стратегии читают дивиденд-скорректированный ряд (engine_bt/dividends.py),
исполнение и кривая капитала — сырые цены. Капитал библиотеки не видит
дивидендного остатка и стоимости докупленных бумаг — обёртка правит каждую
точку кривой на `dividend_delta_by_bar`, PnL сделки дополняет
нетто-дивидендами сделки. Начисления позиции, открытой на последнем баре,
не имеют бара для реинвеста — уходят в результат как есть. «Купить и
держать» считает те же начисления и реинвест (metrics_bt). Без блока
(паспорт `dividends: off`) результат несёт обязательную пометку.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from pydantic import ValidationError

from engine_bt.broker import BudgetBacktest, OrderSizing
from engine_bt.compiler_bt import compile_strategy
from engine_bt.dividends import adjusted_frame, dividend_plan
from engine_bt.metrics_bt import buyhold_return as bh_return
from engine_bt.metrics_bt import buyhold_with_dividends as bh_with_dividends
from engine_bt.metrics_bt import compute_all
from engine_bt.models import (
    DIVIDENDS_NOTE_OFF,
    DIVIDENDS_NOTE_ON,
    TASK_SCHEMA_VERSION,
    BacktestResult,
    BacktestTask,
    CandleData,
    DividendAccrual,
    DividendCoverage,
    DividendEvent,
    DividendInfo,
    OrderRecord,
    TaskRejected,
    Trade,
    validate_passport,
)


def _candles_frame(task: BacktestTask) -> pd.DataFrame:
    return _block_frame(task.candles)


def _block_frame(data: CandleData) -> pd.DataFrame:
    """Блок свечей (период или прогрев) → DataFrame в колонках bt."""
    index = pd.DatetimeIndex(pd.to_datetime(data.dates))
    return pd.DataFrame(
        {
            "Open": data.open,
            "High": data.high,
            "Low": data.low,
            "Close": data.close,
            # None (индекс, правило объёма) → NaN: bt 0.6.6 делает Volume
            # необязательной (при all-null сам глушит чтение в графиках),
            # расчёт объём не использует
            "Volume": [np.nan if v is None else v for v in data.volume],
        },
        index=index,
    )


def _with_defaults(passport: dict) -> dict:
    """Копия паспорта с умолчаниями DSL: costs необязателен, умолчания —
    10 б.п. комиссия и 5 б.п. проскальзывание (contracts.dsl.Costs, решение
    владельца 2026-11-25). Ревью M2 п. 4.3: сокращённый валидный паспорт
    даёт тот же результат, что паспорт с явными умолчаниями."""
    filled = dict(passport)
    costs = dict(filled.get("costs") or {})
    costs.setdefault("commission_bp", 10.0)
    costs.setdefault("slippage_bp", 5.0)
    filled["costs"] = costs
    return filled


COMMISSION_LIB_LIMIT_FRACTION = 0.1
"""Предел библиотеки backtesting 0.6.6: комиссия строго < 10% оборота
(assert в _Broker.__init__, 1000 б.п. == 0.1). Граница контракта DSL сужена
до «строго < 1000 б.п.» — решение владельца 2026-12-02 совместило её
с исполнимым пределом (ревью M2, п. 4.4); паспорт с ≥ 1000 б.п. отклоняет
валидация по пиннутой схеме (exclusiveMaximum), проверка ниже — страховка
путей мимо неё, а не падение библиотеки."""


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
    if task.schema_version != TASK_SCHEMA_VERSION:
        # ревью M2, п. 4.3: чужая версия конверта — явный отказ, как у
        # монорепо (execute._parse_task), не молчаливый разбор
        raise TaskRejected(
            f"несовпадение schema_version задачи: {task.schema_version!r}, "
            f"ожидается {TASK_SCHEMA_VERSION!r} — явный отказ"
        )
    validate_passport(task.passport)
    passport = _with_defaults(task.passport)
    if task.calendar is not None:
        period = passport["period"]
        if (task.calendar[0] < date.fromisoformat(period["from"])
                or task.calendar[-1] > date.fromisoformat(period["to"])):
            raise TaskRejected("календарь выходит за период паспорта")
    period_frame = _candles_frame(task)
    trade_from = pd.Timestamp(passport["period"]["from"])
    # ряд данных — прогрев + период: индикаторы видят историю до периода
    frame = (
        pd.concat([_block_frame(task.warmup), period_frame])
        if task.warmup is not None else period_frame
    )

    # дивиденды (веха M9 монорепы, этап 8): ex-дни → бары ряда; None —
    # в паспорте dividends: off. Правила видят скорректированный ряд
    plan = dividend_plan(task, frame.index)
    strategy_class = compile_strategy(passport, adjusted_frame(frame, plan))
    commission_bp = passport["costs"]["commission_bp"]
    spread_bp = passport["costs"]["slippage_bp"]
    commission = commission_bp / 10_000.0
    if commission >= COMMISSION_LIB_LIMIT_FRACTION:
        # страховка: >= 1000 б.п. отваливается раньше — на валидации
        # паспорта по пиннутой схеме (exclusiveMaximum, решение владельца
        # 2026-12-02); сюда попадают только пути мимо validate_passport,
        # где >= 1000 б.п. упало бы assert'ом библиотеки (код 1, пустой
        # stdout) — явный отказ задачи вместо этого
        raise TaskRejected(
            f"комиссия {commission_bp:g} б.п. — за границей контракта DSL "
            f"(строго < 1000 б.п.) и за исполнимым пределом библиотеки "
            f"backtesting 0.6.6 (ревью M2, п. 4.4)"
        )
    spread = spread_bp / 10_000.0
    capital = float(passport["capital"])
    lot = int(passport.get("lot_size", 1))
    stop_percent = (
        passport["exit"]["percent"]
        if passport.get("exit") and passport["exit"]["op"] == "stop"
        else None
    )

    bt = BudgetBacktest(
        frame, strategy_class, cash=capital, commission=commission,
        # плечо паспорта (веха M11, решение Д2): margin = 1/leverage —
        # библиотечная проверка маржи ослабляется тем же множителем, что
        # и проверка средств векторной половины; плата за заём — в брокере
        spread=spread, margin=1.0 / float(passport.get("leverage", 1.0)),
        trade_on_close=False, hedging=False,
        exclusive_orders=True, finalize_trades=False,
        # ставка издержек входа — то же выражение, что в векторной половине
        # (engine_vector._order_size): иначе границы лотов разойдутся на
        # последнем бите float
        sizing=OrderSizing(
            lot=lot, lots=task.lot_sizes,
            spread_rate=spread_bp / 10_000.0,
            commission_rate=commission_bp / 10_000.0,
        ),
        # стоп по касанию проверяет брокер — уровень считается от
        # фактической цены входа (веха M9, этап 5)
        stop_percent=stop_percent,
        # начисление и реинвест дивидендов — в брокере (этап 8)
        dividends=plan,
        # база ставки платы за заём (веха M11, решение Д3)
        key_rate={point.date: point.annual_rate_pct for point in task.key_rate},
    )
    stats = bt.run()
    strategy = stats["_strategy"]
    broker = strategy._broker
    # начисления позиции, открытой на последнем баре, не имеют бара для
    # реинвеста — закрываются как есть; счётчики сделки (нетто дивидендов,
    # плата за заём, реинвест — веха M11) — в итоги прогона
    open_net, open_borrow, open_reinvested = broker.settle_open_dividends()
    deals = {deal["exit_bar"]: deal for deal in broker.dividend_deals}

    # кривая и сигналы — только период: бары прогрева уходят из результата
    equity = stats["_equity_curve"]["Equity"]
    equity = equity[equity.index >= trade_from]
    if plan is not None:
        # капитал по конвенции = капитал библиотеки + дивидендный остаток +
        # стоимость докупленных бумаг (broker.dividend_delta)
        correction = pd.Series(
            [broker.dividend_delta_by_bar.get(bar, 0.0) for bar in range(len(frame))],
            index=frame.index,
        )
        equity = equity + correction.loc[equity.index]
    collector: pd.DataFrame = strategy.collector.full_series().loc[equity.index]
    last_close = float(period_frame["Close"].iloc[-1])

    trades = []
    for row in stats["_trades"].itertuples():
        deal = deals.get(int(row.ExitBar))
        # библиотечный PnL уже несёт базу докупленных бумаг (средневзвешенная
        # цена, пересчитанная комиссия входа) — нетто-дивиденды сделки
        # сверху, плата за заём вычитается (веха M11; плата уже списана
        # из cash, в библиотечном PnL её нет)
        deal_net = deal["net"] if deal else 0.0
        deal_borrow = deal["borrow"] if deal else 0.0
        trades.append(Trade(
            entry_date=row.EntryTime.date().isoformat(),
            entry_price=float(row.EntryPrice),
            exit_date=row.ExitTime.date().isoformat(),
            exit_price=float(row.ExitPrice),
            quantity=int(abs(row.Size)),
            commission=float(row.Commission),
            pnl=float(row.PnL) + deal_net - deal_borrow,
            dividends=deal_net,
            borrow_fees=deal_borrow,
            reinvested=deal["reinvested"] if deal else 0,
            exit_on_ex_date=deal["exit_on_ex_date"] if deal else False,
        ))

    exit_fee = 0.0
    exit_mark_loss = 0.0
    open_trades = strategy.trades  # открытая позиция в таблицу _trades не попадает
    if open_trades:
        # Правило 6 конвенций: выход по последнему закрытию как всякая
        # продажа — с симметричным проскальзыванием и комиссией выхода
        # (шорт откупает — исполнение дороже закрытия, веха M11); pnl и
        # итоговая точка кривой — как в векторной половине
        # (engine_vector, _close_position): pnl = (выход − вход)·размер −
        # обе комиссии. Инструмент один, exclusive_orders — открытая сделка
        # не больше одной.
        trade = open_trades[0]
        quantity = int(abs(trade.size))
        exit_price = last_close * (1.0 - spread if trade.size > 0 else 1.0 + spread)
        amount_out = exit_price * quantity
        fee_out = commission * amount_out
        fee_in = commission * float(trade.entry_price) * quantity
        pnl = (
            (exit_price - float(trade.entry_price)) * float(trade.size)
            - fee_out - fee_in
            # цена входа здесь средневзвешенная (с реинвестом): база
            # докупленных бумаг уже вычтена — нетто-дивиденды сделки сверху,
            # плата за заём вычитается (веха M11)
            + open_net - open_borrow
        )
        trades.append(Trade(
            entry_date=trade.entry_time.date().isoformat(),
            entry_price=float(trade.entry_price),
            exit_date=equity.index[-1].date().isoformat(),
            exit_price=exit_price,
            quantity=quantity,
            commission=fee_in + fee_out,
            pnl=pnl,
            dividends=open_net,
            borrow_fees=open_borrow,
            reinvested=open_reinvested,
        ))
        exit_fee = fee_out
        # последняя точка кривой библиотеки — отметка по сырой цене закрытия;
        # продажа дешевле на спред — разница уходит из капитала
        exit_mark_loss = (last_close - exit_price) * quantity

    equity_curve = [
        {"date": ts.date().isoformat(), "equity": float(value)}
        for ts, value in equity.items()
    ]
    if exit_fee or exit_mark_loss:
        # финальная точка — после закрытия позиции: отметка по закрытию
        # минус комиссия выхода и знаковая поправка проскальзывания выхода
        # (у лонга продажа дешевле закрытия — минус; у шорта откуп дороже
        # закрытия — плюс, веха M11); векторная половина: equity = cash
        mark_correction = (
            -exit_mark_loss if trade.size > 0 else exit_mark_loss
        )
        equity_curve[-1]["equity"] += mark_correction - exit_fee
    bar_signals = [
        {
            "date": ts.date().isoformat(),
            "entry_signal": bool(row.entry),
            "exit_signal": bool(row.exit),
            "position": int(row.position),
        }
        for ts, row in zip(equity.index, collector.itertuples(), strict=True)
    ]
    if open_trades:
        # ревью M2, п. 3.2: принудительное закрытие входит в итог дня —
        # последняя строка bar_signals несёт позицию 0 (контракт
        # BarSignal.position: «по итогам дня»); экспозиция считается по
        # тем же позициям: день закрытия не «в рынке» — единое правило
        # с обычным выходом (позиция в конце дня исполнения — 0)
        bar_signals[-1] = {**bar_signals[-1], "position": 0}

    # журнал приказов: не дошедшие до исполнения входы — «не исполнен»;
    # синтетическое закрытие конца периода — выход с пометкой причины
    broker.expire_pending()
    if open_trades:
        broker.journal.append({
            "kind": "exit",
            # сторона выхода: лонг продаёт, шорт откупает (веха M11)
            "side": "sell" if trade.size > 0 else "buy",
            "signal_date": equity.index[-1].date().isoformat(),
            "exec_date": equity.index[-1].date().isoformat(),
            "status": "executed", "reason": "period_end",
            "quantity": quantity, "price": exit_price,
        })
    orders = [
        OrderRecord(**entry) for entry in sorted(
            broker.journal, key=lambda entry: entry["signal_date"],
        )
    ]

    if task.calendar is not None:
        observed = {
            point["date"]: (point, signal)
            for point, signal in zip(equity_curve, bar_signals, strict=True)
        }
        equity_curve = []
        bar_signals = []
        mark, position = capital, 0
        for day in task.calendar:
            key = day.isoformat()
            if key in observed:
                point, signal = observed[key]
                mark, position = point["equity"], signal["position"]
            else:
                point = {"date": key, "equity": mark}
                signal = {
                    "date": key, "entry_signal": False, "exit_signal": False, "position": position,
                }
            equity_curve.append(point)
            bar_signals.append(signal)

    positions = [point["position"] for point in bar_signals]
    # «купить и держать» — по свечам периода (вход в первый день периода);
    # с дивидендами — те же начисление и реинвест, что у стратегии
    first_open = float(period_frame["Open"].iloc[0])
    last_close = float(period_frame["Close"].iloc[-1])
    if plan is None and task.lot_sizes is None:
        buyhold = bh_return(capital, first_open, last_close, lot, spread, commission)
    else:
        buyhold = bh_with_dividends(
            capital, period_frame["Open"].tolist(), period_frame["Close"].tolist(),
            [ts.date() for ts in period_frame.index], lot, spread, commission,
            {frame.index[bar].date(): amount for bar, amount in plan.amounts.items()
             if frame.index[bar] >= trade_from} if plan else {},
            plan.tax_rate if plan else 0.0, lots=task.lot_sizes,
        )
    metrics = compute_all(
        equity_curve=[(date.fromisoformat(point["date"]), point["equity"])
                      for point in equity_curve],
        trade_pnls=[float(t.pnl) for t in trades],
        positions=positions,
        capital=capital,
        buyhold=buyhold,
        key_rate={point.date: point.annual_rate_pct for point in task.key_rate},
    )

    dividend_info = None
    if plan is not None:
        block = task.dividends
        period_days = set(period_frame.index.date)
        covered_from = (
            block.covered_from.isoformat() if block.covered_from is not None else None
        )
        covered_to = (
            block.covered_to.isoformat() if block.covered_to is not None else None
        )
        dividend_info = DividendInfo(
            tax_rate=plan.tax_rate,
            # события периода (прогрев на начисления не влияет)
            events=[
                DividendEvent(date=event.date, amount=event.amount,
                              record_date=event.record_date)
                for event in block.events if event.date in period_days
            ],
            accruals=[DividendAccrual(**row) for row in broker.dividend_accruals],
            dividends_net=broker.dividend_total_net + open_net,
            reinvested=broker.dividend_total_reinvested + open_reinvested,
            coverage=DividendCoverage(
                snapshot_sha256=block.snapshot_sha256,
                covered_from=covered_from, covered_to=covered_to,
                notes=list(block.notes),
            ),
        )

    result = BacktestResult(
        user_id=task.user_id,
        data_slice_version=task.data_slice_version,
        trades=trades,
        equity_curve=equity_curve,
        bar_signals=bar_signals,
        orders=orders,
        metrics=metrics,
        dividends_included=plan is not None,
        dividends_note=DIVIDENDS_NOTE_ON if plan is not None else DIVIDENDS_NOTE_OFF,
        dividends=dividend_info,
    )
    # режим json: даты событий дивидендов — строками ISO (раннер пишет
    # результат в stdout как JSON)
    return result.model_dump(mode="json")


__all__ = ["TaskRejected", "run_task"]
