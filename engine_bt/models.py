"""Модели задачи и результата engine-bt — собственные pydantic-схемы.

Формат результата совместим с `backtest_result` монорепо (тот же набор
полей, обе половины сериализуются в одну модель — сверка этапа M2.4).
Никакой зависимости от кода монорепо: вход валидируется по пиннутой копии
`schemas/dsl-v1.schema.json` (ст. I, II); несовпадение `schema_version` —
явный отказ задачи, не молчаливый разбор (воспроизводимость входов, ст. VI).
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any, Literal

import jsonschema
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "dsl-v1.schema.json"
TASK_SCHEMA_VERSION = "task-v1"
RESULT_SCHEMA_VERSION = "result-1"
RUN_SCHEMA_VERSION = "run-1"
DSL_SCHEMA_VERSION = "1"
"""Версия схемы DSL, которую этот движок умеет исполнять; берётся из
пиннутой копии схемы (см. test_contract.py — копия сверяется с экспортом
монорепо)."""


class TaskRejected(ValueError):
    """Явный отказ задачи: чужая версия схемы, невалидный паспорт, битые
    свечи. Отказ — это контракт: монорепо показывает «не подтверждено»,
    а не подбирает интерпретацию (ст. IV, VI)."""


def load_pinned_schema() -> dict[str, Any]:
    if not SCHEMA_PATH.is_file():
        raise TaskRejected(
            f"пиннутая схема не найдена: {SCHEMA_PATH} — копия экспорта "
            "монорепо должна обновляться тем же коммитом"
        )
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def validate_passport(passport: dict[str, Any]) -> None:
    """Валидация паспорта по пиннутой JSON Schema + явные проверки,
    которые схема не переносит (порядок периода) и версии документа."""
    version = passport.get("schema_version")
    if version != DSL_SCHEMA_VERSION:
        raise TaskRejected(
            f"несовпадение schema_version: задача заявляет {version!r}, "
            f"движок исполняет только {DSL_SCHEMA_VERSION!r} — явный отказ"
        )
    schema = load_pinned_schema()
    try:
        jsonschema.Draft202012Validator(schema).validate(passport)
    except jsonschema.ValidationError as exc:
        path = "/".join(str(p) for p in exc.absolute_path)
        raise TaskRejected(
            f"паспорт не прошёл валидацию по пиннутой схеме "
            f"(schema v{DSL_SCHEMA_VERSION}) на {path or '<корень>'}: "
            f"{exc.message}"
        ) from exc
    period = passport.get("period", {})
    try:
        start = date.fromisoformat(period["from"])
        end = date.fromisoformat(period["to"])
    except (KeyError, ValueError) as exc:
        raise TaskRejected(f"некорректный период паспорта: {exc}") from exc
    if start > end:
        raise TaskRejected(
            f"начало периода позже конца: {period['from']} > {period['to']}"
        )


class CandleData(BaseModel):
    """Свечи внутри задачи (InMemory, v1): параллельные колонки, даты ISO.
    Цены скорректированы по сплитам (конвенция раздела 5). Колонка объёма —
    по правилу объёма (arch §5, решение владельца 2026-12-01): все значения
    положительны (акция) или все отсутствуют — None/NaN (индекс, сигнатура
    ответа сервиса данных для IMOEX); смешанная колонка или неположительное
    значение — явный отказ задачи."""

    model_config = ConfigDict(extra="forbid")

    dates: list[str] = Field(min_length=2)
    open: list[float]
    high: list[float]
    low: list[float]
    close: list[float]
    volume: list[float | None]

    @model_validator(mode="after")
    def _aligned(self) -> CandleData:
        lengths = {len(self.dates), len(self.open), len(self.high),
                   len(self.low), len(self.close), len(self.volume)}
        if len(lengths) != 1:
            raise TaskRejected(
                f"колонки свечей разной длины: {sorted(lengths)}"
            )
        for name, column in (("open", self.open), ("high", self.high),
                             ("low", self.low), ("close", self.close)):
            if any(not (v > 0) or math.isnan(v) for v in column):
                raise TaskRejected(
                    f"некорректная цена в колонке {name}: NaN, 0 или меньше"
                )
        missing = [v is None or math.isnan(v) for v in self.volume]
        if all(missing):
            pass  # индекс: объёмов нет — контроль ликвидности не выполняется
        elif any(missing):
            raise TaskRejected(
                "смешанная колонка объёма: часть значений есть, "
                "часть отсутствует"
            )
        elif any(v <= 0 for v in self.volume):
            raise TaskRejected(
                "нулевой или отрицательный объём — день неликвиден"
            )
        if len(set(self.dates)) != len(self.dates):
            # ревью M2, п. 4.6: повтор торгового дня — отказ до расчёта;
            # отсортированность дубли пропускает, поэтому отдельная
            # проверка уникальности
            raise TaskRejected(
                "дубли даты свечей: торговый день встречается дважды"
            )
        if self.dates != sorted(self.dates):
            raise TaskRejected("даты свечей не отсортированы")
        return self


class WarmupCandleData(CandleData):
    """Бары прогрева строго до периода (веха M9 монорепо, этап 2): та же
    форма и те же проверки, что у свечей; от одного бара. На этих барах
    считаются индикаторы, приказы не подаются — сделки и кривая капитала
    только внутри периода. Поле задачи аддитивное: задача без `warmup`
    считается как прежде (прогрев внутри периода)."""

    dates: list[str] = Field(min_length=1)


class KeyRateDay(BaseModel):
    """Запись ряда ключевой ставки ЦБ (веха M9 монорепо, этап 6, Р3):
    дата и годовая ставка в процентах — безрисковая ставка Шарпа."""

    model_config = ConfigDict(extra="forbid")

    date: date
    annual_rate_pct: float


class BacktestTask(BaseModel):
    """Задача бэктеста: паспорт (сырой dict — валидация по JSON Schema)
    + владелец прогона + свечи. Свечи внутри задачи — v1 (InMemory);
    REST к сервису данных — после M1, за тем же входом. `warmup` —
    необязательные бары прогрева до периода. `key_rate` — ряд ключевой
    ставки ЦБ по торговым дням оси исполнения: блок ОБЯЗАТЕЛЬНЫЙ,
    Sharpe без безрисковой ставки не считается (молчаливый rf=0 —
    дефект, который веха M9 этап 6 чинит)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = TASK_SCHEMA_VERSION
    user_id: str = Field(min_length=1)
    passport: dict[str, Any]
    data_slice_version: str = ""
    candles: CandleData
    calendar: list[date] | None = None
    warmup: WarmupCandleData | None = None
    key_rate: list[KeyRateDay]

    @field_validator("calendar", mode="before")
    @classmethod
    def _parse_calendar(cls, raw: Any) -> list[date]:
        if not isinstance(raw, list) or not raw:
            raise TaskRejected("календарь задачи: требуется непустой список дат")
        try:
            dates = [date.fromisoformat(day) for day in raw]
        except (TypeError, ValueError) as exc:
            raise TaskRejected("некорректные даты календаря задачи") from exc
        if any(raw_day != day.isoformat() for raw_day, day in zip(raw, dates, strict=True)):
            raise TaskRejected("даты календаря должны иметь формат YYYY-MM-DD")
        return dates

    @model_validator(mode="after")
    def _check_calendar(self) -> BacktestTask:
        if self.calendar is None:
            return self
        if self.calendar != sorted(set(self.calendar)):
            raise TaskRejected("даты календаря должны строго возрастать")
        if not set(map(date.fromisoformat, self.candles.dates)).issubset(self.calendar):
            raise TaskRejected("календарь не покрывает все даты свечей")
        return self

    @model_validator(mode="after")
    def _check_warmup(self) -> BacktestTask:
        """Прогрев — строго раньше начала периода и первой свечи периода;
        признак инструмента (объём есть у всех баров или нет ни у одного)
        один у обоих блоков."""
        if self.warmup is None:
            return self
        boundary = min(
            date.fromisoformat(self.candles.dates[0]),
            date.fromisoformat(self.passport["period"]["from"]),
        )
        if date.fromisoformat(self.warmup.dates[-1]) >= boundary:
            raise TaskRejected(
                "блок warmup: даты прогрева должны быть строго раньше начала "
                "периода и первой свечи периода"
            )
        warmup_missing = [v is None or math.isnan(v) for v in self.warmup.volume]
        candles_missing = [v is None or math.isnan(v) for v in self.candles.volume]
        if all(warmup_missing) != all(candles_missing):
            raise TaskRejected(
                "объём в блоке warmup расходится со свечами периода: "
                "отсутствует только в одном из блоков"
            )
        return self

    @model_validator(mode="after")
    def _check_key_rate(self) -> BacktestTask:
        """Ряд ставки: даты уникальны и по возрастанию, ставки конечны
        и положительны; ряд покрывает РОВНО ось исполнения (календарь,
        а без него — даты свечей): пропущенный торговый день или лишний
        день — отказ, воспроизводимость входов (ст. VI)."""
        days = [point.date for point in self.key_rate]
        if days != sorted(set(days)):
            raise TaskRejected(
                "блок key_rate: даты должны строго возрастать без повторов"
            )
        for point in self.key_rate:
            if not math.isfinite(point.annual_rate_pct) or point.annual_rate_pct <= 0:
                raise TaskRejected(
                    f"блок key_rate: некорректная ставка на {point.date.isoformat()}: "
                    f"{point.annual_rate_pct!r}"
                )
        axis = (
            set(self.calendar)
            if self.calendar is not None
            else {date.fromisoformat(day) for day in self.candles.dates}
        )
        covered = set(days)
        missing = sorted(axis - covered)
        if missing:
            raise TaskRejected(
                "ряд ключевой ставки не покрывает торговые дни: "
                + ", ".join(day.isoformat() for day in missing[:3])
            )
        extra = sorted(covered - axis)
        if extra:
            raise TaskRejected(
                "блок key_rate несёт дни вне оси исполнения задачи: "
                + ", ".join(day.isoformat() for day in extra[:3])
            )
        return self


# --- результат: формат, совместимый с contracts.backtest_result монорепо ----


class Trade(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry_date: str
    entry_price: float
    exit_date: str | None = None
    exit_price: float | None = None
    quantity: int = Field(ge=0)
    commission: float = Field(ge=0)
    pnl: float


class EquityPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: str
    equity: float


class BarSignal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: str
    entry_signal: bool
    exit_signal: bool
    position: int = Field(ge=0)


class OrderRecord(BaseModel):
    """Запись журнала приказов — та же форма, что `OrderRecord` в
    contracts.backtest_result монорепо (обе половины пишут журнал по одним
    правилам, сверку ведёт gate). Причина — кодом: текст для отчёта
    собирается из кода и чисел записи."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["entry", "exit"]
    side: Literal["buy", "sell"]
    signal_date: str
    exec_date: str | None = None
    status: Literal["executed", "cancelled", "expired"]
    quantity: int = Field(default=0, ge=0)
    price: float | None = None
    reason: (
        Literal["insufficient_funds", "budget_below_lot", "size_below_lot",
                "period_end", "stop_touch"]
        | None
    ) = None
    """stop_touch — выход по стопу от касания уровня внутри дня (веха M9,
    этап 5): исполнен в день касания, сигнал и исполнение — одна дата."""
    planned_quantity: int | None = Field(default=None, ge=0)
    ref_close: float | None = None
    open_price: float | None = None
    budget: float | None = Field(default=None, ge=0)
    cost: float | None = Field(default=None, ge=0)
    cash: float | None = Field(default=None, ge=0)


class Metrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_return: float
    cagr: float
    max_drawdown: float
    drawdown_start: str | None = None
    drawdown_end: str | None = None
    volatility: float
    sharpe: float | None = None
    """None — оценки нет: разброса дневных доходностей нет (веха M9
    монорепо, этап 3 — «нет оценки» вместо нуля)."""
    trades_count: int = Field(ge=0)
    win_rate: float | None = None
    """None — сделок нет, оценка невозможна (веха M9 монорепо, этап 3)."""
    exposure: float
    buyhold_return: float
    buyhold_diff: float


class GateTolerances(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capital_tolerance_pct: float = Field(default=0.1, gt=0, le=100)
    trades_tolerance: int = Field(default=1, ge=0, le=100)


class CrosscheckStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["pending", "verified", "not_verified"] = "pending"
    discrepancies: list[str] = Field(default_factory=list)
    tolerances: GateTolerances = GateTolerances()


class BacktestResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = RESULT_SCHEMA_VERSION
    user_id: str = Field(min_length=1)
    run_schema_version: str = RUN_SCHEMA_VERSION
    engine: Literal["vector", "engine-bt"] = "engine-bt"
    dividends_included: Literal[False] = False
    dividends_note: str = (
        "Метрики без дивидендов: дивиденды удалены из ISS, корректный учёт "
        "не обеспечен (architecture раздел 5)."
    )
    data_slice_version: str = ""
    trades: list[Trade] = Field(default_factory=list)
    equity_curve: list[EquityPoint] = Field(default_factory=list)
    bar_signals: list[BarSignal] = Field(default_factory=list)
    orders: list[OrderRecord] = Field(default_factory=list)
    metrics: Metrics
    crosscheck: CrosscheckStatus = CrosscheckStatus()


__all__ = [
    "DSL_SCHEMA_VERSION",
    "RESULT_SCHEMA_VERSION",
    "TASK_SCHEMA_VERSION",
    "BacktestResult",
    "BacktestTask",
    "BarSignal",
    "CandleData",
    "CrosscheckStatus",
    "EquityPoint",
    "GateTolerances",
    "Metrics",
    "OrderRecord",
    "TaskRejected",
    "Trade",
    "WarmupCandleData",
    "load_pinned_schema",
    "validate_passport",
]
