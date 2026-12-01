#!/usr/bin/env python3
"""Генератор эталонных синтетических рядов — один источник для двух репо.

Запуск из корня монорепо:

    uv run python tests/synthetic/generate.py

Ряды детерминированы (формулы, без случайности) — повторный запуск даёт
байт-в-байт те же CSV. Копия скрипта живёт в engine-bt (stage-3.5): оба репо
генерируют идентичные ряды, ожидания захардкожены в тестах обеих сторон
одинаково; расхождение ловит сверка (gate), а не синхронизация файлов.

Каждый ряд проверяет ровно одно правило (stage-2.4):

- uptrend_20        — вход в первый день, рост: buy&hold и total_return;
- commission_lot_10 — лоты и округление вниз (капитал между лотами);
- missing_bar_10    — пропуск бара: перенос исполнения на день с ценой;
- zero_volume_10    — нулевой объём: понятная ошибка качества;
- split_adjusted_20 — скорректированные по сплиту цены: сделки не ломаются;
- boundary_step_10  — ступенька цен: строгое неравенство пересечения;
- sma_cross_300     — волна для SMA-пересечений (золотой кейс 4.2);
- index_sma_300     — та же волна с объёмом null у всех баров (сигнатура
  индекса, правило объёма arch §5): пересечения со сделками;
- index_flat_10     — flat 100 с объёмом null: индекс без сделок.

CSV: date,open,high,low,close,volume; date — индекс datetime64 (ISO),
цены скорректированы по сплитам (конвенция раздела 5). Пустая ячейка
объёма при чтении — NaN (значение отсутствует, индекс).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

MANIFEST: dict[str, str] = {
    "uptrend_20": "линейный рост 100+5i, 20 торговых дней",
    "commission_lot_10": "flat 100, 10 дней — лоты и округление",
    "missing_bar_10": "flat 100, 10 дней календаря, нет бара дня 5",
    "zero_volume_10": "flat 100, объём 0 в день 3 — ошибка качества",
    "split_adjusted_20": "flat 50 — ряд после сплит-коррекции 2:1",
    "boundary_step_10": "ступенька 100 -> 105 на день 5",
    "sma_cross_300": "синусоида 100±15, период 40, 300 дней",
    "index_sma_300": "та же синусоида, объём null у всех баров — индекс со сделками",
    "index_flat_10": "flat 100, объём null — индекс без сделок",
}


def _business_days(n: int, start: str = "2015-01-05") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def _frame(idx: pd.DatetimeIndex, prices: list[float], volumes: list[float] | None = None) -> pd.DataFrame:
    n = len(idx)
    assert len(prices) == n
    if volumes is None:
        volumes = [10_000.0] * n
    return pd.DataFrame(
        {
            "open": prices,
            "high": prices,
            "low": prices,
            "close": prices,
            "volume": volumes,
        },
        index=idx,
    )


def uptrend_20() -> pd.DataFrame:
    idx = _business_days(20)
    prices = [100.0 + 5.0 * i for i in range(20)]
    return _frame(idx, prices)


def commission_lot_10() -> pd.DataFrame:
    return _frame(_business_days(10), [100.0] * 10)


def missing_bar_10() -> pd.DataFrame:
    idx = _business_days(10)
    return _frame(idx, [100.0] * 10).drop(idx[5])


def zero_volume_10() -> pd.DataFrame:
    idx = _business_days(10)
    volumes = [10_000.0] * 10
    volumes[3] = 0.0
    return _frame(idx, [100.0] * 10, volumes)


def split_adjusted_20() -> pd.DataFrame:
    # сырой ряд был: 100 до сплита, 50 после; коррекция задним числом x0.5
    # убирает разрыв — эталон содержит скорректированный (гладкий) ряд
    return _frame(_business_days(20), [50.0] * 20)


def boundary_step_10() -> pd.DataFrame:
    idx = _business_days(10)
    prices = [100.0] * 5 + [105.0] * 5
    return _frame(idx, prices)


def sma_cross_300() -> pd.DataFrame:
    idx = _business_days(300)
    prices = [100.0 + 15.0 * math_sin_2pi(i / 40.0) for i in range(300)]
    return _frame(idx, prices)


def index_sma_300() -> pd.DataFrame:
    # тот же ценовой путь, что sma_cross_300, но объём отсутствует у всех
    # баров — сигнатура индекса (в CSV пустые ячейки → NaN при чтении)
    idx = _business_days(300)
    prices = [100.0 + 15.0 * math_sin_2pi(i / 40.0) for i in range(300)]
    return _frame(idx, prices, volumes=[float("nan")] * 300)


def index_flat_10() -> pd.DataFrame:
    # flat 100 без объёма: SMA 20/50 совпадают — пересечений и сделок нет
    return _frame(_business_days(10), [100.0] * 10, volumes=[float("nan")] * 10)


def math_sin_2pi(x: float) -> float:
    import math

    return math.sin(2.0 * math.pi * x)


GENERATORS = {
    "uptrend_20": uptrend_20,
    "commission_lot_10": commission_lot_10,
    "missing_bar_10": missing_bar_10,
    "zero_volume_10": zero_volume_10,
    "split_adjusted_20": split_adjusted_20,
    "boundary_step_10": boundary_step_10,
    "sma_cross_300": sma_cross_300,
    "index_sma_300": index_sma_300,
    "index_flat_10": index_flat_10,
}


def main() -> None:
    for name, generator in GENERATORS.items():
        frame = generator()
        path = HERE / f"{name}.csv"
        frame.to_csv(path, index=True, index_label="date",
                     float_format="%.6f")
    manifest_path = HERE / "manifest.json"
    manifest_path.write_text(
        json.dumps(MANIFEST, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    print(f"рядов: {len(GENERATORS)}; манифест: {manifest_path}")


if __name__ == "__main__":
    main()
