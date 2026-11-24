"""Мини-компилятор SMA-пересечений для эталонных тестов и золотого кейса.

Полный компилятор DSL -> сигнал-матрица — это M3 (stage-1 примечания);
здесь только одна операция `cross_above`/`cross_below` на SMA-операндах
с формальной семантикой (architecture раздел 6):

- cross_above(A, B): prev(A) <= prev(B) И cur(A) > cur(B) — строгое
  неравенство на текущем баре, нестрогое на предыдущем;
- прогрев: значения до полного окна — NaN, сигнала нет.

Используется тестами монорепо (этап 2.4, 4.2); в engine-bt настоящий
компилятор (stage-3.3) обязан воспроизводить ту же семантику — расхождение
ловит золотой кейс.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def sma(close: pd.Series, window: int) -> pd.Series:
    """SMA по закрытиям; бары до полного окна — NaN (прогрев)."""
    return close.rolling(window).mean()


def cross_matrix(close: pd.Series, fast: int = 20, slow: int = 50) -> pd.DataFrame:
    """Сигнал-матрица пересечения SMA(fast)/SMA(slow) с NaN-прогревом."""
    left = sma(close, fast)
    right = sma(close, slow)
    prev_left, prev_right = left.shift(1), right.shift(1)
    entry = (prev_left <= prev_right) & (left > right)
    exit_ = (prev_left >= prev_right) & (left < right)
    warmed = left.notna() & right.notna() & prev_left.notna() & prev_right.notna()
    # float-матрица для движка: 1.0/0.0 в прогретой части, NaN в прогреве
    return pd.DataFrame(
        {
            "entry": entry.astype(float).where(warmed),
            "exit": exit_.astype(float).where(warmed),
        }
    )


def load_row(name: str) -> pd.DataFrame:
    """Эталонный ряд из tests/synthetic/<name>.csv (индекс — даты)."""
    path = Path(__file__).resolve().parent / f"{name}.csv"
    return pd.read_csv(path, index_col="date", parse_dates=True)
