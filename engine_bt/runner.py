"""Точка входа задачи: читает задачу JSON (stdin или --file), пишет результат.

Вызов из монорепо — subprocess (репетиция контракта очереди; позже — брокер):

    uv run python -m engine_bt.runner --file task.json > result.json

Отказ задачи (чужая версия схемы, битые свечи) — ненулевой код возврата и
JSON-ошибка в stdout: монорепо показывает «не подтверждено», не подбирая
интерпретацию (ст. IV, VI).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from engine_bt.engine_bt import run_task
from engine_bt.models import TaskRejected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="engine-bt: задача → результат")
    parser.add_argument("--file", help="путь к файлу задачи JSON (stdin — по умолчанию)")
    args = parser.parse_args(argv)

    if args.file:
        payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
    else:
        payload = json.loads(sys.stdin.read())

    try:
        result = run_task(payload)
    except (TaskRejected, ValueError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
