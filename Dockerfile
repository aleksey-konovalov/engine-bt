# engine-bt — внешний бэктест-движок (AGPL-3.0).
# Сборка: docker build -t engine-bt:0.1.0 .
# Локальный тег должен совпадать со ссылкой в compose монорепо
# (architecture раздел 11); для дев-цикла — git-игнорируемый
# docker-compose.override.yml со сборкой из соседнего чекаута.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY engine_bt ./engine_bt
COPY tests ./tests
COPY schemas ./schemas

# полный sync (с dev-группой): эталонные тесты зелёные в контейнере —
# условие принимаемого образа (stage-3.6)
RUN uv sync --frozen --compile-bytecode

CMD ["uv", "run", "--no-sync", "python", "-m", "engine_bt.runner"]
