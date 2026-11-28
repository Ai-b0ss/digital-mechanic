# Цифровой механик (Digital Mechanic)

Веб-приложение поддержки диагностики двигателей внутреннего сгорания по результатам акустической ML-классификации, с привязкой рекомендаций к техническим руководствам конкретного двигателя (страничные ссылки PDF) и контролируемым оформлением заявок на дефектовку в ТОиР.

## Содержание

- [Архитектура и ключевые свойства](#архитектура-и-ключевые-свойства)
- [Внешние данные вне Git](#внешние-данные-вне-git)
- [Быстрый старт (< 5 минут)](#быстрый-старт--5-минут)
  - [Вариант A. Локальный запуск (Python)](#вариант-a-локальный-запуск-python)
  - [Вариант B. Docker Compose](#вариант-b-docker-compose)
- [Подключение внешних руководств и офлайн-индексация](#подключение-внешних-руководств-и-офлайн-индексация)
- [Конфигурация и соответствие переменных окружения](#конфигурация-и-соответствие-переменных-окружения)
- [Политика диагностики, уверенности и срочности](#политика-диагностики-уверенности-и-срочности)
- [HTTP API и CLI-утилиты](#http-api-и-cli-утилиты)
- [Проверки качества и разграничение стендов](#проверки-качества-и-разграничение-стендов)
- [Ограничения системы и границы безопасности](#ограничения-системы-и-границы-безопасности)

---

## Архитектура и ключевые свойства

Приложение построено как слоистый модульный монолит без циклических зависимостей между слоями:

| Слой | Модули | Назначение |
|---|---|---|
| `L0` Конфигурация | `config/settings.py` | Чтение 33 канонических переменных окружения и псевдонимов совместимости; без внутренних импортов |
| `L1` Контракты | `contracts/models.py`, `contracts/ports.py` | 29 доменных DTO/перечислений, 16-состояний FSM, реестр метаданных руководств и 14 кодов неисправностей, 9 синхронных портов |
| `L2` Адаптеры и RAG | `backend/*`, `rag/*` | HTTP-клиенты ML и ТОиР (`0` повторов на `POST /tickets`), SQLite WAL-хранилище, лексический поиск BM25+ с блокировкой по модели двигателя, детерминированный верификатор |
| `L3` Агент и экономика | `agent/*`, `economics/*` | Детерминированная политика, оркестратор с 5 инструментами без права отправки заявки, защита исходящего трафика LLM, учёт токенов и стоимости на чистой stdlib |
| `L4` HTTP API | `backend/api.py`, `backend/middleware.py`, `backend/manual_pages.py` | 16 базовых маршрутов FastAPI, токены сессии `X-Chat-Token`, корреляция `X-Correlation-ID`, доступ к тексту страниц руководств только по процитированным ссылкам |
| `L5` Веб-интерфейс | `web/` | Адаптивный интерфейс (от `360px`), чистый HTML5 + ES-модули, строгая CSP `script-src 'self'`, опциональный браузерный голосовой ввод |
| Инфраструктура | `deploy/`, `scripts/` | Многоступенчатый контейнер (`runtime` без OCR/PDF-инструментов и `ingest` для офлайн-индексации), Compose-профили, Caddy, резервное копирование SQLite, QA и отчёт по экономике |

Ключевые инварианты:
- **Никакой автоматической отправки в ТОиР:** у языковой модели нет инструмента отправки заявки; отправка выполняется только после явного подтверждения механика (`POST .../confirm`), строго 8-полевой JSON, `0` автоматических повторов при сетевой ошибке.
- **Строгая привязка к двигателю:** поиск и верификация ограничены документами выбранного двигателя; нормы другого двигателя, неподтверждённые числовые значения и посторонние марки отклоняются.
- **Честный отказ при отсутствии применимой процедуры:** если для пары «двигатель + неисправность» отсутствует применимая процедура или пара физически невозможна, система возвращает `INSUFFICIENT_EVIDENCE` (`can_submit=false`) без формирования фиктивной заявки.
- **Разделение гипотез и норм руководства:** инженерные гипотезы структурно отделены от проверок и ремонтных операций, подтверждённых страницами руководства.

---

## Внешние данные вне Git

Репозиторий **не содержит** и не принимает в историю Git:
- исходные PDF-руководства производителей двигателей (`data/manuals/`);
- производные поисковые индексы по полному корпусу руководств (`data/index/`);
- архив внешних mock-сервисов заказчика (`data/mock/`);
- рабочие файлы `.env`, ключи и базы данных `*.sqlite3`.

Для автономного локального запуска тестов и базовой проверки в репозитории поставляются только синтетические фикстуры (`fixtures/vehicles_fixture.json`, `fixtures/fault_types.json`, `fixtures/index/`).

---

## Быстрый старт (< 5 минут)

Требования:
- Python `>= 3.12` (для локального запуска);
- Docker + Docker Compose v2 (для контейнерного запуска);
- опционально: локальный OpenAI-совместимый LLM-сервер (Ollama, vLLM, `llama-server`);
- опционально: Node.js `>= 20` и Playwright с Chromium для браузерных E2E-тестов.

### Вариант A. Локальный запуск (Python)

1. Подготовьте окружение и установите зависимости runtime (6 пакетов):

```bash
cp .env.example .env
python -m venv .venv
```

Активация окружения:
- Linux / macOS: `source .venv/bin/activate`
- Windows (cmd): `.venv\Scripts\activate`
- Windows (PowerShell): `.venv\Scripts\Activate.ps1`

Установка пакетов:

```bash
pip install -r requirements.txt
# Для разработки и запуска тестов:
pip install -r requirements-dev.in
```

2. **Быстрая автономная проверка без внешних сервисов** (поднимает временные локальные loopback-серверы ML, ТОиР, LLM и FastAPI):

```bash
python -X utf8 -B scripts/smoke.py --local-loopback
```

3. **Запуск с внешними mock-сервисами ML и ТОиР** (распакуйте архив mock-сервисов заказчика в `./data/mock`, чтобы внутри находились `mock_ml/app.py`, `mock_toir/app.py`, `data/vehicles.json`, `data/fault_types.json`):

```bash
# Терминал 1 — Mock ML API (порт 8001)
uvicorn mock_ml.app:app --app-dir data/mock --host 127.0.0.1 --port 8001

# Терминал 2 — Mock ТОиР API (порт 8002)
uvicorn mock_toir.app:app --app-dir data/mock --host 127.0.0.1 --port 8002
```

Укажите пути каталога и адреса сервисов в `.env`:

```dotenv
DM_ML_API_URL=http://127.0.0.1:8001
DM_TOIR_API_URL=http://127.0.0.1:8002
DM_VEHICLES_PATH=data/mock/data/vehicles.json
DM_FAULT_TYPES_PATH=data/mock/data/fault_types.json
DM_INDEX_DIR=data/index
DM_LLM_BASE_URL=http://127.0.0.1:11434/v1
DM_LLM_MODEL=qwen2.5:14b
```

4. Запустите веб-сервер приложения:

```bash
python -X utf8 -B scripts/serve.py
```

Откройте в браузере `http://127.0.0.1:8000` и проверьте готовность `GET http://127.0.0.1:8000/api/v1/health`.

### Вариант B. Docker Compose

Из корня репозитория всегда передавайте `--env-file .env`, чтобы переменные подставлялись из корневого `.env`, а секреты передавались только сервису `digital-mechanic`:

1. **Локальный запуск с внешними mock-сервисами (`data/mock`) и готовым индексом (`data/index`):**

```bash
cp .env.example .env
mkdir -p data/state data/index data/mock data/manuals data/backups
docker compose --env-file .env \
  -f deploy/compose.yaml \
  -f deploy/compose.customer.yaml \
  up --build -d
```

2. **Продуктивный HTTPS-стенд (Caddy + резервное копирование SQLite):**

```bash
docker compose --env-file .env \
  -f deploy/compose.yaml \
  -f deploy/compose.customer.yaml \
  -f deploy/compose.prod.yaml \
  up --build -d
```

3. **Опциональный аутентифицированный доступ (Caddy Basic Auth или автономный режим):**
   - На периметре Caddy — добавьте overlay `-f deploy/compose.auth.yaml` (монтирует [`deploy/Caddyfile.auth`](deploy/Caddyfile.auth)) и задайте `DM_BASIC_AUTH_USER` / `DM_BASIC_AUTH_HASH` в `.env`.
   - Без Caddy (автономный запуск) — задайте в `.env` либо `DM_APP_BASIC_AUTH_USER` + `DM_APP_BASIC_AUTH_PASSWORD`, либо `DM_APP_ACCESS_TOKEN` (`Authorization: Bearer <token>` или `X-Access-Token`).

Подробная эксплуатация HTTPS, прав UID/GID `10001:10001`, резервного копирования, восстановления и релизных ворот описана в [`docs/OPERATIONS_RUNBOOK.md`](docs/OPERATIONS_RUNBOOK.md) и [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md).

---

## Подключение внешних руководств и офлайн-индексация

Исходные PDF-руководства монтируются только в офлайн-стадию индексации (`ingest`, `network_mode: none`, `:ro`) и **никогда не монтируются** в рабочий контейнер `runtime`, который читает только опубликованный снапшот `/data/index:ro`.

Ожидаемый комплект из 6 руководств (`1 743` физические страницы PDF):

| `document_id` | Группа | Модели двигателей | Имя файла в `data/manuals/` | Обозначение в ссылках | Стр. |
|---|---|---|---|---|---:|
| `G1-YAMZ236M2-OP` | `G1` | ЯМЗ-236М2 | `ЯМЗ_236_руководство по эксплуатации.pdf` | `236-3902150-Б РЭ` | 172 |
| `G1-YAMZ236M2-REP` | `G1` | ЯМЗ-236М2 | `ЯМЗ_236_руководство по РЕМОНТУ.pdf` | `236.01.01 РК` | 287 |
| `G2-YAMZ536-OP` | `G2` | ЯМЗ-536 | `yamz-536_re_2016.pdf` | `536.3902150 РЭ` | 285 |
| `G2-YAMZ536-REP` | `G2` | ЯМЗ-536 | `yamz-536_rk_2013.pdf` | `536.01.02 РК` | 603 |
| `G3-ZMZ5234-REP` | `G3` | ЗМЗ-5234.10 | `zmz-5234_rk_2025.pdf` | `Двигатели ЗМЗ-5234.10 со сцеплением. Руководство по ремонту` | 158 |
| `G4-ZMZ409-COMB` | `G4` | ЗМЗ-40904.10, ЗМЗ-40905.10 | `zmz-40904-40905_rk_2025.pdf` | `ЗМЗ-40904.10 и ЗМЗ-40905.10: Руководство по эксплуатации, техническому обслуживанию и ремонту` | 238 |

Запуск офлайн-индексации в Docker (содержит `tesseract-ocr` `rus+eng` и `requirements-ingest.in`):

```bash
docker compose --env-file .env \
  -f deploy/compose.yaml \
  --profile ingest \
  run --rm ingest --strict-official
```

Локальный запуск индексации (после `pip install -r requirements-ingest.in` и установки Tesseract):

```bash
python -X utf8 -B scripts/ingest_manuals.py \
  --manuals-dir data/manuals \
  --index-dir data/index \
  --strict-official
```

Индексатор формирует временную директорию снапшота, проверяет контрольные суммы и атомарно переключает `data/index/CURRENT.json`.

### Приватная воспроизводимая загрузка внешних материалов (URL + SHA-256)

Для развёртывания нового стенда без хранения PDF, mock-архивов и индексов в Git используйте `scripts/fetch_external_materials.py`, задавая адреса и учётные данные исключительно через переменные окружения (`DM_EXTERNAL_MANIFEST_URL`, `DM_EXTERNAL_MANUALS_BASE_URL`, `DM_EXTERNAL_MOCK_ARCHIVE_URL`/`SHA256`, `DM_EXTERNAL_INDEX_ARCHIVE_URL`/`SHA256`, `DM_EXTERNAL_MATERIALS_TOKEN` и др., см. шаблон в [`.env.example`](.env.example)):

```bash
# Загрузка и проверка SHA-256 (HTTPS, запрет редиректов, защита от Zip-Slip):
python -X utf8 -B scripts/fetch_external_materials.py \
  --manuals-dir data/manuals \
  --mock-dir data/mock \
  --index-dir data/index

# Только проверка уже размещённых локально материалов без сети:
python -X utf8 -B scripts/fetch_external_materials.py \
  --verify-only \
  --manuals-dir data/manuals \
  --index-dir data/index
```

---

## Конфигурация и соответствие переменных окружения

Полный шаблон находится в [`.env.example`](.env.example). Поддерживаемые псевдонимы совместимости:

| Каноническая переменная | Псевдоним совместимости | Значение по умолчанию | Назначение |
|---|---|---|---|
| `DM_ML_API_URL` | `MOCK_ML_URL` | `http://127.0.0.1:8001` | Базовый URL сервиса ML-диагностики (`POST /diagnose`) |
| `DM_TOIR_API_URL` | `MOCK_TOIR_URL` | `http://127.0.0.1:8002` | Базовый URL сервиса ТОиР (`POST /tickets`) |
| `DM_WARNING_CONFIDENCE_THRESHOLD` | `DM_CONFIDENCE_WARNING_MIN` | `0.65` | Порог предупреждения по уверенности ML (требуется явный ACK) |

Основные параметры безопасности, таймаутов и путей:

| Переменная | По умолчанию | Описание |
|---|---|---|
| `DM_HOST`, `DM_PORT`, `DM_LOG_LEVEL` | `0.0.0.0`, `8000`, `INFO` | Параметры HTTP-сервера и структурированного JSON-логирования |
| `DM_DOMAIN` | `localhost` | Домен автоматического HTTPS в `deploy/Caddyfile` |
| `DM_TOKEN_SECRET` | `dev-only-change-me` | Секрет HMAC-SHA256 токенов сессий (обязательно заменить на стенде) |
| `DM_ALLOW_EXTERNAL_MANUAL_EGRESS` | `0` | По умолчанию запрещает отправку фрагментов руководств на внешние облачные LLM |
| `DM_LLM_TRUSTED_LOCAL_HOSTS` | `localhost,127.0.0.1,::1,host.docker.internal,ollama,vllm,llm,llama-server` | Разрешённые локальные хосты LLM без внешнего egress |
| `DM_LLM_PROVIDER`, `DM_LLM_BASE_URL`, `DM_LLM_MODEL`, `DM_LLM_API_KEY` | `openai_compat`, `http://127.0.0.1:11434/v1`, `qwen2.5:14b`, `""` | Подключение к OpenAI-совместимой LLM |
| `DM_LLM_CONTEXT_WINDOW`, `DM_LLM_MAX_TOKENS`, `DM_MAX_LLM_CALLS_PER_TURN`, `DM_MAX_TOKENS_PER_TURN`, `DM_LLM_DAILY_BUDGET_USD` | `8192`, `1024`, `8`, `40000`, `10.0` | Бюджеты контекстного окна, вызовов, токенов и суточных расходов |
| `DM_HTTP_TIMEOUT_SECONDS`, `DM_TOIR_TIMEOUT_SECONDS`, `DM_LLM_TIMEOUT_SECONDS`, `DM_TOOL_TIMEOUT_SECONDS`, `DM_DRAFT_TOOL_TIMEOUT_SECONDS`, `DM_TURN_TIMEOUT_SECONDS` | `15.0`, `10.0`, `60.0`, `15.0`, `60.0`, `120.0` | Раздельные таймауты ML, ТОиР, LLM, быстрых инструментов, черновика и хода |
| `DM_MIN_TICKET_CONFIDENCE` | `0.0` | Опциональный минимальный порог уверенности для формирования черновика (например, `0.50`) |
| `DM_ENABLE_VOICE_INPUT` | `1` | Включает прогрессивный браузерный голосовой ввод (`capabilities.voice_enabled`) |
| `DM_RATE_LIMIT_PER_MIN` | `60` | Ограничение частоты запросов на клиента (`/api/v1/health` исключён) |
| `DM_VEHICLES_PATH`, `DM_FAULT_TYPES_PATH`, `DM_INDEX_DIR`, `DM_MANUALS_DIR`, `DM_SQLITE_PATH` | `fixtures/...`, `""`, `data/state/digital_mechanic.sqlite3` | Пути к каталогу ТС, справочнику кодов, индексу, руководствам и SQLite |

---

## Политика диагностики, уверенности и срочности

### Качество записи и пороги уверенности

| Условие входа ML | Состояние FSM | Политика приложения |
|---|---|---|
| `status == "check_failed"` или `signal_quality == "bad"` | `RECORDING_FAILURE` | Жёсткая остановка: без выводов по двигателю, без заявки, рекомендация повторить запись |
| `status == "normal"` (`signal_quality != "bad"`) | `NORMAL` | Штатная эксплуатация, заявка не создаётся (без искусственного отсечения по уверенности) |
| `status == "anomaly"` и `signal_quality == "warning"` | `DIAGNOSED_ANOMALY` → `NEEDS_ACK` | Видимое предупреждение; отправка заявки возможна только после явного подтверждения осмотра (`inspection_acknowledged=true`, иначе `409 WARNING_ACK_REQUIRED`, `0` запросов в ТОиР) |
| `status == "anomaly"` и `confidence < 0.65` (`DM_WARNING_CONFIDENCE_THRESHOLD`) | `DIAGNOSED_ANOMALY` → `NEEDS_ACK` | Предупреждение о сниженной уверенности и обязательный ACK; уверенность не меняет срочность |
| `status == "anomaly"` и `anomaly_score < 0.50` | `DIAGNOSED_ANOMALY` → `NEEDS_ACK` | Пограничная оценка: смягчённый режим с предупреждением и обязательным ACK |
| `DM_MIN_TICKET_CONFIDENCE > 0.0` (опционально, например `0.50`) и `confidence < порога` | `DIAGNOSED_ANOMALY` (`allow_draft=false`) | Опциональный командный порог (по умолчанию `0.0` — выключен): блокирует черновик и рекомендует очный осмотр и повторную запись |

### Уровни срочности и правило запрета выпуска в рейс

| Уровень `urgency` | Операционное значение |
|---|---|
| `high` | машина ставится на дефектовку до выпуска в рейс |
| `medium` | дефектовка планируется на ближайшее ТО, машина работает под наблюдением |
| `low` | машина работает, узел проверяется на следующей проверке |

Правила расчёта срочности:
- Базовая срочность определяется таблицей кодов `F01..F14` ниже.
- При `anomaly_score >= 0.85` допускается ограниченное повышение срочности не более чем на 1 шаг (`low -> medium`, `medium -> high`); `confidence` никогда не изменяет срочность.
- Категорический запрет эксплуатации или выпуска в рейс (`explicit_dispatch_prohibition=true`) допускается **только** при наличии подтверждённой прямой нормы запрета в процитированном руководстве этого же двигателя (`prohibition_reference`); при её отсутствии выдаётся исключительно рекомендация, а отсутствие запрета не трактуется как разрешение движения своим ходом.

### Базовая критичность кодов неисправностей (`F01..F14`)

| Код | Узел / тип отклонения | Базовая срочность |
|---|---|---|
| `F01` | Клапанный механизм | `medium` |
| `F02` | Низкое давление масла | `high` |
| `F03` | Перегрев, охлаждающая жидкость в масле | `high` |
| `F04` | Ремённый привод агрегатов | `low` |
| `F05` | Генератор | `low` |
| `F06` | Сцепление | `low` |
| `F07` | Коробка передач | `low` |
| `F08` | Дизельная топливоподача | `medium` |
| `F09` | Турбокомпрессор, наддув | `medium` |
| `F10` | Компрессор пневмотормозов, насос ГУР | `low` |
| `F11` | Рециркуляция отработавших газов | `low` |
| `F12` | Зажигание | `medium` |
| `F13` | Подача бензина | `medium` |
| `F14` | Цепь ГРМ, гидронатяжитель | `high` |

---

## HTTP API и CLI-утилиты

### Основные маршруты HTTP API

| Метод и путь | Доступ | Назначение |
|---|---|---|
| `GET /`, `GET /robots.txt` | Публичный | Веб-интерфейс и запрет индексации поисковиками |
| `GET /api/v1/health` | Публичный | Состояние сервисов ML/ТОиР/LLM (`ml_ok`, `toir_ok`, `llm_ok`, `llm`, `degraded_reasons`), версия индекса, `capabilities`, `confidence_policy`; `?strict=true` возвращает `503` при деградации |
| `GET /api/v1/vehicles`, `GET /api/v1/vehicles/{vehicle_id}/sessions`, `GET /api/v1/fault-types` | Публичный каталог | Справочник ТС, записей проверок и кодов `F01..F14` |
| `POST /api/v1/chats` | Выдаёт токен | Создание чат-сессии и однократная выдача `X-Chat-Token` |
| `GET /api/v1/chats/{chat_id}` | `X-Chat-Token` | Текущее состояние FSM, история сообщений, активный черновик и отправки |
| `POST /api/v1/chats/{chat_id}/select` | `X-Chat-Token` | Выбор пары `(vehicle_id, session_id)` со сбросом предыдущего черновика |
| `POST /api/v1/chats/{chat_id}/diagnose` | `X-Chat-Token` | Запуск диагностики выбранной записи |
| `POST /api/v1/chats/{chat_id}/messages` | `X-Chat-Token` | Диалоговый запрос механика с агентским циклом инструментов |
| `POST /api/v1/chats/{chat_id}/cancel` | `X-Chat-Token` | Отмена активного запроса (`409 CANCEL_NOT_ALLOWED_DURING_SUBMIT` во время отправки) |
| `POST /api/v1/chats/{chat_id}/ticket-drafts` | `X-Chat-Token` | Формирование проверенного черновика заявки |
| `PATCH /api/v1/chats/{chat_id}/ticket-drafts/{draft_id}` | `X-Chat-Token` | Редактирование черновика с CAS-проверкой (`draft_version` + `version_hash`) и повторной верификацией |
| `POST /api/v1/chats/{chat_id}/ticket-drafts/{draft_id}/confirm` | `X-Chat-Token` | Явное подтверждение и отправка в ТОиР (`201 SUBMITTED`, `409`, `422`, `502`, `504`) |
| `GET /api/v1/manuals/{document_id}/pages/{pdf_page}` | `X-Chat-Token` + ссылка | Текст и таблицы страницы руководства (только для процитированных страниц, иначе `403 MANUAL_PAGE_NOT_CITED`) |

*(Опциональный модуль истории и сводки парка, при его подключении, автоматически монтирует `GET /api/v1/vehicles/{vehicle_id}/history` и `GET /api/v1/fleet/summary`.)*

### CLI-скрипты

| Команда | Назначение |
|---|---|
| `python -X utf8 -B scripts/serve.py` | Запуск HTTP-сервера приложения (`uvicorn`) |
| `python -X utf8 -B scripts/ingest_manuals.py --manuals-dir ... --index-dir ...` | Офлайн-разбор PDF, OCR и атомарная публикация снапшота индекса |
| `python -X utf8 -B scripts/state.py [backup\|integrity\|restore\|recover]` | Онлайн-резервное копирование SQLite WAL, проверка целостности, восстановление и разбор незавершённых отправок |
| `python -X utf8 -B scripts/fetch_external_materials.py` | Приватная загрузка и SHA-256 верификация внешних OEM PDF, mock-архива и снапшота индекса по URL из env |
| `python -X utf8 -B scripts/smoke.py --local-loopback` | Сквозной HTTP smoke-тест (включая реальную и деградированную готовность LLM и закрытые `/docs`; или `--base-url http://127.0.0.1:8000`) |
| `python -X utf8 -B scripts/economics.py --db data/state/digital_mechanic.sqlite3 --output-xlsx /tmp/economics.xlsx` | Расчёт 4 таблиц экономики (успешные/неуспешные пути, 11 шагов, разовая индексация, парк `50` ТС × `26` проверок × `2–3` вопроса) с экспортом JSON/MD/CSV/XLSX |
| `python -X utf8 -B scripts/license_gate.py --check-git-history --json` | Проверка лицензий Python/Node, отсутствия OEM PDF, mock-архивов заказчика, производных индексов, секретов и ссылок в дереве и истории Git |
| `python -X utf8 -B scripts/release_qa.py` | Мастер-проверка релиза (гигиена, архитектура, тесты, HTTP-семантика, экономика, проверка видео) |
| `node tests/e2e_browser/playwright_customer_e2e.mjs --local-loopback` | Браузерные E2E-сценарии Playwright (`--base-url ... --mode live_external_stand` для живого стенда) |

---

## Проверки качества и разграничение стендов

Базовая локальная проверка (CPU-only, синтетические фикстуры и локальные loopback-заглушки):

```bash
python -X utf8 -B scripts/license_gate.py --check-git-history
python -X utf8 -B -m ruff check --no-cache .
python -X utf8 -B -m pytest -p no:cacheprovider -v
python -X utf8 -B scripts/smoke.py --local-loopback
python -X utf8 -B scripts/economics.py --stdout-format markdown
python -X utf8 -B scripts/release_qa.py --with-browser-e2e
```

**Важное разграничение:**
- Локальные прогоны с `--local-loopback` и синтетическими фикстурами проверяют контракты, верификацию, состояние, отмену, перезапуск и UI, но **не заменяют** приёмку на внешнем корпусе и живом стенде.
- Полная стендовая приёмка требует отдельного запуска офлайн-индексации и OCR всех 6 PDF-руководств на Linux/Docker, а также повторных прогонов `playwright_customer_e2e.mjs --base-url <url> --mode live_external_stand` против живой LLM и внешних mock-сервисов ML/ТОиР.

---

## Ограничения системы и границы безопасности

- **Не замена очной дефектовке:** система предназначена для поддержки принятия решений механиком; окончательное решение о ремонте и допуске машины к эксплуатации принимает квалифицированный специалист после очного осмотра.
- **Отсутствие обработки сырого звука:** приложение работает исключительно со структурированным JSON-ответом ML API и не принимает аудиофайлы WAV или данные CAN-шины.
- **Нет заявленной точности ML:** достоверность классификации полностью определяется внешним сервисом ML.
- **Неопределённый исход отправки (`SUBMIT_UNKNOWN`):** при обрыве связи или таймауте во время `POST /tickets` повторная отправка заблокирована; механик или оператор обязан проверить статус заявки непосредственно в системе ТОиР.
- **Конфиденциальность руководств и внешний egress:** внешняя отправка фрагментов руководств в облачные LLM заблокирована по умолчанию (`DM_ALLOW_EXTERNAL_MANUAL_EGRESS=0`); облачные тарифы в расчётах экономики помечены как `provisional_parametric_band` (параметрические диапазоны), а попытки с неизвестным учётом токенов отображаются как `UNKNOWN` (`null`), никогда не приравниваясь к `0`.
- **Защита доступа к страницам и служебной документации:** интерактивные маршруты `/docs`, `/redoc` и `/openapi.json` отключены по умолчанию (`404`, включаются только явно через `DM_ENABLE_API_DOCS=1` для локальной отладки); в веб-интерфейсе и API отсутствуют массовая выгрузка руководств и растровые рендеры страниц, а просмотр текста ограничен только страницами, процитированными в активной сессии (`403 MANUAL_PAGE_NOT_CITED`).
- **Наблюдаемость без утечек:** неразрешённые вопросы (`INSUFFICIENT_EVIDENCE`) и конфликты руководств фиксируются структурированными событиями `dm.support_event.v1` (`digital_mechanic.support`) только с обезличенными метаданными (без текста руководств, цитат, сырых промптов и ключей).
