# Руководство по эксплуатации и стендовой приёмке (Operations Runbook)

Настоящее руководство описывает развёртывание, настройку HTTPS, офлайн-индексацию руководств, резервное копирование и восстановление состояния SQLite, мониторинг, план отката, расчёт экономики и регламент записи демонстрационного видео для приложения **«Цифровой механик»**.

---

## 1. Топологии развёртывания и требования к хосту

| Сценарий | Состав Compose | Порты наружу | Назначение |
|---|---|---|---|
| Локальная разработка | `deploy/compose.yaml` | `127.0.0.1:${DM_PORT:-8000}` | Приложение + локальные или внешние ML/ТОиР/LLM |
| Стендовый запуск с mock-сервисами | `deploy/compose.yaml` + `deploy/compose.customer.yaml` | `127.0.0.1:${DM_PORT:-8000}` | Приложение + изолированные `mock-ml:8001` и `mock-toir:8002` |
| Публичный HTTPS-стенд | `deploy/compose.yaml` + `deploy/compose.customer.yaml` + `deploy/compose.prod.yaml` | `80/tcp`, `443/tcp`, `443/udp` (только `caddy`) | Полная изоляция приложения за Caddy с авто-HTTPS и фоновым backup |
| Аутентифицированный HTTPS-стенд | `... + deploy/compose.prod.yaml + deploy/compose.auth.yaml` | `80/tcp`, `443/tcp`, `443/udp` (только `caddy`) | Включает обязательную Basic Auth на периметре (`deploy/Caddyfile.auth`) без правки базового `Caddyfile` |
| Офлайн-индексация руководств | `deploy/compose.yaml --profile ingest` | Нет (`network_mode: none`) | Разбор 6 PDF и Tesseract OCR с публикацией снапшота в `/data/index` |

### Права каталогов на Linux-хосте

Контейнеры `runtime` и `ingest` работают от непривилегированного пользователя `dm` (`UID 10001`, `GID 10001`, корневая ФС `read_only: true`, `cap_drop: [ALL]`, `no-new-privileges:true`). На Linux-хосте назначьте владельца `10001:10001` на записываемые bind-монтирования до первого запуска:

```bash
mkdir -p data/state data/backups data/index data/manuals data/mock
sudo chown -R 10001:10001 data/state data/backups data/index
chmod 750 data/state data/backups
```

Каталоги `data/manuals` и `data/mock` монтируются в режиме только для чтения (`:ro`).

### Правило передачи `.env` и изоляция секретов

Файлы Compose расположены в каталоге `deploy/`, поэтому Docker Compose по умолчанию ищет `deploy/.env`. Всегда запускайте команды из корня репозитория с явным флагом `--env-file .env`:

```bash
docker compose --env-file .env \
  -f deploy/compose.yaml \
  -f deploy/compose.customer.yaml \
  -f deploy/compose.prod.yaml \
  config --quiet
```

Изоляция секретов:
- `DM_TOKEN_SECRET` и `DM_LLM_API_KEY` передаются через `env_file: ../.env` **только** контейнеру `digital-mechanic`; сервисы `caddy`, `backup`, `ingest`, `mock-ml` и `mock-toir` этих переменных не получают.
- Обязательно замените `DM_TOKEN_SECRET` в `.env` на случайный секрет длиной не менее 32 байт (`python -c "import secrets; print(secrets.token_hex(32))"`).
- Если включается базовая аутентификация на уровне Caddy (`DM_BASIC_AUTH_HASH`), экранируйте каждый символ `$` в bcrypt-хеше как `$$` внутри `.env`, иначе Docker Compose попытается подставить переменные окружения.

---

## 2. Приватная загрузка материалов, офлайн-индексация и управление снапшотами

Исходные PDF-файлы, официальный mock-архив и производные индексы размещаются вне Git. Для воспроизводимого развёртывания из приватного HTTPS-хранилища задайте `DM_EXTERNAL_*` в `.env` (см. [`.env.example`](../.env.example)) и запустите:

```bash
python -X utf8 -B scripts/fetch_external_materials.py \
  --manuals-dir data/manuals \
  --mock-dir data/mock \
  --index-dir data/index
```

Скрипт требует HTTPS (кроме loopback при явном тесте), отклоняет редиректы и небезопасные IP, проверяет SHA-256 до атомарной замены файлов, защищает распаковку ZIP от Zip-Slip и не выводит секреты/учётные данные в stdout/stderr. Для офлайн-проверки уже размещённых файлов выполните `scripts/fetch_external_materials.py --verify-only ...`.

Индексация PDF выполняется изолированно без сетевого доступа (`network_mode: none`):

```bash
docker compose --env-file .env \
  -f deploy/compose.yaml \
  --profile ingest \
  run --rm ingest --strict-official
```

После завершения проверьте опубликованный снапшот:

```bash
cat data/index/CURRENT.json
```

Проверка целостности:
1. Убедитесь, что `CURRENT.json` указывает на новую директорию `snapshots/<snapshot_id>`.
2. Проверьте в `manifest.json` поля `total_pages` (`1743`), `total_chunks`, `citable_chunks`, `chunks_content_sha256` и `ocr_backend`.
3. Перезапустите только `digital-mechanic` (`docker compose --env-file .env -f deploy/compose.yaml -f deploy/compose.customer.yaml -f deploy/compose.prod.yaml restart digital-mechanic`) и убедитесь, что `GET /api/v1/health` возвращает новый `index_version`.

**Откат снапшота индекса:** укажите предыдущий проверенный `snapshot_id` в `data/index/CURRENT.json` (атомарной заменой файла) и перезапустите `digital-mechanic`.

---

## 3. HTTPS, обратный прокси (`deploy/Caddyfile`) и защита стенда

### Чек-лист автоматического HTTPS (Caddy)

1. Настройте DNS-записи `A` / `AAAA` для домена `DM_DOMAIN` на публичный IP стенда.
2. Откройте на файрволе только порты `80/tcp`, `443/tcp` и `443/udp` (порт `8000` в `deploy/compose.prod.yaml` снят с хоста через `ports: !reset []`).
3. Проверьте синтаксис `deploy/Caddyfile` перед запуском:

```bash
docker run --rm \
  -e DM_DOMAIN="${DM_DOMAIN:-localhost}" \
  -v "$(pwd)/deploy/Caddyfile:/etc/caddy/Caddyfile:ro" \
  caddy:2-alpine caddy validate --config /etc/caddy/Caddyfile
```

### Принудительные заголовки и маршрутизация на прокси

`deploy/Caddyfile` гарантирует:
- Заголовки безопасности: `X-Robots-Tag "noindex, nofollow"`, `Cache-Control "no-store"`, `Referrer-Policy "no-referrer"`, `X-Content-Type-Options "nosniff"`, `X-Frame-Options "DENY"`, `Permissions-Policy "geolocation=(), camera=(), payment=(), microphone=(self)"`, `Strict-Transport-Security`, удаление заголовка `Server` (`-Server`).
- Заголовок `Content-Security-Policy` (`script-src 'self'`) сохраняется от приложения без перезаписи.
- Блокировка служебных путей ответом `404` до проксирования: `/docs`, `/docs/*`, `/redoc`, `/redoc/*`, `/openapi.json`, `/health`, `/readyz`, `/livez`, `/metrics`, `/api/v1/integrations/status`, `/api/v1/internal/*`.
- Таймаут заголовков ответа `response_header_timeout 130s` (превышает `DM_TURN_TIMEOUT_SECONDS=120.0`).
- Удаление заголовка `Authorization` при проксировании (`header_up -Authorization`) при сохранении `X-Chat-Token`.

### Опциональная аутентификация доступа (периметр Caddy или уровень приложения)

**Вариант 1 — на периметре Caddy (рекомендуется для HTTPS-стенда):**

1. Сгенерируйте bcrypt-хеш:

```bash
docker run --rm caddy:2-alpine caddy hash-password --plaintext 'STRONG_PASSWORD'
```

2. Добавьте `DM_BASIC_AUTH_USER` и `DM_BASIC_AUTH_HASH` (с заменой каждого `$` на `$$`) в `.env` и подключите overlay `deploy/compose.auth.yaml` (монтирует `deploy/Caddyfile.auth` с активным `basic_auth` без изменения базового `deploy/Caddyfile`):

```bash
docker compose --env-file .env \
  -f deploy/compose.yaml \
  -f deploy/compose.customer.yaml \
  -f deploy/compose.prod.yaml \
  -f deploy/compose.auth.yaml \
  up -d caddy
```

3. Проверьте, что запрос без пароля получает `401`, а с паролем передаёт `X-Chat-Token` без утечки `Authorization` в backend (`header_up -Authorization`).

**Вариант 2 — на уровне самого FastAPI-приложения (для стендов без Caddy):**
- Задайте `DM_APP_BASIC_AUTH_USER` и `DM_APP_BASIC_AUTH_PASSWORD` (HTTP Basic Auth) **либо** `DM_APP_ACCESS_TOKEN` (`Authorization: Bearer <token>` или `X-Access-Token`).
- Маршруты `/api/v1/health` и `/robots.txt` остаются доступными для healthcheck; остальные маршруты возвращают `401 ACCESS_AUTH_REQUIRED` без утечки пароля/токена в логи.
- Маршруты `/docs`, `/redoc`, `/openapi.json` отключены в самом FastAPI по умолчанию (`404`, включаются только при явном `DM_ENABLE_API_DOCS=1`).

### Работа за внешним TLS-терминатором

Если HTTPS завершается на внешнем балансировщике или корпоративном прокси, сохраните эквивалентные правила: блокировку `/docs`/`/redoc`/`/openapi.json`/`/metrics`, передачу `X-Correlation-ID` и `X-Chat-Token`, таймаут ответа `>= 130s` и запрет индексации `X-Robots-Tag: noindex, nofollow`.

---

## 4. Резервное копирование, восстановление (`<= 24ч`) и обработка `SUBMIT_UNKNOWN`

Сервис `backup` в `deploy/compose.prod.yaml` работает без сети (`network_mode: none`) и по умолчанию запускает `deploy/backup-cron.sh loop` каждые 6 часов (`DM_BACKUP_INTERVAL_SECONDS=21600`), сохраняя снимки на 14 дней (`DM_BACKUP_RETENTION_DAYS=14`, до `48` копий).

### Ручное создание и проверка резервной копии

```bash
# Онлайн-бэкап SQLite WAL с проверкой PRAGMA integrity_check и foreign_key_check:
python -X utf8 -B scripts/state.py backup \
  --db data/state/digital_mechanic.sqlite3 \
  --output data/backups/manual_$(date -u +%Y%m%dT%H%M%SZ).sqlite3

# Или через скрипт сопровождения (создаёт .sha256 и выполняет ротацию):
DM_SQLITE_PATH=data/state/digital_mechanic.sqlite3 \
DM_BACKUP_DIR=data/backups \
bash deploy/backup-cron.sh backup

# Проверка сохранённой копии:
bash deploy/backup-cron.sh verify data/backups/digital_mechanic_<timestamp>.sqlite3
python -X utf8 -B scripts/state.py integrity --db data/state/digital_mechanic.sqlite3
```

### Процедура восстановления БД (целевой срок восстановления <= 24 ч)

1. Остановите приложение и сервис резервного копирования:

```bash
docker compose --env-file .env \
  -f deploy/compose.yaml \
  -f deploy/compose.customer.yaml \
  -f deploy/compose.prod.yaml \
  stop digital-mechanic backup
```

2. Проверьте целостность и контрольную сумму резервной копии и выполните восстановление:

```bash
bash deploy/backup-cron.sh verify data/backups/<snapshot>.sqlite3
python -X utf8 -B scripts/state.py restore \
  --backup data/backups/<snapshot>.sqlite3 \
  --target data/state/digital_mechanic.sqlite3 \
  --force
```

3. Проверьте незавершённые отправки (`SUBMITTING`):

```bash
python -X utf8 -B scripts/state.py recover --db data/state/digital_mechanic.sqlite3 --dry-run
```

4. Запустите сервисы и проверьте готовность (`lifespan` автоматически переводит зависшие `SUBMITTING` в `SUBMIT_UNKNOWN`):

```bash
docker compose --env-file .env \
  -f deploy/compose.yaml \
  -f deploy/compose.customer.yaml \
  -f deploy/compose.prod.yaml \
  up -d digital-mechanic backup
```

### Регламент при статусе `SUBMIT_UNKNOWN`

Статус `SUBMIT_UNKNOWN` возникает при сетевом обрыве/таймауте `POST /tickets` (`504 TOIR_OUTCOME_UNKNOWN`) или после аварийного перезапуска в момент отправки (`PROCESS_CRASH_DURING_SUBMIT`).
- **Запрещено** автоматически или вручную удалять записи из `ticket_submissions` или обходить блокировку дублей.
- Оператор обязан проверить наличие заявки по `(vehicle_id, session_id)` непосредственно в системе ТОиР и зафиксировать результат в журнале эксплуатации.

---

## 5. Предполётная проверка стенда, мониторинг и откат

### Предполётный чек-лист стенда

1. **Гигиена и релизный QA:**

```bash
python -X utf8 -B scripts/license_gate.py --check-git-history
python -X utf8 -B -m ruff check --no-cache .
python -X utf8 -B -m pytest -p no:cacheprovider -v
python -X utf8 -B scripts/release_qa.py --base-url "https://${DM_DOMAIN}" --execution-mode live_external_stand --with-browser-e2e
```

2. **Проверка внешних маршрутов через HTTPS:**
   - `GET https://${DM_DOMAIN}/api/v1/health` → `200`, `status="ok"`, `ml_ok=true`, `toir_ok=true`, `llm_ok=true`, непустой `index_version`, `degraded_reasons=[]`;
   - `GET https://${DM_DOMAIN}/api/v1/health?strict=true` → `200` (при деградации любого контура, включая LLM/бюджет/circuit breaker/egress, возвращает `503`);
   - `GET https://${DM_DOMAIN}/robots.txt` → `200`, `Disallow: /`;
   - `GET https://${DM_DOMAIN}/docs`, `/redoc` и `/openapi.json` → `404` (как на Caddy, так и напрямую на приложении);
   - Проверка заголовков ответа: `X-Robots-Tag: noindex, nofollow`, `Content-Security-Policy` с `script-src 'self'`, `X-Correlation-ID`.
3. **Проверка журналов и событий эскалации:** убедитесь, что структурированные JSON-логи (`digital_mechanic` и `digital_mechanic.support` со схемой `dm.support_event.v1`) содержат `correlation_id`, не содержат `insecure_default_token_secret`, и **не содержат** токены `X-Chat-Token`, API-ключи, сырые пользовательские запросы или фрагменты руководств.
4. **Проверка бюджета LLM и релизных ворот:** убедитесь, что задан `DM_LLM_DAILY_BUDGET_USD`, `DM_ALLOW_EXTERNAL_MANUAL_EGRESS=0` (если внешний egress не согласован письменно), и сверитесь с полным чек-листом в [`docs/RELEASE_CHECKLIST.md`](RELEASE_CHECKLIST.md).

### Диагностика инцидентов и план отката

| Симптом | Причина | Действие оператора |
|---|---|---|
| `GET /api/v1/health` показывает `status=degraded` (`ml_ok=false`, `toir_ok=false` или `llm_ok=false`) и `?strict=true` возвращает `503` | Недоступен ML, ТОиР или LLM сервис, сработал egress-блок, разомкнут circuit breaker или исчерпан `DM_LLM_DAILY_BUDGET_USD` | Проверить поле `llm.reason` и `degraded_reasons`, доступность `DM_ML_API_URL`, `DM_TOIR_API_URL`, `DM_LLM_BASE_URL` и сетевые таймауты |
| `503 BUDGET_EXHAUSTED` | Достигнут `DM_LLM_DAILY_BUDGET_USD` или лимит вызовов хода | Проверить отчёт `scripts/economics.py`, убедиться в отсутствии паразитного трафика, при необходимости скорректировать лимит |
| `504 TURN_TIMEOUT` / `504 DRAFT_TIMEOUT` | Задержка ответа LLM превышает `DM_LLM_TIMEOUT_SECONDS` / `DM_TURN_TIMEOUT_SECONDS` | Проверить загрузку LLM-сервера; сессия сохранена, механик может повторить запрос |
| `502 TOIR_REJECTED` | Временная ошибка или отказ ТОиР | Состояние `SUBMIT_FAILED`: после устранения причины допустима повторная отправка подтверждённого черновика |
| Ошибка после обновления образа | Регрессия новой сборки | Переключить тег образа/коммит на предыдущий проверенный релиз, при необходимости откатить `CURRENT.json` и восстановить SQLite-бэкап из `data/backups/` |

---

## 6. Расчёт экономики эксплуатации

Для выгрузки 4-табличного отчёта (полный сценарий с разделением успешных и неуспешных путей, повторами и `$0.00` лексическими запросами, разбивка по 11 шагам, отдельная разовая индексация и годовая экстраполяция на парк `50` ТС × `26` проверок × `2–3` вопроса) выполните:

```bash
python -X utf8 -B scripts/economics.py \
  --db data/state/digital_mechanic.sqlite3 \
  --output-json /tmp/economics_report.json \
  --output-md /tmp/economics_report.md \
  --output-csv /tmp/fleet_50_costs.csv \
  --output-xlsx /tmp/economics_report.xlsx
```

Храните сгенерированные отчёты вне репозитория Git. При отсутствии фактического учёта токенов у провайдера отчёт сохраняет значение `UNKNOWN` (`null`) и нижнюю границу известных расходов, никогда не подменяя неизвестные значения нулём. Подробный чек-лист публикации таблицы и сценария видео см. в [`docs/RELEASE_CHECKLIST.md`](RELEASE_CHECKLIST.md).

---

## 7. Сценарий демонстрационной видеозаписи (один дубль, <= 3 минут)

- **Целевая длительность:** `120–150 секунд` (жёсткий предел **`<= 180 секунд`**).
- **Формат:** один непрерывный дубль без монтажных склеек, крупный читаемый интерфейс, реальный сервер приложения.

| Временной отрезок | Действия на экране | Что подтверждается |
|---|---|---|
| `0:00 – 0:20` | Открыть веб-интерфейс, показать статус сервисов ML/ТОиР, версию индекса и плашку политики уверенности (`< 0.65`) | Работоспособность стенда, прозрачность политики |
| `0:20 – 0:55` | Выбрать ТС с аномалией (`C1`), нажать «Проверить запись», показать карточку вердикта, разделённые блоки «Инженерные гипотезы» и «Проверки по руководству», открыть страницу руководства по ссылке | Привязка к двигателю, разделение гипотез и норм, просмотр только процитированных страниц |
| `0:55 – 1:25` | Задать уточняющий вопрос «Можно ли своим ходом перегнать машину на базу?», показать сохранение черновика и корректную формулировку без ложного разрешения движения; открыть черновик и явно подтвердить отправку в ТОиР (`201`, `ticket_id`) | Контекстный диалог, правило запрета выпуска, отсутствие автоотправки и явное подтверждение механика |
| `1:25 – 1:50` | Выбрать запись со сбоем (`check_failed` / `bad`, сценарий `C3`) → «Сбой записи», кнопка заявки отключена; затем показать запись с предупреждением (`warning` / низкая уверенность) и обязательным флажком подтверждения осмотра | Жёсткая остановка при плохом сигнале и явный ACK при предупреждении |
| `1:50 – 2:15` | Показать отказ при отсутствии применимой процедуры (`INSUFFICIENT_EVIDENCE`, без заявки) и вопрос по тепловым зазорам клапанов ЯМЗ-236М2 с карточкой расхождения двух руководств (`236-3902150-Б РЭ` и `236.01.01 РК`) | Честный отказ без выдуманной заявки и выявление противоречий между руководствами |
| `2:15 – 2:30` | Краткий итог: ограничения ассистента и ссылка на воспроизводимый отчёт по экономике | Честные границы применения и готовность к эксплуатации |

### Проверка длительности записи перед сдачей

```bash
python -X utf8 -B scripts/release_qa.py \
  --demo-video path/to/demo_single_take.mp4 \
  --require-demo-video \
  --skip-pytest --skip-smoke --skip-semantic-qa
```

Команда проверяет контейнер видео и завершается с кодом `0` только если фактическая длительность `0 < duration <= 180.0` секунд.
