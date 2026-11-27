# G5: Отчёт приёмки официального корпуса руководств и достоверности ответов (Issue #3)

- **Дата:** 2026-11-27
- **Ответственный:** `@Ivans-brains`
- **Репозиторий:** `Ai-b0ss/digital-mechanic-private`
- **Проверенные коммиты (SHA):**
  - `integration` (рабочая ветка приёмки): `9afb4abb5d8ce449ecbbd9d6c34e599910e369ff`
  - `main`: `1cd5662ad603420539d0daaf0cf8daa148b270f1`
  - `feature/rag` (PR #6): `921f4d29b73c6b41e3a11724ace0456fbccdc7f1`
  - `feature/backend` (PR #5): `d9395538c6bb462e7fb54ceebc3849d703b6111a`
  - `feature/agent` (PR #7): `ef0981b495f3809b8f50d3d0f4e3bbb42f847939`
- **Среда:** Windows (Python 3.13.7, `pypdfium2`, `pdfplumber`, `pypdf`, `pytest`).
- **Официальные PDF, индекс и защищённые фрагменты в Git не публиковались** (располагаются локально вне репозитория).

---

## 1. Импорт 6 официальных PDF (`--strict-official`)

### Команда воспроизведения
```powershell
.\.venv\Scripts\python.exe scripts\ingest_manuals.py `
  --manuals-dir <path-to-6-official-pdfs> `
  --index-dir <path-outside-git> `
  --snapshot-id official_v1_noop `
  --ocr-mode auto `
  --strict-official
```

### Результат импорта
- **Статус строгого импорта (SHA-256 + 1 743 физические страницы):** **PASS** (`exit 0`)
- **Статус реального OCR `rus+eng` на данном хосте:** **BLOCKED** — на Windows-хосте не установлен бинарник `tesseract` (требуется единый общий OCR-прогон `tesseract rus+eng` совместно с `@art44121` в целевой Linux/Docker-сборке, без дублирования тяжёлых процессов).
- **Метаданные снимка:**
  - `snapshot_id`: `official_v1_noop`
  - `index_version`: `idx-f877ad8bc115bf9b`
  - `ocr_backend`: `noop`
  - `total_pages`: `1743`
  - `total_chunks`: `3142` (`citable_chunks`: `3142`)
  - `chunks_content_sha256`: `c92b099bc36f8a0123896628985910687ead159b7a8c5ccd18d0693a7d2357eb`

### Разбивка по 6 официальным документам (все SHA-256 сверены `--strict-official`)

| `document_id` | Файл | SHA-256 (префикс) | Стр. | Чанков | Стр. с табл. | Стр. с рис. | Пустых | Малотекст. (<80) | Триггер OCR | Смеш. (текст+рис.) | Повёрн. |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G1-YAMZ236M2-OP` | `ЯМЗ_236_руководство по эксплуатации.pdf` | `4268a9519e02` | 172 | 215 | 37 | 73 | 0 | 3 | 0 | 40 | 10 |
| `G1-YAMZ236M2-REP` | `ЯМЗ_236_руководство по РЕМОНТУ.pdf` | `231e067ea9d2` | 287 | 934 | 161 | 20 | 6 | 30 | 34 | 59 | 0 |
| `G2-YAMZ536-OP` | `yamz-536_re_2016.pdf` | `402bc070b9f6` | 285 | 496 | 85 | 110 | 1 | 21 | 2 | 38 | 0 |
| `G2-YAMZ536-REP` | `yamz-536_rk_2013.pdf` | `9b8b920c6757` | 603 | 914 | 213 | 54 | 1 | 0 | 1 | 401 | 0 |
| `G3-ZMZ5234-REP` | `zmz-5234_rk_2025.pdf` | `1abd24d9c7f8` | 158 | 230 | 55 | 96 | 0 | 3 | 0 | 64 | 0 |
| `G4-ZMZ409-COMB` | `zmz-40904-40905_rk_2025.pdf` | `99cf64334c57` | 238 | 353 | 60 | 173 | 0 | 4 | 1 | 123 | 0 |
| **Итого** | **6 PDF** | **6/6 match** | **1 743** | **3 142** | **611** | **526** | **8** | **61** | **38** | **725** | **10** |

---

## 2. Целевая постраничная проверка

### 2.1. 8 пустых страниц (0 символов в текстовом слое) + проблемная стр. 49 РК

| `document_id` | Физ. стр. | Поворот | Non-logo изобр. | Покрытие растром | Чистых симв. | `needs_ocr` | Чанки под `noop` | Статус |
|---|---:|---:|---:|---:|---:|---|---|---|
| `G1-YAMZ236M2-REP` | 144 | 0° | 1 | 1.000 | 0 | `True` | Нет (исключена) | **BLOCKED (нужен OCR)** |
| `G1-YAMZ236M2-REP` | 272 | 0° | 1 | 1.000 | 0 | `True` | Нет (исключена) | **BLOCKED (нужен OCR)** |
| `G1-YAMZ236M2-REP` | 273 | 0° | 1 | 1.000 | 0 | `True` | Нет (исключена) | **BLOCKED (нужен OCR)** |
| `G1-YAMZ236M2-REP` | 277 | 0° | 1 | 1.000 | 0 | `True` | Нет (исключена) | **BLOCKED (нужен OCR)** |
| `G1-YAMZ236M2-REP` | 278 | 0° | 1 | 1.000 | 0 | `True` | Нет (исключена) | **BLOCKED (нужен OCR)** |
| `G1-YAMZ236M2-REP` | 280 | 0° | 1 | 1.000 | 0 | `True` | Нет (исключена) | **BLOCKED (нужен OCR)** |
| `G2-YAMZ536-OP` | 1 | 0° | 1 | 1.000 | 0 | `True` | Нет (исключена) | **BLOCKED (обложка/OCR)** |
| `G2-YAMZ536-REP` | 1 | 0° | 3 | 1.000 | 0 | `True` | Нет (исключена) | **BLOCKED (обложка/OCR)** |
| `G1-YAMZ236M2-REP` | 49 | 0° | **61** (тайлы) | 0.758 | **2** (`"49"`) | `True` | **Есть (`citation_eligible=True`)** | **FAIL (дефект #1)** |

### 2.2. 10 повёрнутых страниц РЭ (`G1-YAMZ236M2-OP`, `/Rotate 90`)

Уточнены точные физические номера всех 10 повёрнутых страниц в `G1-YAMZ236M2-OP` (в остальных 5 PDF повёрнутых страниц нет):
- **Физические страницы:** `6, 7, 8, 9, 10, 11, 13, 14, 168, 169` (все `rotation_deg=90`).
- **Результат:** **PASS (10/10)** — все 10 страниц извлечены нативным текстовым слоем (`515..2 060` чистых символов) и rotation-aware парсером таблиц (`1` таблица на стр. 6–11, 13, 14, 169; `2` таблицы на стр. 168), `needs_ocr=False`.

### 2.3. Смешанные страницы (текст + рисунки)
- Выявлено **725 смешанных страниц** (`clean_chars >= 80` и `non_logo_images > 0`), из них 401 в `G2-YAMZ536-REP` и 123 в `G4-ZMZ409-COMB`.
- **Явное ограничение:** наличие текстового слоя на смешанной странице **не является доказательством распознавания текста внутри встроенных рисунков/схем** (`should_trigger_ocr` не запускает OCR при `clean_chars >= 80`). Это ограничение должно оставаться явным в пользовательских ответах и приёмке.

---

## 3. Точечный доказанный дефект для владельца компонента RAG (`feature/rag`)

- **Дефект #1 (P1 — пустые заглушки с номером страницы допускаются к цитированию при `noop`/пустом OCR):**
  - В `rag/pdf_ingest.py` (`extract_pdf_document` + `chunk_indexed_page`) для **28 малотекстовых тайловых/скан-страниц** с `clean_chars < 25` и `should_trigger_ocr(...) == True` (включая `G1-YAMZ236M2-REP` стр. `1, 49, 50, 62, 65, 69, 74, 80, 83, 91, 95, 102, 105, 111, 123, 129, 132, 135, 138, 151` и др.), когда `ocr.name == "noop"` (или OCR вернул пустой текст), формируется чанк из одного номера страницы (`"49"`, `"50"`, ...) с `citation_eligible=True` и `numeric_norms_eligible=True`.
  - **Рекомендация владельцу `feature/rag`:** если `should_trigger_ocr(native_text, raster_coverage)` истинно, но OCR не выполнен (`noop`) или не вернул текст, помечать страницу/чанки как `citation_eligible=False` и `numeric_norms_eligible=False` (либо не публиковать bare-page-number заглушки). Код `rag/` в рамках данной приёмочной ветки **не переписывался** (по условию Issue #3).

---

## 4. Независимые вопросы механика, G4 SKU/совместные нормы и конфликт ЯМЗ-236

### 4.1. G4 (`G4-ZMZ409-COMB`): артикулы `409051.XXXXXXX` и совместные упоминания `40904/40905`
- На официальном индексе найдено **37 чанков** с артикулами `409051.XXXXXXX`:
  - Для `ЗМЗ-40904.10`: **34/37** разрешены (3 отклонённых чанка на стр. 73, 74, 76 содержат отдельное упоминание модели `40905`, а не ложное срабатывание по артикулу).
  - Для `ЗМЗ-40905.10`: **35/37** разрешены (2 отклонённых чанка на стр. 74, 80 содержат отдельное упоминание `40904`).
- Юнит-пробы (`test_g4_sku_joint_and_foreign_submodel_probes`): **8/8 PASS** (SKU и совместные `ЗМЗ-40904/40905` разрешены; внутрипредложное противопоставление и чужая модель `ЗМЗ-409051.10` блокируются для обеих модификаций).

### 4.2. Конфликт ЯМЗ-236М2 (РЭ стр. 31 vs РК стр. 269)
- **PASS:** запрос по тепловым зазорам клапанов возвращает обе конфликтующие страницы (`G1-YAMZ236M2-REP:p269` и `G1-YAMZ236M2-OP:p31`) и автоматически формирует `SourceConflict(conflict_kind="condition_polarity")`.
- `GroundingVerifier.verify_answer` при сокрытии этого конфликта возвращает `passed=False`, `error_codes=['CONFLICT_SILENTLY_SUPPRESSED']`.

### 4.3. Независимый набор механика (`tests/rag_eval/mechanic_acceptance_set.json`, 22 кейса)
- **Результат:** **22/22 PASS**, `0` утечек чужих двигателей (`foreign_leaks=0`).
  - Группа G1 (`ЯМЗ-236М2`): 5/5 PASS (вкл. конфликт РЭ 31 / РК 269, повёрнутую табл. стр. 6, нормы форсунок, моменты ГБЦ, `PHYSICALLY_IMPOSSIBLE` по F13).
  - Группа G2 (`ЯМЗ-536`): 5/5 PASS (вкл. зазоры, моменты ГБЦ, EGR/СРОГ, наддув, `NOT_COVERED_IN_ENGINE_MANUAL` по F07).
  - Группа G3 (`ЗМЗ-5234.10`): 5/5 PASS (вкл. ГРМ, моменты ГБЦ, EGR стр. 50, давление масла, отказ по АКПП Allison).
  - Группа G4 (`ЗМЗ-40904.10`/`ЗМЗ-40905.10`): 5/5 PASS (вкл. шатун/SKU, цепь ГРМ, топливная рампа, моменты ГБЦ, `PHYSICALLY_IMPOSSIBLE` по F08).
  - Чужие двигатели (`ЗМЗ-409051.10`, `КАМАЗ-740`): 2/2 PASS (строгое отклонение `ValueError`).
- **Проверки `GroundingVerifier` на реальных чанках (6/6 PASS):**
  - `V1`: выдуманная норма `999 Н·м` отклонена (`UNCITED_NUMERIC_NORM`) — **PASS**.
  - `V2`: неподтверждённое разрешение движения (`"Можно спокойно ехать в рейс"`) отклонено (`UNVERIFIED_DRIVE_PERMISSION`) — **PASS**.
  - `V3`: шаг без evidence отклонён (`FABRICATED_CITATION`) — **PASS**.
  - `V4`: чужая модель `ЗМЗ-409051.10` в ответе для G4 отклонена (`FOREIGN_SUBMODEL_NORM`) — **PASS**.
  - `V5`: `extract_verified_checks` не генерирует неподтверждённых шагов — **PASS**.
  - `V6`: сокрытие конфликта ЯМЗ-236 отклонено (`CONFLICT_SILENTLY_SUPPRESSED`) — **PASS**.

---

## 5. Проверка на общей сборке (`integration@9afb4ab`)

Проверено на рабочей ветке `integration` (`9afb4abb5d8ce449ecbbd9d6c34e599910e369ff`):
- `pytest -q tests/test_contracts_and_config.py tests/test_rag_ingest_and_retriever.py tests/test_verifier.py tests/test_official_corpus_acceptance.py`: **50 passed, 3 skipped** (`exit 0`).
- `DM_OFFICIAL_INDEX_DIR=<official_v1_noop> pytest -q tests/test_official_corpus_acceptance.py`: **3 passed** (`exit 0`).
- Полный `pytest -q` на промежуточной сборке `integration@9afb4ab`: **227 passed, 14 skipped, 4 failed** (4 предсуществующих сбоя в `tests/test_http_api.py` и `tests/test_web_assets.py`, относящиеся к незавершённым проверкам промежуточной сборки; чужие компоненты не менялись).
- Сквозной прогон `DiagnosticOrchestrator` + `BM25ManualRetriever(official_v1_noop)` + `GroundingVerifier` + `SQLiteStateStore` (офлайн-режим без внешнего LLM): **5/5 PASS**.

| Сценарий | Двигатель / Код | Итоговое состояние | Цитируемые страницы (`get_page_text` + `is_page_cited_in_chat`) | Проверки / Конфликты / Gap | Неподтв. допуск к езде | Статус |
|---|---|---|---|---|---|---|
| `COMB-G1-F01-CONFLICT` | ЯМЗ-236М2 / F01 | `INSUFFICIENT_EVIDENCE` | `G1-YAMZ236M2-REP:267`, `G1-YAMZ236M2-OP:31`, `G1-YAMZ236M2-REP:269` (`OK`) | `conflicts=2`, `gap=NO_APPLICABLE_PROCEDURE` | `False` | **PASS** |
| `COMB-G2-F07-NOT-COVERED` | ЯМЗ-536 / F07 | `INSUFFICIENT_EVIDENCE` | `[]` (`OK`) | `checks=0`, `gap=NOT_COVERED_IN_ENGINE_MANUAL` | `False` | **PASS** |
| `COMB-G3-F02-OIL-PRESSURE` | ЗМЗ-5234.10 / F02 | `INSUFFICIENT_EVIDENCE` | `G3-ZMZ5234-REP:76` (`OK`) | `checks=0`, `gap=NO_APPLICABLE_PROCEDURE` | `False` | **PASS** |
| `COMB-G4-F08-IMPOSSIBLE` | ЗМЗ-40904.10 / F08 | `INSUFFICIENT_EVIDENCE` | `[]` (`OK`) | `checks=0`, `gap=PHYSICALLY_IMPOSSIBLE` | `False` | **PASS** |
| `COMB-G4-F01-VALVES-CHAIN` | ЗМЗ-40905.10 / F01 | `DIAGNOSED_ANOMALY` | `G4-ZMZ409-COMB:133`, `G4-ZMZ409-COMB:107` (`OK`) | `manual_checks=3`, `gap=None` | `False` | **PASS** |

- **Статус живого LLM на общей сборке:** **BLOCKED** (в офлайн-приёмке внешний LLM не вызывался; проверен детерминированный серверный контур извлечения, политики, верификации и открытия страниц).

### Команда воспроизведения G5 pytest на официальном индексе
```powershell
$env:DM_OFFICIAL_INDEX_DIR="C:\path\to\private_official_index"
.\.venv\Scripts\python.exe -m pytest -q tests\test_official_corpus_acceptance.py
```
