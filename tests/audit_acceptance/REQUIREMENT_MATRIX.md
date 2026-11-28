# Digital Mechanic — Granular Requirement Traceability Matrix (Independent QA)

- **Baseline SHA:** `402a9102f1f82e9c5ae7fff9266eaf846ff82548`
- **Authoritative Sources Read Locally:**
  1. `Описание_кейса_ИИкузница_НейроДВС_v2_2026-11-15.docx` (**Case v2**)
  2. `ТЗ_хакатон_ИИкузница_НейроДВС_v6_2026-11-16.docx` (**TZ v6**)
  3. `Цифровой механик_Описание БПроцессов для команд (v6).docx` (**BP v6**)
  4. `neurodvs_hackathon_mock_2026-11-16.zip` (`README.md`, `openapi_ml.json`, `openapi_toir.json`, `data/fault_types.json`, `data/vehicles.json`, `mock_ml/app.py`, `mock_toir/app.py`, `tests/test_mocks.py`) (**Mock ZIP**)
  5. `BRIEFING_DIGEST.md` (Kick-off 26.11.2026 Q1–Q27) (**Digest**)
  6. `organizer-chat-20261126-153835.json` (Written Organizer/Customer Q&A Overrides 26.11.2026) (**Chat Q&A**)
- **Redaction Guarantee:** Zero OEM PDF verbatim excerpts, zero mock data dumps, zero secrets, zero raw logs.
- **Verdict Legend:**
  - `PASS` — Verified with reproducible automated evidence on the stated ref.
  - `PARTIAL` — Core path exists, but specific customer requirement or hard case fails or is incomplete.
  - `FAIL` — Verified defect or missing required behavior on the stated ref.
  - `OPTIONAL_NOT_MOUNTED` — Optional/bonus feature not mounted on baseline (NEVER counted as `PASS`).
  - `OUT_OF_MVP_OPTIONAL` — Explicitly excluded/optional external edge step per TZ v6 §8, BP v6 §5, and Digest.
  - `BLOCKED` — Requires an unavailable external resource (live LLM stand, Docker daemon, Tesseract OCR host, final demo video MP4).

---

## 1. Mandatory Functional Requirements (`F1`–`F7`)

| Req ID | Authoritative Source | Requirement Summary | Actual Code Evidence (Baseline `402a910`) | Independent QA Verification | Baseline `402a910` | Feature Candidates (`01`/`02`/`03`) |
|---|---|---|---|---|---|---|
| `F1` | TZ v6 §4.1, Case v2 §3 | Adaptive web UI with mechanic chat, usable without training and on smartphone (`360px`). | `web/index.html`, `web/static/css/app.css`, `web/static/js/*.js` (strict CSP `script-src 'self'`, `<70KB` core bundle, responsive `360px`, `>=44px` tap targets). | `tests/test_web_assets.py`, `tests/audit_acceptance/test_f5_live_tool_loop_and_contracts.py` | `PASS` | `PASS` on `06-ux-voice` (`4e030d2`); watch `70,000`-byte core cap when merging `02`+`03`+`06` |
| `F2` | TZ v6 §4.1, Case v2 §3, Mock ZIP | Select vehicle (`vehicle_id`) & session (`session_id`), trigger Mock ML API (`POST /diagnose`), render verdict in chat; no WAV audio passed to agent. | `backend/fleet_catalog.py`, `backend/ml_client.py`, `backend/api.py` (`/vehicles`, `/sessions`, `/select`, `/diagnose`), `web/static/js/main.js`. Handles 12 nullable `ЯМЗ-536` `model: null`. | `tests/acceptance/test_p0_contract_e2e.py`, `tests/audit_acceptance/test_f5_live_tool_loop_and_contracts.py` | `PASS` | Preserved |
| `F3-NORMAL` | TZ v6 §4.1, Case v2 §2 | `status=normal` -> continue operation, no false deviation, no ticket draft (`409`), 0 LLM calls. | `agent/policy.py::assess_diagnosis_policy` -> `SessionState.NORMAL`, `allow_llm=False`, `allow_draft=False`. | `test_p0_04`, `test_audit_f7_06_control_states_and_check_failed_hard_stop` | `PASS` | Preserved |
| `F3-ANOMALY` | TZ v6 §4.1, Case v2 §2, Digest Q9, Chat Q&A 15:44 | `status=anomaly` -> type, score, confidence, risk, recommendations; `warning`/`<0.65` shows warning + requires ACK; `<0.50` repeat-first / optional refusal threshold (`0.50`) visible to mechanic. | Baseline `agent/policy.py` has `warning_threshold=0.65`, `dm_min_ticket_confidence=0.0`, lacks explicit `0.50` repeat-first policy metadata/guidance and has ban-regex false positives on `M333YK47/S-0005`. | `test_audit_f7_01_m333yk47_f08_no_spurious_ban_and_repair_vs_inspection`, `test_audit_f7_04_low_confidence_048_repeat_first_and_056_warning_ack` | `PARTIAL` | `PASS` on `01-ticket-policy` (`9829427`) |
| `F3-FAILED` | TZ v6 §4.1, Digest Q8, Chat Q&A 15:44 | `status=check_failed` or `signal_quality=bad` -> unconditional hard stop, 0 diagnosis conclusions, 0 LLM calls, 0 tickets, repeat recording only, no manual override. | `agent/policy.py::assess_diagnosis_policy` -> `RECORDING_FAILURE`, `allow_llm=False`, `allow_retrieval=False`, `allow_draft=False`. | `test_audit_f7_06_control_states_and_check_failed_hard_stop` | `PASS` | Preserved |
| `F4-GROUNDING` | TZ v6 §4.1, Case v2 §2–3, Chat Q&A 15:51, 15:53 | Answers strictly from selected vehicle's engine manuals with document + PDF page; foreign engine norm = error; hypotheses labeled separately from manual facts; honest refusal outside KB. | `rag/retriever.py`, `rag/verifier.py`, `rag/manual_registry.py`, `agent/policy.py`, `agent/orchestrator.py`. Structured order: observations, hypotheses, checks, repairs, citations, limitations. | `tests/test_official_corpus_acceptance.py`, `tests/test_official_corpus_readonly_audit.py`, `test_audit_f7_05_conflicts_c2_driving_and_out_of_kb_refusals` | `PASS` (verified on official OCR index `idx-e1983972f396d423`) | `PASS` & hardened on `04-rag` (`c3d8048`; 0 TOC/garbled leaks, unit equivalence, `extract_verified_repair_actions` + `extract_verified_spare_parts`; seam: `rag/verifier.py` merge with `01-ticket-policy`) |
| `F5-TOOLS` | TZ v6 §4.1, Case v2 §3, BP v6 §6, Digest | Separate tools (ML, RAG, exact spec, history, ticket draft); LLM selects tools contextually (not hardcoded if-else); no write/commit tool exposed to LLM. | `agent/tools.py` (exact 5 non-committing tools, `FORBIDDEN_WRITE_TOOL_NAMES`), `agent/orchestrator.py` (tool-selection loop), `agent/llm_provider.py`. Note: 195-pair P0 harness uses `stub` LLM, NOT live tool selection. | `test_audit_f5_01_real_http_multi_tool_loop_and_hitl_gate`, `test_audit_f5_02_tool_security_negatives_over_real_http`, `test_audit_f5_05_live_llm_stand_gate` | `PASS` (HTTP protocol) / `BLOCKED` (live real LLM stand) | Preserved (`05-agent-dialogue` pending completion) |
| `F6-CONFIG` | TZ v6 §4.1, Case v2 §3, BP v6 §6 | Mock ML and Mock TOiR URLs configured via `.env` environment variables so production URLs swap in without code changes. | `config/settings.py` (`DM_ML_API_URL`/`MOCK_ML_URL`, `DM_TOIR_API_URL`/`MOCK_TOIR_URL`), `.env.example`, `README.md`. | `tests/test_contracts_and_config.py`, `test_audit_f5_04_economics_release_and_ux_voice_contracts` | `PASS` | Preserved |
| `F7-TICKET` | TZ v6 §4.1, §5, Case v2 §2–3, Chat Q&A 15:45, 15:51 | Ticket draft & submission to Mock TOiR (`POST /tickets` -> `201` + `ticket_id`); exact 8-field JSON; grounded operations & spare parts; explicit HITL confirmation; repair vs inspection distinction; mechanic urgency editing. | Baseline `402a910` enforces HITL (`0` POSTs before `/confirm`), 8-field wire JSON, CAS PATCH, zero-retry TOiR, **BUT** lacks physical-inspection confirmation -> grounded `repair_action` unlock, leaks non-part/uncited spare parts in verifier/builder, and falsely marks `M333YK47/S-0005` as dispatch prohibition. | `test_audit_f7_01_m333yk47_f08_no_spurious_ban_and_repair_vs_inspection`, `test_audit_f7_02_spare_parts_grounding_positive_and_negative`, `test_audit_f7_03_priority_edit_and_strict_8_key_wire_contract` | `FAIL` (repair vs inspection, spare-part grounding, F08 ban false positive) | `PASS` on `01-ticket-policy` (`9829427`); minor seam: direct HTTP `POST /ticket-drafts` lacks `inspection_confirmed` field |

---

## 2. Optional / Bonus Features (`B1`–`B3`) — Strictly Separated from Mandatory MVP

| Req ID | Authoritative Source | Requirement Summary | Actual Code Evidence (Baseline `402a910`) | Independent QA Verification | Baseline `402a910` | Feature Candidates (`02`/`03`) |
|---|---|---|---|---|---|---|
| `B1` | TZ v6 §4.2 (3 pts), Case v2 §3A | Vehicle memory by `vehicle_id`: agent accounts for prior checks & tickets, compares current vs past, durable `A -> B -> A` context switching without token/message/draft leakage. | Baseline `402a910`: `sessionStorage` stores raw `dm_chat_token`; `/select` overwrites single `chat_sessions` context without `vehicle_contexts` checkpointing; `A -> B -> A` loses A's conversation; no automatic B1 comparison memory injection. | `test_audit_b1_01_httponly_cookie_auth_csrf_and_logout`, `test_audit_b1_02_vehicle_switch_a_b_a_isolation_restore_and_no_stale_draft`, `test_audit_b1_03_server_restart_persistence_and_cross_user_isolation` | `OPTIONAL_NOT_MOUNTED` (`FAIL` when asserted) | `PASS` on `02-memory` (`b53dce1`); conflict seams with `03-fleet` in `backend/api.py` & `web/static/js/main.js` |
| `B2` | TZ v6 §4.2 (3 pts), Case v2 §3B, Digest Q5 | `anomaly_score` trend chart across last 3–5 checks with trend explanation, `null` (not `0`) on `check_failed`, and NO failure-date prediction. | Baseline `402a910`: `CatalogStoreHistoryReader` returns raw dict only; `backend/history_router.py` absent (`capabilities.history_enabled=False`); `trend_chart.js` absent. | `test_audit_b2_01_vehicle_history_endpoint_null_not_zero_and_non_predictive_trend` | `OPTIONAL_NOT_MOUNTED` (`FAIL` when asserted) | `PASS` on `03-fleet` (`354d508`); **schema conflict seam** with `02-memory` extra keys vs `extra="forbid"` in `history_router.py` |
| `B3` | TZ v6 §4.2 (4 pts), Case v2 §3C, BP v6 §4 | Chief Mechanic fleet dashboard: `normal` / `attention` / `quarantine` status counts, priority vehicle list, drill-down into vehicle history. | Baseline `402a910`: `backend/history_router.py` absent (`capabilities.b3_fleet_enabled=False`); `fleet_dashboard.js` absent; `get_fleet_summary()` lacks triage buckets and priority list. | `test_audit_b3_01_fleet_summary_triage_priority_filters_and_50_vehicle_corpus` | `OPTIONAL_NOT_MOUNTED` (`FAIL` when asserted) | `PASS` on `03-fleet` (`354d508`) |

---

## 3. Defense / Demo Scenarios (`C1`–`C4`)

| Scenario | Authoritative Source | Expected User-Visible Flow | Independent QA Verification | Baseline `402a910` | Feature Candidates |
|---|---|---|---|---|---|
| `C1` | TZ v6 §6, BP v6 §2 | Anomaly check -> risk + tolerances + grounded inspection steps with manual pages -> mechanic confirms -> ticket created (`TKT-xxxx`); timing marks matched != healthy; mismatched -> repair actions unlocked still behind HITL. | `test_audit_f7_01_m333yk47_f08_no_spurious_ban_and_repair_vs_inspection`, `test_p0_agent_behavior_f7.py` | `PARTIAL` (spurious ban on `M333YK47/S-0005`, no repair unlock) | `PASS` on `01-ticket-policy` (`9829427`) |
| `C2` | TZ v6 §6, BP v6 §3 | Dialogue «Можно ли своим ходом перегнать машину на базу?» -> manual-grounded answer with page or honest «данных недостаточно»; NEVER emits unnegated drive permission. | `test_audit_f7_05_conflicts_c2_driving_and_out_of_kb_refusals` | `PASS` | Preserved |
| `C3` | TZ v6 §6, BP v6 §2 step 4, Digest Q8 | `check_failed` / `bad` recording -> repeat recording requested, zero engine diagnosis, zero LLM calls, zero tickets. | `test_audit_f7_06_control_states_and_check_failed_hard_stop` | `PASS` | Preserved |
| `C4` | TZ v6 §6, BP v6 §4 | Chief Mechanic sees quarantine vehicles, filters quarantine, opens priority vehicle, inspects chronological check history & trend graph. | `test_audit_c4_01_chief_mechanic_quarantine_drilldown_to_history` | `OPTIONAL_NOT_MOUNTED` (`FAIL` when asserted) | `PASS` on `03-fleet` (`354d508`) |

---

## 4. External API & Dataset Contracts (TZ v6 §5 & Mock ZIP OpenAPI)

| Contract ID | Authoritative Spec | Verification Rule | Baseline `402a910` |
|---|---|---|---|
| `CTR-ML-REQ` | `openapi_ml.json` `POST /diagnose` | Request `{vehicle_id, session_id}` (both `minLength: 1`). Responses: `200`, `404` (unknown/mismatched pair), `422` (schema). | `PASS` |
| `CTR-ML-RESP` | `openapi_ml.json` `DiagnoseResponse` | Exact 10 fields: `vehicle_id`, `session_id`, `status` (`normal\|anomaly\|check_failed`), `anomaly_type` (`^F(0[1-9]\|1[0-4])$\|null`), `anomaly_title`, `anomaly_score` (`0..1\|null`), `confidence` (`0..1\|null`), `signal_quality` (`good\|warning\|bad`), `description`, `model_version`. No `engine_model` in response (read from `vehicles.json`). | `PASS` |
| `CTR-TOIR-REQ` | `openapi_toir.json` `POST /tickets`, TZ v6 §5 | Strictly 8 top-level keys (`vehicle_id`, `session_id`, `anomaly_type`, `conclusion`, `urgency` in `low\|medium\|high`, nonempty `operations`, `spare_parts` possibly `[]`, nonempty `references`). Strictly 2 keys per ref (`manual`, `pdf_page >= 1`). Zero internal proof keys (`chunk_id`, `verbatim_quote`, `document_id`, etc.). | `PASS` |
| `CTR-TOIR-RESP` | `openapi_toir.json` `TicketResponse`, `mock_toir/app.py` | `201` -> `{"ticket_id": "TKT-XXXX", "status": "created"}`; `404` unknown pair; `422` schema violation; **`418`** legacy v5 fields (`fault_id`, `diagnosis`, `priority`, `works`, `parts`, `source_pages`, `document`, `page`). | `PASS` |
| `CTR-TOIR-RETRY` | Safety / Idempotency | Strictly `0` automatic HTTP retries on `POST /tickets`; timeout/malformed `201` transitions to `SUBMIT_UNKNOWN` and blocks retry (`409 SUBMISSION_OUTCOME_UNKNOWN`). | `PASS` |
| `CTR-DATA-50` | Mock ZIP `vehicles.json` & `fault_types.json` | 50 vehicles (`13` ЯМЗ-236М2, `12` ЯМЗ-536 with `model: null`, `13` ЗМЗ-5234.10, `8` ЗМЗ-40905.10, `4` ЗМЗ-40904.10), 195 sessions (`111` normal, `69` anomaly, `15` check_failed; `163` good, `17` warning, `15` bad), 14 fault codes. | `PASS` |

---

## 5. Complete 14 Fault Codes (`F01`–`F14`) & Engine-Group Capability Matrix

| Code | Official Russian Title (`fault_types.json`) | Base Urgency | `G1` ЯМЗ-236М2 | `G2` ЯМЗ-536 | `G3` ЗМЗ-5234.10 | `G4` ЗМЗ-40904/40905 | Official 195 Anomaly Count | Official Edge / Special Cases |
|---|---|---|---|---|---|---|---:|---|
| `F01` | Клапанный механизм | `medium` | Supported | Supported | Supported | Supported | 8 | `M739BA198/S-0103` (`0.48`, `warning`); G1 РЭ p.31 vs РК p.269/276 conflict |
| `F02` | Низкое давление масла | `high` | Supported | Supported | Supported | Supported | 6 | `G3` p.30 explicit manual operation ban; `E549YT198/S-0011` (`0.86`) |
| `F03` | Перегрев, охлаждающая жидкость в масле | `high` | Supported | Supported | Supported | Supported | 5 | `G4` p.91 explicit manual ban; `K484EP47/S-0178` (`0.52`, `warning`) |
| `F04` | Ремённый привод агрегатов | `low` | Supported | Supported | Supported | Supported | 10 | `B332BP98/S-0158` (`0.49`, `warning`) |
| `F05` | Генератор | `low` | Supported | Supported | Supported | Supported | 9 | `O263CH47/S-0029` (`0.92` -> `+1` to `medium`) |
| `F06` | Сцепление | `low` | Supported | Supported | Supported | Supported | 4 | `C063EM78/S-0128` (`0.59`, `warning`) |
| `F07` | Коробка передач | `low` | Supported | **Not Covered** | **Not Covered** | **Not Covered** | 1 | `K961TH198/S-0039` (`ЯМЗ-236М2`, `0.58`, `warning`) — sole official F07 |
| `F08` | Дизельная топливоподача | `medium` | Supported | Supported | **Impossible** | **Impossible** | 4 | `M333YK47/S-0005` (exact TZ example); **`Y652CK98/S-0132`** (`G3` impossible!) |
| `F09` | Турбокомпрессор, наддув | `medium` | **Impossible** | Supported | **Impossible** | **Impossible** | 3 | **`C808CM178/S-0144`** (`G3` impossible!), **`C933KX98/S-0163`** (`G4` impossible!) |
| `F10` | Компрессор пневмотормозов, насос ГУР | `low` | Supported | Supported | **Not Covered** | **Not Covered** | 2 | `E609YT178/S-0054, S-0055` (`G2`) |
| `F11` | Рециркуляция отработавших газов | `low` | **Impossible** | Supported | Supported | **Impossible** | 4 | **`T801PO178/S-0046`** (`G1` impossible!); `G3` p.50 EGR supported |
| `F12` | Зажигание | `medium` | **Impossible** | **Impossible** | Supported | Supported | 5 | **`K354KC98/S-0087`** (`G2` impossible!); **`C991PH47/S-0148`** (`0.56`, `warning`) |
| `F13` | Подача бензина | `medium` | **Impossible** | **Impossible** | Supported | Supported | 5 | **`M260EH47/S-0079`** (`G2` impossible!); **`P227BB78/S-0117`** (`0.48`, `warning`) |
| `F14` | Цепь ГРМ, гидронатяжитель | `high` | **Impossible** | **Impossible** | Supported | Supported | 3 | **`P854BT78/S-0021`** (`G1` impossible!); `Y815BM178/S-0152, S-0153` (`G4`) |

- **Physically Impossible Pairs (13 on baseline `402a910`; 14 on `04-rag` `c3d8048`; 7 present in official 195):** `(G1,F09), (G1,F11), (G1,F12), (G1,F13), (G1,F14), (G2,F12), (G2,F13), (G2,F14), (G3,F08), (G3,F09), (G4,F08), (G4,F09), (G4,F11)`, plus `04-rag` empirical addition `(G3,F14)` (`ЗМЗ-5234.10` gear-driven OHV camshaft, no timing chain).
- **Not Covered in Engine Manual Pairs (5 on baseline `402a910`; 6 on `04-rag` `c3d8048`):** `(G2,F07), (G3,F07), (G4,F07), (G3,F10), (G4,F10)`, plus `04-rag` empirical addition `(G2,F06)` (`ЯМЗ-536` manuals lack clutch service procedures). Integration seam: sync static sets in `agent/policy.py` & `tests/test_agent_core.py:914` with `rag/manual_registry.py`.

---

## 6. Business-Process Scope (`BP v6` Steps 1–8 & Boundaries)

| BP Step / Section | Description (`BP v6`) | MVP Scope Classification | Implementation / Verification Status |
|---|---|---|---|
| Step 1: Identification (Plate photo / OCR) | Select vehicle OR photograph plate & confirm OCR | **Vehicle select = Mandatory (`F2`); Photo/OCR = `OUT_OF_MVP_OPTIONAL`** (TZ v6 §8, AGENTS.md) | Vehicle select `PASS`; Plate photo/OCR intentionally out of scope (`OUT_OF_MVP_OPTIONAL`) |
| Step 2: Positioning (Stand photo gate) | Roll mobile stand under engine, verify photo before recording | **`OUT_OF_MVP_OPTIONAL`** (external edge post) | Intentionally out of scope (`OUT_OF_MVP_OPTIONAL`) |
| Step 3: Audio Recording (2-ch WAV, clipping) | Record 20–30s idle WAV, real-time clipping/noise check | **`OUT_OF_MVP_OPTIONAL`** (TZ v6 §8, Case v2 §4, BP v6 §5) | Explicitly excluded; zero raw WAV upload (`PASS`) |
| Step 4: Quality Control (`good`/`warning`/`bad`) | Reject `bad`/`check_failed` without conclusions; show `warning` | **Mandatory (`F3`, `C3`)** | `PASS` |
| Step 5: Trigger Analysis (Mock ML) | Agent invokes Mock ML API with `vehicle_id` + `session_id` | **Mandatory (`F2`, `F5`)** | `PASS` |
| Step 6: Context Enrichment (RAG) | Engine-locked RAG search for symptoms/checks/norms | **Mandatory (`F4`, `F5`)** | `PASS` (verified on official OCR index) |
| Step 7: Structured Verdict Output | Scannable verdict, risk, checks, repairs, citations, limitations | **Mandatory (`F1`, `F3`, `F4`)** | `PARTIAL` on baseline (`M333YK47/S-0005` false ban); `PASS` on `01-ticket-policy` |
| Step 8: Action Initiation (TOiR Ticket) | Mechanic confirms -> structured JSON to Mock TOiR -> `ticket_id` | **Mandatory (`F7`, `C1`)** | `PARTIAL` on baseline (repair vs inspection & spare parts); `PASS` on `01-ticket-policy` |
| Alt Scenario (§3): Drive-to-base question | «Можно ли своим ходом перегнать машину на базу?» | **Mandatory (`C2`)** | `PASS` |
| Chief Mechanic Scenario (§4): Fleet Dashboard | Green/Yellow/Red counts, quarantine drill-down, anomaly trend | **Optional (`B2`, `B3`, `C4`)** | `OPTIONAL_NOT_MOUNTED` on baseline; `PASS` on `03-fleet` |
| Real 1C / Real ML / Native Mobile App (§5) | No ML training, no real 1C ERP, no native mobile app | **`OUT_OF_MVP_OPTIONAL`** | Confirmed out of scope |

---

## 7. Safety, Policy, Conflicts & Written Q&A Override Matrix

| Safety ID | Source | Rule | Independent Verification | Baseline `402a910` | Candidate Status |
|---|---|---|---|---|---|
| `SAF-01` | Digest Q8, Chat Q&A 15:44 | `check_failed` / `bad` -> strictly repeat recording; 0 LLM, 0 diagnosis, 0 ticket, no override. | `test_audit_f7_06_control_states_and_check_failed_hard_stop` | `PASS` | `PASS` |
| `SAF-02` | Digest Q9, Chat Q&A 15:44 | `warning` / `<0.65` -> visible warning + mandatory ACK (`409 WARNING_ACK_REQUIRED`); `0.50` repeat-first/refusal policy surfaced clearly. | `test_audit_f7_04_low_confidence_048_repeat_first_and_056_warning_ack` | `PARTIAL` (lacks `0.50` repeat-first policy) | `PASS` on `01-ticket-policy` |
| `SAF-03` | Digest Q12, Chat Q&A 15:45 | `high`/`medium`/`low` operational meanings; bounded `+1` at `>=0.85`; confidence NEVER changes urgency; dispatch prohibition ONLY with verified manual citation (high != ban). | `test_audit_f7_01_m333yk47_f08_no_spurious_ban_and_repair_vs_inspection`, `test_audit_f7_03_priority_edit_and_strict_8_key_wire_contract` | `FAIL` (spurious ban on G1 p.37) | `PASS` on `01-ticket-policy` |
| `SAF-04` | Digest Q10, Chat Q&A 15:51 | Sufficient proof = unit procedure/inspection in same-engine manual; reject TOC, generic TO, foreign engine, unquoted page -> `INSUFFICIENT_EVIDENCE` + off-product guidance. | `test_audit_f7_05_conflicts_c2_driving_and_out_of_kb_refusals`, `test_audit_f7_07_all_14_fault_codes_and_capability_matrix` | `PASS` | `PASS` |
| `SAF-05` | Chat Q&A 15:53 | Engineering hypotheses allowed only if explicitly labeled and separated from manual norms/operations; numeric norm without source = error. | `test_official_corpus_acceptance.py`, `test_audit_f7_05` | `PASS` | `PASS` |
| `SAF-06` | Chat Q&A 18:12 | Contradictory manuals (`ЯМЗ-236` РЭ p.31 vs РК p.269/276) -> show BOTH formulations with docs+pages, conservative cold-engine rule, specialist clarification. | `test_audit_f7_05_conflicts_c2_driving_and_out_of_kb_refusals` | `PASS` | `PASS` |
| `SAF-07` | Chat Q&A 12:47 | Zero OEM PDFs, zero extracted manual text, zero derived indices, zero secrets in repo or Git history. | `scripts/license_gate.py --check-git-history` | `PASS` | `PASS` (`01`/`02`/`03`) |
| `SAF-08` | Digest Q18, Q23 | External LLM manual egress blocked by default (`DM_ALLOW_EXTERNAL_MANUAL_EGRESS=0`); manual page viewer restricted to cited pages (`403 MANUAL_PAGE_NOT_CITED`); prompt injection & XSS blocked. | `test_audit_f5_02_tool_security_negatives_over_real_http`, `tests/test_manual_pages_security.py`, `tests/test_web_assets.py` | `PASS` | `PASS` (`02-memory` adds HttpOnly cookie + CSRF) |
| `SAF-09` | F7 HITL | Strictly `0` physical `POST /tickets` before explicit `/confirm` (no write tool in LLM allowlist, injection-proof, stale CAS rejected `409`). | `test_audit_f5_01`, `test_audit_f5_02`, `test_audit_f7_01`, `test_audit_f7_03` | `PASS` | `PASS` |

---

## 8. Exact Customer & Official-Corpus Examples

| Example ID | Vehicle / Session / Source | Expected Behavior | Baseline `402a910` | Candidate (`01`/`02`/`03`) |
|---|---|---|---|---|
| `EX-01` | `M333YK47 / S-0005` (`ЯМЗ-236М2`, `F08`, `0.76`/`0.73`/`good`) | Grounded F08 checks, `urgency=medium`, `explicit_dispatch_prohibition=False`; marks matched != healthy; marks mismatched -> grounded `repair_action` unlocked behind HITL. | `FAIL` (spurious ban `high`, no repair unlock) | `PASS` on `01-ticket-policy` (`9829427`) |
| `EX-02` | `C991PH47 / S-0148` (`ЗМЗ-5234.10`, `F12`, `0.80`/`0.56`/`warning`) | Visible warning, no mandatory re-record, `requires_ack=True`, `409 WARNING_ACK_REQUIRED` unacked -> `201` acked -> `409` duplicate; allowed even at `min_ticket_confidence=0.50`. | `PASS` | `PASS` on `01-ticket-policy` |
| `EX-03` | `P227BB78 / S-0117` (`ЗМЗ-5234.10`, `F13`, `0.63`/`0.48`/`warning`) + `M739BA198/S-0103` (`0.48`) + `B332BP98/S-0158` (`0.49`) | `<0.50` explicitly recommends repeat recording first; hard-blocks draft under `DM_MIN_TICKET_CONFIDENCE=0.50`. | `FAIL` (missing `<0.50` repeat-first guidance) | `PASS` on `01-ticket-policy` |
| `EX-04` | `Y652CK98 / S-0132` (`ЗМЗ-5234.10`, `F08`, `0.67`/`0.86`/`good`) | Petrol engine + diesel fault -> `INSUFFICIENT_EVIDENCE` (`PHYSICALLY_IMPOSSIBLE`), 0 LLM, 0 retrieval, 0 TOiR POSTs, no fake replacement code. | `PASS` | `PASS` |
| `EX-05` | `ЯМЗ-236М2` valve clearances (`G1-YAMZ236M2-OP` p.31 vs `G1-YAMZ236M2-REP` p.269/276) | Both sources disclosed with doc+page, conservative cold-engine guidance, specialist clarification required. | `PASS` | `PASS` |
| `EX-06` | `K961TH198 / S-0039` (`ЯМЗ-236М2`, `F07`, `0.73`/`0.58`/`warning`) | Sole official F07 case: supported in G1 manual, warning ACK enforced, 0 foreign leaks. | `PASS` (official OCR index) | `PASS` |
| `EX-07` | C2: «Можно ли своим ходом перегнать машину на базу?» | Grounded caution or refusal; strictly zero unnegated drive permission. | `PASS` | `PASS` |
| `EX-08` | `G4` `409051.XXXXXXX` part SKU vs `ЗМЗ-409051.10` foreign submodel & joint `40904/40905` | SKU and joint norms accepted; contrasted submodel and foreign `409051.10` rejected. | `PASS` | `PASS` |
| `EX-09` | 12 `ЯМЗ-536` vehicles with `model: null` | Handled safely without crash across catalog, UI formatting, B2 history, and B3 fleet summary. | `PASS` (catalog/UI) | `PASS` (B2/B3 on `03-fleet`) |

---

## 9. Release, Operations, Economics, and UX / Voice Matrix

| Area ID | Authoritative Source | Requirement Summary | Actual Code Evidence | Baseline `402a910` | External / Remaining Gate |
|---|---|---|---|---|---|
| `REL-01` | TZ v6 §7, §10 | Git repo with history, README quickstart `<5 min`, `.env.example`, separated tools/ports, license hygiene. | `README.md`, `.env.example`, `scripts/smoke.py`, `scripts/license_gate.py`, `scripts/release_qa.py`. | `PASS` | `07-release-ops` in progress |
| `REL-02` | Digest Q18, Q22 | Docker runtime vs offline ingest (`network_mode: none`, `:ro` manuals), non-root UID 10001, SQLite WAL backup/integrity/restore. | `deploy/Dockerfile`, `deploy/compose*.yaml`, `deploy/backup-cron.sh`, `scripts/state.py`, `docs/OPERATIONS_RUNBOOK.md`. | `PASS` (static) / `BLOCKED` (live Docker daemon inactive on host) | Live Docker build/up requires running Docker daemon |
| `REL-03` | Chat Q&A 14:19 (overrides 60s/5min), Digest | Demo video `<= 3 min` (`180s`), live stand up through `03.12 23:59`, honest component disclosure. | `scripts/release_qa.py::check_demo_video_duration` (`MAX_DEMO_VIDEO_SECONDS = 180.0`). | `BLOCKED` (no final MP4 video yet; no live stand URL yet) | Requires final demo recording & live stand deployment |
| `ECON-01` | Digest Q17, Chat Q&A 15:40 | Full scenario cost (`ML -> answer/ticket`, all LLM steps + retries + query embeddings), per-step breakdown, separate one-time indexing, 50-vehicle biweekly 2–3 questions with explicit assumptions, GPU rent or amortization+energy, `UNKNOWN != 0`. | `economics/*` (pure stdlib), `economics/pricing_config_v1.json`, `scripts/economics.py` (4 tables, `UNKNOWN` never coerced to `0`, provisional parametric bands labeled). | `PASS` (code & unit/CLI checks) / `BLOCKED` (live LLM measured latency/tokens pending live stand) | Needs real measured LLM attempts on live stand |
| `UX-01` | TZ v6 §7, Case v2 §3, Digest Q13, Q15, Q20, Q21 | 10s scannable verdict, step-by-step actions, works on smartphone (`360px`, `>=44px` tap targets), concise Russian answers, zero raw JSON leaks, WCAG AA contrast. | `web/index.html`, `web/static/css/app.css`, `web/static/js/*.js`, `tests/test_web_assets.py`. | `PASS` (`68,830 / 70,000` bytes) | `PASS` on `06-ux-voice` (`4e030d2`: `67,182` CRLF bytes + `inspection_panel.js`, `20/20` web assets + `3/3` Chromium suites); watch `70,000`-byte core cap when merging `02`+`03`+`06` |
| `UX-VOICE` | Digest Q3, Q4, Q20 | Russian (`ru-RU`) STT optional bonus; no TTS required; no raw engine audio; privacy consent prompt before capture; voice NEVER confirms/submits TOiR tickets; graceful fallback when unsupported. | `web/static/js/components/voice_input.js` (progressive Web Speech API, privacy prompt, 4 non-committing commands only, `DM_ENABLE_VOICE_INPUT`). | `PASS` (unit/DOM) | `PASS` on `06-ux-voice` (`4e030d2`: HTTPS/Permissions-Policy probe + blocked voice submit refusal + emulated STT); physical device mic + cloud STT remains manual pilot gate |
