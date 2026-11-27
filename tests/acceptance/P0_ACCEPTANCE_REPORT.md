# P0 Contract & End-to-End HTTP Acceptance Report (Issue #2)

- **Target branch / baseline:** `integration`
- **Verified baseline SHA:** `9afb4abb5d8ce449ecbbd9d6c34e599910e369ff`
- **Working branch:** `issue2/p0-contract-e2e-acceptance`
- **Runtime modified:** **No** (runtime code untouched per Issue #2 constraints; defects documented with minimal reproductions below).
- **Real TOiR tickets sent:** **0** (all runs executed against ephemeral local `127.0.0.1` official Mock ML & Mock TOiR with temporary SQLite DBs; no private archive files stored in Git).

---

## 1. Reproducible Commands

```powershell
# 1. Point to the local permitted archive (zip or extracted mock directory; never commit to Git)
$env:DM_OFFICIAL_ARCHIVE_PATH = "C:\path\to\007_хакатон_ИИ.zip"

# 2. Run the independent P0 acceptance pytest suite (real local HTTP + official Mock ML/TOiR)
.\.venv\Scripts\pytest.exe -vv --tb=short tests/acceptance/test_p0_contract_e2e.py

# 3. Run the standalone P0 acceptance runner with secret-redacted HTTP trace export
.\.venv\Scripts\python.exe scripts/run_p0_acceptance.py --output-json p0_trace.json

# 4. Lint acceptance suite
.\.venv\Scripts\ruff.exe check tests/acceptance/p0_harness.py tests/acceptance/test_p0_contract_e2e.py scripts/run_p0_acceptance.py
```

---

## 2. PASS / FAIL / BLOCKED Matrix (`9afb4abb5d8ce449ecbbd9d6c34e599910e369ff`)

| ID | Area / Scenario | Status | Evidence / Result |
| --- | --- | --- | --- |
| `P0-01` | Official Mock ML & Mock TOiR direct HTTP (`201`/`404`/`422`/`418`) | **PASS** | Mock ML: `200`/`404`/`422`; Mock TOiR: `201` (`TKT-0001`), `404` unknown pair, `422` invalid `anomaly_type`, `418` legacy `fault_id`. |
| `P0-02` | All 195 official `(vehicle_id, session_id)` pairs via real local HTTP | **FAIL** | **146/195 matched**, **49/195 diverged**, physical TOiR `POST /tickets = 0`. Matched: `111/111` `normal` → `NORMAL`, `15/15` `check_failed/bad` → `RECORDING_FAILURE`, `7/7` `physically_impossible` → `INSUFFICIENT_EVIDENCE`, `13/46` `supported_anomaly_direct`. Diverged: `16/16` `supported_anomaly_ack` (**DEFECT-01**) + `33/46` `supported_anomaly_direct` (**BLOCKER-01** `fixture_v1` coverage). |
| `P0-03a` | Policy matrix: `warning + 0.56` | **FAIL** | **DEFECT-01**: `/diagnose` returned `INSUFFICIENT_EVIDENCE` instead of `DIAGNOSED_ANOMALY`; draft blocked with `409`. |
| `P0-03b` | Policy matrix: `warning + 0.85` | **FAIL** | **DEFECT-01**: `/diagnose` returned `INSUFFICIENT_EVIDENCE` instead of `DIAGNOSED_ANOMALY`; draft blocked with `409`. |
| `P0-03c` | Policy matrix: `good + 0.52` | **FAIL** | **DEFECT-01**: `/diagnose` returned `INSUFFICIENT_EVIDENCE` instead of `DIAGNOSED_ANOMALY`; draft blocked with `409`. |
| `P0-03d` | Policy matrix: `good + 0.55` | **FAIL** | **DEFECT-01**: `/diagnose` returned `INSUFFICIENT_EVIDENCE` instead of `DIAGNOSED_ANOMALY`; draft blocked with `409`. |
| `P0-03e` | Policy matrix control: `good + 0.85` + exact 8-field wire JSON + physical POST counter | **PASS** | `DIAGNOSED_ANOMALY` → `DRAFT_READY` → `201 SUBMITTED` (`TKT-0001`); physical POSTs: `0` before confirm → `1` after confirm → `1` after duplicate `409 DUPLICATE_SUBMISSION`; exact 8 wire keys + `{manual, pdf_page}`. |
| `P0-04` | Policy controls: `normal/good`, `bad/check_failed`, incompatible engine/fault, missing evidence (`G3+F10`) | **PASS** | `NORMAL` (409 draft), `RECORDING_FAILURE` (409 draft), `INSUFFICIENT_EVIDENCE` (409 draft) ×2; physical TOiR POSTs = `0`. |
| `P0-05` | Negative HTTP: invalid context, stale draft version, `SUBMIT_UNKNOWN`, double confirm, server restart, foreign/uncited page | **PASS** | Invalid context `404`; foreign/uncited/ambiguous page `403`; stale draft `409 DRAFT_VERSION_CONFLICT` (`0` POST); malformed `201` → `SUBMIT_UNKNOWN` + retry `409 SUBMISSION_OUTCOME_UNKNOWN` (no 2nd POST); state/diagnosis/draft survive full uvicorn restart on same SQLite DB. |
| `P0-06` | Canonical `document_id` consistency across diagnose / chat / draft / page viewer | **PASS** | Consistent `G1-YAMZ236M2-OP` across all 4 endpoints; unknown/foreign/ambiguous/traversal IDs rejected (`403`/`404`). |
| `P0-07a` | Diagnosis persistence + draft timeout (`504 DRAFT_TIMEOUT`) + dialogue & draft resume | **PASS** | `504 DRAFT_TIMEOUT` preserves `diagnosis` (`F02`) and `DIAGNOSED_ANOMALY`; follow-up `POST /messages` (`200`) and retry `POST /ticket-drafts` (`200`, `can_submit=True`) succeed. |
| `P0-07b` | Cancel (`POST /cancel`) + diagnosis persistence + dialogue & draft resume | **FAIL** | **DEFECT-02**: `diagnosis` is preserved, but `POST /messages` fails with `409 INVALID_STATE_TRANSITION` (`Cannot append 'assistant' message while session '...' is CANCELLED`), and `POST /ticket-drafts` is also blocked (`409`). |
| `P0-08a` | B1–B3 criteria on `CatalogStoreHistoryReader` | **PASS** | B1 actual sessions/tickets history; B2 `anomaly_score=None` and `confidence=None` preserved on `check_failed` without `0.0` substitution; B3 transparent 50-vehicle summary (`G1=13, G2=12, G3=13, G4=12`; `normal=25, anomaly=23, check_failed=2, no_data=0`). |
| `P0-08b` | B1–B3 HTTP endpoints mounted | **BLOCKED** | **BLOCKER-02**: `/api/v1/health` reports `capabilities.history_enabled=false`, `capabilities.b3_fleet_enabled=false` (`backend.history_router` not yet present on `integration`). |

---

## 3. Criteria B1–B3 Specification

- **B1 (Actual inspection & ticket history):**
  - Per-vehicle history returns only real recorded inspection sessions from the fleet catalog (`vehicles.json`) and real submitted TOiR tickets from `SQLiteStateStore`, ordered chronologically, with exact `total_sessions` and `total_submitted_tickets` counts.
- **B2 (Score series without `null` substitution):**
  - `anomaly_score_series` preserves `anomaly_score: null` and `confidence: null` for `check_failed` (and any session lacking scores) without substituting `0.0` or fabricating trends.
- **B3 (Transparent fleet summary):**
  - Fleet summary aggregates all 50 vehicles strictly from catalog data: `total_vehicles`, exact engine-group breakdown (`G1..G4`), and latest session status counts (`normal`, `anomaly`, `check_failed`, `no_data`), summing to `total_vehicles` with zero synthetic interpolation.

---

## 4. Defects & Blockers (with Minimal Reproductions)

### DEFECT-01 (P0): `warning` signal quality or low confidence (`< 0.65`) forces `INSUFFICIENT_EVIDENCE` during `/diagnose`
- **Impact:** All 4 policy matrix ACK cases (`warning+0.56`, `warning+0.85`, `good+0.52`, `good+0.55`) and all 16 official `warning` anomaly pairs in the 195-pair dataset fail `/diagnose` with `state="INSUFFICIENT_EVIDENCE"` instead of `DIAGNOSED_ANOMALY`, making ticket drafting impossible (`409 INVALID_STATE_TRANSITION`). Also reproduces on baseline `tests/test_http_api.py::test_t_api_04_confirm_six_case_ack_policy_matrix`.
- **Expected:** Warning/low confidence require explanation and explicit mechanic confirmation (`requires_ack=True`, `409 WARNING_ACK_REQUIRED` until `inspection_acknowledged=True`), but MUST NOT forbid preparing and submitting a valid grounded ticket.
- **Minimal reproduction:**
  ```powershell
  .\.venv\Scripts\pytest.exe -vv tests/acceptance/test_p0_contract_e2e.py -k "warning+0.56"
  ```
- **Observed HTTP response on `POST /api/v1/chats/{chat_id}/diagnose`:**
  - `state: "INSUFFICIENT_EVIDENCE"`, `status: "insufficient_evidence"`, despite identical `F02` / `ЯМЗ-236М2` passing with `DIAGNOSED_ANOMALY` when `signal_quality="good"` and `confidence=0.85`.

### DEFECT-02 (P0): Session trapped in `CANCELLED` after `POST /cancel` — dialogue resume fails with `409`
- **Impact:** When a mechanic cancels an in-flight turn or draft via `POST /api/v1/chats/{chat_id}/cancel`, the session transitions to `CANCELLED` (keeping `diagnosis` persisted). Attempting to resume dialogue via `POST /api/v1/chats/{chat_id}/messages` passes endpoint pre-checks, invokes the orchestrator, and then fails with `409 INVALID_STATE_TRANSITION`:
  `"Cannot append 'assistant' message while session '<chat_id>' is CANCELLED"`. Retrying `POST /api/v1/chats/{chat_id}/ticket-drafts` is also rejected with `409`.
- **Minimal reproduction:**
  ```powershell
  .\.venv\Scripts\pytest.exe -vv tests/acceptance/test_p0_contract_e2e.py -k "test_p0_07"
  ```

### BLOCKER-01 (G5 / Issue #3): Incomplete fixture index (`fixture-v1-20261127`) for full 195-pair anomaly coverage
- `fixtures/index` contains only 19 synthetic chunks across 6 manuals, so 33/46 `good`-signal supported official anomalies (e.g., `M333YK47/S-0005` `F08`, `B418HK98/S-0008` `F01`, `O710HH78/S-0014` `F04`) return `INSUFFICIENT_EVIDENCE`. Full 195-pair anomaly acceptance depends on mounting the official 6-manual corpus index (Issue #3).

### BLOCKER-02 (B1–B3 HTTP): Optional `backend.history_router` not yet mounted on `integration`
- `GET /api/v1/health` returns `capabilities: {"history_enabled": false, "b3_fleet_enabled": false, "voice_enabled": true}`. Internal `CatalogStoreHistoryReader` satisfies B1–B3 invariants (`PASS`), while HTTP history/fleet routes remain `BLOCKED` until `backend.history_router` is integrated.

---

## 5. Sanitized HTTP Traces (No Secrets)

Captured from `scripts/run_p0_acceptance.py` against `9afb4abb5d8ce449ecbbd9d6c34e599910e369ff` with real local `uvicorn` instances of official Mock ML, official Mock TOiR, and `backend.api:create_app`:

### 5.1 `GET /api/v1/health` → `200`
```json
{
  "status": "ok",
  "index_version": "fixture-v1-20261127",
  "ml_ok": true,
  "toir_ok": true,
  "capabilities": {
    "history_enabled": false,
    "b3_fleet_enabled": false,
    "voice_enabled": true
  },
  "confidence_policy": {
    "policy_version": "dm-policy-v1",
    "warning_threshold": 0.65,
    "min_ticket_confidence": 0.0,
    "min_ticket_confidence_enabled": false,
    "warning_acknowledgment_required": true,
    "score_escalation_threshold": 0.85
  }
}
```

### 5.2 `POST /api/v1/chats/{chat_id}/ticket-drafts/{draft_id}/confirm` → `201` (Physical POST #1)
Request (`X-Chat-Token: [REDACTED]`):
```json
{
  "draft_version": 1,
  "version_hash": "29f36fb8cb8c8735b423767d0fd40febe23bb1d5b42ac39fea625fca1a4f5fc9",
  "inspection_acknowledged": true
}
```
Response (`201 Created`):
```json
{
  "status": "SUBMITTED",
  "ticket_id": "TKT-0001",
  "submission_id": "sub-acf6748bb68f4e9184073aeb9524eef9",
  "chat_id": "chat-d1468672453a433c8ee572ff5da18417",
  "draft_id": "drf-S-0001-2e7390d1",
  "draft_version": 1,
  "lease_generation": 1,
  "state": "SUBMITTED",
  "correlation_id": "81a0702250fa440f8cf2c15b867984e6"
}
```

### 5.3 Exact 8-field Wire Payload Received by Official Mock TOiR (`POST /tickets`)
```json
{
  "vehicle_id": "P456AT178",
  "session_id": "S-0001",
  "anomaly_type": "F02",
  "conclusion": "По проверке S-0001 двигателя ЯМЗ-236М2 зафиксировано подозрение на отклонение F02 (Низкое давление масла); anomaly_score=0.78, confidence=0.85, качество записи good. Требуется очная дефектовка по руководству.",
  "urgency": "high",
  "operations": [
    "На прогретом двигателе ЯМЗ-236М2 проверить давление масла в системе смазки: на номинальной частоте вращения давление составляет 4,0–7 кгс/см², на минимальной частоте холостого хода не менее 1,0 кгс/см²."
  ],
  "spare_parts": [],
  "references": [
    {
      "manual": "236-3902150-Б РЭ",
      "pdf_page": 7
    }
  ]
}
```

### 5.4 Duplicate `POST /api/v1/chats/{chat_id}/ticket-drafts/{draft_id}/confirm` → `409` (Physical POST count remains `1`)
```json
{
  "code": "DUPLICATE_SUBMISSION",
  "message_ru": "Заявка для данной сессии уже была успешно отправлена в ТОиР.",
  "retryable": false,
  "details": {},
  "correlation_id": "7974a3ea001b4557962dd404de3a5b9d"
}
```
