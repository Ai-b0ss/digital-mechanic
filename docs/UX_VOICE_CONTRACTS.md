# UX, Voice, Accessibility, and Component Coordination Contracts (`web/`)

This document defines the stable frontend module contracts for Digital Mechanic (`web/`), enabling independent integration across session memory (`02-memory`), ticket policy (`01-ticket-policy`), fleet/trend (`03-fleet`), and visual redesign (Danya) without layout or API breakage.

---

## 1. Module Inventory & Zero-Framework Constraints

- **Strict CSP:** `script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'`. Zero inline scripts, zero inline event handlers, zero `innerHTML`/`outerHTML`/`insertAdjacentHTML`/`eval`/`new Function` sinks.
- **Core 9-file static bundle (`STATIC_ASSET_PATHS`):** `< 70,000` uncompressed bytes (LF and CRLF) across `web/index.html`, `web/static/css/app.css`, `main.js`, `api.js`, `state.js`, `chat_panel.js`, `ticket_drawer.js`, `manual_drawer.js`, `voice_input.js`.
- **Additive Design-Independent Modules:**
  - `web/static/js/components/inspection_panel.js` — Confidence Policy normalization/disclosure, Verdict technical details on demand, Actionable Step-by-Step Observation Capture, and Optional Session Memory slot.
  - `web/static/css/workflow.css` — Minimal additive stylesheet (`style-src 'self'`, reusing `:root` tokens from untouched `app.css` so Danya's visual redesign integrates with zero merge conflicts in `app.css`).
  - Optional `fleet_dashboard.js` + `trend_chart.js` (owned by `03-fleet`, dynamically imported into `#optional-fleet-slot` when `capabilities.b3_fleet_enabled === true`).

---

## 2. Voice Input Capability, Consent & Safety Contract (`voice_input.js`)

### Capability Inspection (`inspectVoiceCapability({ enabled, win, doc })`)
Returns a deterministic descriptor without device-list fingerprinting (never calls `enumerateDevices`):
```json
{
  "enabled": true,
  "speechApi": true,
  "secureContext": true,
  "mediaDevicesSupported": true,
  "permissionsApiSupported": true,
  "permissionsPolicyAllowed": true,
  "canDictate": true,
  "reason": "ready | disabled | insecure_context | policy_blocked | speech_api_unsupported"
}
```
- **HTTPS / Secure Context:** Microphone access requires `window.isSecureContext === true` (HTTPS or `localhost`/`127.0.0.1`) and non-blocking `Permissions-Policy` (`deploy/Caddyfile` sets `microphone=(self)`). When `enabled === true` on insecure HTTP or `microphone=()`, clicking `#btn-voice` explains the Russian HTTPS/policy fallback rather than failing silently.
- **Permission Probe (`probeMicrophonePermission(win)`):** Safely queries `navigator.permissions.query({ name: "microphone" })` if available, caches state changes (`granted` / `prompt` / `denied`), and keeps `rec.start()` synchronous inside the click gesture for mobile Chrome/Safari activation compatibility.

### Explicit Consent & Safe Command Policy
- First click displays explicit Russian consent notice (`privacy_prompt`) before invoking browser `SpeechRecognition` (`lang = "ru-RU"`), with `"Продолжить"` and `"Текст"` fallback.
- **Allowed Safe Commands (`matchVoiceCommand`):** `diagnose`, `open_draft`, `cancel` (local stop when idle; `POST /cancel` only when an in-flight cancellable turn is active), `clear`. Every command reuses the same FSM state guards (`canDiagnose`, `canOpenDraft`, `canCancelTurn`) as buttons and notifies via `#voice-panel` if unavailable.
- **No Voice Submit (`isBlockedVoiceSubmitCommand`):** Imperative submit/confirm phrases (e.g. «отправь заявку», «подтверди заявку в ТОиР») are explicitly blocked with `submit_blocked`, render a persistent Russian refusal banner, never call `confirmDraft`, and never submit to TOiR. Questions starting with «как / можно ли / почему / нужно ли / когда» remain normal editable chat transcripts.
- **Verification Labeling Policy:** Automated test evidence strictly separates:
  1. `REAL_BROWSER_CAPABILITY_PROBE` — unmocked Chromium checks of `isSecureContext`, `Permissions-Policy`, `webkitSpeechRecognition`, `navigator.mediaDevices.getUserMedia`, and `navigator.permissions.query` on localhost, local HTTPS, and non-secure HTTP;
  2. `EMULATED_SPEECH_RECOGNITION` — deterministic JS mock of `SpeechRecognition` events (`privacy_prompt`, `privacy_accepted`, `start`, `interim`, `result`, `submit_blocked`, `error`, `cancel`, `end`);
  3. Physical hardware microphone + browser cloud STT on physical Android/iOS phones is explicitly noted as requiring manual on-device HTTPS verification.

---

## 3. Full Confidence Policy Display Contract (`inspection_panel.js`)

Consumes `GET /api/v1/health -> confidence_policy` compatibly across baseline and `01-ticket-policy` schemas:
- `warning_threshold` (default `0.65`)
- `repeat_first_threshold` (default `0.50`)
- `min_ticket_confidence` (default `0.0`) & `min_ticket_confidence_enabled` (boolean)
- `score_escalation_threshold` (default `0.85`)
- `warning_acknowledgment_required` (default `true`)
- `bad_signal_hard_block` (default `true`)
- `confidence_affects_urgency` (default `false`)

Rendered in two layers:
1. Compact always-visible `#policy-chip` summarizing bad-signal hard stop, `< 0.50` repeat-first/block rule, and `< 0.65` / warning ACK rule.
2. On-demand `<details data-confidence-policy="full">` in `#policy-details-slot` listing all 5 rules (including urgency independence from confidence and manual-backed prohibition distinction).

---

## 4. Operator Workflow: Verdict, Technical Details, Observations & Refusals

- **10-Second Verdict (`renderVerdictCard`):** Distinct semantic badges & Russian action summary for every FSM state (`IDLE`, `FETCHING_DIAGNOSIS`, `NORMAL`, `DIAGNOSED_ANOMALY`, `RECORDING_FAILURE`, `INSUFFICIENT_EVIDENCE`, `SERVICE_ERROR`, `CANCELLED`, `SUBMITTING`, `SUBMITTED`, `SUBMIT_FAILED`, `SUBMIT_UNKNOWN`). `signal_quality` is localized (`хороший`, `предупреждение`, `плохой`) — raw English enums never appear in primary operator badges.
- **Technical Details on Demand:** Collapsed `<details data-technical-details="verdict">` inside `#verdict-card` (`model_version`, raw signal enum, engine group, session ID, thresholds, ML description) and `<details>` page metadata inside `#manual-drawer`.
- **Actionable Step-by-Step Checks & Mechanic Observations (`renderObservationCapture`):**
  - Active `manual_checks` steps render accessible checkboxes (`>= 44px` hit target).
  - Mechanic selects outcome (`confirmed`, `marks_matched`, `needs_bench`) and optional note. Selecting `marks_matched` shows an explicit non-clearance caution (never clears ML anomaly to `NORMAL`, never claims drive permission).
  - State is persisted in `sessionStorage` keyed strictly by `dm_obs:<chatId>:<vehicleId>:<sessionId>:<context_version>` and cleared on vehicle/session/context switch to prevent cross-vehicle bleed.
  - **Session Memory Coordination (`02-memory`):** `"Передать осмотр в диалог"` formats a clean Russian observation message via `formatObservationForChat(...)` and sends it through `POST /api/v1/chats/{chat_id}/messages`, ensuring persistence in chat history and availability to orchestrator tools (including `prepare_ticket_draft(inspection_note=...)`). If backend snapshots include additive `vehicle_memory` or `memory_summary` (`{ summary_ru, recent_events[] }`), `renderOptionalMemorySlot` renders `#optional-memory-slot` without changing required fields.
  - **Ticket Component Coordination (`01-ticket-policy` / `ticket_drawer.js`):** `"Вставить в черновик"` (and `"Добавить заметку осмотра в заключение"` inside `#ticket-drawer`) merges `formatObservationForDraft(...)` into `#draft-conclusion`, marks `dirty = true`, NFC-normalizes text on `PATCH`, and strictly requires explicit `"Сохранить изменения"` + explicit `"Подтвердить и отправить заявку"` (`POST /confirm`). Zero automatic submissions.
- **Useful Refusals & Citations:** `renderGapCard` explains the exact Russian refusal reason, lists checked manuals by human-readable title + document ID, and provides off-product defectoscopy guidance. Manual drawer localizes `extraction_mode` (`Текст PDF`, `Распознавание (OCR)`, `PDF + OCR`), provides `<caption class="sr-only">` on tables, and disables retry on `403 MANUAL_PAGE_NOT_CITED`.

---

## 5. Visual Redesign Integration Seams (Danya Compatibility)

- All styling relies exclusively on CSS custom properties in `:root` (14 verified WCAG AA contrast pairs), standard semantic classes, and minimal additive utility classes (`.tech-details`, `.step-check`, `.obs-box`, `.chip-active`, `.verdict-action`).
- Stable DOM IDs and `data-*` contracts preserved: `#service-status`, `#policy-chip`, `#policy-details-slot`, `#vehicle-select`, `#session-select`, `#btn-diagnose`, `#btn-open-draft`, `#verdict-card`, `#optional-memory-slot`, `#optional-fleet-slot`, `#chat-timeline`, `#voice-panel`, `#chat-input`, `#btn-voice`, `#btn-send`, `#ticket-drawer`, `#manual-drawer`, `#ticket-ack-checkbox`, `#btn-confirm-ticket`.
- Accessibility invariants preserved across `320px` / `360px` / `1280px`: single `<h1>` -> `<h2>` -> `<h3>` heading tree, IME-safe Enter (`isComposing || keyCode === 229`), `>= 44x44px` tap targets, `16px` mobile inputs (`<= 639px`), `overscroll-behavior: contain` on drawers, `@media (forced-colors: active)`, `inert` background + `Tab`/`Escape` stack restoration on modals.
