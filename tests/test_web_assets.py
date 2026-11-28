"""Web UI static asset, accessibility, mobile ergonomics, voice input, and XSS security tests."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

from contracts.models import (
    OFFICIAL_MANUALS,
    URGENCY_OPERATIONAL_MEANINGS,
    SessionState,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "web"

STATIC_ASSET_PATHS: tuple[Path, ...] = (
    WEB_DIR / "index.html",
    WEB_DIR / "static" / "css" / "app.css",
    WEB_DIR / "static" / "js" / "main.js",
    WEB_DIR / "static" / "js" / "api.js",
    WEB_DIR / "static" / "js" / "state.js",
    WEB_DIR / "static" / "js" / "components" / "chat_panel.js",
    WEB_DIR / "static" / "js" / "components" / "ticket_drawer.js",
    WEB_DIR / "static" / "js" / "components" / "manual_drawer.js",
    WEB_DIR / "static" / "js" / "components" / "voice_input.js",
)

JS_ASSET_PATHS: tuple[Path, ...] = tuple(p for p in STATIC_ASSET_PATHS if p.suffix == ".js")

MAX_UNCOMPRESSED_BUNDLE_BYTES = 70_000

_MINI_DOM_PRELUDE = """
class FakeElement {
  constructor(tag) {
    this.tagName = String(tag).toUpperCase();
    this.attributes = Object.create(null);
    this.dataset = Object.create(null);
    this.children = [];
    this.childNodes = this.children;
    this.listeners = Object.create(null);
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.value = "";
    this._className = "";
    this._text = "";
    this.classList = {
      toggle: (cls, force) => {
        const set = new Set(this._className.split(/\\s+/).filter(Boolean));
        const shouldAdd = force === undefined ? !set.has(cls) : Boolean(force);
        if (shouldAdd) set.add(cls); else set.delete(cls);
        this._className = [...set].join(" ");
      },
      contains: (cls) => this._className.split(/\\s+/).includes(cls),
    };
  }
  get className() { return this._className; }
  set className(v) { this._className = String(v || ""); }
  get firstChild() { return this.children[0] || null; }
  get textContent() {
    if (this.children.length === 0) return this._text;
    return this.children.map((c) => c.textContent).join("");
  }
  set textContent(v) {
    this.children = [];
    this.childNodes = this.children;
    this._text = String(v ?? "");
  }
  setAttribute(k, v) {
    const val = String(v);
    this.attributes[k] = val;
    if (k === "id") this.id = val;
    if (k === "hidden") this.hidden = true;
    if (k === "disabled") this.disabled = true;
    if (k === "checked") this.checked = true;
  }
  getAttribute(k) { return k in this.attributes ? this.attributes[k] : null; }
  appendChild(child) { this.children.push(child); return child; }
  append(...nodes) { for (const n of nodes) this.appendChild(typeof n === "string" ? { textContent: n } : n); }
  removeChild(child) {
    const idx = this.children.indexOf(child);
    if (idx >= 0) this.children.splice(idx, 1);
    return child;
  }
  addEventListener(ev, fn) {
    if (!this.listeners[ev]) this.listeners[ev] = [];
    this.listeners[ev].push(fn);
  }
  removeEventListener(ev, fn) {
    if (!this.listeners[ev]) return;
    this.listeners[ev] = this.listeners[ev].filter((f) => f !== fn);
  }
  dispatch(ev, payload = {}) {
    for (const fn of (this.listeners[ev] || [])) fn({ target: this, preventDefault() {}, ...payload });
  }
  findAll(pred, out = []) {
    if (pred(this)) out.push(this);
    for (const c of this.children) if (c instanceof FakeElement) c.findAll(pred, out);
    return out;
  }
  find(pred) { return this.findAll(pred)[0] || null; }
}
globalThis.document = {
  createElement: (tag) => new FakeElement(tag),
  createTextNode: (txt) => ({ nodeType: 3, textContent: String(txt) }),
};
"""


def _run_node_module(script_body: str) -> dict[str, Any]:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node runtime not installed")
    js_root = (WEB_DIR / "static" / "js").resolve().as_uri() + "/"
    full_script = f"const JS_ROOT = {json.dumps(js_root)};\n{_MINI_DOM_PRELUDE}\n{script_body}\n"
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", full_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"Node module check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert lines, "Expected JSON output from Node module test"
    return json.loads(lines[-1])


class _HtmlSecurityParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.inline_scripts: list[str] = []
        self.external_scripts: list[dict[str, str | None]] = []
        self.inline_handlers: list[tuple[str, str]] = []
        self.inline_styles: list[str] = []
        self.has_style_tag = False
        self.lang: str | None = None
        self.viewport: str | None = None
        self.ids: set[str] = set()
        self.labels_for: set[str] = set()
        self.dialogs: list[dict[str, str | None]] = []
        self._in_script = False
        self._current_script_has_src = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "html":
            self.lang = attr_map.get("lang")
        if tag == "meta" and attr_map.get("name") == "viewport":
            self.viewport = attr_map.get("content")
        if tag == "style":
            self.has_style_tag = True
        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])
        if tag == "label" and attr_map.get("for"):
            self.labels_for.add(attr_map["for"] or "")
        if attr_map.get("role") == "dialog":
            self.dialogs.append(attr_map)
        for name, val in attrs:
            lower = name.lower()
            if lower.startswith("on"):
                self.inline_handlers.append((tag, name))
            if lower == "style":
                self.inline_styles.append(f"{tag}:{val}")
        if tag == "script":
            self._in_script = True
            self._current_script_has_src = bool(attr_map.get("src"))
            if self._current_script_has_src:
                self.external_scripts.append(attr_map)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False
            self._current_script_has_src = False

    def handle_data(self, data: str) -> None:
        if self._in_script and not self._current_script_has_src and data.strip():
            self.inline_scripts.append(data.strip())


def _parse_css_tokens(css_text: str) -> dict[str, str]:
    root_match = re.search(r":root\s*\{([^}]+)\}", css_text, re.DOTALL)
    assert root_match, "CSS :root token block not found"
    tokens: dict[str, str] = {}
    for name, val in re.findall(r"(--[a-z0-9-]+)\s*:\s*([^;}\n]+)", root_match.group(1)):
        tokens[name.strip()] = val.strip()
    return tokens


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    cleaned = hex_color.lstrip("#")
    assert len(cleaned) == 6, f"Expected 6-digit hex color, got {hex_color!r}"
    return tuple(int(cleaned[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _relative_luminance(hex_color: str) -> float:
    def linearize(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    r, g, b = (linearize(c) for c in _hex_to_rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(fg: str, bg: str) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_t_ui_01_root_html_and_strict_csp_compliance() -> None:
    """T-UI-01: Root HTML shell is semantic Russian HTML5 with strict script-src 'self' and zero inline code."""
    html_path = WEB_DIR / "index.html"
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")

    parser = _HtmlSecurityParser()
    parser.feed(html_text)

    assert parser.lang == "ru"
    assert parser.viewport is not None and "width=device-width" in parser.viewport
    assert parser.inline_scripts == []
    assert parser.inline_handlers == []
    assert parser.inline_styles == []
    assert parser.has_style_tag is False
    assert len(parser.external_scripts) == 1
    assert parser.external_scripts[0].get("type") == "module"
    script_url = urlsplit(parser.external_scripts[0].get("src") or "")
    assert not script_url.scheme and not script_url.netloc
    assert script_url.path == "/static/js/main.js"
    assert parser.labels_for.issubset(parser.ids)
    assert len(parser.dialogs) == 2
    for dlg in parser.dialogs:
        assert dlg.get("aria-modal") == "true"
        assert dlg.get("aria-labelledby") in parser.ids

    # Optional extension modules are dynamically imported only when capabilities.b3_fleet_enabled is true.
    main_js = (WEB_DIR / "static" / "js" / "main.js").read_text(encoding="utf-8")
    assert "b3_fleet_enabled" in main_js
    assert re.search(r'import\("\./components/fleet_dashboard\.js(?:\?[^"]+)?"\)', main_js)
    assert 'import("./components/trend_chart.js")' in main_js


def test_t_ui_02_asset_budget_and_voice_input_seven_events() -> None:
    """T-UI-02: Static assets stay within budget (LF and CRLF), and voice input handles 7+ events."""
    total_bytes = 0
    total_crlf_bytes = 0
    for asset in STATIC_ASSET_PATHS:
        assert asset.is_file(), f"Missing web asset: {asset}"
        raw = asset.read_bytes()
        total_bytes += len(raw)
        total_crlf_bytes += len(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        assert b"data:font/" not in raw and b"base64," not in raw

    assert total_bytes < MAX_UNCOMPRESSED_BUNDLE_BYTES, (
        f"Uncompressed web asset bundle {total_bytes} bytes exceeds {MAX_UNCOMPRESSED_BUNDLE_BYTES} byte limit"
    )
    assert total_crlf_bytes < MAX_UNCOMPRESSED_BUNDLE_BYTES, (
        f"CRLF-normalized web asset bundle {total_crlf_bytes} bytes exceeds {MAX_UNCOMPRESSED_BUNDLE_BYTES} byte limit"
    )
    assert [p.name for p in WEB_DIR.glob("*.html")] == ["index.html"]

    result = _run_node_module(
        """
        const { createVoiceController, matchVoiceCommand } = await import(JS_ROOT + "components/voice_input.js");

        // Event 1: unsupported when disabled or browser API absent
        const eventsUnsupported = [];
        const btnOff = document.createElement("button");
        const panelOff = document.createElement("div");
        const ctrlOff = createVoiceController({
          enabled: false, buttonEl: btnOff, panelEl: panelOff, win: {},
          onEvent: (e) => eventsUnsupported.push(e.type),
        });

        // Events 2..7: privacy_prompt -> privacy_accepted -> start -> interim -> result -> error -> cancel -> end
        let lastRec = null;
        class FakeSpeechRecognition {
          constructor() { lastRec = this; this.aborted = false; }
          start() { this.onstart?.(); }
          abort() { this.aborted = true; this.onend?.(); }
        }
        const events = [];
        const transcripts = [];
        const commands = [];
        const btn = document.createElement("button");
        const panel = document.createElement("div");
        const ctrl = createVoiceController({
          enabled: true, buttonEl: btn, panelEl: panel,
          win: { SpeechRecognition: FakeSpeechRecognition },
          onTranscript: (t) => transcripts.push(t),
          onCommand: (c) => commands.push(c),
          onEvent: (e) => events.push(e),
        });

        ctrl.trigger(); // privacy_prompt
        ctrl.acceptPrivacy(); // privacy_accepted + start
        lastRec.onresult({ resultIndex: 0, results: [{ isFinal: false, 0: { transcript: "проверь" } }] });
        lastRec.onresult({ resultIndex: 0, results: [{ isFinal: true, 0: { transcript: "Проверь запись!" } }] });
        lastRec.onresult({ resultIndex: 0, results: [{ isFinal: true, 0: { transcript: "Какой зазор клапанов?" } }] });
        lastRec.onerror({ error: "no-speech" });
        ctrl.trigger(); // starts directly after consent
        ctrl.cancel(); // cancel + end

        // Safety invariant: voice commands never submit or confirm tickets.
        const unsafeCmd = matchVoiceCommand("отправь заявку и подтверди");
        const diagCmd = matchVoiceCommand("Проверить двигатель");
        const draftCmd = matchVoiceCommand("Открой черновик заявки");
        const cancelCmd = matchVoiceCommand("Стоп");

        console.log(JSON.stringify({
          offAvailable: ctrlOff.isAvailable,
          offHidden: btnOff.hidden,
          eventsUnsupported,
          eventTypes: events.map((e) => e.type),
          lang: lastRec ? lastRec.lang : null,
          transcripts,
          commands,
          unsafeCmd,
          diagCmd,
          draftCmd,
          cancelCmd,
          errorMessageRu: events.find((e) => e.type === "error")?.messageRu || "",
        }));
        """
    )

    assert result["offAvailable"] is False
    assert result["offHidden"] is True
    assert result["eventsUnsupported"] == ["unsupported"]
    assert result["lang"] == "ru-RU"
    required_events = (
        "privacy_prompt",
        "privacy_accepted",
        "start",
        "interim",
        "result",
        "error",
        "cancel",
        "end",
    )
    for required_event in required_events:
        assert required_event in result["eventTypes"], f"Missing voice event {required_event}"
    assert result["commands"] == ["diagnose"]
    assert result["transcripts"] == ["Какой зазор клапанов?"]
    assert result["unsafeCmd"] is None
    assert result["diagCmd"] == "diagnose"
    assert result["draftCmd"] == "open_draft"
    assert result["cancelCmd"] == "cancel"
    assert "текст" in result["errorMessageRu"].lower()


def test_t_ui_03_newest_session_default_and_nullable_vehicle_model() -> None:
    """T-UI-03: Session selection defaults to newest session sessions[-1] and handles null vehicle model."""
    result = _run_node_module(
        """
        const { selectNewestSession, formatVehicleModel, formatVehicleOption } = await import(JS_ROOT + "state.js");
        const sessions = [
          { session_id: "S-0001", recorded_at: "2026-11-01T08:00:00Z", status: "normal" },
          { session_id: "S-0003", recorded_at: "2026-11-10T08:00:00Z", status: "anomaly", anomaly_type: "F08" },
          { session_id: "S-0005", recorded_at: "2026-11-20T08:00:00Z", status: "anomaly", anomaly_type: "F08" },
        ];
        const newest = selectNewestSession(sessions);
        const nullModelLabel = formatVehicleModel(null);
        const opt = formatVehicleOption({
          vehicle_id: "M333YK47", plate: "M333YK47", model: null, engine_model: "ЯМЗ-236М2",
        });
        const unmapped = formatVehicleOption({
          vehicle_id: "UNMAPPED", model: null, engine_model: "ЯМЗ-236М2",
        });
        console.log(JSON.stringify({
          newestId: newest?.session_id, emptyNewest: selectNewestSession([]), nullModelLabel, opt, unmapped,
        }));
        """
    )
    assert result["newestId"] == "S-0005"
    assert result["emptyNewest"] is None
    assert result["nullModelLabel"] == "Модель не указана"
    assert result["opt"] == "M333YK47 — МАЗ (ЯМЗ-236М2)"
    assert result["unmapped"] == "UNMAPPED — Модель не указана (ЯМЗ-236М2)"


def test_t_ui_04_explicit_confirm_drawer_and_504_unknown_outcome_lock() -> None:
    """T-UI-04: Ticket drawer requires explicit confirm, supports CAS edits, and locks retry on 504 unknown outcome."""
    api_js = (WEB_DIR / "static" / "js" / "api.js").read_text(encoding="utf-8")
    assert "/toir/reconcile" not in api_js
    assert "/image" not in api_js
    assert "/api/v1/chats" in api_js
    assert "X-Chat-Token" in api_js
    assert "X-Correlation-ID" in api_js

    result = _run_node_module(
        """
        const { createStore, SESSION_STATES } = await import(JS_ROOT + "state.js");
        const { renderTicketDrawer } = await import(JS_ROOT + "components/ticket_drawer.js");
        const { createApiClient } = await import(JS_ROOT + "api.js");

        const ref = {
          document_id: "G1-YAMZ236M2-OP", manual: "236-3902150-Б РЭ", pdf_page: 37,
          verbatim_quote: "Проверить давление начала впрыскивания форсунок.",
        };
        const draft = {
          draft_id: "d-1", draft_version: 2, version_hash: "a".repeat(64), context_version: 2,
          chat_id: "c-1", vehicle_id: "M333YK47", session_id: "S-0005", anomaly_type: "F08",
          conclusion: "Требуется проверка форсунок.", urgency: "medium",
          urgency_rationale: {
            urgency: "medium",
            operational_meaning: "дефектовка планируется на ближайшее ТО, машина работает под наблюдением",
            base_fault_urgency: "medium", score_adjustment_note: "Базовая срочность.",
            explicit_dispatch_prohibition: false, prohibition_reference: null,
          },
          operations: ["Проверить давление начала впрыскивания форсунок"],
          operation_evidence: [{
            text: "Проверить давление начала впрыскивания форсунок",
            references: [ref], item_kind: "check", required_conditions: ["двигатель остановлен"],
          }],
          spare_parts: ["Шайба форсунки"], references: [ref],
          can_submit: true, requires_ack: false, inspection_acknowledged: false,
          human_edited: false, evidence_gap: null,
        };

        // Case 1: Ready draft -> explicit confirm click sends exact draft_version + version_hash
        const bodyReady = document.createElement("div");
        let confirmedPayload = null;
        const stReady = createStore({ state: SESSION_STATES.DRAFT_READY, draft }).getState();
        renderTicketDrawer(bodyReady, stReady, { onConfirmDraft: (p) => { confirmedPayload = p; } });
        const confirmBtn = bodyReady.find((n) => n.id === "btn-confirm-ticket");
        const readyDisabled = confirmBtn.disabled;
        confirmBtn.dispatch("click");

        // Case 2: 504 TOIR_OUTCOME_UNKNOWN locks retry and displays safety banner
        let apiCalls = 0;
        const api = createApiClient({
          fetchImpl: async () => {
            apiCalls += 1;
            return {
              ok: false, status: 504, headers: { get: () => "corr-504" },
              text: async () => JSON.stringify({
                code: "TOIR_OUTCOME_UNKNOWN", message_ru: "timeout",
                retryable: false, details: {}, correlation_id: "corr-504",
              }),
            };
          },
        });
        api.setToken("tok-1");
        let err504 = null;
        try { await api.confirmTicketDraft("c-1", "d-1", confirmedPayload); } catch (e) { err504 = e; }

        const bodyUnknown = document.createElement("div");
        const stUnknown = createStore({
          state: SESSION_STATES.SUBMIT_UNKNOWN, draft, sub: { status: "SUBMIT_UNKNOWN" },
        }).getState();
        renderTicketDrawer(bodyUnknown, stUnknown, {});
        const unknownBtn = bodyUnknown.find((n) => n.id === "btn-confirm-ticket");
        const unknownBanner = bodyUnknown.find((n) => n.dataset.submissionStatus === "SUBMIT_UNKNOWN");

        // Case 3: Evidence gap disables submission
        const bodyGap = document.createElement("div");
        const gapDraft = {
          ...draft, operations: [], operation_evidence: [], references: [], can_submit: false,
          evidence_gap: {
            reason_code: "NOT_COVERED_IN_ENGINE_MANUAL", engine_model: "ЗМЗ-5234.10", fault_code: "F10",
            checked_documents: ["G3-ZMZ5234-REP"], recommendation_text: "Провести внепродуктовую дефектовку.",
          },
        };
        const stGap = createStore({
          state: SESSION_STATES.INSUFFICIENT_EVIDENCE, draft: gapDraft,
        }).getState();
        renderTicketDrawer(bodyGap, stGap, {});
        const gapBtn = bodyGap.find((n) => n.id === "btn-confirm-ticket");
        const gapCard = bodyGap.find((n) => Boolean(n.dataset.evidenceGap));

        // Case 4: Untyped 504 on confirm locks retry; invalid 200 JSON/HTML on confirm is rejected.
        const untyped504Api = createApiClient({
          fetchImpl: async () => ({
            ok: false, status: 504, headers: { get: () => "corr-gw" },
            text: async () => "<html>Gateway Timeout</html>",
          }),
        });
        let untyped504Err = null;
        try { await untyped504Api.confirmTicketDraft("c-1", "d-1", confirmedPayload); } catch (e) { untyped504Err = e; }

        const incomplete200Api = createApiClient({
          fetchImpl: async () => ({
            ok: true, status: 200, headers: { get: () => "corr-inc" },
            text: async () => JSON.stringify({ status: "ok" }),
          }),
        });
        let incomplete200Err = null;
        try {
          await incomplete200Api.confirmTicketDraft("c-1", "d-1", confirmedPayload);
        } catch (e) {
          incomplete200Err = e;
        }

        // Case 5: PATCH omits unmodified operations when only conclusion changes.
        const bodyPatch = document.createElement("div");
        let patchPayload = null;
        renderTicketDrawer(bodyPatch, stReady, { onPatchDraft: (p) => { patchPayload = p; } });
        const concEl = bodyPatch.find((n) => n.id === "draft-conclusion");
        concEl.value = "Уточнённое заключение механика.";
        concEl.dispatch("input");
        const saveBtn = bodyPatch.find((n) => n.tagName === "BUTTON" && n.textContent === "Сохранить изменения");
        saveBtn.dispatch("click");

        console.log(JSON.stringify({
          readyDisabled, confirmedPayload, apiCalls,
          err504Status: err504?.status, err504Code: err504?.code,
          err504Retryable: err504?.retryable, err504Msg: err504?.messageRu,
          untyped504Retryable: untyped504Err?.retryable, untyped504Msg: untyped504Err?.messageRu || "",
          incomplete200Code: incomplete200Err?.code || "",
          patchHasOperations: Object.prototype.hasOwnProperty.call(patchPayload || {}, "operations"),
          patchConclusion: patchPayload?.conclusion || "",
          unknownDisabled: unknownBtn.disabled, unknownText: unknownBanner?.textContent || "",
          gapDisabled: gapBtn.disabled, gapText: gapCard?.textContent || "",
        }));
        """
    )

    assert result["readyDisabled"] is False
    assert result["confirmedPayload"] == {
        "draft_version": 2,
        "version_hash": "a" * 64,
        "inspection_acknowledged": False,
    }
    assert result["apiCalls"] == 1
    assert result["err504Status"] == 504
    assert result["err504Code"] == "TOIR_OUTCOME_UNKNOWN"
    assert result["err504Retryable"] is False
    assert "Повторная отправка заблокирована" in result["err504Msg"]
    assert result["untyped504Retryable"] is False
    assert "Повторная отправка заблокирована" in result["untyped504Msg"]
    assert result["incomplete200Code"] == "INVALID_RESPONSE"
    assert result["patchHasOperations"] is False
    assert result["patchConclusion"] == "Уточнённое заключение механика."
    assert result["unknownDisabled"] is True
    assert "Повторная отправка заблокирована" in result["unknownText"]
    assert result["gapDisabled"] is True
    assert "внепродуктовую дефектовку" in result["gapText"]


def test_t_ui_05_warning_banner_policy_chip_and_ack_checkbox_gate() -> None:
    """T-UI-05: Warning/low-confidence threshold policy chip, visible banner, and conscious ACK checkbox gate."""
    html_text = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    assert "0.65" in html_text
    assert "подтверждение при уверенности" in html_text

    result = _run_node_module(
        """
        const { createStore, needsConfidenceWarning, SESSION_STATES } = await import(JS_ROOT + "state.js");
        const { renderVerdictCard } = await import(JS_ROOT + "components/chat_panel.js");
        const { renderTicketDrawer } = await import(JS_ROOT + "components/ticket_drawer.js");

        const lowConfDiag = {
          vehicle_id: "K484EP47", session_id: "S-0178", status: "anomaly",
          anomaly_type: "F03", anomaly_title: "Перегрев", anomaly_score: 0.72,
          confidence: 0.56, signal_quality: "warning", description: "Шум в системе охлаждения",
        };
        const goodDiag = { ...lowConfDiag, confidence: 0.84, signal_quality: "good" };
        const ref = {
          document_id: "G2-YAMZ536-OP", manual: "536.3902150 РЭ",
          pdf_page: 82, verbatim_quote: "Проверить уровень ОЖ.",
        };
        const ackDraft = {
          draft_id: "d-ack", draft_version: 1, version_hash: "b".repeat(64), context_version: 2,
          chat_id: "c-2", vehicle_id: "K484EP47", session_id: "S-0178", anomaly_type: "F03",
          conclusion: "Проверить систему охлаждения.", urgency: "high",
          urgency_rationale: {
            urgency: "high", operational_meaning: "машина ставится на дефектовку до выпуска в рейс",
            base_fault_urgency: "high", score_adjustment_note: "",
            explicit_dispatch_prohibition: false, prohibition_reference: null,
          },
          operations: ["Проверить уровень ОЖ"],
          operation_evidence: [{
            text: "Проверить уровень ОЖ", references: [ref], item_kind: "check", required_conditions: [],
          }],
          spare_parts: [], references: [ref], can_submit: true, requires_ack: true,
          inspection_acknowledged: false, human_edited: false, evidence_gap: null,
        };

        const verdictEl = document.createElement("div");
        const stVerdict = createStore({
          state: SESSION_STATES.NEEDS_ACK, diagnosis: lowConfDiag, draft: ackDraft,
        }).getState();
        renderVerdictCard(verdictEl, stVerdict, {});
        const verdictWarn = verdictEl.find((n) => n.dataset.roleWarning === "confidence");

        const bodyUnchecked = document.createElement("div");
        const stUnchecked = createStore({
          state: SESSION_STATES.NEEDS_ACK, draft: ackDraft, ack: false,
        }).getState();
        renderTicketDrawer(bodyUnchecked, stUnchecked, {});
        const cb = bodyUnchecked.find((n) => n.id === "ticket-ack-checkbox");
        const btnUnchecked = bodyUnchecked.find((n) => n.id === "btn-confirm-ticket");

        const bodyChecked = document.createElement("div");
        let sentPayload = null;
        const stChecked = createStore({
          state: SESSION_STATES.NEEDS_ACK, draft: ackDraft, ack: true,
        }).getState();
        renderTicketDrawer(bodyChecked, stChecked, {
          onConfirmDraft: (p) => { sentPayload = p; },
        });
        const btnChecked = bodyChecked.find((n) => n.id === "btn-confirm-ticket");
        btnChecked.dispatch("click");

        console.log(JSON.stringify({
          warnLow: needsConfidenceWarning(lowConfDiag, 0.65),
          warnGood: needsConfidenceWarning(goodDiag, 0.65),
          verdictWarnText: verdictWarn?.textContent || "",
          hasCheckbox: Boolean(cb),
          uncheckedDisabled: btnUnchecked.disabled,
          checkedDisabled: btnChecked.disabled,
          sentPayload,
          drawerText: bodyUnchecked.textContent,
        }));
        """
    )

    assert result["warnLow"] is True
    assert result["warnGood"] is False
    assert "0.65" in result["verdictWarnText"]
    assert result["hasCheckbox"] is True
    assert result["uncheckedDisabled"] is True
    assert result["checkedDisabled"] is False
    assert result["sentPayload"] == {
        "draft_version": 1,
        "version_hash": "b" * 64,
        "inspection_acknowledged": True,
    }
    assert "Ознакомлен с предупреждением качества записи / уверенности и подтверждаю осмотр" in result["drawerText"]


def test_t_ui_06_recommendation_versus_manual_prohibition_styling() -> None:
    """T-UI-06: Calm recommendation styling by default; red prohibition banner only with manual-backed flag."""
    result = _run_node_module(
        """
        const { renderUrgencyBanner, URGENCY_MEANINGS } = await import(JS_ROOT + "state.js");
        const ref = {
          document_id: "G4-ZMZ409-COMB",
          manual: "ЗМЗ-40904.10 и ЗМЗ-40905.10: Руководство по эксплуатации, "
            + "техническому обслуживанию и ремонту",
          pdf_page: 91,
          verbatim_quote: "Эксплуатация двигателя запрещена.",
        };

        const recBanner = renderUrgencyBanner({
          urgency: "high",
          urgency_rationale: {
            urgency: "high", operational_meaning: URGENCY_MEANINGS.high,
            base_fault_urgency: "high", score_adjustment_note: "",
            explicit_dispatch_prohibition: false, prohibition_reference: null,
          },
        }, () => {});

        const prohibBanner = renderUrgencyBanner({
          urgency: "high",
          urgency_rationale: {
            urgency: "high", operational_meaning: URGENCY_MEANINGS.high,
            base_fault_urgency: "high", score_adjustment_note: "",
            explicit_dispatch_prohibition: true, prohibition_reference: ref,
          },
        }, () => {});

        console.log(JSON.stringify({
          recClass: recBanner.className,
          recFlag: recBanner.dataset.dispatchProhibition,
          recText: recBanner.textContent,
          prohibClass: prohibBanner.className,
          prohibFlag: prohibBanner.dataset.dispatchProhibition,
          prohibText: prohibBanner.textContent,
          meanings: URGENCY_MEANINGS,
        }));
        """
    )

    assert result["meanings"] == dict(URGENCY_OPERATIONAL_MEANINGS)
    assert result["recFlag"] == "false"
    assert "banner-info" in result["recClass"]
    assert "banner-danger" not in result["recClass"]
    assert "Рекомендация по дефектовке" in result["recText"]
    assert "Запрет эксплуатации" not in result["recText"]

    assert result["prohibFlag"] == "true"
    assert "banner-danger" in result["prohibClass"]
    assert "Запрет эксплуатации по руководству (стр. 91)" in result["prohibText"]


def test_t_ux_01_wcag_aa_contrast_tokens() -> None:
    """T-UX-01: All CSS palette foreground/background tokens meet WCAG AA contrast ratios."""
    css_text = (WEB_DIR / "static" / "css" / "app.css").read_text(encoding="utf-8")
    tokens = _parse_css_tokens(css_text)

    text_pairs: list[tuple[str, str, float]] = [
        ("--text", "--surface", 4.5),
        ("--text", "--bg", 4.5),
        ("--text", "--surface-alt", 4.5),
        ("--muted", "--surface", 4.5),
        ("--muted", "--bg", 4.5),
        ("--muted", "--surface-alt", 4.5),
        ("--primary-ink", "--primary", 4.5),
        ("--primary-ink", "--primary-hover", 4.5),
        ("--ok-text", "--ok-bg", 4.5),
        ("--warn-text", "--warn-bg", 4.5),
        ("--danger-text", "--danger-bg", 4.5),
        ("--hyp-text", "--hyp-bg", 4.5),
        ("--info-text", "--info-bg", 4.5),
        ("--control-border", "--surface", 3.0),
    ]
    for fg_tok, bg_tok, minimum in text_pairs:
        ratio = _contrast_ratio(tokens[fg_tok], tokens[bg_tok])
        assert ratio >= minimum, (
            f"Contrast {fg_tok} ({tokens[fg_tok]}) on {bg_tok} ({tokens[bg_tok]}) = {ratio:.2f} < {minimum}"
        )

    assert ":focus-visible" in css_text


def test_t_ux_02_scannable_verdict_card_outcomes_and_state_parity() -> None:
    """T-UX-02: Verdict card renders distinct normal, anomaly, check_failed, and gap states preserving nulls."""
    result = _run_node_module(
        """
        const { createStore, SESSION_STATES } = await import(JS_ROOT + "state.js");
        const { renderVerdictCard } = await import(JS_ROOT + "components/chat_panel.js");

        const renderCase = (patch) => {
          const box = document.createElement("div");
          renderVerdictCard(box, createStore(patch).getState(), {});
          const badge = box.find((n) => n.className.includes("verdict-badge"));
          return { badge: badge?.textContent || "", badgeClass: badge?.className || "", text: box.textContent };
        };

        console.log(JSON.stringify({
          states: Object.keys(SESSION_STATES),
          normal: renderCase({
            state: "NORMAL",
            diagnosis: {
              status: "normal", signal_quality: "good",
              anomaly_score: 0.38, confidence: 0.88, anomaly_type: null,
            },
          }),
          anomaly: renderCase({
            state: "DRAFT_READY",
            diagnosis: {
              status: "anomaly", signal_quality: "good", anomaly_score: 0.76,
              confidence: 0.73, anomaly_type: "F08", anomaly_title: "Дизельная топливоподача",
            },
          }),
          failed: renderCase({
            state: "RECORDING_FAILURE",
            diagnosis: {
              status: "check_failed", signal_quality: "bad", anomaly_score: null,
              confidence: null, anomaly_type: null, description: "Перегрузка микрофона",
            },
          }),
          gap: renderCase({
            state: "INSUFFICIENT_EVIDENCE",
            gap: { reason_code: "PHYSICALLY_IMPOSSIBLE" },
          }),
        }));
        """
    )

    assert set(result["states"]) == {s.value for s in SessionState}
    assert "Норма" in result["normal"]["badge"]
    assert "badge-normal" in result["normal"]["badgeClass"]
    assert "Отклонение F08" in result["anomaly"]["badge"]
    assert "0.76" in result["anomaly"]["text"]
    assert "Сбой записи" in result["failed"]["badge"]
    assert "Перегрузка микрофона" in result["failed"]["text"]
    assert "0.00" not in result["failed"]["text"]
    assert "Недостаточно данных" in result["gap"]["badge"]


def test_t_ux_03_escape_closes_drawers_and_restores_focus() -> None:
    """T-UX-03: Modal drawers trap focus, inert background, stack nested drawers, and restore opener focus."""
    main_js = (WEB_DIR / "static" / "js" / "main.js").read_text(encoding="utf-8")
    assert 'e.key==="Escape"' in main_js or 'e.key === "Escape"' in main_js
    assert 'e.key==="Tab"' in main_js or 'e.key === "Tab"' in main_js
    assert "closeDrawers()" in main_js
    assert "inert" in main_js
    assert '"btn-close-ticket"' in main_js
    assert '"btn-close-manual"' in main_js
    assert '"drawer-backdrop"' in main_js

    result = _run_node_module(
        """
        const { createDrawerStack } = await import(JS_ROOT + "state.js");
        const ds = createDrawerStack();
        const pageOpener = { id: "btn-open-draft" };
        const pillOpener = { id: "pill-37" };
        const confirmBtn = { id: "btn-confirm-ticket" };

        const openedTicket = ds.open("ticket", pageOpener);
        // Re-opening already active drawer preserves original page opener.
        const reopenedTicket = ds.open("ticket", confirmBtn);
        // Nested manual drawer opened from inside ticket drawer.
        const openedManual = ds.open("manual", pillOpener, { docId: "G1-YAMZ236M2-OP", page: 37 });
        const depthNested = ds.depth();
        const popManual = ds.close();
        const afterPopManual = ds.current();
        const popTicket = ds.close();
        const afterPopTicket = ds.current();

        console.log(JSON.stringify({
          openedTicket,
          reopenedTicket,
          openedManual,
          depthNested,
          popManualNext: popManual?.next?.name || null,
          popManualRef: popManual?.closed?.ref || null,
          afterPopManual,
          popTicketOpenerId: popTicket?.closed?.opener?.id || null,
          afterPopTicket,
        }));
        """
    )

    assert result["openedTicket"] is True
    assert result["reopenedTicket"] is False
    assert result["openedManual"] is True
    assert result["depthNested"] == 2
    assert result["popManualNext"] == "ticket"
    assert result["popManualRef"] == {"docId": "G1-YAMZ236M2-OP", "page": 37}
    assert result["afterPopManual"] == "ticket"
    assert result["popTicketOpenerId"] == "btn-open-draft"
    assert result["afterPopTicket"] is None


def test_t_ux_04_structured_diagnostic_section_ordering_and_conditions() -> None:
    """T-UX-04: Diagnostic sections render in strict order from wrapped or top-level API payloads."""
    result = _run_node_module(
        """
        const {
          createStore, extractAssistantMessage, extractGap, resolveNextDraft,
        } = await import(JS_ROOT + "state.js");
        const { renderChatTimeline } = await import(JS_ROOT + "components/chat_panel.js");
        const ref = {
          document_id: "G1-YAMZ236M2-OP", manual: "236-3902150-Б РЭ",
          pdf_page: 37, verbatim_quote: "Проверить форсунки.",
        };
        const topLevelResp = {
          status: "completed", state: "DIAGNOSED_ANOMALY", context_version: 2,
          content: "Сводка",
          sections: {
            observations: ["Зафиксирован код F08 (оценка 0.76)."],
            engineering_hypotheses: ["Вероятен износ распылителей форсунок."],
            manual_checks: [{
              text: "Проверить давление начала впрыскивания.",
              references: [ref], item_kind: "check", required_conditions: ["двигатель остановлен"],
            }],
            manual_repair_actions: [{
              text: "Заменить распылитель форсунки при негерметичности.",
              references: [ref], item_kind: "repair_action",
              required_conditions: ["после дефектовки на стенде"],
            }],
            citations: [ref],
            limitations: ["Окончательный вывод после проверки на стенде."],
            source_conflicts: [],
            evidence_gap: null,
          },
          warnings: [],
        };
        const msg = extractAssistantMessage(topLevelResp, 2);
        const box = document.createElement("div");
        let opened = null;
        renderChatTimeline(box, createStore({ cv: 2, messages: [msg] }).getState(), {
          onOpenManual: (docId, page, quote) => { opened = { docId, page, quote }; },
        });
        const sectionOrder = box.findAll((n) => Boolean(n.dataset.section)).map((n) => n.dataset.section);
        const pills = box.findAll((n) => n.className.includes("citation-pill"));
        pills[0].dispatch("click");
        const condTags = box.findAll((n) => n.className.includes("cond-tag")).map((n) => n.textContent);

        const gapResp = {
          state: "INSUFFICIENT_EVIDENCE", content: "Нет оснований.",
          sections: {
            observations: ["Несовместимый код."],
            evidence_gap: { reason_code: "PHYSICALLY_IMPOSSIBLE", recommendation_text: "Внепродуктовая дефектовка." },
          },
        };
        const prevDraft = { draft_id: "d-old", version_hash: "0".repeat(64) };
        console.log(JSON.stringify({
          sectionOrder, pillCount: pills.length, opened, condTags,
          extractedGapCode: extractGap(gapResp, null)?.reason_code || null,
          clearedOnDraftNull: resolveNextDraft({ state: "INSUFFICIENT_EVIDENCE", draft: null }, prevDraft),
          clearedOnPreparedNull: resolveNextDraft({ state: "INSUFFICIENT_EVIDENCE", prepared_draft: null }, prevDraft),
          clearedOnActiveNull: resolveNextDraft({ state: "SELECTED", active_draft: null }, prevDraft),
          keptWhenOmitted: resolveNextDraft({ state: "DRAFT_READY" }, prevDraft)?.draft_id || null,
        }));
        """
    )

    assert result["sectionOrder"] == [
        "observations",
        "engineering_hypotheses",
        "manual_checks",
        "manual_repair_actions",
        "citations",
        "limitations",
    ]
    assert result["pillCount"] >= 3
    assert result["opened"] == {
        "docId": "G1-YAMZ236M2-OP",
        "page": 37,
        "quote": "Проверить форсунки.",
    }
    assert any("двигатель остановлен" in tag for tag in result["condTags"])
    assert result["extractedGapCode"] == "PHYSICALLY_IMPOSSIBLE"
    assert result["clearedOnDraftNull"] is None
    assert result["clearedOnPreparedNull"] is None
    assert result["clearedOnActiveNull"] is None
    assert result["keptWhenOmitted"] == "d-old"


def test_t_ux_05_clear_russian_error_states_and_manual_403_handling() -> None:
    """T-UX-05: HTTP error codes and manual 403 MANUAL_PAGE_NOT_CITED render clear Russian error messages."""
    result = _run_node_module(
        """
        const { resolveRussianErrorMessage } = await import(JS_ROOT + "api.js");
        const { renderManualDrawer } = await import(JS_ROOT + "components/manual_drawer.js");

        const codes = [
          [401, "UNAUTHORIZED"],
          [403, "MANUAL_PAGE_NOT_CITED"],
          [404, "NOT_FOUND"],
          [409, "WARNING_ACK_REQUIRED"],
          [409, "DRAFT_VERSION_CONFLICT"],
          [422, "INSUFFICIENT_EVIDENCE"],
          [502, "TOIR_REJECTED"],
          [504, "TOIR_OUTCOME_UNKNOWN"],
        ];
        const mapped = Object.fromEntries(codes.map(([st, c]) => [c, resolveRussianErrorMessage(st, c, "")]));

        const box403 = document.createElement("div");
        renderManualDrawer(box403, {
          status: "error", documentId: "G1-YAMZ236M2-OP", pdfPage: 99,
          error: { code: "MANUAL_PAGE_NOT_CITED", messageRu: mapped.MANUAL_PAGE_NOT_CITED },
        }, {});
        const retryBtn403 = box403.find((n) => n.tagName === "BUTTON");
        console.log(JSON.stringify({ mapped, text403: box403.textContent, hasRetryOn403: Boolean(retryBtn403) }));
        """
    )

    for code, msg in result["mapped"].items():
        assert re.search(r"[А-Яа-яЁё]", msg), f"Non-Russian message for {code}: {msg!r}"
        assert "{" not in msg and "}" not in msg
    assert "подтверждёнными ссылками" in result["text403"]
    assert result["hasRetryOn403"] is False


def test_t_ux_06_zero_raw_json_leaks_to_mechanic() -> None:
    """T-UX-06: Raw JSON error payloads are sanitized and never displayed verbatim to the mechanic."""
    result = _run_node_module(
        """
        const { resolveRussianErrorMessage, createApiClient } = await import(JS_ROOT + "api.js");
        const sanitizedObj = resolveRussianErrorMessage(422, "HTTP_422", '{"detail":[{"loc":["body"],"msg":"bad"}]}');
        const sanitizedArr = resolveRussianErrorMessage(500, "HTTP_500", '["traceback"]');
        const api = createApiClient({
          fetchImpl: async () => ({
            ok: false, status: 422, headers: { get: () => "corr-422" },
            text: async () => JSON.stringify({
              code: "VALIDATION", message_ru: '{"raw":"leak"}',
              retryable: false, correlation_id: "corr-422",
            }),
          }),
        });
        let errMsg = "";
        try { await api.getHealth(); } catch (e) { errMsg = e.messageRu; }
        console.log(JSON.stringify({ sanitizedObj, sanitizedArr, errMsg }));
        """
    )

    for text in (result["sanitizedObj"], result["sanitizedArr"], result["errMsg"]):
        assert not text.startswith("{") and not text.startswith("[")
        assert '"detail"' not in text and '"raw"' not in text
        assert re.search(r"[А-Яа-яЁё]", text)


def test_t_ux_07_zero_silent_failures_on_network_or_malformed_responses() -> None:
    """T-UX-07: Network drops, malformed 2xx/5xx bodies, and retryable non-TOiR 504 raise explicit errors."""
    result = _run_node_module(
        """
        const { createApiClient, ApiError } = await import(JS_ROOT + "api.js");
        const { UNKNOWN_SUBMIT_TEXT } = await import(JS_ROOT + "state.js");

        const netApi = createApiClient({ fetchImpl: async () => { throw new TypeError("Failed to fetch"); } });
        let netErr = null;
        try {
          await netApi.listVehicles();
        } catch (e) {
          netErr = { isApi: e instanceof ApiError, code: e.code, msg: e.messageRu, retryable: e.retryable };
        }

        const badJsonApi = createApiClient({
          fetchImpl: async () => ({
            ok: false, status: 503, headers: { get: () => null },
            text: async () => "<html>Bad Gateway</html>",
          }),
        });
        let badErr = null;
        try {
          await badJsonApi.getHealth();
        } catch (e) {
          badErr = { isApi: e instanceof ApiError, status: e.status, msg: e.messageRu };
        }

        const html200Api = createApiClient({
          fetchImpl: async () => ({
            ok: true, status: 200, headers: { get: () => "corr-html" },
            text: async () => "<html><body>Maintenance</body></html>",
          }),
        });
        let diagHtmlErr = null;
        try { await html200Api.diagnose("c-1"); } catch (e) {
          diagHtmlErr = { isApi: e instanceof ApiError, code: e.code, retryable: e.retryable, msg: e.messageRu };
        }
        let confirmHtmlErr = null;
        try { await html200Api.confirmTicketDraft("c-1", "d-1", { draft_version: 1, version_hash: "a".repeat(64) }); }
        catch (e) {
          confirmHtmlErr = { isApi: e instanceof ApiError, code: e.code, retryable: e.retryable, msg: e.messageRu };
        }

        const turnTimeoutApi = createApiClient({
          fetchImpl: async () => ({
            ok: false, status: 504, headers: { get: () => "corr-to" },
            text: async () => JSON.stringify({
              code: "TURN_TIMEOUT",
              message_ru: "Превышено время ожидания операции диагностики. Можно повторить запрос.",
              retryable: true,
              details: {},
              correlation_id: "corr-to",
            }),
          }),
        });
        let turnTimeoutErr = null;
        try { await turnTimeoutApi.diagnose("c-1"); } catch (e) {
          turnTimeoutErr = {
            code: e.code, retryable: e.retryable, msg: e.messageRu, isUnknownText: e.messageRu === UNKNOWN_SUBMIT_TEXT,
          };
        }

        const abortApi = createApiClient({
          fetchImpl: async () => { const err = new Error("Aborted"); err.name = "AbortError"; throw err; },
        });
        let abortName = "";
        try { await abortApi.diagnose("c-1"); } catch (e) { abortName = e.name; }

        console.log(JSON.stringify({ netErr, badErr, diagHtmlErr, confirmHtmlErr, turnTimeoutErr, abortName }));
        """
    )

    assert result["netErr"]["isApi"] is True
    assert result["netErr"]["code"] == "NETWORK_ERROR"
    assert result["netErr"]["retryable"] is True
    assert re.search(r"[А-Яа-яЁё]", result["netErr"]["msg"])
    assert result["badErr"]["isApi"] is True
    assert result["badErr"]["status"] == 503
    assert "<html>" not in result["badErr"]["msg"]
    assert result["diagHtmlErr"]["isApi"] is True
    assert result["diagHtmlErr"]["code"] == "INVALID_RESPONSE"
    assert result["diagHtmlErr"]["retryable"] is True
    assert result["confirmHtmlErr"]["isApi"] is True
    assert result["confirmHtmlErr"]["code"] == "INVALID_RESPONSE"
    assert result["confirmHtmlErr"]["retryable"] is False
    assert result["turnTimeoutErr"]["code"] == "TURN_TIMEOUT"
    assert result["turnTimeoutErr"]["retryable"] is True
    assert result["turnTimeoutErr"]["isUnknownText"] is False
    assert "повторить" in result["turnTimeoutErr"]["msg"].lower()
    assert result["abortName"] == "AbortError"


def test_t_ux_08_separated_hypothesis_badges_and_dual_source_conflict_card() -> None:
    """T-UX-08: Hypotheses carry explicit non-manual badge separate from manual citations and dual-source conflicts."""
    m_op = OFFICIAL_MANUALS[0]
    m_rep = OFFICIAL_MANUALS[1]
    result = _run_node_module(
        f"""
        const {{ createStore }} = await import(JS_ROOT + "state.js");
        const {{ renderChatTimeline }} = await import(JS_ROOT + "components/chat_panel.js");
        const srcA = {{
          document_id: {json.dumps(m_op.document_id)}, manual: {json.dumps(m_op.manual_citation)},
          pdf_page: 31, verbatim_quote: "менее чем через 15 минут",
        }};
        const srcB = {{
          document_id: {json.dumps(m_rep.document_id)}, manual: {json.dumps(m_rep.manual_citation)},
          pdf_page: 269, verbatim_quote: "не ранее, чем через 15 мин",
        }};
        const msg = {{
          message_id: 2, role: "assistant", content: "Анализ", created_at: "2026-11-20T09:00:00Z",
          sections: {{
            observations: ["Выявлено отклонение клапанного механизма."],
            engineering_hypotheses: ["Возможен увеличенный тепловой зазор клапанов."],
            manual_checks: [{{
              text: "Проверить зазоры клапанов щупом.", references: [srcA],
              item_kind: "check", required_conditions: ["двигатель холодный"],
            }}],
            manual_repair_actions: [],
            citations: [srcA, srcB],
            limitations: ["Уточните регламент у специалиста."],
            source_conflicts: [{{
              conflict_kind: "condition_polarity",
              topic: "Время ожидания после остановки двигателя перед регулировкой клапанов",
              source_a: srcA, claim_a: "на холодном двигателе или менее чем через 15 минут после остановки",
              source_b: srcB, claim_b: "не ранее, чем через 15 мин после остановки двигателя",
              conservative_guidance: "Ориентируйтесь на холодный двигатель и уточните у специалиста.",
              requires_specialist_clarification: true,
            }}],
            evidence_gap: null,
          }},
        }};
        const box = document.createElement("div");
        renderChatTimeline(box, createStore({{ messages: [msg] }}).getState(), {{}});
        const hypBadge = box.find((n) => n.className.includes("badge-hyp"));
        const pills = box.findAll((n) => n.className.includes("citation-pill")).map((n) => n.textContent);
        const conflict = box.find((n) => Boolean(n.dataset.conflictKind));
        console.log(JSON.stringify({{
          hypBadgeText: hypBadge?.textContent || "",
          pills,
          conflictKind: conflict?.dataset.conflictKind || "",
          conflictText: conflict?.textContent || "",
        }}));
        """
    )

    assert result["hypBadgeText"] == "Инженерная гипотеза (не из руководства)"
    assert any("По руководству (стр. 31)" in p for p in result["pills"])
    assert any("По руководству (стр. 269)" in p for p in result["pills"])
    assert result["conflictKind"] == "condition_polarity"
    assert m_op.manual_citation in result["conflictText"]
    assert m_rep.manual_citation in result["conflictText"]
    assert "холодный двигатель" in result["conflictText"]


def test_t_mob_01_02_03_mobile_360px_wrapping_tap_targets_and_drawer() -> None:
    """T-MOB-01..03: CSS enforces 320/360px zero-overflow wrapping, >=44px tap targets, and single-column drawers."""
    css = (WEB_DIR / "static" / "css" / "app.css").read_text(encoding="utf-8")

    # T-MOB-01: Long Cyrillic citations and dialog headings wrap without horizontal overflow.
    assert "overflow-wrap:anywhere" in css
    assert "word-break:break-word" in css
    assert "minmax(0,1fr)" in css
    assert ".citation-pill" in css and "white-space:normal" in css
    assert "@media(max-width:359px)" in css and ".metric-label{font-size:10px" in css

    # T-MOB-02: Interactive controls enforce >= 44px touch targets.
    assert "min-height:44px" in css
    assert "min-width:44px" in css
    assert "width:44px;height:44px" in css

    # T-MOB-03: Drawer defaults to full-width single-column layout on mobile viewports.
    assert re.search(r"\.drawer\{[^}]*width:100%", css)
    assert re.search(r"\.conflict-grid\{[^}]*grid-template-columns:minmax\(0,1fr\)", css)


def test_t_sec_05_xss_escaping_and_zero_unsafe_dom_sinks() -> None:
    """T-SEC-05: Zero unsafe HTML/eval sinks across all JS modules and untrusted payloads stay inert text."""
    unsafe_patterns = (
        r"\.innerHTML\b",
        r"\.outerHTML\b",
        r"\binsertAdjacentHTML\b",
        r"\bdocument\.write\b",
        r"\beval\s*\(",
        r"\bnew\s+Function\b",
        r"javascript:",
    )
    all_js_paths = sorted((WEB_DIR / "static" / "js").rglob("*.js"))
    assert len(all_js_paths) >= len(JS_ASSET_PATHS) + 1
    for js_path in all_js_paths:
        content = js_path.read_text(encoding="utf-8")
        for pattern in unsafe_patterns:
            assert re.search(pattern, content) is None, f"Unsafe sink {pattern} found in {js_path.name}"

    result = _run_node_module(
        """
        const { createStore } = await import(JS_ROOT + "state.js");
        const { renderChatTimeline, renderVerdictCard } = await import(JS_ROOT + "components/chat_panel.js");
        const { renderTicketDrawer } = await import(JS_ROOT + "components/ticket_drawer.js");
        const { renderManualDrawer } = await import(JS_ROOT + "components/manual_drawer.js");

        const payload = '<img src=x onerror="globalThis.__xss=1"><script>globalThis.__xss=2</script>';
        const ref = { document_id: "G1-YAMZ236M2-OP", manual: payload, pdf_page: 5, verbatim_quote: payload };
        const st = createStore({
          state: "DRAFT_READY",
          diagnosis: {
            status: "anomaly", signal_quality: "good", anomaly_score: 0.8, confidence: 0.9,
            anomaly_type: "F08", anomaly_title: payload, description: payload,
          },
          messages: [{
            message_id: 1, role: "assistant", content: payload,
            sections: {
              observations: [payload], engineering_hypotheses: [payload],
              manual_checks: [{
                text: payload, references: [ref], item_kind: "check", required_conditions: [payload],
              }],
              manual_repair_actions: [], citations: [ref], limitations: [payload],
              source_conflicts: [], evidence_gap: null,
            },
          }],
          draft: {
            draft_id: "d-x", draft_version: 1, version_hash: "c".repeat(64), context_version: 1,
            chat_id: "c-x", vehicle_id: "V1", session_id: "S1", anomaly_type: "F08",
            conclusion: payload, urgency: "medium",
            urgency_rationale: {
              urgency: "medium", operational_meaning: payload, base_fault_urgency: "medium",
              score_adjustment_note: payload, explicit_dispatch_prohibition: false,
              prohibition_reference: null,
            },
            operations: [payload],
            operation_evidence: [{
              text: payload, references: [ref], item_kind: "check", required_conditions: [payload],
            }],
            spare_parts: [payload], references: [ref], can_submit: true, requires_ack: false,
            inspection_acknowledged: false, human_edited: false, evidence_gap: null,
          },
          manual: {
            status: "loaded", documentId: "G1-YAMZ236M2-OP", pdfPage: 5, quote: payload,
            page: {
              document_id: "G1-YAMZ236M2-OP", manual_citation: payload, engine_group: "G1",
              pdf_page: 5, text: payload, tables: [{ headers: [payload], rows: [[payload]] }],
              extraction_mode: "native",
            },
            error: null,
          },
        }).getState();

        const boxes = Array.from({ length: 4 }, () => document.createElement("div"));
        renderVerdictCard(boxes[0], st, {});
        renderChatTimeline(boxes[1], st, {});
        renderTicketDrawer(boxes[2], st, {});
        renderManualDrawer(boxes[3], st.manual, {});

        const forbiddenTags = boxes.flatMap((b) => b.findAll((n) => n.tagName === "IMG" || n.tagName === "SCRIPT"));
        console.log(JSON.stringify({
          xssFlag: globalThis.__xss ?? null,
          forbiddenTagCount: forbiddenTags.length,
          allContainLiteralPayload: boxes.every((b) => b.textContent.includes(payload)),
        }));
        """
    )

    assert result["xssFlag"] is None
    assert result["forbiddenTagCount"] == 0
    assert result["allContainLiteralPayload"] is True


def test_submission_scoping_warning_scoping_and_action_state_guards() -> None:
    """Submissions, timeline warnings, composer availability, and voice actions stay scoped to active state."""
    result = _run_node_module(
        """
        const {
          CHAT_ALLOWED_STATES, SESSION_STATES, canCancelTurn, canDiagnose,
          canOpenDraft, canSendChat, createStore, selectActiveSubmission,
        } = await import(JS_ROOT + "state.js");
        const { renderChatTimeline } = await import(JS_ROOT + "components/chat_panel.js");

        const submissions = [
          {
            status: "SUBMITTED", vehicle_id: "M333YK47", session_id: "S-0005",
            draft_id: "d-a", ticket_id: "TKT-0001",
          },
        ];
        const otherVehicleSub = selectActiveSubmission(submissions, null, {
          vehicleId: "K484EP47", sessionId: "S-0178", draftId: "d-b", state: "NEEDS_ACK",
        });
        const sameVehicleOtherSessionSub = selectActiveSubmission(submissions, null, {
          vehicleId: "M333YK47", sessionId: "S-0001", draftId: null, state: "NORMAL",
        });
        const activeVehicleSub = selectActiveSubmission(submissions, null, {
          vehicleId: "M333YK47", sessionId: "S-0005", draftId: "d-a", state: "SUBMITTED",
        });

        // Confidence warnings apply only to messages in the active context_version or with explicit msg.warnings.
        const box = document.createElement("div");
        const stWarn = createStore({
          state: SESSION_STATES.NEEDS_ACK,
          cv: 4,
          diagnosis: {
            status: "anomaly", signal_quality: "warning", anomaly_score: 0.72,
            confidence: 0.56, anomaly_type: "F03",
          },
          messages: [
            {
              message_id: 1, role: "assistant", context_version: 2, content: "Норма",
              sections: { observations: ["Штатная работа."] },
            },
            {
              message_id: 2, role: "assistant", context_version: 3, content: "Аномалия F08",
              sections: { observations: ["Отклонение F08 (good)."] },
            },
            {
              message_id: 3, role: "assistant", context_version: 4, content: "Предупреждение F03",
              sections: { observations: ["Отклонение F03 (warning)."] },
            },
          ],
        }).getState();
        renderChatTimeline(box, stWarn, {});
        const warnCount = box.findAll((n) => n.dataset.section === "warnings").length;

        const base = { chatId: "c-1", vehicleId: "V1", sessionId: "S1", busy: false, draft: null, gap: null };
        const chatBlocked = ["IDLE", "FETCHING_DIAGNOSIS", "SUBMITTING", "SERVICE_ERROR", "CANCELLED", "CLOSED"]
          .map((s) => [s, canSendChat({ ...base, state: s })]);
        const chatAllowed = [...CHAT_ALLOWED_STATES].map((s) => [s, canSendChat({ ...base, state: s })]);

        console.log(JSON.stringify({
          otherVehicleSub,
          sameVehicleOtherSessionSub,
          activeVehicleTicket: activeVehicleSub?.ticket_id || null,
          warnCount,
          chatBlocked: Object.fromEntries(chatBlocked),
          chatAllowedAllTrue: chatAllowed.every(([, ok]) => ok),
          chatAllowedCount: chatAllowed.length,
          idleCancelDraftReady: canCancelTurn({ ...base, state: "DRAFT_READY", busy: false }, false),
          busyCancelDraftReady: canCancelTurn({ ...base, state: "DRAFT_READY", busy: true }, true),
          submittingCancel: canCancelTurn({ ...base, state: "SUBMITTING", busy: true }, true),
          diagnoseWithoutSession: canDiagnose({ ...base, sessionId: null, state: "SELECTED" }),
          diagnoseWhileSubmitting: canDiagnose({ ...base, state: "SUBMITTING" }),
          openDraftInNormal: canOpenDraft({ ...base, state: "NORMAL" }),
          openDraftInDiagnosed: canOpenDraft({ ...base, state: "DIAGNOSED_ANOMALY" }),
        }));
        """
    )

    assert result["otherVehicleSub"] is None
    assert result["sameVehicleOtherSessionSub"] is None
    assert result["activeVehicleTicket"] == "TKT-0001"
    assert result["warnCount"] == 1
    assert all(allowed is False for allowed in result["chatBlocked"].values())
    assert result["chatAllowedCount"] == 10
    assert result["chatAllowedAllTrue"] is True
    assert result["idleCancelDraftReady"] is False
    assert result["busyCancelDraftReady"] is True
    assert result["submittingCancel"] is False
    assert result["diagnoseWithoutSession"] is False
    assert result["diagnoseWhileSubmitting"] is False
    assert result["openDraftInNormal"] is False
    assert result["openDraftInDiagnosed"] is True


def test_voice_capability_https_permissions_and_blocked_submit_safety() -> None:
    """Voice enforces HTTPS/policy capability checks, permission denial fallback, and blocks voice submit."""
    result = _run_node_module(
        """
        const {
          createVoiceController,
          inspectVoiceCapability,
          isBlockedVoiceSubmitCommand,
          matchVoiceCommand,
          probeMicrophonePermission,
        } = await import(JS_ROOT + "components/voice_input.js");

        // 1. Insecure HTTP context blocks dictation and shows Russian HTTPS fallback on click.
        const btnHttp = document.createElement("button");
        const panelHttp = document.createElement("div");
        const httpEvents = [];
        const ctrlHttp = createVoiceController({
          enabled: true, buttonEl: btnHttp, panelEl: panelHttp,
          win: { isSecureContext: false, SpeechRecognition: class {} },
          onEvent: (e) => httpEvents.push(e),
        });
        ctrlHttp.trigger();

        // 2. Permissions-Policy: microphone=() blocks dictation and explains policy fallback.
        const btnPol = document.createElement("button");
        const panelPol = document.createElement("div");
        const ctrlPol = createVoiceController({
          enabled: true, buttonEl: btnPol, panelEl: panelPol,
          win: { isSecureContext: true, SpeechRecognition: class {} },
          doc: { permissionsPolicy: { allowsFeature: (f) => f !== "microphone" } },
        });
        ctrlPol.trigger();

        // 3. Denied microphone permission fails gracefully to Russian text fallback.
        let startedWhenDenied = false;
        class DeniedCheckRec { start() { startedWhenDenied = true; } abort() {} }
        const deniedEvents = [];
        const btnDenied = document.createElement("button");
        const panelDenied = document.createElement("div");
        const deniedWin = {
          isSecureContext: true,
          SpeechRecognition: DeniedCheckRec,
          navigator: { permissions: { query: async () => ({ state: "denied" }) } },
        };
        const probedState = await probeMicrophonePermission(deniedWin);
        const ctrlDenied = createVoiceController({
          enabled: true, buttonEl: btnDenied, panelEl: panelDenied, win: deniedWin,
          onEvent: (e) => deniedEvents.push(e),
        });
        await Promise.resolve();
        await Promise.resolve();
        ctrlDenied.acceptPrivacy();

        // 4. Emulated SpeechRecognition blocks imperative submit/confirm phrases (and survives onend).
        let lastRec = null;
        class FakeRec {
          constructor() { lastRec = this; }
          start() { this.onstart?.(); }
          abort() { this.onend?.(); }
        }
        const subEvents = [];
        const transcripts = [];
        const commands = [];
        const panelSub = document.createElement("div");
        const ctrlSub = createVoiceController({
          enabled: true, buttonEl: document.createElement("button"), panelEl: panelSub,
          win: { isSecureContext: true, SpeechRecognition: FakeRec },
          onTranscript: (t) => transcripts.push(t),
          onCommand: (c) => commands.push(c),
          onEvent: (e) => subEvents.push(e),
        });
        ctrlSub.acceptPrivacy();
        lastRec.onresult({
          resultIndex: 0,
          results: [{ isFinal: true, 0: { transcript: "Подтверди и отправь заявку в ТОиР" } }],
        });
        lastRec.onend();

        const blockedPhrases = [
          "отправь заявку в тоир",
          "подтверди заявку",
          "подтвердить и отправить черновик",
          "заявку в тоир отправь",
        ];
        const allowedQuestions = [
          "Как отправить заявку в ТОиР?",
          "Можно ли подтвердить заявку без осмотра?",
        ];

        console.log(JSON.stringify({
          httpCap: ctrlHttp.capability,
          httpBtnHidden: btnHttp.hidden,
          httpPanelText: panelHttp.textContent,
          httpEvents: httpEvents.map((e) => e.reason),
          polCap: ctrlPol.capability,
          polPanelText: panelPol.textContent,
          probedState,
          startedWhenDenied,
          deniedErrCode: deniedEvents.find((e) => e.type === "error")?.errorCode || null,
          deniedPanelText: panelDenied.textContent,
          subEventTypes: subEvents.map((e) => e.type),
          subPanelAfterEnd: panelSub.textContent,
          subPanelHiddenAfterEnd: panelSub.hidden,
          transcripts,
          commands,
          allBlocked: blockedPhrases.every((p) => isBlockedVoiceSubmitCommand(p) && matchVoiceCommand(p) === null),
          questionsNotBlocked: allowedQuestions.every((q) => !isBlockedVoiceSubmitCommand(q)),
          readyCap: inspectVoiceCapability({
            enabled: true,
            win: { isSecureContext: true, webkitSpeechRecognition: FakeRec },
          }),
        }));
        """
    )

    assert result["httpCap"]["canDictate"] is False
    assert result["httpCap"]["reason"] == "insecure_context"
    assert result["httpBtnHidden"] is False
    assert "HTTPS" in result["httpPanelText"]
    assert result["polCap"]["reason"] == "policy_blocked"
    assert "Permissions-Policy" in result["polPanelText"]
    assert result["probedState"] == "denied"
    assert result["startedWhenDenied"] is False
    assert result["deniedErrCode"] == "not-allowed"
    assert "текст" in result["deniedPanelText"].lower()
    assert "submit_blocked" in result["subEventTypes"]
    assert result["subPanelHiddenAfterEnd"] is False
    assert "голосом запрещены" in result["subPanelAfterEnd"].lower()
    assert result["transcripts"] == []
    assert result["commands"] == []
    assert result["allBlocked"] is True
    assert result["questionsNotBlocked"] is True
    assert result["readyCap"]["canDictate"] is True


def test_full_confidence_policy_russian_verdict_tech_details_and_honest_statuses() -> None:
    """Full confidence policy (<0.50/<0.65/bad/>=0.85), Russian signal labels, tech details, honest statuses."""
    result = _run_node_module(
        """
        const { createStore, SESSION_STATES } = await import(JS_ROOT + "state.js");
        const { renderVerdictCard } = await import(JS_ROOT + "components/chat_panel.js");
        const {
          formatPolicyChipText,
          renderConfidencePolicyDetails,
          renderServiceStatusPills,
        } = await import(JS_ROOT + "components/inspection_panel.js");

        const chipDefault = formatPolicyChipText({
          warning_threshold: 0.65, repeat_first_threshold: 0.50, min_ticket_confidence: 0.0,
        });
        const chipStrict = formatPolicyChipText({
          warning_threshold: 0.65, repeat_first_threshold: 0.50,
          min_ticket_confidence: 0.50, min_ticket_confidence_enabled: true,
        });
        const detailsEl = renderConfidencePolicyDetails({
          warning_threshold: 0.65, repeat_first_threshold: 0.50,
          min_ticket_confidence: 0.0, score_escalation_threshold: 0.85,
        });

        const renderV = (patch) => {
          const box = document.createElement("div");
          renderVerdictCard(box, createStore(patch).getState(), {});
          const pills = box.findAll((n) => n.className.includes("pill")).map((n) => n.textContent);
          const tech = box.find((n) => n.dataset.technicalDetails === "verdict");
          const warn = box.find((n) => n.dataset.roleWarning === "confidence");
          return {
            text: box.textContent, pills, hasTech: Boolean(tech),
            techText: tech?.textContent || "", warnText: warn?.textContent || "",
          };
        };

        const low048 = renderV({
          state: SESSION_STATES.NEEDS_ACK,
          vehicleId: "P227BB78",
          sessionId: "S-0117",
          vehicles: [{ vehicle_id: "P227BB78", engine_model: "ЯМЗ-536", engine_group: "G2" }],
          diagnosis: {
            status: "anomaly", signal_quality: "warning", anomaly_score: 0.68,
            confidence: 0.48, anomaly_type: "F09", anomaly_title: "Турбокомпрессор, наддув",
            description: "Свист на впуске", model_version: "mock-v1",
          },
        });
        const goodAnom = renderV({
          state: SESSION_STATES.DIAGNOSED_ANOMALY,
          diagnosis: {
            status: "anomaly", signal_quality: "good", anomaly_score: 0.76,
            confidence: 0.73, anomaly_type: "F08",
            anomaly_title: "Дизельная топливоподача", model_version: "mock-v1",
          },
        });
        const svcErr = renderV({ state: SESSION_STATES.SERVICE_ERROR });
        const cancelled = renderV({ state: SESSION_STATES.CANCELLED });
        const stale = renderV({ state: SESSION_STATES.SELECTED, draftStale: true });

        const sbMissingIdx = document.createElement("div");
        renderServiceStatusPills(sbMissingIdx, { ml_ok: true, toir_ok: true, index_version: "" }, false);
        const sbErr = document.createElement("div");
        renderServiceStatusPills(sbErr, null, true);

        console.log(JSON.stringify({
          chipDefault,
          chipStrict,
          detailsText: detailsEl.textContent,
          low048,
          goodAnom,
          svcErrText: svcErr.text,
          cancelledText: cancelled.text,
          staleText: stale.text,
          missingIdxText: sbMissingIdx.textContent,
          sbErrText: sbErr.textContent,
        }));
        """
    )

    assert "0.50" in result["chipDefault"] and "0.65" in result["chipDefault"]
    assert "плохой сигнал" in result["chipDefault"]
    assert "заявка блокируется" in result["chipStrict"]
    for token in ("0.50", "0.65", "0.85", "не меняет срочность", "Плохая запись", "прямой цитате запрета"):
        assert token in result["detailsText"], f"Missing policy detail {token!r}"
    assert "Сигнал: предупреждение" in result["low048"]["pills"]
    assert all("good" not in p and "warning" not in p and "bad" not in p for p in result["low048"]["pills"])
    assert "Сигнал: хороший" in result["goodAnom"]["pills"]
    assert result["low048"]["hasTech"] is True
    assert "mock-v1" in result["low048"]["techText"] and "ЯМЗ-536" in result["low048"]["techText"]
    assert "0.50" in result["low048"]["warnText"] and "повторите запись" in result["low048"]["warnText"].lower()
    assert "Ошибка сервиса" in result["svcErrText"]
    assert "Отменено" in result["cancelledText"]
    assert "устарел" in result["staleText"].lower()
    assert "Индекс: отсутствует" in result["missingIdxText"]
    assert "Сервис: недоступен" in result["sbErrText"]


def test_actionable_checks_observations_refusals_manual_a11y_and_contracts() -> None:
    """Actionable step checks, mechanic observations, NFC ticket coordination, useful refusals, and IME/CSS a11y."""
    main_js = (WEB_DIR / "static" / "js" / "main.js").read_text(encoding="utf-8")
    assert "isComposing" in main_js and "229" in main_js
    workflow_css = (WEB_DIR / "static" / "css" / "workflow.css").read_text(encoding="utf-8")
    assert "forced-colors:active" in workflow_css
    assert "overscroll-behavior:contain" in workflow_css
    assert "font-size:16px" in workflow_css

    result = _run_node_module(
        """
        const { createStore, SESSION_STATES } = await import(JS_ROOT + "state.js");
        const { renderChatTimeline } = await import(JS_ROOT + "components/chat_panel.js");
        const { renderTicketDrawer } = await import(JS_ROOT + "components/ticket_drawer.js");
        const { renderManualDrawer } = await import(JS_ROOT + "components/manual_drawer.js");
        const {
          formatObservationForChat, inspectionCheckId,
          renderOptionalMemorySlot,
          renderRefusalGapCard,
        } = await import(JS_ROOT + "components/inspection_panel.js");

        const ref = {
          document_id: "G1-YAMZ236M2-OP", manual: "236-3902150-Б РЭ",
          pdf_page: 37, verbatim_quote: "Проверить метки.",
        };
        const checks = [
          {
            text: "Проверить совпадение меток привода ТНВД", references: [ref],
            item_kind: "check", required_conditions: ["двигатель остановлен"],
          },
          {
            text: "Проверить давление начала впрыскивания форсунок", references: [ref],
            item_kind: "check", required_conditions: [],
          },
        ];
        const st = createStore({
          chatId: "c-1", vehicleId: "M333YK47", sessionId: "S-0005", cv: 2,
          state: SESSION_STATES.DIAGNOSED_ANOMALY,
          diagnosis: {
            status: "anomaly", signal_quality: "warning", anomaly_score: 0.76,
            confidence: 0.48, anomaly_type: "F08", anomaly_title: "Дизельная топливоподача",
          },
          checkedSteps: { [inspectionCheckId(checks[0])]: true },
          obs: { outcome: "marks_matched", note: "Метки совпали, но стук сохраняется" },
          messages: [{
            message_id: 1, role: "assistant", context_version: 2, content: "Анализ",
            sections: {
              observations: ["Отклонение F08."], engineering_hypotheses: ["Износ распылителей."],
              manual_checks: checks, manual_repair_actions: [], citations: [ref],
              limitations: ["Требуется очная дефектовка."], source_conflicts: [], evidence_gap: null,
            },
          }],
        }).getState();

        const tl = document.createElement("div");
        let sentObs = "";
        let toggled = null;
        renderChatTimeline(tl, st, {
          onToggleStep: (i, v) => { toggled = { i, v }; },
          onSendObservation: (txt) => { sentObs = txt; },
          onOutcomeChange: () => {},
          onNoteChange: () => {},
          onApplyToDraft: () => {},
        });
        const stepCbs = tl.findAll((n) => n.tagName === "INPUT" && n.attributes.type === "checkbox");
        stepCbs[1].checked = true;
        stepCbs[1].dispatch("change");
        const nonClearance = tl.find((n) => n.dataset.nonClearanceNotice === "true");
        const sendObsBtn = tl.find((n) => n.id === "btn-send-observation");
        sendObsBtn.dispatch("click");
        const sectionOrder = tl.findAll((n) => Boolean(n.dataset.section)).map((n) => n.dataset.section);

        // Ticket drawer: repeat-first <0.50 notice + insert observation + NFC PATCH normalization
        const draft = {
          draft_id: "d-obs", draft_version: 1, version_hash: "e".repeat(64), context_version: 2,
          chat_id: "c-1", vehicle_id: "M333YK47", session_id: "S-0005", anomaly_type: "F08",
          conclusion: "Подозрение на F08.", urgency: "medium",
          urgency_rationale: {
            urgency: "medium", operational_meaning: "плановое ТО", base_fault_urgency: "medium",
            score_adjustment_note: "", explicit_dispatch_prohibition: false, prohibition_reference: null,
          },
          operations: ["Проверить форсунки"], operation_evidence: checks, spare_parts: [], references: [ref],
          can_submit: true, requires_ack: true, inspection_acknowledged: false, human_edited: false, evidence_gap: null,
        };
        const td = document.createElement("div");
        let patched = null;
        renderTicketDrawer(
          td,
          { ...st, state: SESSION_STATES.NEEDS_ACK, draft },
          { onPatchDraft: (p) => { patched = p; } },
        );
        const repeatBanner = td.find((n) => n.dataset.repeatFirst === "true");
        const insertObsBtn = td.find((n) => n.id === "btn-insert-obs-draft");
        insertObsBtn.dispatch("click");
        const concEl = td.find((n) => n.id === "draft-conclusion");
        concEl.value = concEl.value + " " + "е\\u0308мкость"; // NFD Cyrillic ё
        const confirmBtnAfterInsert = td.find((n) => n.id === "btn-confirm-ticket");
        const saveBtn = td.find((n) => n.tagName === "BUTTON" && n.textContent === "Сохранить изменения");
        saveBtn.dispatch("click");

        // Refusal card & Manual drawer Russian extraction mode + table caption
        const gapEl = renderRefusalGapCard({
          reason_code: "PHYSICALLY_IMPOSSIBLE",
          engine_model: "ЗМЗ-5234.10",
          checked_documents: ["G3-ZMZ5234-REP"],
          recommendation_text: "Проверьте соответствие записи карточке ТС.",
          off_product_defectoscopy_suggested: true,
        });
        const md = document.createElement("div");
        renderManualDrawer(md, {
          status: "loaded", documentId: "G1-YAMZ236M2-OP", pdfPage: 37, quote: "Проверить метки.",
          page: {
            document_id: "G1-YAMZ236M2-OP", manual_citation: "236-3902150-Б РЭ", engine_group: "G1",
            pdf_page: 37, text: "Текст страницы.", extraction_mode: "ocr",
            tables: [{ headers: ["Параметр"], rows: [["Значение"]] }],
          },
        }, {});
        const caption = md.find((n) => n.tagName === "CAPTION");

        // Optional memory slot (XSS-safe + hidden when null)
        const memSlot = document.createElement("section");
        renderOptionalMemorySlot(memSlot, null);
        const hiddenWhenNull = memSlot.hidden;
        renderOptionalMemorySlot(
          memSlot,
          { summary_ru: "Ранее: S-0001 норма", recent_events: ["<script>xss</script>"] },
        );
        const memScripts = memSlot.findAll((n) => n.tagName === "SCRIPT").length;

        console.log(JSON.stringify({
          stepCbCount: stepCbs.length,
          toggled,
          expectedCheckId: inspectionCheckId(checks[1]),
          hasNonClearance: Boolean(nonClearance),
          sentObs,
          sectionOrder,
          hasRepeatBanner: Boolean(repeatBanner),
          confirmDisabledAfterInsert: confirmBtnAfterInsert.disabled,
          patchedConclusion: patched?.conclusion || "",
          patchedIsNFC: patched?.conclusion === patched?.conclusion?.normalize("NFC"),
          gapText: gapEl.textContent,
          manualText: md.textContent,
          captionText: caption?.textContent || "",
          hiddenWhenNull,
          memHiddenWhenSet: memSlot.hidden,
          memScripts,
          chatFmtSample: formatObservationForChat({
            checks, checkedSteps: { [inspectionCheckId(checks[0])]: true }, outcome: "confirmed", note: "Течь",
          }),
        }));
        """
    )

    assert result["stepCbCount"] == 2
    assert result["toggled"] == {"i": result["expectedCheckId"], "v": True}
    assert result["hasNonClearance"] is True
    assert "Метки/нормы совпали" in result["sentObs"]
    assert "без снятия сигнала" in result["sentObs"]
    assert result["sectionOrder"] == [
        "observations",
        "warnings",
        "engineering_hypotheses",
        "manual_checks",
        "citations",
        "limitations",
    ]
    assert result["hasRepeatBanner"] is True
    assert result["confirmDisabledAfterInsert"] is True
    assert "ёмкость" in result["patchedConclusion"] and result["patchedIsNFC"] is True
    assert "ЗМЗ-5234.10 РК (G3-ZMZ5234-REP)" in result["gapText"]
    assert "вне продукта" in result["gapText"].lower()
    assert "Распознавание (OCR)" in result["manualText"]
    assert "ocr" not in result["manualText"].lower().replace("(ocr)", "")
    assert "Таблица, стр. 37" in result["captionText"]
    assert result["hiddenWhenNull"] is True
    assert result["memHiddenWhenSet"] is False
    assert result["memScripts"] == 0
    assert "Дефект подтверждён осмотром" in result["chatFmtSample"]
