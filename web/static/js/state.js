const NAMES = ["IDLE", "SELECTED", "FETCHING_DIAGNOSIS", "NORMAL", "RECORDING_FAILURE", "DIAGNOSED_ANOMALY", "DRAFT_READY", "NEEDS_ACK", "INSUFFICIENT_EVIDENCE", "SUBMITTING", "SUBMITTED", "SUBMIT_FAILED", "SUBMIT_UNKNOWN", "SERVICE_ERROR", "CANCELLED", "CLOSED"];
export const SESSION_STATES = Object.freeze(Object.fromEntries(NAMES.map((s) => [s, s])));
export const CANCELLABLE_STATES = new Set(["SELECTED", "FETCHING_DIAGNOSIS", "DIAGNOSED_ANOMALY", "DRAFT_READY", "NEEDS_ACK"]);
export const STATE_LABELS = Object.freeze({ IDLE: "Ожидание", SELECTED: "Выбрана запись", FETCHING_DIAGNOSIS: "Диагностика", NORMAL: "Норма", RECORDING_FAILURE: "Сбой записи", DIAGNOSED_ANOMALY: "Отклонение", DRAFT_READY: "Черновик готов", NEEDS_ACK: "Подтверждение", INSUFFICIENT_EVIDENCE: "Нет данных", SUBMITTING: "Отправка", SUBMITTED: "Отправлена", SUBMIT_FAILED: "Ошибка отправки", SUBMIT_UNKNOWN: "Статус неизвестен", SERVICE_ERROR: "Ошибка сервиса", CANCELLED: "Отменено", CLOSED: "Закрыто" });
export const URGENCY_LABELS = Object.freeze({ high: "Высокий", medium: "Средний", low: "Низкий" });
export const URGENCY_MEANINGS = Object.freeze({
  high: "машина ставится на дефектовку до выпуска в рейс",
  medium: "дефектовка планируется на ближайшее ТО, машина работает под наблюдением",
  low: "машина работает, узел проверяется на следующей проверке",
});
export const GAP_LABELS = Object.freeze({ NO_APPLICABLE_PROCEDURE: "Нет применимой процедуры по узлу", PHYSICALLY_IMPOSSIBLE: "Признак не соответствует конструкции двигателя", NOT_COVERED_IN_ENGINE_MANUAL: "Узел не описан в руководстве", INSUFFICIENT_CITATIONS: "Недостаточно ссылок на руководство" });
export const UNKNOWN_SUBMIT_TEXT = "Ответ от ТОиР не получен (статус неизвестен). Повторная отправка заблокирована во избежание дубля — проверьте заявку в ТОиР";

export function el(tag, props = null, ...kids) {
  const n = document.createElement(tag);
  if (typeof props === "string") n.className = props;
  else if (props) for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "className") n.className = String(v);
    else if (k === "textContent") n.textContent = String(v);
    else if (k === "dataset") Object.entries(v).forEach(([a, b]) => { if (b != null) n.dataset[a] = String(b); });
    else if (k.startsWith("on") && typeof v === "function") n.addEventListener(k.slice(2).toLowerCase(), v);
    else n.setAttribute(k, v === true ? "" : String(v));
  }
  for (const ch of kids.flat()) if (ch != null && ch !== false) n.appendChild(typeof ch === "string" || typeof ch === "number" ? document.createTextNode(String(ch)) : ch);
  return n;
}

export const clearNode = (n) => { while (n.firstChild) n.removeChild(n.firstChild); };
export const createCitationBtn = (r, onOpen) => el("button", { type: "button", className: "citation-pill", dataset: { documentId: r.document_id, pdfPage: r.pdf_page }, onClick: () => onOpen(r.document_id, r.pdf_page, r.verbatim_quote || null) }, `По руководству (стр. ${r.pdf_page}): ${r.manual}`);
export const dedupRefBtns = (refs, onOpen) => {
  const seen = new Set();
  return refs.filter((r) => { const k = `${r.document_id}:${r.pdf_page}`; return seen.has(k) ? false : Boolean(seen.add(k)); }).map((r) => createCitationBtn(r, onOpen));
};
export const renderConditions = (list) => (Array.isArray(list) && list.length ? el("div", "row", list.map((c) => el("span", "cond-tag", `Условие: ${c}`))) : null);

export function renderGapCard(gap, title = "Оформление заявки в ТОиР недоступно") {
  const docs = Array.isArray(gap?.checked_documents) && gap.checked_documents.length ? gap.checked_documents.join(", ") : "нет";
  return el("div", { className: "banner banner-gap", dataset: { evidenceGap: gap?.reason_code || "INSUFFICIENT_EVIDENCE" } },
    el("strong", null, title), el("p", null, (gap && GAP_LABELS[gap.reason_code]) || "Нет применимой процедуры в руководстве."),
    gap?.recommendation_text ? el("p", null, gap.recommendation_text) : null,
    gap?.engine_model ? el("p", "muted", `Двигатель: ${gap.engine_model}. Документы: ${docs}.`) : null
  );
}

export function renderUrgencyBanner(d, onOpen) {
  const r = d?.urgency_rationale || { urgency: d?.urgency, operational_meaning: URGENCY_MEANINGS[d?.urgency] || "", explicit_dispatch_prohibition: false, prohibition_reference: null };
  if (r.explicit_dispatch_prohibition && r.prohibition_reference) {
    return el("div", { className: "banner banner-danger", dataset: { dispatchProhibition: "true" } },
      el("strong", null, `Запрет эксплуатации по руководству (стр. ${r.prohibition_reference.pdf_page})`),
      el("p", null, r.operational_meaning || URGENCY_MEANINGS[d.urgency] || ""),
      el("div", "row", createCitationBtn(r.prohibition_reference, onOpen))
    );
  }
  return el("div", { className: "banner banner-info", dataset: { dispatchProhibition: "false" } },
    el("strong", null, `Рекомендация по дефектовке (${URGENCY_LABELS[d.urgency] || d.urgency})`),
    el("p", null, r.operational_meaning || URGENCY_MEANINGS[d.urgency] || ""),
    r.score_adjustment_note ? el("p", "muted", r.score_adjustment_note) : null
  );
}

export const selectNewestSession = (l) => (Array.isArray(l) && l.length ? l.at(-1) : null);
export const formatVehicleModel = (m) => (typeof m === "string" && m.trim() ? m.trim() : "Модель не указана");
export const formatVehicleOption = (v) => `${v.plate || v.vehicle_id} — ${formatVehicleModel(v.model)} (${v.engine_model})`;
export function formatSessionOption(s) {
  const dt = s.recorded_at ? ` (${String(s.recorded_at).slice(0, 16).replace("T", " ")})` : "";
  const st = { normal: "норма", anomaly: s.anomaly_type ? `отклонение ${s.anomaly_type}` : "отклонение", check_failed: "сбой записи" }[s.status];
  return `${s.session_id}${dt}${st ? ` — ${st}` : ""}`;
}
export const formatMetric = (v) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(2));
export const needsConfidenceWarning = (d, thr = 0.65) => Boolean(d && (d.signal_quality === "warning" || (d.status === "anomaly" && ((typeof d.confidence === "number" && d.confidence < thr) || (typeof d.anomaly_score === "number" && d.anomaly_score < 0.5)))));
export const extractDraft = (p) => (p && typeof p === "object" ? (p.active_draft || p.draft || p.prepared_draft || null) : null);

export function createStore(init = {}) {
  let cur = {
    health: null, caps: { history_enabled: false, b3_fleet_enabled: false, voice_enabled: false }, policy: { warning_threshold: 0.65, min_ticket_confidence: 0.0 },
    vehicles: [], sessions: [], faultTypes: [], chatId: null, chatToken: null, state: "IDLE", cv: 1, vehicleId: null, sessionId: null, diagnosis: null, messages: [],
    draft: null, draftForm: null, warnings: [], gap: null, sub: null, subs: [], ack: false, ticketErr: null, ticketBusy: false, busy: false, progress: "", alert: null, drawer: null,
    manual: { status: "idle", documentId: null, pdfPage: null, quote: null, page: null, error: null }, ...init,
  };
  const subs = new Set();
  return { getState: () => cur, setState(p) { cur = typeof p === "function" ? p(cur) : { ...cur, ...p }; subs.forEach((f) => f(cur)); return cur; }, subscribe(f) { subs.add(f); return () => subs.delete(f); } };
}
