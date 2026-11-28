import * as U from "../state.js?v=workspace-fixes-1";

const { el, btn, clearNode, SESSION_STATES: S } = U;

export const SIGNAL_QUALITY_LABELS = Object.freeze({
  good: "хороший",
  warning: "предупреждение",
  bad: "плохой",
});
export const EXTRACTION_MODE_LABELS = Object.freeze({
  native: "Текст PDF",
  ocr: "Распознавание (OCR)",
  hybrid: "PDF + OCR",
});
const DOC_NAMES = Object.freeze({
  "G1-YAMZ236M2-OP": "236-3902150-Б РЭ",
  "G1-YAMZ236M2-REP": "236.01.01 РК",
  "G2-YAMZ536-OP": "536.3902150 РЭ",
  "G2-YAMZ536-REP": "536.01.02 РК",
  "G3-ZMZ5234-REP": "ЗМЗ-5234.10 РК",
  "G4-ZMZ409-COMB": "ЗМЗ-40904/40905 РЭиР",
});
const GAP_REASON_RU = Object.freeze({
  NO_APPLICABLE_PROCEDURE: "Нет применимой процедуры в руководстве на этот двигатель.",
  PHYSICALLY_IMPOSSIBLE: "Код неисправности не соответствует конструкции данного двигателя — проверьте запись и карточку ТС.",
  NOT_COVERED_IN_ENGINE_MANUAL: "В руководстве на этот двигатель нет инструкции по данной неисправности.",
  INSUFFICIENT_CITATIONS: "Не найдено подтверждённых ссылок на страницы руководства.",
});
const OUTCOMES = [
  ["confirmed", "Дефект подтверждён осмотром"],
  ["marks_matched", "Метки/нормы совпали (сигнал не снят)"],
  ["needs_bench", "Нужна доп. проверка на стенде"],
];
const OUTCOME_TEXT = Object.fromEntries(OUTCOMES);
const fmtNum = (v, fb) => (Number.isFinite(Number(v)) ? Number(v).toFixed(2) : fb);
const setBtnLabel = (buttonEl, text) => {
  const lbl = buttonEl?.querySelector?.(".voice-button-label");
  if (lbl) lbl.textContent = text;
  else if (buttonEl) buttonEl.textContent = text;
};
const NON_BLOCKING_GAP_STATES = new Set([
  S.DIAGNOSED_ANOMALY,
  S.DRAFT_READY,
  S.NEEDS_ACK,
  S.SUBMITTING,
  S.SUBMITTED,
  S.SUBMIT_UNKNOWN,
  S.SUBMIT_FAILED,
]);

export function isBlockingEvidenceGap(state, gap) {
  return state === S.INSUFFICIENT_EVIDENCE || (Boolean(gap) && !NON_BLOCKING_GAP_STATES.has(state));
}

export const RISK_LABELS = Object.freeze({
  high: "высокий",
  moderate: "умеренный",
  low: "низкий",
});

export function resolveDiagnosticRisk(st) {
  const { diagnosis: d, state: ss, draft, gap, policy } = st || {};
  if (!d && ss === S.IDLE) return { diagState: "idle", riskKey: "" };
  if (ss === S.SERVICE_ERROR) return { diagState: "service_error", riskKey: "" };
  if (ss === S.RECORDING_FAILURE || d?.status === "check_failed" || d?.signal_quality === "bad") {
    return { diagState: "recording_failure", riskKey: "" };
  }
  if (isBlockingEvidenceGap(ss, gap)) return { diagState: "insufficient_evidence", riskKey: "" };
  if (d?.status === "normal" || ss === S.NORMAL) return { diagState: "normal", riskKey: "" };
  if (d?.status === "anomaly") {
    const urg = draft?.urgency || draft?.urgency_rationale?.urgency || "";
    const pol = normalizeConfidencePolicy(policy);
    const score = Number.isFinite(Number(d.anomaly_score)) ? Number(d.anomaly_score) : null;
    let riskKey = "moderate";
    if (urg === "high" || (score !== null && score >= pol.scoreEscalationThreshold)) riskKey = "high";
    else if (urg === "low" || (score !== null && score < 0.5)) riskKey = "low";
    return { diagState: riskKey, riskKey };
  }
  return { diagState: "idle", riskKey: "" };
}

export const VOICE_ERRORS = Object.freeze({
  "not-allowed": "Нет доступа к микрофону. Разрешите микрофон в браузере или введите текст.",
  "service-not-allowed": "Распознавание речи отключено в браузере. Введите текст.",
  "no-speech": "Речь не распознана. Повторите или введите текст.",
  "audio-capture": "Микрофон не найден. Подключите микрофон или введите текст.",
  network: "Сбой сети распознавания речи. Введите текст.",
  aborted: "Голосовой ввод отменён.",
});
export const VOICE_MESSAGES = Object.freeze({
  consent:
    "Голосовой ввод использует службу распознавания речи браузера (ru-RU) только для диктовки текста и безопасных команд. Подтверждение и отправка заявки голосом запрещены.",
  listening: "Запись голоса (ru-RU). Безопасные команды: «проверь запись», «открой черновик», «очисти», «стоп».",
  submitBlocked:
    "Подтверждение и отправка заявки голосом запрещены. Проверьте черновик и подтвердите отправку кнопкой вручную.",
  insecure: "Микрофон работает только по HTTPS (или на localhost). Используйте текстовый ввод.",
  policyBlocked: "Доступ к микрофону запрещён политикой браузера (Permissions-Policy). Используйте текстовый ввод.",
  startFailed: "Не удалось запустить голосовой ввод. Введите текст.",
  unknownError: "Сбой распознавания речи. Введите текст.",
  inputDisabled: "Ввод вопроса сейчас недоступен — сначала выберите запись или завершите операцию.",
  diagnoseBlocked: "Проверка записи сейчас недоступна.",
  draftBlocked: "Черновик заявки недоступен в текущем состоянии.",
});

const Q_PREFIX_RE = /^(?:как|можно\s+ли|почему|нужно\s+ли|когда|зачем|где)(?=\s|$)/;
const BLOCKED_SUBMIT_RE =
  /(?:^|\s)(?:подтверд(?:и|ить|ите|аю)|отправ(?:ь|ить|ьте)|зарегистриру(?:й|йте|ть)|оформ(?:и|ить)\s+и\s+отправ)(?=\s|$).*(?:^|\s)(?:заявк|тоир|отправк|черновик)|(?:^|\s)(?:заявк\S*|черновик\S*)\s+(?:в\s+тоир\s+)?(?:отправ|подтверд)/;

export const normalizeVoicePhrase = (s) =>
  String(s || "")
    .toLowerCase()
    .replaceAll("ё", "е")
    .replace(/[.,!?;:«»"()—-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();

export function isBlockedVoiceSubmitCommand(raw) {
  const n = normalizeVoicePhrase(raw);
  return Boolean(n && !Q_PREFIX_RE.test(n) && BLOCKED_SUBMIT_RE.test(n));
}

export function inspectVoiceCapability({ enabled = false, win = globalThis.window, doc = globalThis.document } = {}) {
  const speechApi = Boolean(win && typeof (win.SpeechRecognition || win.webkitSpeechRecognition) === "function");
  const secureContext = win?.isSecureContext !== false;
  const mediaDevicesSupported = typeof win?.navigator?.mediaDevices?.getUserMedia === "function";
  const permissionsApiSupported = typeof win?.navigator?.permissions?.query === "function";
  let permissionsPolicyAllowed = null;
  try {
    const p = doc?.permissionsPolicy || doc?.featurePolicy;
    if (typeof p?.allowsFeature === "function") permissionsPolicyAllowed = Boolean(p.allowsFeature("microphone"));
  } catch {}
  const reason = !enabled
    ? "disabled"
    : !secureContext
      ? "insecure_context"
      : permissionsPolicyAllowed === false
        ? "policy_blocked"
        : !speechApi
          ? "speech_api_unsupported"
          : "ready";
  return {
    enabled: Boolean(enabled),
    speechApi,
    secureContext,
    mediaDevicesSupported,
    permissionsApiSupported,
    permissionsPolicyAllowed,
    canDictate: reason === "ready",
    reason,
  };
}

export async function probeMicrophonePermission(win = globalThis.window) {
  try {
    const q = win?.navigator?.permissions?.query;
    if (typeof q !== "function") return "unknown";
    const st = await q.call(win.navigator.permissions, { name: "microphone" });
    return typeof st?.state === "string" ? st.state : "unknown";
  } catch {
    return "unknown";
  }
}

export function normalizeConfidencePolicy(raw) {
  const minConf = Number.isFinite(Number(raw?.min_ticket_confidence)) ? Number(raw.min_ticket_confidence) : 0;
  return {
    policyVersion: String(raw?.policy_version || "dm-policy-v1"),
    warningThreshold: Number.isFinite(Number(raw?.warning_threshold)) ? Number(raw.warning_threshold) : 0.65,
    repeatFirstThreshold: Number.isFinite(Number(raw?.repeat_first_threshold)) ? Number(raw.repeat_first_threshold) : 0.5,
    minTicketConfidence: minConf,
    minTicketEnabled: Boolean(raw?.min_ticket_confidence_enabled ?? minConf > 0),
    scoreEscalationThreshold: Number.isFinite(Number(raw?.score_escalation_threshold)) ? Number(raw.score_escalation_threshold) : 0.85,
    warningAckRequired: raw?.warning_acknowledgment_required !== false,
    badSignalHardBlock: raw?.bad_signal_hard_block !== false,
    confidenceAffectsUrgency: Boolean(raw?.confidence_affects_urgency ?? false),
  };
}

export function formatSignalQuality(q) {
  return SIGNAL_QUALITY_LABELS[q] || String(q || "—");
}

export function needsRepeatRecordingAdvice(d, repeatThreshold = 0.5) {
  return Boolean(d && d.status === "anomaly" && d.signal_quality !== "bad" && typeof d.confidence === "number" && d.confidence < repeatThreshold);
}

export function formatPolicyChipText(raw) {
  const p = normalizeConfidencePolicy(raw);
  const w = fmtNum(p.warningThreshold, "0.65");
  const r = fmtNum(p.repeatFirstThreshold, "0.50");
  const lowRule = p.minTicketEnabled
    ? `< ${fmtNum(p.minTicketConfidence, r)} — заявка блокируется`
    : `< ${r} — сначала повторить запись`;
  return `Политика: плохой сигнал — повтор записи; ${lowRule}; подтверждение при уверенности < ${w} или предупреждении записи`;
}

export function renderConfidencePolicyDetails(raw) {
  const p = normalizeConfidencePolicy(raw);
  const w = fmtNum(p.warningThreshold, "0.65");
  const r = fmtNum(p.repeatFirstThreshold, "0.50");
  const esc = fmtNum(p.scoreEscalationThreshold, "0.85");
  const minRule = p.minTicketEnabled
    ? `Уверенность < ${fmtNum(p.minTicketConfidence, r)}: действует порог отказа — черновик заявки заблокирован, повторите запись и осмотрите узел.`
    : `Уверенность < ${r}: рекомендуется сначала повторить запись; черновик допускается только после очного осмотра и явного подтверждения (порог жёсткого отказа не включён: 0.00).`;
  return el(
    "details",
    { className: "tech-details policy-details", dataset: { confidencePolicy: "full" } },
    el("summary", null, "Полная политика уверенности и срочности"),
    el(
      "ul",
      "plain-list",
      el("li", null, "Плохая запись (сбой записи / плохой сигнал): выводы о двигателе и заявка запрещены — только повторная запись."),
      el("li", null, minRule),
      el("li", null, `Уверенность < ${w} или сигнал «предупреждение»: предупреждение видно сразу; отправка заявки возможна только после осмотра и отметки флажка подтверждения.`),
      el("li", null, `Уверенность модели не меняет срочность заявки; срочность задаётся типом узла и может повыситься на 1 шаг при оценке отклонения >= ${esc}.`),
      el("li", null, "Красный запрет выпуска в рейс выводится только при прямой цитате запрета в руководстве на этот двигатель; иначе это рекомендация по дефектовке."),
    ),
  );
}

export function renderServiceStatusPills(box, health, healthErr) {
  if (!box) return;
  clearNode(box);
  if (healthErr) return box.appendChild(el("span", "pill danger", "Сервис: недоступен"));
  if (!health) return box.appendChild(el("span", "pill", "Проверка..."));
  box.append(
    el("span", `pill ${health.ml_ok ? "ok" : "danger"}`, health.ml_ok ? "ML: готов" : "ML: сбой"),
    el("span", `pill ${health.toir_ok ? "ok" : "danger"}`, health.toir_ok ? "ТОиР: готов" : "ТОиР: сбой"),
    health.index_version ? el("span", "pill", `Индекс: ${health.index_version}`) : el("span", "pill danger", "Индекс: отсутствует"),
  );
}

export function renderRefusalGapCard(g, heading = "Заявка недоступна") {
  const docs = Array.isArray(g?.checked_documents) && g.checked_documents.length
    ? g.checked_documents.map((id) => (DOC_NAMES[id] ? `${DOC_NAMES[id]} (${id})` : id)).join(", ")
    : "нет";
  const rec = String(g?.recommendation_text || "").trim();
  const addOff = g?.off_product_defectoscopy_suggested !== false && !rec.toLowerCase().includes("вне");
  return el(
    "div",
    { className: "banner banner-gap", dataset: { evidenceGap: g?.reason_code || S.INSUFFICIENT_EVIDENCE } },
    el("strong", null, heading),
    el("p", null, (g && GAP_REASON_RU[g.reason_code]) || "Нет применимой процедуры в руководстве."),
    rec ? el("p", null, rec) : null,
    addOff ? el("p", "muted", "Заявка в ТОиР не отправляется — оформите дефектовку вне продукта по порядку автопарка.") : null,
    g?.engine_model ? el("p", "muted", `Проверены руководства для ${g.engine_model}: ${docs}`) : null,
  );
}

export function buildVerdictView(st) {
  const { diagnosis: d, state: ss, gap, policy: rawPol } = st;
  const pol = normalizeConfidencePolicy(rawPol);
  if (!d && ss === S.IDLE) {
    return { idle: true, pol, diagState: "idle", riskKey: "" };
  }
  const { diagState, riskKey } = resolveDiagnosticRisk(st);
  let cls = "";
  let badge = "Ожидание проверки";
  let title = "Готово к диагностике";
  let act = "";
  if (ss === S.FETCHING_DIAGNOSIS || (st.busy && String(st.progress).startsWith("Диагностика"))) {
    badge = "Диагностика...";
    title = "Выполняется проверка записи";
  } else if (ss === S.SERVICE_ERROR) {
    cls = "badge-failure";
    badge = "✕ Ошибка сервиса";
    title = "Диагностика не завершена";
    act = "Повторите проверку или уточните состояние сервиса.";
  } else if (ss === S.CANCELLED) {
    badge = "⊘ Отменено";
    title = "Операция отменена";
    act = "Выберите запись для нового запуска проверки.";
  } else if (ss === S.RECORDING_FAILURE || d?.status === "check_failed" || d?.signal_quality === "bad") {
    cls = "badge-failure";
    badge = "✕ Сбой записи";
    title = d?.description || "Повторите запись";
    act = "Выводы о двигателе не делаются, заявка заблокирована. Повторите запись на холостом ходу.";
  } else if (isBlockingEvidenceGap(ss, gap)) {
    badge = "◌ Недостаточно данных";
    title = d?.anomaly_title || "Нет процедуры в руководстве";
    act = "Заявка не отправляется — оформите дефектовку вне системы по порядку автопарка.";
  } else if (d?.status === "normal" || ss === S.NORMAL) {
    cls = "badge-normal";
    badge = "✓ Норма";
    title = "Отклонений не выявлено";
    act = "Значимых акустических отклонений нет. Заявка не требуется; контроль по регламенту парка.";
  } else if (d?.status === "anomaly") {
    cls = "badge-anomaly";
    badge = `! Отклонение ${d.anomaly_type || ""}`.trim();
    title = d.anomaly_title || d.description || "Выявлено отклонение";
    act = needsRepeatRecordingAdvice(d, pol.repeatFirstThreshold)
      ? `Низкая уверенность (< ${pol.repeatFirstThreshold.toFixed(2)}): сначала повторите запись; при подтверждении осмотра возможна дефектовка.`
      : U.needsConfidenceWarning(d, pol.warningThreshold)
        ? "Есть предупреждение по сигналу или уверенности: выполните очный осмотр по шагам ниже."
        : "Предполагаемое отклонение по акустике — выполните пошаговые проверки по руководству и зафиксируйте осмотр.";
  }
  const sigCls = d?.signal_quality === "bad" ? "danger" : d?.signal_quality === "warning" ? "warn" : d?.signal_quality === "good" ? "ok" : "";
  const sigLabel = d?.signal_quality ? formatSignalQuality(d.signal_quality) : "";
  let warnMsg = "";
  if (U.needsConfidenceWarning(d, pol.warningThreshold)) {
    const rep = needsRepeatRecordingAdvice(d, pol.repeatFirstThreshold);
    const blk = pol.minTicketEnabled && typeof d.confidence === "number" && d.confidence < pol.minTicketConfidence;
    warnMsg = blk
      ? `Уверенность < ${pol.minTicketConfidence.toFixed(2)} (порог < ${pol.warningThreshold.toFixed(2)}): сначала повторите запись, создание заявки заблокировано политикой.`
      : rep
        ? `Низкая уверенность (< ${pol.repeatFirstThreshold.toFixed(2)}, порог предупреждения < ${pol.warningThreshold.toFixed(2)}): сначала повторите запись; отправка заявки только после очного осмотра и подтверждения.`
        : `Предупреждение: сигнал «${sigLabel}» или уверенность < ${pol.warningThreshold.toFixed(2)}. Требуется очный осмотр.`;
  }
  return { idle: false, cls, badge, title, act, sigCls, sigLabel, warnMsg, pol, diagState, riskKey };
}

export function renderVerdictTechDetails(d, { vehicle = null, sessionId = null, policy = null, cv = 1, signalLabel = "" } = {}) {
  if (!d) return null;
  const p = normalizeConfidencePolicy(policy);
  const row = (k, v) => el("div", null, el("dt", null, k), el("dd", null, v));
  const sigVal = signalLabel ? `${signalLabel} (${d.signal_quality})` : String(d.signal_quality || "—");
  return el(
    "details",
    { className: "tech-details", dataset: { technicalDetails: "verdict" } },
    el("summary", null, "Технические детали"),
    el(
      "dl",
      "meta-grid",
      row("Двигатель", vehicle ? `${vehicle.engine_model} (${vehicle.engine_group})` : "—"),
      row("Сессия", sessionId || d.session_id || "—"),
      row("Качество сигнала", sigVal),
      row("Версия ML", d.model_version || "—"),
      row("Пороги", `< ${fmtNum(p.repeatFirstThreshold, "0.50")} / < ${fmtNum(p.warningThreshold, "0.65")} / >= ${fmtNum(p.scoreEscalationThreshold, "0.85")}`),
      row("Контекст", `v${cv}`),
    ),
    d.description ? el("p", "muted", `Признаки ML: ${d.description}`) : null,
  );
}

export function renderManualMetaHeader(p, documentId) {
  const modeRu = p.extraction_mode ? EXTRACTION_MODE_LABELS[p.extraction_mode] || p.extraction_mode : null;
  const meta = el(
    "div",
    "diag-sec",
    el("div", "conflict-doc", p.manual_citation || p.manual || documentId),
    el(
      "div",
      "row",
      el("span", "pill", `Стр. ${p.pdf_page}`),
      p.engine_group ? el("span", "pill", `Группа ${p.engine_group}`) : null,
      modeRu ? el("span", "pill", modeRu) : null,
    ),
  );
  if (p.document_id || p.document_version || p.index_version) {
    meta.appendChild(
      el(
        "details",
        "tech-details",
        el("summary", null, "Технические реквизиты страницы"),
        el(
          "p",
          "muted",
          [
            p.document_id ? `Код: ${p.document_id}` : null,
            p.document_version ? `Версия: ${p.document_version}` : null,
            p.index_version ? `Индекс: ${p.index_version}` : null,
          ]
            .filter(Boolean)
            .join(" · "),
        ),
      ),
    );
  }
  return meta;
}

const normalizeCheckText = (value) => String(value ?? "").normalize("NFC").trim().replace(/\s+/g, " ");
export function inspectionCheckId(check) {
  // A grounded item has no ID on the wire. Include its action, conditions and
  // cited pages so a different instruction cannot inherit an earlier mark.
  const conditions = [...new Set((check.required_conditions || []).map(normalizeCheckText))].sort();
  const sources = [...new Set((check.references || []).map((ref) =>
    JSON.stringify([ref.document_id || ref.manual || "", ref.pdf_page]),
  ))].sort();
  return `check:${JSON.stringify([check.item_kind || "check", normalizeCheckText(check.text), conditions, sources])}`;
}

const completedChecks = (checks, marks) => checks.filter((check) => marks[inspectionCheckId(check)] === true);

export function formatObservationForChat({ checks = [], checkedSteps = {}, outcome = "", note = "" } = {}) {
  const done = completedChecks(checks, checkedSteps).map((c, idx) => `${idx + 1}) ${c.text}`);
  const parts = [];
  if (outcome && OUTCOME_TEXT[outcome]) parts.push(`Итог очного осмотра: ${OUTCOME_TEXT[outcome]}.`);
  if (done.length) parts.push(`Выполненные проверки: ${done.join("; ")}.`);
  const clean = String(note || "").normalize("NFC").trim();
  if (clean) parts.push(`Наблюдения механика: ${clean}`);
  if (outcome === "marks_matched") parts.push("Прошу уточнить дальнейшие проверки по руководству без снятия сигнала отклонения.");
  return parts.join(" ").trim();
}

const DRAFT_OUTCOME_TEXT = Object.freeze({
  confirmed: "Выполнен очный осмотр по руководству; признаки отклонения подтверждаются осмотром механика.",
  marks_matched: "Выполнен очный осмотр по руководству; метки и нормы совпали, сигнал отклонения сохраняется.",
  needs_bench: "Выполнен очный осмотр по руководству; требуется дополнительная проверка на стенде.",
});

export function formatObservationForDraft({ checks = [], checkedSteps = {}, outcome = "", note = "" } = {}) {
  const parts = [];
  if (outcome && DRAFT_OUTCOME_TEXT[outcome]) parts.push(DRAFT_OUTCOME_TEXT[outcome]);
  const doneCount = completedChecks(checks, checkedSteps).length;
  if (doneCount > 0 && !parts.length) parts.push("Выполнены первичные проверки по руководству.");
  const clean = String(note || "").normalize("NFC").trim();
  if (clean) parts.push(clean);
  return parts.join(" ").trim();
}

export function renderObservationCapture({
  checks = [],
  checkedSteps = {},
  obs = { outcome: "", note: "" },
  canSend = false,
  canOpenDraft = false,
  onOutcomeChange = () => {},
  onNoteChange = () => {},
  onSendObservation = () => {},
  onApplyToDraft = () => {},
} = {}) {
  const curOutcome = String(obs?.outcome || "");
  const curNote = String(obs?.note || "");
  const doneCount = completedChecks(checks, checkedSteps).length;
  const hasPayload = Boolean(curOutcome || curNote.trim() || doneCount > 0);
  const inputId = "mechanic-observation-input";
  const noteInput = el("input", {
    type: "text",
    id: inputId,
    className: "obs-input",
    placeholder: "Например: метки не совпали, следы течи...",
    disabled: !canSend && !canOpenDraft,
  });
  noteInput.value = curNote;
  noteInput.addEventListener("input", () => onNoteChange(noteInput.value));

  const chips = el(
    "div",
    { className: "row", role: "group", "aria-label": "Результат очного осмотра" },
    OUTCOMES.map(([code, label]) =>
      el(
        "button",
        {
          type: "button",
          className: `chip-btn ${curOutcome === code ? "chip-active" : ""}`.trim(),
          "aria-pressed": String(curOutcome === code),
          dataset: { obsOutcome: code },
          disabled: !canSend && !canOpenDraft,
          onClick: () => onOutcomeChange(curOutcome === code ? "" : code),
        },
        label,
      ),
    ),
  );

  const sendText = formatObservationForChat({ checks, checkedSteps, outcome: curOutcome, note: curNote });
  const draftText = formatObservationForDraft({ checks, checkedSteps, outcome: curOutcome, note: curNote });

  return el(
    "section",
    { className: "diag-sec obs-box", dataset: { sectionExtra: "mechanic-observations" }, "aria-label": "Фиксация осмотра механика" },
    el(
      "div",
      "row-between",
      el("h3", null, "Фиксация осмотра механика"),
      checks.length ? el("span", "pill", `Шагов: ${doneCount}/${checks.length}`) : null,
    ),
    chips,
    curOutcome === "marks_matched"
      ? el(
          "div",
          { className: "banner banner-warn", dataset: { nonClearanceNotice: "true" } },
          "Совпадение меток или норм не снимает отклонение ML и не даёт разрешения на выпуск — продолжите диагностику.",
        )
      : null,
    el("div", "field", el("label", { for: inputId }, "Заметка по осмотру"), noteInput),
    el(
      "div",
      "row actions",
      btn("btn-secondary", "Передать осмотр в диалог", () => sendText && onSendObservation(sendText), {
        id: "btn-send-observation",
        disabled: !canSend || !hasPayload,
      }),
      canOpenDraft
        ? btn("btn-secondary", "Вставить в черновик", () => draftText && onApplyToDraft(draftText), {
            id: "btn-observation-to-draft",
            disabled: !hasPayload,
          })
        : null,
    ),
  );
}

export function renderRepeatFirstNotice(diag, rawPol, locked) {
  const pol = normalizeConfidencePolicy(rawPol);
  if (locked || !needsRepeatRecordingAdvice(diag, pol.repeatFirstThreshold)) return null;
  return el(
    "div",
    { className: "banner banner-warn", dataset: { repeatFirst: "true" } },
    `Уверенность модели < ${pol.repeatFirstThreshold.toFixed(2)}: рекомендуется сначала повторить запись; подтверждайте заявку только после очного осмотра.`,
  );
}

export function renderOptionalMemorySlot(slot, memory) {
  if (!slot) return;
  clearNode(slot);
  if (!memory || typeof memory !== "object") {
    slot.hidden = true;
    return;
  }
  const summary = String(memory.summary_ru || memory.summary || "").trim();
  const rawEvents = Array.isArray(memory.recent_events) ? memory.recent_events : [];
  const compNotes = Array.isArray(memory.comparison_notes) ? memory.comparison_notes : [];
  const items = rawEvents.length ? rawEvents : compNotes;
  const tickets = Array.isArray(memory.submitted_tickets) ? memory.submitted_tickets : [];
  const ticketSummary =
    !summary && !items.length && tickets.length
      ? `Ранее отправленные заявки ТОиР: ${tickets.map((t) => t?.external_ticket_id || t?.submission_id || "").filter(Boolean).slice(-3).join(", ")}`
      : "";
  const finalSummary = summary || ticketSummary;
  if (!finalSummary && !items.length) {
    slot.hidden = true;
    return;
  }
  slot.hidden = false;
  slot.append(
    ...[
      el("h2", null, "Память по ТС"),
      finalSummary ? el("p", "op-text", finalSummary) : null,
      items.length ? el("ul", "plain-list", items.slice(0, 5).map((x) => el("li", null, String(x)))) : null,
    ].filter(Boolean),
  );
}

export const obsStoreKey = (c, v, s, cv) => (c && v && s ? `dm_obs:${c}:${v}:${s}:${cv}` : "");
export function loadScopedObservation(ss, c, v, s, cv) {
  try {
    const k = obsStoreKey(c, v, s, cv);
    const raw = k && ss.getItem(k);
    if (raw) {
      const j = JSON.parse(raw);
      // Legacy numerical keys cannot be mapped to checks without their original list.
      const marks=Object.entries(j?.checkedSteps || {}).filter(([id, checked])=>id.startsWith("check:")&&checked===true);
      return { checkedSteps: Object.fromEntries(marks), obs: j?.obs || { outcome: "", note: "" } };
    }
  } catch {}
  return { checkedSteps: {}, obs: { outcome: "", note: "" } };
}
export function saveScopedObservation(ss, st) {
  try {
    const k = obsStoreKey(st.chatId, st.vehicleId, st.sessionId, st.cv);
    if (k) ss.setItem(k, JSON.stringify({ checkedSteps: st.checkedSteps, obs: st.obs }));
  } catch {}
}
export function mergeObservationDraftForm(d, fc, obsText) {
  const base = (fc?.versionHash === d.version_hash ? fc.conclusion : d.conclusion) || "";
  const conclusion = base.includes(obsText) ? base : base.trim() ? `${base.trim()} ${obsText}` : obsText;
  return {
    versionHash: d.version_hash,
    conclusion,
    urgency: fc?.urgency || d.urgency || "medium",
    operationsText: fc?.operationsText ?? (d.operations || []).join("\n"),
    partsText: fc?.partsText ?? (d.spare_parts || []).join("\n"),
    dirty: true,
  };
}

export function renderVerdictCardImpl(box, st, { onOpenDraft = () => {}, onOpenManual = () => {} } = {}) {
  if (!box) return;
  clearNode(box);
  const { diagnosis: d, state: ss, draft, draftStale, sub, vehicles, vehicleId, sessionId, cv } = st;
  const v = buildVerdictView(st);
  if (box.dataset) {
    box.dataset.diagState = v.diagState || "idle";
    if (v.riskKey) box.dataset.risk = v.riskKey;
    else delete box.dataset.risk;
  }
  if (v.idle) {
    return box.append(
      el("span", "verdict-badge", "Ожидание проверки"),
      el("p", "muted", "Выберите запись и нажмите «Проверить запись»."),
    );
  }
  const veh = vehicles?.find?.((x) => x.vehicle_id === vehicleId) || null;
  const metaPills = [
    v.riskKey ? el("span", { className: "verdict-risk", dataset: { risk: v.riskKey } }, `Риск: ${RISK_LABELS[v.riskKey]}`) : null,
    v.sigLabel ? el("span", `pill ${v.sigCls}`.trim(), `Сигнал: ${v.sigLabel}`) : null,
  ].filter(Boolean);
  box.append(
    ...[
      el(
        "div",
        "row-between",
        el("span", `verdict-badge ${v.cls}`.trim(), v.badge),
        metaPills.length ? el("div", "row", metaPills) : null,
      ),
      el("p", "verdict-title", v.title),
      v.act ? el("p", "verdict-action", v.act) : null,
    ].filter(Boolean),
  );
  if (d) {
    const c = (k, v0) => el("div", "metric-cell", el("span", "metric-label", k), el("span", "metric-value", v0));
    box.appendChild(
      el("div", "metric-row", c("Оценка", U.formatMetric(d.anomaly_score)), c("Уверенность", U.formatMetric(d.confidence)), c("Код", d.anomaly_type || "—")),
    );
  }
  if (v.warnMsg) box.appendChild(el("div", { className: "banner banner-warn", dataset: { roleWarning: "confidence" } }, v.warnMsg));
  if (d) box.appendChild(renderVerdictTechDetails(d, { vehicle: veh, sessionId, policy: v.pol, cv, signalLabel: v.sigLabel }));
  if (draft?.urgency_rationale) box.appendChild(U.renderUrgencyBanner(draft, onOpenManual));
  if (draftStale && !draft) {
    box.appendChild(el("div", { className: "banner banner-warn", dataset: { draftStale: "true" } }, "Предыдущий черновик устарел — подготовьте новый."));
  }
  if (ss === S.SUBMITTING) box.appendChild(el("div", "banner banner-info", "Отправка заявки в ТОиР..."));
  else if (sub?.status === "SUBMITTED" || ss === S.SUBMITTED) {
    box.appendChild(el("div", "banner banner-ok", `Заявка отправлена в ТОиР: ${sub?.ticket_id || sub?.external_ticket_id || "создана"}`));
  } else if (sub?.status === "SUBMIT_UNKNOWN" || ss === S.SUBMIT_UNKNOWN) {
    box.appendChild(el("div", "banner banner-unknown", U.UNKNOWN_SUBMIT_TEXT));
  } else if (sub?.status === "SUBMIT_FAILED" || ss === S.SUBMIT_FAILED) {
    box.appendChild(el("div", "banner banner-warn", "ТОиР отклонил отправку — откройте черновик и повторите."));
  }
  if (draft?.can_submit && ss !== S.SUBMITTED && ss !== S.SUBMIT_UNKNOWN && ss !== S.SUBMITTING) {
    box.appendChild(btn("btn-primary", draft.requires_ack ? "Проверить и подтвердить заявку" : "Открыть черновик заявки", onOpenDraft));
  }
}

export function renderTicketHeaderBanners(body, st, onRequestDraft) {
  const { draft: d, draftStale, state: ss, sub, gap, ticketErr: err, ticketBusy: busy } = st;
  if (err) {
    body.appendChild(
      el("div", { className: "banner banner-danger", role: "alert", dataset: { ticketError: err.code || "ERROR" } }, el("strong", null, "Ошибка: "), err.messageRu || "Сбой операции."),
    );
  }
  const isUnk = sub?.status === "SUBMIT_UNKNOWN" || ss === S.SUBMIT_UNKNOWN;
  const isSub = sub?.status === "SUBMITTED" || ss === S.SUBMITTED;
  const isFail = sub?.status === "SUBMIT_FAILED" || ss === S.SUBMIT_FAILED;
  if (isUnk) {
    body.appendChild(el("div", { className: "banner banner-unknown", role: "alert", dataset: { submissionStatus: "SUBMIT_UNKNOWN" } }, U.UNKNOWN_SUBMIT_TEXT));
  } else if (isSub) {
    body.appendChild(
      el("div", { className: "banner banner-ok", role: "status", dataset: { submissionStatus: "SUBMITTED" } }, el("strong", null, `Заявка зарегистрирована в ТОиР: ${sub?.ticket_id || sub?.external_ticket_id || "создана"}`), el("p", null, "Повторная отправка отключена.")),
    );
  } else if (isFail) {
    body.appendChild(el("div", { className: "banner banner-warn", role: "alert", dataset: { submissionStatus: "SUBMIT_FAILED" } }, "ТОиР отклонил отправку. Проверьте поля и повторите."));
  }
  if (!d) {
    if (ss === S.INSUFFICIENT_EVIDENCE || (gap && ss !== S.DIAGNOSED_ANOMALY)) {
      body.appendChild(renderRefusalGapCard(gap, "Заявка не сформирована"));
    } else if (ss === S.RECORDING_FAILURE) {
      body.appendChild(el("div", "banner banner-warn", "Запись отбракована. Повторите запись."));
    } else if (ss === S.NORMAL) {
      body.appendChild(el("p", "muted", "Отклонений нет — заявка не требуется."));
    } else {
      if (gap) body.appendChild(renderRefusalGapCard(gap, "Ограничение последнего ответа"));
      if (draftStale) body.appendChild(el("div", "banner banner-warn", "Черновик устарел после обновления базы."));
      body.appendChild(el("p", "muted", "Черновик не подготовлен."));
      if (ss === S.DIAGNOSED_ANOMALY) body.appendChild(btn("btn-primary", "Подготовить черновик", onRequestDraft, { disabled: busy }));
    }
    return { done: true, isUnk, isSub, isFail };
  }
  return { done: false, isUnk, isSub, isFail };
}

export function createUnsupportedVoiceHandle({ enabled, cap, buttonEl, notify, sh, em }) {
  const exp = Boolean(enabled) && (cap.reason === "insecure_context" || cap.reason === "policy_blocked");
  const rMsg = cap.reason === "insecure_context" ? VOICE_MESSAGES.insecure : VOICE_MESSAGES.policyBlocked;
  if (buttonEl) {
    buttonEl.hidden = !exp;
    if (exp) {
      setBtnLabel(buttonEl, "Голос");
      buttonEl.setAttribute("aria-pressed", "false");
      if (buttonEl.dataset) buttonEl.dataset.voiceState = "unavailable";
    }
  }
  sh([]);
  em("unsupported", { enabled: Boolean(enabled), reason: cap.reason, capability: cap });
  const trigger = () => {
    if (exp) notify(rMsg);
    em("unsupported", { enabled: Boolean(enabled), reason: cap.reason, capability: cap });
  };
  if (exp) buttonEl?.addEventListener("click", trigger);
  return {
    isAvailable: false,
    capability: cap,
    isListening: () => false,
    trigger,
    acceptPrivacy() {},
    cancel() {
      sh([]);
    },
    notify,
    destroy() {
      if (exp) buttonEl?.removeEventListener("click", trigger);
    },
  };
}

export function buildVoiceCallbacks({ get, getAc, getVoice, inputEl, diagnose, openTicket, cancelTurn, onInput = () => {} }) {
  return {
    onTranscript(t) {
      if (inputEl.disabled) return getVoice()?.notify(VOICE_MESSAGES.inputDisabled);
      inputEl.value = inputEl.value ? `${inputEl.value.trim()} ${t}` : t;
      onInput();
      inputEl.focus();
    },
    onCommand(c) {
      const map = {
        diagnose: () => (U.canDiagnose(get()) ? diagnose() : getVoice()?.notify(VOICE_MESSAGES.diagnoseBlocked)),
        open_draft: () => (U.canOpenDraft(get()) ? openTicket() : getVoice()?.notify(VOICE_MESSAGES.draftBlocked)),
        cancel: () => (U.canCancelTurn(get(), getAc() !== null) ? cancelTurn() : getVoice()?.cancel?.()),
        clear: () => {
          if (!inputEl.disabled) {
            inputEl.value = "";
            onInput();
            inputEl.focus();
          }
        },
      };
      map[c]?.();
    },
  };
}
