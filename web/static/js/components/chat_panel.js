import { SESSION_STATES as S, UNKNOWN_SUBMIT_TEXT, clearNode, createCitationBtn, dedupRefBtns, el, formatMetric, needsConfidenceWarning, renderConditions, renderGapCard, renderUrgencyBanner } from "../state.js";

const ul = (items) => el("ul", "plain-list", items.map((t) => el("li", null, t)));
const sec = (id, title, badge, body, extra = "") => el("section", { className: `diag-sec ${extra}`.trim(), dataset: { section: id } }, el("div", "row-between", el("h3", null, title), badge), body);
const grounded = (items, onOpen) => el("ol", "step-list", items.map((it) =>
  el("li", "step-item", it.item_kind === "norm" ? el("span", "pill", "Норма") : null, el("p", "op-text", it.text), renderConditions(it.required_conditions), it.references?.length ? el("div", "row", it.references.map((r) => createCitationBtn(r, onOpen))) : null)
));

function conflictCard(c, onOpen) {
  const side = (src, claim) => el("div", "conflict-side", el("div", "conflict-doc", `${src.manual}, стр. ${src.pdf_page}`), el("p", "op-text", claim), el("div", "row", createCitationBtn(src, onOpen)));
  return el("div", { className: "conflict-card", dataset: { conflictKind: c.conflict_kind } },
    el("strong", null, `Расхождение в руководствах: ${c.topic}`),
    el("div", "conflict-grid", side(c.source_a, c.claim_a), side(c.source_b, c.claim_b)),
    el("div", "conflict-guidance", c.conservative_guidance),
    c.requires_specialist_clarification !== false ? el("p", "muted", "Уточните регламент у специалиста.") : null
  );
}

export function renderVerdictCard(box, st, { onOpenDraft = () => {}, onOpenManual = () => {} } = {}) {
  clearNode(box);
  const { diagnosis: d, state: ss, draft, gap, sub, policy } = st;
  if (!d && ss === S.IDLE) return box.append(el("span", "verdict-badge", "Ожидание проверки"), el("p", "muted", "Выберите машину и запись, затем нажмите «Проверить запись»."));

  let cls = "", badge = "Ожидание проверки", title = "Запись готова к диагностике";
  if (ss === S.RECORDING_FAILURE || d?.status === "check_failed" || d?.signal_quality === "bad") { cls = "badge-failure"; badge = "✕ Сбой записи"; title = d?.description || "Повторите запись двигателя"; }
  else if (ss === S.INSUFFICIENT_EVIDENCE || gap) { badge = "◌ Недостаточно данных"; title = d?.anomaly_title || "Нет применимой процедуры в руководстве"; }
  else if (d?.status === "normal" || ss === S.NORMAL) { cls = "badge-normal"; badge = "✓ Норма"; title = "Отклонений не выявлено — штатная эксплуатация"; }
  else if (d?.status === "anomaly") { cls = "badge-anomaly"; badge = `! Отклонение ${d.anomaly_type || ""}`.trim(); title = d.anomaly_title || d.description || "Выявлено отклонение"; }

  box.append(el("div", "row-between", el("span", `verdict-badge ${cls}`.trim(), badge), d?.signal_quality ? el("span", "pill", `Сигнал: ${d.signal_quality}`) : null), el("p", "verdict-title", title));
  if (d) {
    const cell = (k, v) => el("div", "metric-cell", el("span", "metric-label", k), el("span", "metric-value", v));
    box.appendChild(el("div", "metric-row", cell("Оценка", formatMetric(d.anomaly_score)), cell("Уверенность", formatMetric(d.confidence)), cell("Код", d.anomaly_type || "—")));
  }
  if (needsConfidenceWarning(d, policy.warning_threshold)) box.appendChild(el("div", { className: "banner banner-warn", dataset: { roleWarning: "confidence" } }, `Предупреждение: сигнал «${d.signal_quality}» или уверенность < ${policy.warning_threshold}. Требуется осмотр и подтверждение.`));
  if (draft?.urgency_rationale) box.appendChild(renderUrgencyBanner(draft, onOpenManual));
  if (sub?.status === "SUBMITTED" || ss === S.SUBMITTED) box.appendChild(el("div", "banner banner-ok", `Заявка отправлена в ТОиР: ${sub?.ticket_id || sub?.external_ticket_id || "создана"}`));
  else if (sub?.status === "SUBMIT_UNKNOWN" || ss === S.SUBMIT_UNKNOWN) box.appendChild(el("div", "banner banner-unknown", UNKNOWN_SUBMIT_TEXT));
  else if (draft?.can_submit) box.appendChild(el("button", { type: "button", className: "btn btn-primary", onClick: onOpenDraft }, draft.requires_ack ? "Проверить и подтвердить заявку" : "Открыть черновик заявки"));
}

export function renderChatTimeline(box, st, { onOpenManual = () => {}, onOpenDraft = () => {}, onRequestDraft = () => {} } = {}) {
  clearNode(box);
  if (!st.messages.length) return box.appendChild(el("div", "empty-chat", el("h3", null, "Рабочий диалог"), el("p", "muted", "Выберите запись слева и нажмите «Проверить запись» или введите вопрос.")));

  const confWarn = needsConfidenceWarning(st.diagnosis, st.policy.warning_threshold);
  for (const msg of st.messages) {
    if (msg.role === "user") { box.appendChild(el("article", "msg-item", el("div", "msg-user", msg.content))); continue; }
    const art = el("article", "msg-item msg-assistant", el("div", "msg-meta", el("strong", null, msg.role === "system" ? "Система" : "Ассистент"), msg.created_at ? el("span", null, String(msg.created_at).slice(11, 19)) : null));
    const s = msg.sections;
    if (s && typeof s === "object") {
      const obs = s.observations || [];
      if (obs.length || msg.content) art.appendChild(sec("observations", "Наблюдения", null, obs.length ? ul(obs) : el("p", "op-text", msg.content)));
      const warns = msg.warnings || [];
      if (warns.length || (confWarn && obs.length)) art.appendChild(el("div", { className: "banner banner-warn", dataset: { section: "warnings" } }, (warns.length ? warns : [`Предупреждение качества или уверенности (< ${st.policy.warning_threshold}).`]).map((w) => el("p", "op-text", w))));
      if (s.engineering_hypotheses?.length) art.appendChild(sec("engineering_hypotheses", "Инженерные гипотезы", el("span", "badge-hyp", "Инженерная гипотеза (не из руководства)"), ul(s.engineering_hypotheses), "sec-hyp"));
      const checks = (s.manual_checks || []).filter((i) => i && i.item_kind !== "repair_action");
      if (checks.length) art.appendChild(sec("manual_checks", "Проверки по руководству", el("span", "badge-man", "По руководству"), grounded(checks, onOpenManual)));
      if (s.manual_repair_actions?.length) art.appendChild(sec("manual_repair_actions", "Возможный ремонт", el("span", "badge-man", "По руководству"), grounded(s.manual_repair_actions, onOpenManual)));
      s.source_conflicts?.forEach((c) => art.appendChild(conflictCard(c, onOpenManual)));
      if (s.citations?.length) art.appendChild(sec("citations", "Источники", null, el("div", "row", dedupRefBtns(s.citations, onOpenManual))));
      if (s.limitations?.length) art.appendChild(sec("limitations", "Ограничения", null, ul(s.limitations)));
      if (s.evidence_gap) art.appendChild(renderGapCard(s.evidence_gap));
    } else art.appendChild(el("p", "op-text", msg.content || ""));
    box.appendChild(art);
  }
  if (st.state === S.DIAGNOSED_ANOMALY && !st.draft) box.appendChild(el("div", "row", el("button", { type: "button", className: "btn btn-secondary", onClick: onRequestDraft }, "Подготовить черновик")));
  else if (st.draft?.can_submit && st.state !== S.SUBMITTED && st.state !== S.SUBMIT_UNKNOWN) box.appendChild(el("div", "row", el("button", { type: "button", className: "btn btn-primary", onClick: onOpenDraft }, "Открыть черновик заявки")));
}
