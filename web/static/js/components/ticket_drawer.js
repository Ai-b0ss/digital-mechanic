import { SESSION_STATES as S, UNKNOWN_SUBMIT_TEXT, clearNode, dedupRefBtns, el, renderConditions, renderGapCard, renderUrgencyBanner } from "../state.js";

const toLines = (raw) => String(raw || "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
const fld = (id, label, input) => el("div", "field", el("label", { for: id }, label), input);

export function renderTicketDrawer(bodyEl, st, { onDraftFormInput = () => {}, onPatchDraft = () => {}, onConfirmDraft = () => {}, onAckChange = () => {}, onRequestDraft = () => {}, onOpenManual = () => {} } = {}) {
  clearNode(bodyEl);
  const { draft, draftForm, state: ss, sub, gap, ack, ticketErr, ticketBusy } = st;
  if (ticketErr) bodyEl.appendChild(el("div", { className: "banner banner-danger", role: "alert", dataset: { ticketError: ticketErr.code || "ERROR" } }, el("strong", null, "Ошибка: "), ticketErr.messageRu || "Не удалось выполнить операцию."));
  const isUnknown = sub?.status === "SUBMIT_UNKNOWN" || ss === S.SUBMIT_UNKNOWN, isSub = sub?.status === "SUBMITTED" || ss === S.SUBMITTED, isFail = sub?.status === "SUBMIT_FAILED" || ss === S.SUBMIT_FAILED;

  if (isUnknown) bodyEl.appendChild(el("div", { className: "banner banner-unknown", role: "alert", dataset: { submissionStatus: "SUBMIT_UNKNOWN" } }, UNKNOWN_SUBMIT_TEXT));
  else if (isSub) bodyEl.appendChild(el("div", { className: "banner banner-ok", role: "status", dataset: { submissionStatus: "SUBMITTED" } }, el("strong", null, `Заявка зарегистрирована в ТОиР: ${sub?.ticket_id || sub?.external_ticket_id || "создана"}`), el("p", null, "Повторная отправка отключена.")));
  else if (isFail) bodyEl.appendChild(el("div", { className: "banner banner-warn", role: "alert", dataset: { submissionStatus: "SUBMIT_FAILED" } }, "ТОиР отклонил отправку. Проверьте поля и повторите."));

  if (!draft) {
    if (gap || ss === S.INSUFFICIENT_EVIDENCE) bodyEl.appendChild(renderGapCard(gap, "Заявка не сформирована"));
    else if (ss === S.RECORDING_FAILURE) bodyEl.appendChild(el("div", "banner banner-warn", "Запись отбракована. Повторите запись."));
    else if (ss === S.NORMAL) bodyEl.appendChild(el("p", "muted", "Отклонений нет — заявка не требуется."));
    else {
      bodyEl.appendChild(el("p", "muted", "Черновик не подготовлен."));
      if (ss === S.DIAGNOSED_ANOMALY) bodyEl.appendChild(el("button", { type: "button", className: "btn btn-primary", disabled: ticketBusy, onClick: onRequestDraft }, "Подготовить черновик"));
    }
    return;
  }

  bodyEl.appendChild(renderUrgencyBanner(draft, onOpenManual));
  if (!draft.can_submit || draft.evidence_gap) bodyEl.appendChild(renderGapCard(draft.evidence_gap, "Отправка заявки заблокирована"));

  const locked = isSub || isUnknown || ss === S.SUBMITTING, dis = locked || ticketBusy;
  const form = draftForm?.versionHash === draft.version_hash ? draftForm : { versionHash: draft.version_hash, conclusion: draft.conclusion || "", urgency: draft.urgency || "medium", operationsText: (draft.operations || []).join("\n"), partsText: (draft.spare_parts || []).join("\n"), dirty: false };
  const meta = (k, v) => el("div", null, el("dt", null, k), el("dd", null, v));
  bodyEl.appendChild(el("dl", "meta-grid", meta("Машина", draft.vehicle_id), meta("Запись", draft.session_id), meta("Код", draft.anomaly_type), meta("Версия", `v${draft.draft_version}${draft.human_edited ? " (изм.)" : ""}`)));

  const ta = (id, rows, val) => { const x = el("textarea", { id, rows, disabled: dis }); x.value = val; return x; };
  const conclusionEl = ta("draft-conclusion", 3, form.conclusion), opsEl = ta("draft-operations", 4, form.operationsText), partsEl = ta("draft-parts", 2, form.partsText);
  const urgencyEl = el("select", { id: "draft-urgency", disabled: dis }, el("option", { value: "low" }, "Низкий — следующий осмотр"), el("option", { value: "medium" }, "Средний — ближайшее ТО"), el("option", { value: "high" }, "Высокий — до выпуска в рейс")); urgencyEl.value = form.urgency;

  const dirtyNote = el("p", { className: "muted", hidden: !form.dirty }, "Сохраните изменения перед отправкой.");
  const canConfirm = Boolean(draft.can_submit) && !draft.evidence_gap && !locked && !ticketBusy;
  const confirmBtn = el("button", { type: "button", id: "btn-confirm-ticket", className: "btn btn-primary", disabled: !canConfirm || form.dirty || (Boolean(draft.requires_ack) && !ack), onClick: () => onConfirmDraft({ draft_version: draft.draft_version, version_hash: draft.version_hash, inspection_acknowledged: Boolean(ack) }) }, isFail ? "Повторить отправку в ТОиР" : "Подтвердить и отправить заявку");

  const sync = () => { dirtyNote.hidden = false; confirmBtn.disabled = true; onDraftFormInput({ versionHash: draft.version_hash, conclusion: conclusionEl.value, urgency: urgencyEl.value, operationsText: opsEl.value, partsText: partsEl.value, dirty: true }); };
  [conclusionEl, urgencyEl, opsEl, partsEl].forEach((x) => { x.addEventListener("input", sync); x.addEventListener("change", sync); });

  bodyEl.appendChild(el("div", "diag-sec", fld("draft-conclusion", "Заключение", conclusionEl), fld("draft-urgency", "Срочность", urgencyEl), fld("draft-operations", "Операции (по одной на строку)", opsEl), fld("draft-parts", "Запчасти", partsEl), dirtyNote));
  if (draft.operation_evidence?.length) bodyEl.appendChild(el("div", "diag-sec", el("h3", null, "Основания операций"), el("ol", "step-list", draft.operation_evidence.map((it) => el("li", "step-item", el("p", "op-text", it.text), renderConditions(it.required_conditions))))));
  if (draft.references?.length) bodyEl.appendChild(el("div", "diag-sec", el("h3", null, "Источники в заявке"), el("div", "row", dedupRefBtns(draft.references, onOpenManual))));
  if (draft.requires_ack && !locked) {
    const cb = el("input", { type: "checkbox", id: "ticket-ack-checkbox", checked: Boolean(ack), disabled: ticketBusy, onChange: (e) => onAckChange(Boolean(e.target.checked)) });
    bodyEl.append(el("div", { className: "banner banner-warn", dataset: { requiresAck: "true" } }, "Предупреждение качества записи или уверенности: перед отправкой подтвердите осмотр."), el("label", { className: "ack-box", for: "ticket-ack-checkbox" }, cb, el("span", null, "Ознакомлен с предупреждением качества записи / уверенности и подтверждаю осмотр")));
  }
  const saveBtn = el("button", { type: "button", className: "btn btn-secondary", disabled: dis, onClick: () => onPatchDraft({ draft_version: draft.draft_version, version_hash: draft.version_hash, conclusion: conclusionEl.value.trim(), urgency: urgencyEl.value, operations: toLines(opsEl.value), spare_parts: toLines(partsEl.value), inspection_acknowledged: Boolean(ack) }) }, "Сохранить изменения");
  bodyEl.appendChild(el("div", "row actions", saveBtn, confirmBtn));
}
