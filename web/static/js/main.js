import { ApiError, createApiClient } from "./api.js";
import { renderChatTimeline, renderVerdictCard } from "./components/chat_panel.js";
import { renderManualDrawer } from "./components/manual_drawer.js";
import { renderTicketDrawer } from "./components/ticket_drawer.js";
import { createVoiceController } from "./components/voice_input.js";
import { CANCELLABLE_STATES, SESSION_STATES as S, STATE_LABELS, clearNode, createStore, el, extractDraft, formatSessionOption, formatVehicleModel, formatVehicleOption, selectNewestSession } from "./state.js";

const $ = (id) => document.getElementById(id), txt = (id, t) => { $(id).textContent = t; };
const errMsg = (e, fb) => (e instanceof ApiError ? e.messageRu : fb);

function initApp() {
  const api = createApiClient(), store = createStore(), get = store.getState, set = store.setState, ss = sessionStorage;
  let ac = null, lastFocus = null, voice = null, formCache = null;

  const setAlert = (messageRu, tone = "danger") => set({ alert: messageRu ? { messageRu, tone } : null });
  const openDrawer = (name) => { lastFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null; set({ drawer: name }); $(`${name}-drawer`)?.focus(); };
  const closeDrawers = () => { if (!get().drawer) return; set({ drawer: null }); lastFocus?.focus?.(); lastFocus = null; };
  const setOpt = (sel, msg) => { clearNode(sel); sel.appendChild(el("option", { value: "" }, msg)); };

  function render(st) {
    const sb = $("service-status"); clearNode(sb);
    if (!st.health) sb.appendChild(el("span", "pill", "Проверка..."));
    else sb.append(el("span", `pill ${st.health.ml_ok ? "ok" : "danger"}`, st.health.ml_ok ? "ML: готов" : "ML: сбой"), el("span", `pill ${st.health.toir_ok ? "ok" : "danger"}`, st.health.toir_ok ? "ТОиР: готов" : "ТОиР: сбой"), ...(st.health.index_version ? [el("span", "pill", `Индекс: ${st.health.index_version}`)] : []));
    txt("policy-chip", `Политика команды: подтверждение при уверенности < ${st.policy?.warning_threshold ?? 0.65} или предупреждении записи`);
    const v = st.vehicles.find((x) => x.vehicle_id === st.vehicleId);
    txt("meta-model", v ? formatVehicleModel(v.model) : "—"); txt("meta-engine", v ? v.engine_model : "—");
    txt("meta-group", v ? v.engine_group : "—"); txt("meta-sessions", v ? String(v.session_count ?? st.sessions.length) : "0");
    txt("fsm-state-badge", STATE_LABELS[st.state] || st.state);

    const sub = st.state === S.SUBMITTING, busy = st.busy || sub;
    $("vehicle-select").disabled = busy || !st.vehicles.length;
    $("session-select").disabled = busy || !st.sessions.length;
    $("btn-diagnose").disabled = busy || !st.vehicleId || !st.sessionId;
    $("btn-open-draft").disabled = sub || (!st.draft && !st.gap && ![S.DIAGNOSED_ANOMALY, S.SUBMITTED, S.SUBMIT_UNKNOWN].includes(st.state));
    $("btn-send").disabled = $("chat-input").disabled = busy || !st.chatId;

    const canCancel = st.busy && !sub && (CANCELLABLE_STATES.has(st.state) || ac !== null);
    $("turn-progress").hidden = !st.busy; txt("turn-progress-text", st.progress || "Запрос...");
    $("btn-cancel-turn").disabled = !canCancel; $("btn-cancel-rail").hidden = !canCancel;

    const a = $("global-alert"); a.hidden = !st.alert;
    if (st.alert) { a.className = `alert-bar ${st.alert.tone === "warn" ? "alert-warn" : st.alert.tone === "info" ? "alert-info" : ""}`.trim(); txt("global-alert-text", st.alert.messageRu); }

    const openTicket = () => openDrawer("ticket");
    renderVerdictCard($("verdict-card"), st, { onOpenDraft: openTicket, onOpenManual });
    renderChatTimeline($("chat-timeline"), st, { onOpenManual, onOpenDraft: openTicket, onRequestDraft: createDraft });

    $("drawer-backdrop").hidden = !st.drawer; $("ticket-drawer").hidden = st.drawer !== "ticket"; $("manual-drawer").hidden = st.drawer !== "manual";
    if (st.drawer === "ticket") renderTicketDrawer($("ticket-drawer-body"), { ...st, draftForm: formCache }, { onDraftFormInput: (f) => { formCache = f; }, onPatchDraft: patchDraft, onConfirmDraft: confirmDraft, onAckChange: (ack) => set({ ack, ticketErr: null }), onRequestDraft: createDraft, onOpenManual });
    else if (st.drawer === "manual") renderManualDrawer($("manual-drawer-body"), st.manual, { onRetry: onOpenManual });
  }
  store.subscribe(render);

  function applyTurn(data) {
    const p = get(), d = extractDraft(data), msgs = Array.isArray(data?.messages) ? [...data.messages] : [...p.messages];
    if (!Array.isArray(data?.messages) && data?.message) msgs.push({ ...data.message, ...(data.warnings?.length && !data.message.warnings ? { warnings: data.warnings } : {}) });
    const nd = d !== null ? d : (data?.active_draft === null ? null : p.draft), same = p.draft?.version_hash && nd?.version_hash === p.draft.version_hash;
    if (!same) formCache = null;
    set({
      state: data?.state || data?.session?.state || p.state, cv: data?.context_version ?? data?.session?.context_version ?? p.cv,
      diagnosis: data?.diagnosis !== undefined ? data.diagnosis : p.diagnosis, messages: msgs, draft: nd,
      ack: nd ? (same ? p.ack : Boolean(nd.inspection_acknowledged)) : false, warnings: data?.warnings || p.warnings,
      gap: data?.evidence_gap ?? data?.message?.sections?.evidence_gap ?? nd?.evidence_gap ?? null,
      sub: data?.submissions?.length ? data.submissions.at(-1) : (data?.submission || p.sub), subs: data?.submissions || p.subs, ticketErr: null,
    });
    const tl = $("chat-timeline"), lm = [...tl.querySelectorAll(".msg-assistant")].at(-1);
    tl.scrollTop = lm ? Math.max(0, lm.offsetTop - tl.offsetTop) : tl.scrollHeight;
  }

  const refresh = async () => { if (get().chatId) try { applyTurn(await api.getChat(get().chatId)); } catch (e) { if (e instanceof ApiError) setAlert(e.messageRu); } };

  async function ensureChat() {
    const sid = ss.getItem("dm_chat_id"), tok = ss.getItem("dm_chat_token");
    if (sid && tok) {
      api.setToken(tok);
      try { const snap = await api.getChat(sid); set({ chatId: sid, chatToken: tok }); applyTurn(snap); return snap; }
      catch { ss.clear(); api.setToken(null); }
    }
    const c = await api.createChat();
    ss.setItem("dm_chat_id", c.chat_id); ss.setItem("dm_chat_token", c.chat_token);
    set({ chatId: c.chat_id, chatToken: c.chat_token, state: c.state || S.IDLE, cv: c.context_version ?? 1 });
    return c;
  }

  async function bindSelection(vehicleId, sessionId) {
    const { chatId, cv } = get();
    if (!chatId || !vehicleId || !sessionId) return;
    setAlert(null); formCache = null;
    try {
      const d = await api.selectContext(chatId, vehicleId, sessionId);
      set({ vehicleId, sessionId, state: d?.state || S.SELECTED, cv: d?.context_version ?? cv + 1, diagnosis: null, draft: null, ack: false, gap: null, warnings: [], sub: null, ticketErr: null });
    } catch (e) { setAlert(errMsg(e, "Ошибка выбора записи.")); }
  }

  async function loadSessions(vehicleId, pref = null, skipBind = false) {
    const sel = $("session-select"); setOpt(sel, "Загрузка..."); set({ vehicleId, sessionId: null, sessions: [] });
    try {
      const list = await api.listSessions(vehicleId); clearNode(sel);
      if (!list.length) { setOpt(sel, "Нет записей"); return set({ sessions: [], sessionId: null }); }
      list.forEach((s) => sel.appendChild(el("option", { value: s.session_id }, formatSessionOption(s))));
      const ch = (pref && list.find((s) => s.session_id === pref)) || selectNewestSession(list);
      sel.value = ch.session_id; set({ sessions: list, sessionId: ch.session_id });
      if (!skipBind) await bindSelection(vehicleId, ch.session_id);
    } catch (e) { setOpt(sel, "Ошибка"); setAlert(errMsg(e, "Ошибка загрузки записей.")); }
  }

  async function runTurn(progress, fn, cancelMsg) {
    const { chatId, busy } = get();
    if (!chatId || busy) return null;
    setAlert(null); ac = new AbortController(); set({ busy: true, progress });
    try { const res = await fn(chatId, ac.signal); applyTurn(res); return res; }
    catch (e) { const ab = e?.name === "AbortError"; setAlert(ab ? cancelMsg : errMsg(e, "Ошибка запроса."), ab ? "info" : "danger"); return null; }
    finally { ac = null; set({ busy: false, progress: "" }); }
  }

  const diagnose = () => runTurn("Диагностика...", (c, signal) => api.diagnose(c, { signal }), "Диагностика отменена.");
  async function sendMsg(raw) {
    const content = String(raw || "").trim();
    if (!content || get().busy || !get().chatId) return;
    $("chat-input").value = "";
    set((p) => ({ ...p, messages: [...p.messages, { message_id: Date.now(), role: "user", content, created_at: new Date().toISOString() }] }));
    await runTurn("Поиск в руководствах...", (c, signal) => api.sendMessage(c, content, { signal }), "Запрос отменён.");
  }

  async function cancelTurn() {
    const { chatId, state } = get();
    if (state === S.SUBMITTING) return setAlert("Отмена невозможна при отправке заявки.", "warn");
    ac?.abort(); ac = null; set({ busy: false, progress: "" });
    if (chatId) try { set({ state: (await api.cancelTurn(chatId))?.state || S.CANCELLED }); } catch (e) { if (e instanceof ApiError) setAlert(e.messageRu, "warn"); }
  }

  async function createDraft() {
    set({ ticketBusy: true });
    const res = await runTurn("Подготовка черновика...", (c, signal) => api.createTicketDraft(c, { signal }), "Подготовка отменена.");
    set({ ticketBusy: false }); if (res) openDrawer("ticket");
  }

  async function patchDraft(body) {
    const { chatId, draft } = get();
    if (!chatId || !draft) return;
    set({ ticketBusy: true, ticketErr: null });
    try {
      const data = await api.patchTicketDraft(chatId, draft.draft_id, body), upd = extractDraft(data) || (data?.draft_id ? data : draft);
      formCache = null; set({ draft: upd, state: data?.state || get().state, ack: Boolean(upd.inspection_acknowledged), ticketBusy: false });
    } catch (err) {
      const e = err instanceof ApiError ? err : new ApiError({ messageRu: "Ошибка сохранения." });
      set({ ticketBusy: false, ticketErr: e }); if (e.code === "DRAFT_VERSION_CONFLICT") await refresh();
    }
  }

  async function confirmDraft(body) {
    const { chatId, draft } = get();
    if (!chatId || !draft) return;
    const done = (p) => set({ ticketBusy: false, ...p });
    set({ ticketBusy: true, ticketErr: null, state: S.SUBMITTING });
    try {
      const { data } = await api.confirmTicketDraft(chatId, draft.draft_id, body), tid = data?.ticket_id || data?.external_ticket_id || "";
      done({ state: S.SUBMITTED, sub: { status: "SUBMITTED", ticket_id: tid, external_ticket_id: tid } });
    } catch (err) {
      const e = err instanceof ApiError ? err : new ApiError({ messageRu: "Ошибка отправки." });
      if (e.status === 504 || e.code === "TOIR_OUTCOME_UNKNOWN" || e.code === "SUBMISSION_OUTCOME_UNKNOWN") done({ state: S.SUBMIT_UNKNOWN, sub: { status: "SUBMIT_UNKNOWN", error_code: e.code } });
      else if (e.status === 502 || e.code === "TOIR_REJECTED") done({ state: S.SUBMIT_FAILED, sub: { status: "SUBMIT_FAILED", error_code: e.code }, ticketErr: e });
      else if (e.status === 409 && e.code === "WARNING_ACK_REQUIRED") { done({ state: S.NEEDS_ACK, ack: false, ticketErr: e }); openDrawer("ticket"); $("ticket-ack-checkbox")?.focus(); }
      else if (e.status === 409 && e.code === "DRAFT_VERSION_CONFLICT") { done({ state: S.DRAFT_READY, ticketErr: e }); await refresh(); }
      else if (e.status === 409 && e.code === "DUPLICATE_SUBMISSION") done({ state: S.SUBMITTED, sub: { status: "SUBMITTED", ticket_id: e.details?.ticket_id || "" }, ticketErr: e });
      else done({ state: e.status === 422 && e.code === "INSUFFICIENT_EVIDENCE" ? S.INSUFFICIENT_EVIDENCE : (draft.requires_ack ? S.NEEDS_ACK : S.DRAFT_READY), ticketErr: e });
    }
  }

  async function onOpenManual(documentId, pdfPage, quote = null) {
    const m = (status, extra) => set({ manual: { status, documentId, pdfPage, quote, page: null, error: null, ...extra } });
    m("loading"); openDrawer("manual");
    try { m("loaded", { page: await api.getManualPage(documentId, pdfPage) }); }
    catch (e) { m("error", { error: e instanceof ApiError ? e : new ApiError({ messageRu: "Не удалось загрузить страницу." }) }); }
  }

  async function loadOptionalViews(caps) {
    if (!caps?.b3_fleet_enabled) return;
    try {
      const [fleet, trend] = await Promise.all([import("./components/fleet_dashboard.js"), import("./components/trend_chart.js")]);
      const slot = $("optional-fleet-slot"); slot.hidden = false;
      fleet?.mountFleetDashboard?.(slot, { api, trendChart: trend, onSelectVehicle: (vid) => { $("vehicle-select").value = vid; loadSessions(vid); } });
    } catch { $("optional-fleet-slot").hidden = true; }
  }

  const on = (id, ev, f) => $(id).addEventListener(ev, f);
  [["btn-diagnose", diagnose], ["btn-open-draft", () => openDrawer("ticket")], ["btn-cancel-turn", cancelTurn], ["btn-cancel-rail", cancelTurn], ["btn-dismiss-alert", () => setAlert(null)], ["btn-close-ticket", closeDrawers], ["btn-close-manual", closeDrawers], ["drawer-backdrop", closeDrawers]].forEach(([i, f]) => on(i, "click", f));
  on("vehicle-select", "change", (e) => e.target.value && loadSessions(e.target.value));
  on("session-select", "change", (e) => e.target.value && bindSelection(get().vehicleId, e.target.value));
  on("chat-form", "submit", (e) => { e.preventDefault(); sendMsg($("chat-input").value); });
  on("chat-input", "keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMsg($("chat-input").value); } });
  on("quick-prompts", "click", (e) => { const b = e.target instanceof Element ? e.target.closest("[data-prompt]") : null; if (b) sendMsg(b.getAttribute("data-prompt")); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") { if (get().drawer) closeDrawers(); else if (voice?.isListening()) voice.cancel(); } });

  (async () => {
    render(get());
    try {
      const [health, vehicles] = await Promise.all([api.getHealth(), api.listVehicles()]);
      const caps = health?.capabilities || { history_enabled: false, b3_fleet_enabled: false, voice_enabled: false }, policy = health?.confidence_policy || { warning_threshold: 0.65, min_ticket_confidence: 0.0 };
      set({ health, caps, policy, vehicles });
      voice = createVoiceController({
        enabled: Boolean(caps.voice_enabled), buttonEl: $("btn-voice"), panelEl: $("voice-panel"),
        onTranscript: (t) => { const inp = $("chat-input"); inp.value = inp.value ? `${inp.value.trim()} ${t}` : t; inp.focus(); },
        onCommand: (c) => ({ diagnose, open_draft: () => openDrawer("ticket"), cancel: cancelTurn, clear: () => { $("chat-input").value = ""; $("chat-input").focus(); } })[c]?.(),
      });
      const chat = await ensureChat(), vsel = $("vehicle-select"); clearNode(vsel);
      if (!vehicles.length) setOpt(vsel, "Нет машин");
      else {
        vehicles.forEach((v) => vsel.appendChild(el("option", { value: v.vehicle_id }, formatVehicleOption(v))));
        const rv = chat?.vehicle_id || chat?.session?.vehicle_id, rs = chat?.session_id || chat?.session?.session_id;
        const initV = rv && vehicles.some((v) => v.vehicle_id === rv) ? rv : vehicles[0].vehicle_id;
        vsel.value = initV; await loadSessions(initV, rv ? rs : null, Boolean(rv && rs));
      }
      await loadOptionalViews(caps);
    } catch (e) { setAlert(errMsg(e, "Не удалось инициализировать рабочее место.")); }
  })();
}
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initApp); else initApp();
