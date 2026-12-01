import * as U from "../state.js";
import * as I from "./inspection_panel.js";

const { el, btn, clearNode, SESSION_STATES: S } = U;

const VIEW_TITLES = Object.freeze({
  work: "Диагностика | Цифровой механик",
  chat: "Чат и руководство | Цифровой механик",
  ledger: "Журнал ТОиР | Цифровой механик",
  fleet: "Главный механик | Цифровой механик",
});

export function syncVehicleContexts(contexts, vCtx) {
  if (!vCtx || !Array.isArray(contexts)) return;
  for (const c of contexts) {
    if (c?.vehicle_id && c?.session_id && !vCtx.has(c.vehicle_id)) {
      vCtx.set(c.vehicle_id, c.session_id);
    }
  }
}

export function matchesRecordingContext(snapshot, vehicleId, sessionId) {
  return snapshot?.vehicle_id === vehicleId && snapshot?.session_id === sessionId
    && Number.isInteger(snapshot.context_version) && snapshot.context_version > 0;
}

export function createRecordingSelection({
  api, get, set, vehicleSelect, recordingSelect, vehicleContexts, storage, onReset, onSelected, setAlert,
}) {
  let revision = 0;
  let pendingWrite = Promise.resolve();
  const emptyVehicleKey = () => `dm_empty_vehicle:${get().chatId}`;

  function maySelect() {
    const {chatId, busy, ticketBusy, state} = get();
    return Boolean(chatId && !busy && !ticketBusy && state !== S.SUBMITTING);
  }

  function reset(vehicleId, sessions = get().sessions) {
    revision += 1;
    onReset();
    set({
      vehicleId, sessions, sessionId: null, state: S.IDLE, diagnosis: null, messages: [],
      draft: null, draftStale: false, warnings: [], gap: null, sub: null, subs: [], ack: false,
      ticketErr: null, drawer: null, alert: null, checkedSteps: {}, obs: {outcome: "", note: ""},
      vehicleMemory: null,
    });
    return revision;
  }

  function showRecordingPlaceholder(text) {
    clearNode(recordingSelect);
    recordingSelect.appendChild(el("option", {value: ""}, text));
  }

  function rejectRecording(message) {
    if (recordingSelect.options[0]?.value !== "") {
      recordingSelect.prepend(el("option", {value: "", disabled: true}, "Выберите запись"));
    }
    recordingSelect.value = "";
    setAlert(message);
  }

  function accept(snapshot) {
    try { storage.removeItem(emptyVehicleKey()); } catch {}
    syncVehicleContexts(snapshot.vehicle_contexts, vehicleContexts);
    vehicleContexts.set(snapshot.vehicle_id, snapshot.session_id);
    onSelected(snapshot);
  }

  function bind(vehicleId, sessionId, requestedRevision) {
    const {chatId} = get();
    // An aborted fetch cannot undo a server-side selection. Serialize writes
    // and only apply the snapshot that matches the latest user selection.
    pendingWrite = pendingWrite.then(async () => {
      if (requestedRevision !== revision) return;
      try {
        const snapshot = await api.selectContext(chatId, vehicleId, sessionId);
        if (requestedRevision !== revision) return;
        if (matchesRecordingContext(snapshot, vehicleId, sessionId)) accept(snapshot);
        else rejectRecording("Сервер не подтвердил выбранную запись. Выберите запись заново.");
      } catch (error) {
        if (requestedRevision === revision) rejectRecording(error.messageRu || "Ошибка выбора.");
      }
    });
    return pendingWrite;
  }

  async function load(vehicleId, preferredSession = null, restored = null) {
    if (!maySelect() || !get().vehicles.some((vehicle) => vehicle.vehicle_id === vehicleId)) return;
    vehicleSelect.value = vehicleId;
    showRecordingPlaceholder("Загрузка...");
    const requestedRevision = reset(vehicleId, []);
    try {
      const sessions = await api.listSessions(vehicleId);
      if (requestedRevision !== revision) return;
      if (!sessions.length) {
        // Keep this tab's empty selection on reload without modifying server history.
        try { storage.setItem(emptyVehicleKey(), vehicleId); } catch {}
        showRecordingPlaceholder("Нет записей");
        return;
      }
      clearNode(recordingSelect);
      for (const session of sessions) {
        recordingSelect.appendChild(el("option", {value: session.session_id}, U.formatSessionOption(session)));
      }
      const preferred = preferredSession || vehicleContexts.get(vehicleId);
      const recording = sessions.find((session) => session.session_id === preferred) || U.selectNewestSession(sessions);
      recordingSelect.value = recording.session_id;
      set({sessions});
      if (matchesRecordingContext(restored, vehicleId, recording.session_id)) accept(restored);
      else await bind(vehicleId, recording.session_id, requestedRevision);
    } catch (error) {
      if (requestedRevision !== revision) return;
      showRecordingPlaceholder("Ошибка");
      setAlert(error.messageRu || "Ошибка загрузки записей.");
    }
  }

  return {
    load,
    restoreEmptyVehicle() {
      try { return storage.getItem(emptyVehicleKey()); } catch { return null; }
    },
    choose(sessionId) {
      const {vehicleId, sessions} = get();
      if (maySelect() && sessions.some((session) => session.session_id === sessionId)) {
        bind(vehicleId, sessionId, reset(vehicleId));
      }
    },
    invalidate() {
      reset(get().vehicleId);
      rejectRecording("Контекст записи изменился. Выберите запись заново.");
    },
    revision: () => revision,
  };
}

export function syncHeroDiagState(st) {
  const { diagState, riskKey } = I.resolveDiagnosticRisk(st);
  const panel = document.getElementById("panel-work") || document.querySelector(".tgk-hero-stage");
  if (panel) {
    panel.dataset.diagState = diagState;
    if (riskKey) panel.dataset.risk = riskKey;
    else delete panel.dataset.risk;
  }
  const verdict = document.getElementById("verdict-card");
  if (verdict) {
    verdict.dataset.diagState = diagState;
    if (riskKey) verdict.dataset.risk = riskKey;
    else delete verdict.dataset.risk;
  }
}

export function renderNextStepSlot(slot, st, { onOpenDraft = () => {}, onCreateDraft = () => {}, onOpenChat = () => {}, onFocusSession = () => {} } = {}) {
  if (!slot) return;
  const { diagnosis: d, state: ss, draft, gap, sub } = st;
  const isIdle = !d && (ss === S.IDLE || ss === S.SELECTED);
  if (isIdle) {
    if (slot.dataset.mode === "onboarding" && slot.firstChild) return;
    slot.dataset.mode = "onboarding";
    slot.className = "manual-callout-tgk onboarding-guide";
    clearNode(slot);
    slot.append(
      el("div", "onboarding-step", el("span", "mono step-num", "01"), el("span", null, el("strong", null, "Выберите машину"), " из списка автопарка выше")),
      el("div", "onboarding-step", el("span", "mono step-num", "02"), el("span", null, el("strong", null, "Выберите запись"), " работы двигателя для проверки")),
      el("div", "onboarding-step", el("span", "mono step-num", "03"), el("span", null, el("strong", null, "Нажмите «Проверить запись»"), " — система покажет вывод, узел ДВС и шаги по руководству")),
    );
    return;
  }

  slot.dataset.mode = "active";
  slot.className = "manual-callout-tgk next-step-panel is-active";
  clearNode(slot);
  let msg = "Проверьте рекомендации по руководству ниже или задайте уточняющий вопрос.";
  const actions = [];
  if (ss === S.RECORDING_FAILURE || d?.status === "check_failed" || d?.signal_quality === "bad") {
    msg = "Запись непригодна для оценки. Выберите другую запись этого двигателя или выполните новый замер на холостом ходу.";
    actions.push(btn("btn-primary", "Выбрать другую запись", onFocusSession));
  } else if (I.isBlockingEvidenceGap(ss, gap)) {
    msg = "В руководстве нет применимой процедуры — выполните очную дефектовку по внутреннему порядку автопарка.";
  } else if (ss === S.NORMAL || d?.status === "normal") {
    msg = "Отклонений не выявлено — заявка в ТОиР не требуется. Можно перейти к следующей машине или задать вопрос.";
  } else if (sub?.status === S.SUBMITTED || ss === S.SUBMITTED) {
    msg = `Заявка зарегистрирована в ТОиР (${sub?.ticket_id || sub?.external_ticket_id || "создана"}).`;
  } else if (sub?.status === S.SUBMIT_UNKNOWN || ss === S.SUBMIT_UNKNOWN) {
    msg = "Статус отправки в ТОиР неизвестен — проверьте заявку в журнале ТОиР без повторной отправки.";
  } else if (draft?.can_submit) {
    msg = draft.requires_ack
      ? "Выполните очный осмотр, проверьте черновик и подтвердите предупреждение перед отправкой."
      : "Проверьте шаги по руководству и подтвердите черновик заявки в ТОиР.";
    actions.push(btn("btn-primary", draft.requires_ack ? "Проверить и подтвердить" : "Открыть черновик", onOpenDraft));
  } else if (ss === S.DIAGNOSED_ANOMALY) {
    msg = "Выполните пошаговые проверки по руководству ниже и при подтверждении подготовьте черновик заявки.";
    actions.push(btn("btn-primary", "Подготовить черновик", onCreateDraft));
  }
  actions.push(btn("btn-outline-tgk", "Задать вопрос в чате", onOpenChat));
  slot.append(
    el("div", "next-step-copy", el("h3", null, "Что делать дальше"), el("p", null, msg)),
    el("div", "row actions", actions),
  );
}

export function renderChatVerdictBanner(banner, st) {
  if (!banner) return;
  const v = I.buildVerdictView(st);
  if (v.idle || (!st.diagnosis && !st.gap)) {
    banner.classList.add("hidden");
    banner.dataset.diagState = "idle";
    delete banner.dataset.risk;
    clearNode(banner);
    return;
  }
  banner.classList.remove("hidden");
  banner.dataset.diagState = v.diagState || "idle";
  if (v.riskKey) banner.dataset.risk = v.riskKey;
  else delete banner.dataset.risk;
  clearNode(banner);
  const nodes = [
    el(
      "div",
      "row-between",
      el("span", `verdict-badge ${v.cls}`.trim(), v.badge),
      v.riskKey ? el("span", { className: "verdict-risk", dataset: { risk: v.riskKey } }, `Риск: ${I.RISK_LABELS[v.riskKey]}`) : null,
    ),
    el("strong", null, v.title),
  ];
  if (v.act) nodes.push(el("p", "muted", v.act));
  banner.append(...nodes);
}

const SUB_LABELS = Object.freeze({
  SUBMITTED: { label: "Отправлена", cls: "ok" },
  SUBMIT_UNKNOWN: { label: "Статус неизвестен", cls: "warn" },
  SUBMIT_FAILED: { label: "Ошибка отправки", cls: "danger" },
});

export function renderLedgerSlot(slot, st) {
  const countEl = document.getElementById("ledger-count");
  const rawSubs = [];
  if (Array.isArray(st.subs)) rawSubs.push(...st.subs);
  if (st.sub && !rawSubs.some((x) => x.draft_id && x.draft_id === st.sub.draft_id && x.status === st.sub.status)) {
    rawSubs.push(st.sub);
  }
  const submittedCount = rawSubs.filter((r) => r?.status === S.SUBMITTED).length;
  if (countEl) countEl.textContent = `(${submittedCount})`;
  if (!slot) return;
  clearNode(slot);
  if (!rawSubs.length) {
    slot.append(el("p", "empty-state", "Подтверждённых заявок в текущей сессии пока нет."));
    return;
  }
  slot.append(
    el(
      "ul",
      "plain-list ledger-list",
      rawSubs.map((r) => {
        const info = SUB_LABELS[r.status] || { label: r.status || "—", cls: "" };
        const tid = r.ticket_id || r.external_ticket_id || "без номера";
        return el(
          "li",
          "ledger-row",
          el("div", "row-between", el("strong", "mono", tid), el("span", `pill ${info.cls}`.trim(), info.label)),
          el("p", "muted", [r.vehicle_id, r.session_id].filter(Boolean).join(" · ")),
        );
      }),
    ),
  );
}

let toastTimer = null;
export function showToast(msg) {
  const t = document.getElementById("toast");
  if (!t || !msg) return;
  t.textContent = String(msg);
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 2800);
}

export function bindTgkNavigation({ onSelectFleet = () => {}, onSwitchView = () => {} } = {}) {
  const shell = document.getElementById("app-shell");
  const tabs = [...document.querySelectorAll('#tgk-nav [role="tab"][data-nav-target]')];
  const home = document.getElementById("brand-home");

  const switchView = (view, focus = false) => {
    const allowed = tabs.filter((t) => !t.hidden).map((t) => t.dataset.navTarget);
    const target = allowed.includes(view) ? view : "work";
    if (shell) shell.dataset.activeView = target;
    for (const t of tabs) {
      const active = t.dataset.navTarget === target;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
      if (active && focus) t.focus();
    }
    if (VIEW_TITLES[target]) document.title = VIEW_TITLES[target];
    if (target === "fleet") onSelectFleet();
    onSwitchView(target);
  };

  for (const t of tabs) {
    t.addEventListener("click", () => switchView(t.dataset.navTarget));
    t.addEventListener("keydown", (e) => {
      const visible = tabs.filter((x) => !x.hidden);
      const idx = visible.indexOf(t);
      const next = {
        ArrowRight: (idx + 1) % visible.length,
        ArrowLeft: (idx + visible.length - 1) % visible.length,
        Home: 0,
        End: visible.length - 1,
      }[e.key];
      if (next === undefined) return;
      e.preventDefault();
      switchView(visible[next].dataset.navTarget, true);
    });
  }
  home?.addEventListener("click", () => {
    switchView("work");
    window.scrollTo?.({ top: 0, behavior: "smooth" });
  });

  return {
    switchView,
    syncCaps(caps) {
      const fleetTab = document.getElementById("tab-fleet");
      if (fleetTab) fleetTab.hidden = !(caps?.b3_fleet_enabled || caps?.history_enabled);
    },
  };
}

export function createProgressClock(setText) {
  let timer = null;
  const stop = () => {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
  };
  const start = (label) => {
    stop();
    const started = Date.now();
    const tick = () => {
      const sec = Math.floor((Date.now() - started) / 1000);
      setText(
        "turn-progress-text",
        `${label} — ${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")} · ожидаем ответ модели`,
      );
    };
    tick();
    timer = setInterval(tick, 1000);
  };
  return { start, stop };
}

const DRAWER_FOCUSABLE = 'button:not([disabled]),[href],input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex="-1"])';

export function trapDrawerTab(e, cd) {
  const box = document.getElementById(`${cd}-drawer`);
  if (!box) return;
  const ls = [...box.querySelectorAll(DRAWER_FOCUSABLE)].filter((n) => !n.hidden && !n.closest("[hidden]"));
  if (!ls.length) { e.preventDefault(); box.focus(); return; }
  const f = ls[0];
  const l = ls.at(-1);
  const c = document.activeElement;
  if (e.shiftKey) {
    if (c === f || c === box || !box.contains(c)) { e.preventDefault(); l.focus(); }
  } else if (c === l || !box.contains(c)) {
    e.preventDefault();
    f.focus();
  }
}
