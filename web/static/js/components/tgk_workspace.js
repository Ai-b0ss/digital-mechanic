import * as U from "../state.js";
import * as I from "./inspection_panel.js";

const { el, btn, clearNode, SESSION_STATES: S } = U;

const VIEW_TITLES = Object.freeze({
  work: "Диагностика | Цифровой механик",
  chat: "Чат и руководство | Цифровой механик",
  ledger: "Журнал ТОиР | Цифровой механик",
  fleet: "Главный механик | Цифровой механик",
});

/**
 * Cookie-session bootstrap (`02-memory` / `dm-integ`) with graceful fallback to
 * `X-Chat-Token` (`origin/main`) when `/api/v1/auth/session` is not mounted.
 */
export async function ensureChatWithFallback({ api, ss, set, applyTurn, vCtx, caps, policy }) {
  const tryCookieAuth = Boolean(
    caps?.auth_session_enabled || caps?.history_enabled || caps?.b3_fleet_enabled || policy?.repeat_first_threshold !== undefined,
  );
  if (tryCookieAuth) {
    try {
      const res = await fetch("/api/v1/auth/session", {
        method: "POST",
        credentials: "same-origin",
        headers: { Accept: "application/json" },
      });
      if (res.ok) {
        const sn = await res.json().catch(() => null);
        if (sn && typeof sn.chat_id === "string" && sn.chat_id) {
          try {
            ss.removeItem("dm_chat_token");
            ss.removeItem("dm_chat_id");
            localStorage.removeItem("dm_chat_token");
          } catch {}
          api.setToken(null);
          syncVehicleContexts(sn.vehicle_contexts, vCtx);
          if (sn.vehicle_id && sn.session_id) vCtx?.set(sn.vehicle_id, sn.session_id);
          set({ chatId: sn.chat_id, chatToken: null, state: sn.state || S.IDLE, cv: sn.context_version ?? 1 });
          applyTurn(sn);
          return sn;
        }
      }
      if (res.status !== 404 && res.status !== 405 && res.status !== 501) {
        const errData = await res.json().catch(() => null);
        if (errData?.code) {
          throw new Error(errData.message_ru || "Ошибка сессии.");
        }
      }
    } catch (err) {
      if (err?.name === "AbortError") throw err;
    }
  }

  // Fallback for origin/main backend without /api/v1/auth/session
  const sid = ss.getItem("dm_chat_id");
  const tok = ss.getItem("dm_chat_token");
  if (sid && tok) {
    api.setToken(tok);
    try {
      const sn = await api.getChat(sid);
      syncVehicleContexts(sn.vehicle_contexts, vCtx);
      if (sn.vehicle_id && sn.session_id) vCtx?.set(sn.vehicle_id, sn.session_id);
      set({ chatId: sid, chatToken: tok });
      applyTurn(sn);
      return sn;
    } catch {
      try {
        ss.removeItem("dm_chat_id");
        ss.removeItem("dm_chat_token");
      } catch {}
      api.setToken(null);
    }
  }
  const c = await api.createChat();
  try {
    ss.setItem("dm_chat_id", c.chat_id);
    ss.setItem("dm_chat_token", c.chat_token);
  } catch {}
  set({ chatId: c.chat_id, chatToken: c.chat_token, state: c.state || S.IDLE, cv: c.context_version ?? 1 });
  return c;
}

export function syncVehicleContexts(contexts, vCtx) {
  if (!vCtx || !Array.isArray(contexts)) return;
  for (const c of contexts) {
    if (c?.vehicle_id && c?.session_id && !vCtx.has(c.vehicle_id)) {
      vCtx.set(c.vehicle_id, c.session_id);
    }
  }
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
  } else if (ss === S.INSUFFICIENT_EVIDENCE || gap) {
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
