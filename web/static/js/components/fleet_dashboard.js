/**
 * B3 Chief Mechanic Fleet Dashboard & C4 Click-Through History Component.
 *
 * Integration contract (design-independent, strict CSP & zero-XSS):
 *   - `mountFleetDashboard(container, { api, trendChart, capabilities, getSelectedVehicle, onSelectVehicle })`
 *     mounts the fleet summary (normal / attention / quarantine), prioritized sortable table,
 *     filtering controls, policy rationale, and inline B2 vehicle history/trend/tickets panel.
 *   - Returns controller `{ refresh, selectVehicle, setActiveVehicle, getState, destroy }`.
 *   - `sortFleetVehicles(items, key, dir)` and `filterFleetVehicles(items, filters)` are pure
 *     helpers exported for reuse in alternate visual layouts and unit tests.
 */

import * as U from "../state.js?v=vehicle-make-1";
import { ensureFleetStylesheet, renderTrendChart as defaultRenderTrendChart } from "./trend_chart.js";

const { el, btn } = U;
const RU_COLLATOR = new Intl.Collator("ru", { numeric: true, sensitivity: "base" });

function replaceNodes(parent, ...nodes) {
  const flat = nodes.flat().filter((n) => n != null && n !== false);
  if (typeof parent.replaceChildren === "function") {
    parent.replaceChildren(...flat);
    return;
  }
  U.clearNode(parent);
  for (const node of flat) {
    parent.appendChild(
      typeof node === "string" || typeof node === "number"
        ? document.createTextNode(String(node))
        : node,
    );
  }
}

function finiteOrNull(val) {
  if (val == null || typeof val === "boolean") return null;
  const n = Number(val);
  return Number.isFinite(n) ? n : null;
}

function triageTone(status) {
  if (status === "quarantine") return "danger";
  if (status === "attention") return "warn";
  if (status === "normal") return "ok";
  return "";
}

function formatTrendTag(dir, delta) {
  if (dir === "increasing") return delta != null ? `↗ ${delta >= 0 ? "+" : ""}${Number(delta).toFixed(2)}` : "↗ рост";
  if (dir === "decreasing") return delta != null ? `↘ ${Number(delta).toFixed(2)}` : "↘ спад";
  if (dir === "stable") return delta != null ? `→ ${delta >= 0 ? "+" : ""}${Number(delta).toFixed(2)}` : "→ стабильно";
  return "— н/д";
}

function formatRowScore(item) {
  if (item.requires_repeat_recording || item.latest_status === "check_failed" || item.latest_signal_quality === "bad") {
    return "н/д (сбой)";
  }
  const sc = finiteOrNull(item.latest_anomaly_score);
  return sc === null ? "н/д" : sc.toFixed(2);
}

/**
 * Pure non-mutating sort of fleet rows preserving `null` values cleanly (never coerced to 0).
 */
export function sortFleetVehicles(items, sortKey = "priority_rank", direction = "ascending") {
  const list = Array.isArray(items) ? items : [];
  const factor = direction === "descending" ? -1 : 1;
  const cmp = (a, b) => {
    if (sortKey === "priority_rank" || sortKey === "priority_score" || sortKey === "submitted_tickets_count") {
      const av = finiteOrNull(a?.[sortKey]);
      const bv = finiteOrNull(b?.[sortKey]);
      if (av === null && bv === null) return RU_COLLATOR.compare(String(a?.vehicle_id || ""), String(b?.vehicle_id || ""));
      if (av === null) return 1;
      if (bv === null) return -1;
      if (av !== bv) return factor * (av - bv);
      return (a?.priority_rank ?? 9999) - (b?.priority_rank ?? 9999);
    }
    if (sortKey === "latest_anomaly_score") {
      const aMissing = Boolean(a?.requires_repeat_recording) || finiteOrNull(a?.latest_anomaly_score) === null;
      const bMissing = Boolean(b?.requires_repeat_recording) || finiteOrNull(b?.latest_anomaly_score) === null;
      if (aMissing && bMissing) return (a?.priority_rank ?? 9999) - (b?.priority_rank ?? 9999);
      if (aMissing) return 1;
      if (bMissing) return -1;
      const diff = Number(a.latest_anomaly_score) - Number(b.latest_anomaly_score);
      if (diff !== 0) return factor * diff;
      return (a?.priority_rank ?? 9999) - (b?.priority_rank ?? 9999);
    }
    const as = String(a?.[sortKey] ?? a?.plate ?? a?.vehicle_id ?? "");
    const bs = String(b?.[sortKey] ?? b?.plate ?? b?.vehicle_id ?? "");
    const c = RU_COLLATOR.compare(as, bs);
    if (c !== 0) return factor * c;
    return (a?.priority_rank ?? 9999) - (b?.priority_rank ?? 9999);
  };
  return typeof list.toSorted === "function" ? list.toSorted(cmp) : [...list].sort(cmp);
}

/**
 * Pure filter for fleet items by triage bucket, engine group, and free-text query.
 */
export function filterFleetVehicles(items, { status = "all", engineGroup = "all", query = "" } = {}) {
  const list = Array.isArray(items) ? items : [];
  const needle = String(query || "").trim().toLowerCase().replaceAll("ё", "е");
  return list.filter((item) => {
    if (status && status !== "all" && item.triage_status !== status) return false;
    if (engineGroup && engineGroup !== "all" && item.engine_group !== engineGroup) return false;
    if (needle) {
      const hay = [
        item.vehicle_id,
        item.plate,
        U.formatVehicleLabel(item),
        item.display_model,
        item.model,
        item.engine_model,
        item.latest_anomaly_type,
        item.latest_anomaly_title,
        item.triage_label_ru,
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase()
        .replaceAll("ё", "е");
      if (!hay.includes(needle)) return false;
    }
    return true;
  });
}

function reorderRowsInPlace(tbody, orderedRows) {
  for (const row of orderedRows) {
    if (typeof tbody.moveBefore === "function") {
      tbody.moveBefore(row, null);
    } else {
      tbody.appendChild(row);
    }
  }
}

/**
 * Mount the Chief Mechanic B3 fleet dashboard and B2 vehicle history panel into `container`.
 */
export function mountFleetDashboard(container, options = {}) {
  if (!container) return null;
  ensureFleetStylesheet();
  const {
    api = null,
    trendChart = null,
    capabilities = { history_enabled: true, b3_fleet_enabled: true },
    getSelectedVehicle = () => null,
    onSelectVehicle = () => {},
    onOpenWorkspace = onSelectVehicle,
  } = options;
  const renderChart = trendChart?.renderTrendChart || defaultRenderTrendChart;
  const b3Enabled = capabilities?.b3_fleet_enabled !== false;

  const state = {
    view: b3Enabled ? "fleet" : "history",
    loadingFleet: false,
    fleetError: null,
    summary: null,
    filterStatus: "all",
    filterGroup: "all",
    searchQuery: "",
    sortKey: "priority_rank",
    sortDir: "ascending",
    selectedVehicleId: getSelectedVehicle() || null,
    selectedSessionId: null,
    loadingHistory: false,
    historyError: null,
    history: null,
    destroyed: false,
  };

  let historyReqSeq = 0;

  // Persistent layout shell so live status announcements and focus survive updates.
  const root = el("div", { className: "fleet-root stack", dataset: { component: "fleet-dashboard" } });
  const headerSlot = el("div", "stack");
  const statusAnnouncer = el("p", { className: "sr-only", role: "status", "aria-live": "polite" });
  const kpiSlot = el("div", {
    className: "fleet-kpi-grid",
    role: "group",
    "aria-label": "Фильтр по статусу парка",
  });
  const controlsSlot = el("div", "fleet-controls");
  const alertSlot = el("div");
  const tableRegion = el("div", {
    className: "fleet-table-wrap",
    tabindex: "0",
    role: "region",
    "aria-labelledby": "fleet-table-caption",
  });
  const policySlot = el("div");
  const detailSlot = el("section", {
    className: "fleet-detail stack",
    "aria-label": "История проверок и тренд выбранного ТС",
  });

  // Build semantic sortable table once so sorting moves existing <tr> nodes in-place.
  const tableEl = el("table", { id: "fleet-priority-table", className: "fleet-table" });
  const captionEl = el(
    "caption",
    { id: "fleet-table-caption", className: "sr-only" },
    "Приоритетный список транспортных средств автопарка",
  );
  const theadEl = el("thead");
  const headerRow = el("tr");
  const tbodyEl = el("tbody");

  const COLUMNS = [
    { key: "priority_rank", label: "№", type: "number", sortable: true },
    { key: "vehicle_id", label: "ТС / Двигатель", type: "text", sortable: true },
    { key: "triage_label_ru", label: "Статус", type: "text", sortable: true },
    { key: "latest_anomaly_score", label: "Оценка", type: "number", sortable: true },
    { key: "submitted_tickets_count", label: "Заявки", type: "number", sortable: true },
  ];

  const headerCells = COLUMNS.map((col) => {
    const th = el("th", {
      scope: "col",
      dataset: { sortKey: col.key, type: col.type },
    });
    if (col.key === state.sortKey) {
      th.setAttribute("aria-sort", state.sortDir);
    }
    const sortBtn = el(
      "button",
      {
        type: "button",
        className: "fleet-sort-btn",
        commandfor: "fleet-priority-table",
        command: "--sort",
        dataset: { sortKey: col.key },
      },
      col.label,
      el("span", { className: "fleet-sort-ind", "aria-hidden": "true" }, ""),
    );
    th.appendChild(sortBtn);
    headerRow.appendChild(th);
    return { col, th, sortBtn };
  });
  theadEl.appendChild(headerRow);
  tableEl.append(captionEl, theadEl, tbodyEl);
  tableRegion.appendChild(tableEl);

  function announce(msg) {
    statusAnnouncer.textContent = msg;
  }

  function syncSortUi() {
    for (const h of headerCells) {
      if (h.col.key === state.sortKey) {
        h.th.setAttribute("aria-sort", state.sortDir);
      } else if (typeof h.th.removeAttribute === "function") {
        h.th.removeAttribute("aria-sort");
      } else if (h.th.attributes) {
        delete h.th.attributes["aria-sort"];
      }
    }
    const selVal = `${state.sortKey}:${state.sortDir}`;
    if (sortSelect && [...(sortSelect.children || [])].some((o) => o.getAttribute?.("value") === selVal || o.value === selVal)) {
      sortSelect.value = selVal;
    }
  }

  function applySort(key, dir, labelText) {
    state.sortKey = key;
    state.sortDir = dir;
    syncSortUi();

    const rowMap = new Map();
    for (const tr of [...tbodyEl.children]) {
      if (tr?.dataset?.vehicleId) rowMap.set(tr.dataset.vehicleId, tr);
    }
    const visible = filterFleetVehicles(state.summary?.vehicles || [], {
      status: state.filterStatus,
      engineGroup: state.filterGroup,
      query: state.searchQuery,
    });
    const sorted = sortFleetVehicles(visible, state.sortKey, state.sortDir);
    const orderedRows = sorted.map((item) => rowMap.get(item.vehicle_id)).filter(Boolean);
    if (orderedRows.length === tbodyEl.children.length && orderedRows.length > 0) {
      reorderRowsInPlace(tbodyEl, orderedRows);
    } else {
      renderTableBody();
    }
    const dirRu = dir === "ascending" ? "по возрастанию" : "по убыванию";
    announce(`Список отсортирован по столбцу «${labelText}», ${dirRu}, строк: ${sorted.length}`);
  }

  function applySortFromHeader(buttonEl) {
    const th = buttonEl?.closest?.("th") || headerCells.find((h) => h.sortBtn === buttonEl)?.th;
    if (!th) return;
    const key = th.dataset.sortKey;
    const prev = th.getAttribute("aria-sort");
    const nextDir = prev === "ascending" ? "descending" : "ascending";
    applySort(key, nextDir, buttonEl.textContent.trim());
  }

  tableEl.addEventListener("command", (event) => {
    if (event?.command === "--sort") applySortFromHeader(event.source);
  });

  // Baseline fallback: only attach click listeners when native Invoker Commands are absent.
  const hasInvokerCommands =
    typeof globalThis.HTMLButtonElement === "function" &&
    "commandForElement" in globalThis.HTMLButtonElement.prototype;
  if (!hasInvokerCommands) {
    for (const h of headerCells) {
      h.sortBtn.addEventListener("click", () => applySortFromHeader(h.sortBtn));
    }
  }

  // Persistent filter & narrow-viewport sort controls so focus is never lost while typing.
  const searchInput = el("input", {
    id: "fleet-search",
    type: "search",
    className: "fleet-input",
    placeholder: "Поиск: госномер, модель, ДВС, код...",
  });
  const groupSelect = el(
    "select",
    { id: "fleet-group-filter", className: "fleet-select" },
    el("option", { value: "all" }, "Все группы ДВС"),
    el("option", { value: "G1" }, "G1 — ЯМЗ-236М2"),
    el("option", { value: "G2" }, "G2 — ЯМЗ-536"),
    el("option", { value: "G3" }, "G3 — ЗМЗ-5234.10"),
    el("option", { value: "G4" }, "G4 — ЗМЗ-40904/40905"),
  );
  const sortSelect = el(
    "select",
    { id: "fleet-sort-select", className: "fleet-select" },
    el("option", { value: "priority_rank:ascending" }, "По приоритету (сначала критичные)"),
    el("option", { value: "latest_anomaly_score:descending" }, "По anomaly_score (по убыванию)"),
    el("option", { value: "latest_anomaly_score:ascending" }, "По anomaly_score (по возрастанию)"),
    el("option", { value: "vehicle_id:ascending" }, "По госномеру (А–Я)"),
    el("option", { value: "submitted_tickets_count:descending" }, "По заявкам ТОиР (сначала с заявками)"),
  );
  sortSelect.value = "priority_rank:ascending";
  searchInput.addEventListener("input", () => {
    state.searchQuery = searchInput.value;
    renderTableBody();
    announce(`Отфильтровано ТС: ${tbodyEl.children.length}`);
  });
  groupSelect.addEventListener("change", () => {
    state.filterGroup = groupSelect.value || "all";
    renderTableBody();
    announce(`Выбрана группа ${state.filterGroup}, строк: ${tbodyEl.children.length}`);
  });
  sortSelect.addEventListener("change", () => {
    const [k, d] = String(sortSelect.value || "priority_rank:ascending").split(":");
    const col = COLUMNS.find((c) => c.key === k);
    applySort(k || "priority_rank", d === "descending" ? "descending" : "ascending", col?.label || k);
  });

  replaceNodes(
    controlsSlot,
    el("div", "field", el("label", { for: "fleet-search" }, "Фильтр по ТС / неисправности"), searchInput),
    el("div", "field", el("label", { for: "fleet-group-filter" }, "Группа двигателя"), groupSelect),
    el("div", "field", el("label", { for: "fleet-sort-select" }, "Сортировка списка"), sortSelect),
  );

  root.append(headerSlot, statusAnnouncer, alertSlot, kpiSlot, controlsSlot, tableRegion, policySlot, detailSlot);
  replaceNodes(container, root);

  function renderHeader() {
    const viewButtons = [];
    if (b3Enabled) {
      viewButtons.push(
        btn(
          state.view === "fleet" ? "btn-primary fleet-tab-btn" : "btn-secondary fleet-tab-btn",
          "Сводка парка",
          () => {
            state.view = "fleet";
            renderAll();
          },
          { "aria-pressed": state.view === "fleet" ? "true" : "false", dataset: { fleetView: "fleet" } },
        ),
      );
    }
    viewButtons.push(
      btn(
        state.view === "history" ? "btn-primary fleet-tab-btn" : "btn-secondary fleet-tab-btn",
        "История и тренд",
        () => {
          state.view = "history";
          renderAll();
          const targetId = state.selectedVehicleId || getSelectedVehicle();
          if (targetId && (!state.history || state.history.vehicle_id !== targetId)) {
            loadHistory(targetId);
          }
        },
        { "aria-pressed": state.view === "history" ? "true" : "false", dataset: { fleetView: "history" } },
      ),
    );

    const refreshBtn = btn(
      "btn-secondary fleet-refresh-btn",
      state.loadingFleet ? "Обновление..." : "Обновить",
      () => refresh(),
      { disabled: state.loadingFleet },
    );

    replaceNodes(
      headerSlot,
      el("div", "row-between", el("h2", null, b3Enabled ? "Главный механик" : "История ТС"), refreshBtn),
      el("div", { className: "row", role: "group", "aria-label": "Режим панели парка" }, viewButtons),
    );
  }

  function renderKpis() {
    if (!b3Enabled || state.view !== "fleet") {
      kpiSlot.hidden = true;
      controlsSlot.hidden = true;
      tableRegion.hidden = true;
      policySlot.hidden = true;
      return;
    }
    kpiSlot.hidden = false;
    controlsSlot.hidden = false;
    tableRegion.hidden = false;
    policySlot.hidden = false;

    const s = state.summary;
    const total = s?.total_vehicles ?? 0;
    const counts = s?.counts || { quarantine: 0, attention: 0, normal: 0 };
    const breakdown = s?.attention_breakdown || { anomaly: 0, repeat_recording: 0, missing_data: 0 };

    const makeCard = (key, label, value, tone, sub = "") =>
      el(
        "button",
        {
          type: "button",
          className: `fleet-kpi ${tone} ${state.filterStatus === key ? "fleet-kpi-active" : ""}`.trim(),
          "aria-pressed": state.filterStatus === key ? "true" : "false",
          dataset: { triageFilter: key },
          onClick: () => {
            state.filterStatus = key;
            renderKpis();
            renderTableBody();
            announce(`Фильтр «${label}»: показано ${tbodyEl.children.length} ТС`);
          },
        },
        el("span", "fleet-kpi-label", label),
        el("strong", "fleet-kpi-val", String(value)),
        sub ? el("span", "fleet-kpi-sub", sub) : null,
      );

    const attnSub =
      breakdown.repeat_recording > 0
        ? `повтор записи: ${breakdown.repeat_recording}`
        : breakdown.missing_data > 0
          ? `нет данных: ${breakdown.missing_data}`
          : "";

    replaceNodes(
      kpiSlot,
      makeCard("all", "Все ТС", total, ""),
      makeCard("quarantine", "Карантин", counts.quarantine ?? 0, "danger"),
      makeCard("attention", "Внимание", counts.attention ?? 0, "warn", attnSub),
      makeCard("normal", "Норма", counts.normal ?? 0, "ok"),
    );

    if (s?.triage_policy) {
      const p = s.triage_policy;
      replaceNodes(
        policySlot,
        el(
          "details",
          "fleet-policy",
          el("summary", null, "Правила приоритета парка (без прогноза отказа и без авто-допуска)"),
          el(
            "ul",
            "plain-list",
            el("li", null, `Карантин: ${p.quarantine_rule_ru}`),
            el("li", null, `Требует внимания: ${p.attention_rule_ru}`),
            el("li", null, `Норма: ${p.normal_rule_ru}`),
            el("li", null, p.dispatch_permission_note_ru),
          ),
        ),
      );
    } else {
      replaceNodes(policySlot);
    }
  }

  function renderTableBody() {
    if (!b3Enabled || state.view !== "fleet") return;
    if (state.loadingFleet && !state.summary) {
      replaceNodes(
        tbodyEl,
        el("tr", null, el("td", { colspan: "5", className: "muted" }, "Загрузка сводки парка...")),
      );
      return;
    }

    const visible = filterFleetVehicles(state.summary?.vehicles || [], {
      status: state.filterStatus,
      engineGroup: state.filterGroup,
      query: state.searchQuery,
    });
    const sorted = sortFleetVehicles(visible, state.sortKey, state.sortDir);

    if (!sorted.length) {
      replaceNodes(
        tbodyEl,
        el(
          "tr",
          null,
          el("td", { colspan: "5", className: "muted" }, "По выбранным фильтрам транспортных средств нет."),
        ),
      );
      return;
    }

    const rows = sorted.map((item) => {
      const isSelected = state.selectedVehicleId === item.vehicle_id;
      const vehBtn = el(
        "button",
        {
          type: "button",
          className: "fleet-veh-btn",
          dataset: { vehicleSelect: item.vehicle_id, triageStatus: item.triage_status },
          onClick: () => selectVehicle(item.vehicle_id, { sessionId: item.latest_session_id, syncWorkspace: true }),
        },
        el("strong", null, item.plate || item.vehicle_id),
        el("span", "muted", `${U.formatVehicleLabel(item)} · ${item.engine_model}`),
      );

      const statusDetails = [];
      if (item.requires_repeat_recording) {
        statusDetails.push(el("span", "muted", "Сбой записи — повторить (не карантин)"));
      } else if (item.latest_anomaly_type) {
        const titleTxt = item.latest_anomaly_title ? ` ${item.latest_anomaly_title}` : "";
        statusDetails.push(el("span", "muted", `${item.latest_anomaly_type}${titleTxt}`));
      } else if (item.triage_reason_code === "missing_data") {
        statusDetails.push(el("span", "muted", "Нет данных проверок"));
      }
      if (item.requires_ack_warning) {
        statusDetails.push(el("span", "cond-tag", "Осмотр / warning"));
      }

      const ticketTxt =
        item.submitted_tickets_count > 0
          ? `${item.submitted_tickets_count}${item.latest_ticket_id ? ` (${item.latest_ticket_id})` : ""}`
          : "0";

      return el(
        "tr",
        {
          className: isSelected ? "fleet-row-active" : "",
          dataset: {
            vehicleId: item.vehicle_id,
            triageStatus: item.triage_status,
            priorityRank: item.priority_rank,
          },
        },
        el("td", { dataset: { value: item.priority_rank } }, String(item.priority_rank)),
        el("th", { scope: "row", dataset: { value: item.vehicle_id } }, vehBtn),
        el(
          "td",
          { dataset: { value: item.triage_label_ru } },
          el("div", "stack", el("span", `pill ${triageTone(item.triage_status)}`.trim(), item.triage_label_ru), statusDetails),
        ),
        el(
          "td",
          {
            dataset: {
              value: item.requires_repeat_recording || item.latest_anomaly_score == null ? "" : item.latest_anomaly_score,
              missing: item.requires_repeat_recording || item.latest_anomaly_score == null ? "true" : "false",
            },
          },
          el("div", "stack", el("strong", null, formatRowScore(item)), el("span", "muted", formatTrendTag(item.trend_direction, item.trend_delta))),
        ),
        el("td", { dataset: { value: item.submitted_tickets_count } }, ticketTxt),
      );
    });

    replaceNodes(tbodyEl, rows);
  }

  function renderAlert() {
    if (!state.fleetError) {
      replaceNodes(alertSlot);
      return;
    }
    replaceNodes(
      alertSlot,
      el(
        "div",
        { className: "banner banner-danger", role: "alert" },
        el("p", null, state.fleetError),
        btn("btn-secondary", "Повторить загрузку", () => loadFleetSummary()),
      ),
    );
  }

  function renderDetail() {
    if (state.loadingHistory) {
      replaceNodes(detailSlot, el("p", "muted", "Загрузка истории проверок ТС..."));
      return;
    }
    if (state.historyError) {
      replaceNodes(
        detailSlot,
        el(
          "div",
          { className: "banner banner-danger", role: "alert" },
          el("p", null, state.historyError),
          state.selectedVehicleId
            ? btn("btn-secondary", "Повторить", () => loadHistory(state.selectedVehicleId))
            : null,
        ),
      );
      return;
    }
    if (!state.history) {
      replaceNodes(
        detailSlot,
        el(
          "p",
          "muted",
          b3Enabled
            ? "Выберите ТС из списка выше, чтобы открыть график anomaly_score, историю проверок и заявки."
            : "Выберите транспортное средство, чтобы увидеть динамику проверок.",
        ),
      );
      return;
    }

    const h = state.history;
    const v = h.vehicle || {};
    const triage = h.triage || null;
    const chartMount = el("div", "stack");
    renderChart(chartMount, h, {
      activeSessionId: state.selectedSessionId,
      onSelectSession: (vid, sid) => {
        state.selectedSessionId = sid;
        renderDetail();
        onOpenWorkspace(vid, sid);
      },
    });

    const latestSessId = h.anomaly_score_series?.at?.(-1)?.session_id || null;
    replaceNodes(
      detailSlot,
      el(
        "div",
        "row-between",
        el("h3", null, `${v.plate || h.vehicle_id} — ${U.formatVehicleLabel(v)}`),
        triage ? el("span", `pill ${triageTone(triage.triage_status)}`.trim(), triage.triage_label_ru) : null,
      ),
      el("p", "muted", `Двигатель: ${v.engine_model || "—"} (${v.engine_group || "—"}) · Всего проверок: ${h.total_sessions ?? 0}`),
      triage?.triage_reason_ru
        ? el("div", { className: `banner ${triage.triage_status === "quarantine" ? "banner-danger" : triage.triage_status === "attention" ? "banner-warn" : "banner-info"}`, dataset: { triageRationale: triage.triage_reason_code } }, triage.triage_reason_ru)
        : null,
      el(
        "div",
        "row",
        btn(
          "btn-primary",
          "Открыть ТС в рабочем окне",
          () => onOpenWorkspace(h.vehicle_id, state.selectedSessionId || latestSessId),
          { dataset: { openVehicleWorkspace: h.vehicle_id } },
        ),
      ),
      chartMount,
    );
  }

  function renderAll() {
    if (state.destroyed) return;
    renderHeader();
    renderAlert();
    renderKpis();
    renderTableBody();
    renderDetail();
  }

  async function loadFleetSummary() {
    if (!b3Enabled || !api?.getFleetSummary) return;
    state.loadingFleet = true;
    state.fleetError = null;
    renderAll();
    try {
      state.summary = await api.getFleetSummary();
      state.fleetError = null;
    } catch (err) {
      state.fleetError = err?.messageRu || "Не удалось загрузить сводку парка.";
    } finally {
      state.loadingFleet = false;
      renderAll();
    }
  }

  async function loadHistory(vehicleId) {
    if (!vehicleId || !api?.getVehicleHistory) return;
    const seq = ++historyReqSeq;
    state.selectedVehicleId = vehicleId;
    state.loadingHistory = true;
    state.historyError = null;
    renderDetail();
    try {
      const res = await api.getVehicleHistory(vehicleId, 5);
      if (seq !== historyReqSeq || state.destroyed) return;
      state.history = res;
      state.historyError = null;
    } catch (err) {
      if (seq !== historyReqSeq || state.destroyed) return;
      state.historyError = err?.messageRu || "Не удалось загрузить историю проверок ТС.";
    } finally {
      if (seq === historyReqSeq && !state.destroyed) {
        state.loadingHistory = false;
        renderDetail();
      }
    }
  }

  async function selectVehicle(vehicleId, { sessionId = null, syncWorkspace = false } = {}) {
    if (!vehicleId) return;
    state.selectedVehicleId = vehicleId;
    state.selectedSessionId = sessionId;
    renderTableBody();
    if (syncWorkspace) {
      onSelectVehicle(vehicleId, sessionId);
    }
    await loadHistory(vehicleId);
  }

  async function refresh() {
    const tasks = [];
    if (b3Enabled) tasks.push(loadFleetSummary());
    const targetId = state.selectedVehicleId || getSelectedVehicle();
    if (targetId) tasks.push(loadHistory(targetId));
    await Promise.all(tasks);
  }

  function setActiveVehicle(vehicleId, sessionId = null) {
    if (!vehicleId) return;
    const changed = state.selectedVehicleId !== vehicleId;
    state.selectedVehicleId = vehicleId;
    state.selectedSessionId = sessionId;
    if (changed) {
      renderTableBody();
      loadHistory(vehicleId);
    } else {
      renderDetail();
    }
  }

  renderAll();
  refresh();

  return {
    refresh,
    selectVehicle,
    setActiveVehicle,
    getState: () => ({ ...state }),
    destroy() {
      state.destroyed = true;
      replaceNodes(container);
    },
  };
}
