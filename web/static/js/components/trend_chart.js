/**
 * B2 Vehicle Anomaly Score Trend Chart & Check History Component.
 *
 * Integration contract (design-independent, strict CSP & zero-XSS):
 *   - `renderTrendChart(container, data, options)` renders an accessible inline SVG
 *     chart of the last 3-5 chronological `anomaly_score` points, explicit `null` gaps
 *     for `check_failed` / missing measurements (never plotted as 0), a factual Russian
 *     trend explanation with explicit non-prediction caveat, chronological check items,
 *     and submitted TOiR tickets.
 *   - `computeClientTrendSummary(points)` provides a pure fallback trend calculator
 *     when callers supply raw chronological points without a precomputed `trend` object.
 */

import * as U from "../state.js";

const { el, btn } = U;
const SVG_NS = "http://www.w3.org/2000/svg";
const NO_PREDICTION_NOTE =
  "Оценка отражает только историческую динамику anomaly_score по выполненным проверкам " +
  "и не является прогнозом даты отказа или остаточного ресурса двигателя.";

export function ensureFleetStylesheet() {
  if (typeof document === "undefined" || !document.head || typeof document.head.appendChild !== "function") {
    return;
  }
  if (typeof document.querySelector === "function" && document.querySelector('link[data-dm-fleet-css="1"]')) {
    return;
  }
  const link = el("link", { rel: "stylesheet", href: "/static/css/fleet.css", dataset: { dmFleetCss: "1" } });
  document.head.appendChild(link);
}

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

function svgEl(tag, attrs = null, ...children) {
  const node =
    typeof document.createElementNS === "function"
      ? document.createElementNS(SVG_NS, tag)
      : document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "dataset") {
        Object.entries(v).forEach(([dk, dv]) => {
          if (dv != null) node.dataset[dk] = String(dv);
        });
      } else {
        node.setAttribute(k, v === true ? "" : String(v));
      }
    }
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.appendChild(
      typeof child === "string" || typeof child === "number"
        ? document.createTextNode(String(child))
        : child,
    );
  }
  return node;
}

function finiteOrNull(val) {
  if (val == null || typeof val === "boolean") return null;
  const n = Number(val);
  return Number.isFinite(n) ? n : null;
}

function isGapPoint(pt) {
  if (!pt || typeof pt !== "object") return true;
  if (pt.is_gap === true || pt.requires_repeat_recording === true) return true;
  if (pt.status === "check_failed" || pt.signal_quality === "bad") return true;
  return finiteOrNull(pt.anomaly_score) === null;
}

function formatShortDate(iso) {
  const s = String(iso || "").trim();
  if (s.length >= 10 && s[4] === "-" && s[7] === "-") {
    return `${s.slice(8, 10)}.${s.slice(5, 7)}`;
  }
  return s.slice(0, 10) || "—";
}

function formatFullDate(iso) {
  const s = String(iso || "").trim();
  if (!s) return "Дата не указана";
  return s.slice(0, 16).replace("T", " ");
}

function statusLabelRu(pt) {
  if (pt.requires_repeat_recording || pt.status === "check_failed" || pt.signal_quality === "bad") {
    return "Сбой записи (повторить)";
  }
  if (pt.status === "anomaly") {
    return pt.anomaly_type ? `Отклонение ${pt.anomaly_type}` : "Отклонение";
  }
  if (pt.status === "normal") return "Норма";
  return "Нет статуса";
}

function statusPillTone(pt) {
  if (pt.requires_repeat_recording || pt.status === "check_failed" || pt.signal_quality === "bad") {
    return "warn";
  }
  if (pt.status === "anomaly") return "danger";
  if (pt.status === "normal") return "ok";
  return "";
}

/**
 * Pure non-predictive trend summary fallback over chronological points.
 * Strictly ignores `null` / `check_failed` gaps (never converts `null` to `0`).
 */
export function computeClientTrendSummary(rawPoints) {
  const points = Array.isArray(rawPoints) ? rawPoints : [];
  const valid = points.filter((p) => !isGapPoint(p));
  const gapCount = points.length - valid.length;
  const latestFailed = Boolean(
    points.length &&
      (points.at(-1)?.requires_repeat_recording ||
        points.at(-1)?.status === "check_failed" ||
        points.at(-1)?.signal_quality === "bad"),
  );
  const gapNote =
    gapCount > 0
      ? ` Пропущено замеров из-за сбоя записи или отсутствия оценки: ${gapCount} (показаны как разрыв null, не как 0.00).`
      : "";
  const failNote = latestFailed
    ? " Последняя проверка завершилась сбоем записи (check_failed / bad): выводы о двигателе не делаются, требуется повторная запись."
    : "";

  if (valid.length < 2) {
    const score0 = valid.length === 1 ? finiteOrNull(valid[0].anomaly_score) : null;
    const explanation =
      valid.length === 0
        ? points.length === 0
          ? "История акустических проверок по данному ТС отсутствует; расчёт динамики невозможен."
          : `В выбранном окне (${points.length}) нет валидных значений anomaly_score.${gapNote}${failNote}`
        : `Доступен только 1 валидный замер (${valid[0].session_id}: anomaly_score = ${score0.toFixed(2)}); для расчёта динамики требуется не менее 2 валидных проверок.${gapNote}${failNote}`;
    return {
      direction: "insufficient_data",
      direction_label_ru: "Недостаточно валидных замеров",
      delta: null,
      latest_step_delta: null,
      valid_points_count: valid.length,
      gap_points_count: gapCount,
      first_valid_score: score0,
      last_valid_score: score0,
      min_score: score0,
      max_score: score0,
      latest_check_failed: latestFailed,
      has_anomaly_in_window: valid.some((p) => p.status === "anomaly"),
      consecutive_anomalies: 0,
      explanation_ru: explanation.trim(),
      no_failure_prediction_note: NO_PREDICTION_NOTE,
      forecast_included: false,
    };
  }

  const scores = valid.map((p) => Number(p.anomaly_score));
  const firstS = scores[0];
  const lastS = scores.at(-1);
  const prevS = scores.at(-2);
  const minS = Math.min(...scores);
  const maxS = Math.max(...scores);
  const delta = Number((lastS - firstS).toFixed(4));
  const stepDelta = Number((lastS - prevS).toFixed(4));
  const hasAnom = valid.some((p) => p.status === "anomaly");

  let direction = "stable";
  let label = "Стабильный уровень";
  let baseText =
    `Показатель anomaly_score по ${valid.length} валидным проверкам остаётся в стабильном диапазоне ` +
    `${minS.toFixed(2)}–${maxS.toFixed(2)}: с ${firstS.toFixed(2)} до ${lastS.toFixed(2)} ` +
    `(изменение ${delta >= 0 ? "+" : ""}${delta.toFixed(2)}).`;

  if (hasAnom && valid.at(-1)?.status === "normal" && lastS < maxS && stepDelta <= -0.1) {
    direction = "decreasing";
    label = "Снижение после ранее зафиксированного отклонения";
    baseText =
      `По ${valid.length} валидным проверкам показатель снизился до ${lastS.toFixed(2)} после максимума ` +
      `${maxS.toFixed(2)} (последний шаг ${stepDelta.toFixed(2)}). Решение по эксплуатации принимает механик.`;
  } else if ((delta >= 0.05 && stepDelta >= -0.05) || stepDelta >= 0.15) {
    direction = "increasing";
    label = "Рост показателя";
    baseText =
      `Зафиксирован рост anomaly_score по ${valid.length} валидным проверкам: с ${firstS.toFixed(2)} до ` +
      `${lastS.toFixed(2)} (${delta >= 0 ? "+" : ""}${delta.toFixed(2)}, последний шаг ` +
      `${stepDelta >= 0 ? "+" : ""}${stepDelta.toFixed(2)}).`;
  } else if ((delta <= -0.05 && stepDelta <= 0.05) || stepDelta <= -0.15) {
    direction = "decreasing";
    label = "Снижение показателя";
    baseText =
      `Зафиксировано снижение anomaly_score по ${valid.length} валидным проверкам: с ${firstS.toFixed(2)} до ` +
      `${lastS.toFixed(2)} (${delta.toFixed(2)}, последний шаг ${stepDelta.toFixed(2)}).`;
  }

  return {
    direction,
    direction_label_ru: label,
    delta,
    latest_step_delta: stepDelta,
    valid_points_count: valid.length,
    gap_points_count: gapCount,
    first_valid_score: firstS,
    last_valid_score: lastS,
    min_score: minS,
    max_score: maxS,
    latest_check_failed: latestFailed,
    has_anomaly_in_window: hasAnom,
    consecutive_anomalies: 0,
    explanation_ru: `${baseText}${gapNote}${failNote}`.trim(),
    no_failure_prediction_note: NO_PREDICTION_NOTE,
    forecast_included: false,
  };
}

function buildTrendSvg(points, trend, chartUid) {
  const W = 320;
  const H = 152;
  const padL = 34;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const yFor = (val) => {
    const clamped = Math.max(0, Math.min(1, Number(val)));
    return Number((padT + plotH * (1 - clamped)).toFixed(1));
  };
  const xFor = (idx) => {
    if (points.length <= 1) return Number((padL + plotW / 2).toFixed(1));
    return Number((padL + (plotW * idx) / (points.length - 1)).toFixed(1));
  };

  const titleId = `${chartUid}-title`;
  const descId = `${chartUid}-desc`;
  const summaryParts = points.map((pt) => {
    if (isGapPoint(pt)) return `${pt.session_id}: сбой записи (null)`;
    return `${pt.session_id}: ${Number(pt.anomaly_score).toFixed(2)} (${pt.status || "—"})`;
  });

  const children = [
    svgEl("title", { id: titleId }, "График динамики anomaly_score по последним проверкам"),
    svgEl(
      "desc",
      { id: descId },
      `${summaryParts.join("; ")}. ${trend.explanation_ru}`,
    ),
  ];

  // Horizontal reference gridlines: 0.00, 0.50, 0.85 (escalation threshold), 1.00.
  for (const [val, cls, lbl] of [
    [1.0, "trend-grid", "1.00"],
    [0.85, "trend-grid-warn", "0.85"],
    [0.5, "trend-grid-mid", "0.50"],
    [0.0, "trend-grid", "0.00"],
  ]) {
    const y = yFor(val);
    children.push(
      svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, class: cls }),
      svgEl("text", { x: padL - 4, y: y + 3, class: "trend-axis-lbl", "text-anchor": "end" }, lbl),
    );
  }

  // Build segmented SVG path breaking strictly across null / check_failed gaps.
  let segCoords = [];
  const flushSegment = () => {
    if (segCoords.length >= 2) {
      const d = segCoords
        .map(([x, y], i) => `${i === 0 ? "M" : "L"}${x} ${y}`)
        .join(" ");
      children.push(svgEl("path", { d, class: "trend-line", fill: "none" }));
    }
    segCoords = [];
  };

  points.forEach((pt, idx) => {
    const x = xFor(idx);
    if (isGapPoint(pt)) {
      flushSegment();
      const midY = Number((padT + plotH * 0.5).toFixed(1));
      children.push(
        svgEl("line", {
          x1: x,
          y1: padT,
          x2: x,
          y2: padT + plotH,
          class: "trend-gap-guide",
          dataset: { gapSession: pt.session_id },
        }),
        svgEl(
          "circle",
          {
            cx: x,
            cy: midY,
            r: 5,
            class: "trend-pt-gap",
            dataset: { pointGap: "true", sessionId: pt.session_id },
          },
          svgEl("title", null, `${pt.session_id}: сбой записи (anomaly_score = null, не 0.00)`),
        ),
        svgEl(
          "text",
          { x, y: midY - 9, class: "trend-gap-lbl", "text-anchor": "middle" },
          "н/д",
        ),
      );
    } else {
      const sc = Number(pt.anomaly_score);
      const y = yFor(sc);
      segCoords.push([x, y]);
      const ptCls = pt.status === "anomaly" ? "trend-pt-anomaly" : "trend-pt-normal";
      children.push(
        svgEl(
          "circle",
          {
            cx: x,
            cy: y,
            r: pt.status === "anomaly" ? 5.5 : 4.5,
            class: ptCls,
            dataset: {
              pointGap: "false",
              sessionId: pt.session_id,
              score: sc.toFixed(2),
            },
          },
          svgEl("title", null, `${pt.session_id}: anomaly_score = ${sc.toFixed(2)} (${statusLabelRu(pt)})`),
        ),
        svgEl(
          "text",
          {
            x,
            y: Math.max(padT + 9, y - 8),
            class: "trend-val-lbl",
            "text-anchor": "middle",
          },
          sc.toFixed(2),
        ),
      );
    }

    // X-axis session & short date tick labels.
    children.push(
      svgEl(
        "text",
        { x, y: H - 18, class: "trend-x-lbl", "text-anchor": "middle" },
        String(pt.session_id || `#${idx + 1}`).slice(0, 10),
      ),
      svgEl(
        "text",
        { x, y: H - 6, class: "trend-x-sub", "text-anchor": "middle" },
        formatShortDate(pt.recorded_at),
      ),
    );
  });
  flushSegment();

  return svgEl(
    "svg",
    {
      class: "trend-svg",
      viewBox: `0 0 ${W} ${H}`,
      role: "img",
      "aria-labelledby": titleId,
      "aria-describedby": descId,
      dataset: {
        validPoints: trend.valid_points_count,
        gapPoints: trend.gap_points_count,
      },
    },
    children,
  );
}

let uidSeq = 0;

/**
 * Render the B2 anomaly_score trend chart, factual explanation, checks timeline, and tickets.
 *
 * @param {HTMLElement} container Target DOM mount node.
 * @param {object|Array} data Full VehicleHistoryResponse or chronological array of score points.
 * @param {object} [options] Optional callbacks and display configuration.
 * @param {(vehicleId: string, sessionId: string) => void} [options.onSelectSession]
 * @param {string|null} [options.activeSessionId]
 * @param {string} [options.title]
 */
export function renderTrendChart(container, data, options = {}) {
  if (!container) return;
  ensureFleetStylesheet();
  const isArrayInput = Array.isArray(data);
  const points = isArrayInput
    ? data
    : Array.isArray(data?.anomaly_score_series)
      ? data.anomaly_score_series
      : Array.isArray(data?.sessions)
        ? data.sessions
        : [];
  const vehicle = isArrayInput ? null : data?.vehicle || null;
  const vehicleId = isArrayInput ? options.vehicleId || "" : data?.vehicle_id || vehicle?.vehicle_id || "";
  const trend =
    (!isArrayInput && data?.trend && typeof data.trend === "object" ? data.trend : null) ||
    computeClientTrendSummary(points);
  const tickets = !isArrayInput && Array.isArray(data?.submitted_tickets) ? data.submitted_tickets : null;
  const { onSelectSession = null, activeSessionId = null, title = "Динамика anomaly_score" } = options;

  uidSeq += 1;
  const chartUid = `dm-trend-${uidSeq}`;

  const dirTone =
    trend.latest_check_failed || trend.direction === "insufficient_data"
      ? "warn"
      : trend.direction === "increasing" && trend.has_anomaly_in_window
        ? "danger"
        : trend.direction === "decreasing" || !trend.has_anomaly_in_window
          ? "ok"
          : "warn";

  const nodes = [
    el(
      "div",
      "row-between",
      el("h3", null, title),
      el(
        "span",
        {
          className: `pill ${dirTone}`.trim(),
          dataset: { trendDirection: trend.direction },
        },
        trend.direction_label_ru || trend.direction,
      ),
    ),
  ];

  if (!points.length) {
    nodes.push(
      el(
        "div",
        { className: "banner banner-info", dataset: { trendEmpty: "true" } },
        el("p", null, trend.explanation_ru || "История проверок по выбранному ТС отсутствует."),
        el("p", "muted", trend.no_failure_prediction_note || NO_PREDICTION_NOTE),
      ),
    );
  } else {
    const svg = buildTrendSvg(points, trend, chartUid);
    const caption = el(
      "figcaption",
      "trend-caption",
      el("p", { className: "op-text", dataset: { trendExplanation: "true" } }, trend.explanation_ru),
      el(
        "p",
        { className: "muted", dataset: { noPredictionNote: "true" } },
        trend.no_failure_prediction_note || NO_PREDICTION_NOTE,
      ),
    );
    nodes.push(el("figure", "trend-figure", svg, caption));

    if (trend.latest_check_failed) {
      nodes.push(
        el(
          "div",
          { className: "banner banner-warn", dataset: { repeatRecordingBanner: "true" } },
          "Последняя запись отбракована (сбой записи / bad): показан разрыв null, не 0.00. Повторите запись.",
        ),
      );
    }

    const listItems = points.map((pt) => {
      const gap = isGapPoint(pt);
      const scoreText = gap
        ? "Оценка: н/д (сбой записи, не 0.00)"
        : `Оценка: ${Number(pt.anomaly_score).toFixed(2)}`;
      const confVal = gap ? null : finiteOrNull(pt.confidence);
      const confText = confVal === null ? "Уверенность: н/д" : `Уверенность: ${confVal.toFixed(2)}`;
      const sqText = pt.signal_quality ? `Сигнал: ${pt.signal_quality}` : "Сигнал: н/д";
      const isCurrent = Boolean(activeSessionId && pt.session_id === activeSessionId);
      const tIds = Array.isArray(pt.ticket_ids) ? pt.ticket_ids : [];

      return el(
        "li",
        {
          className: `trend-item ${isCurrent ? "trend-item-active" : ""}`.trim(),
          dataset: {
            sessionId: pt.session_id,
            pointGap: gap ? "true" : "false",
          },
        },
        el(
          "div",
          "row-between",
          el("strong", null, `${pt.session_id} · ${formatFullDate(pt.recorded_at)}`),
          el("span", `pill ${statusPillTone(pt)}`.trim(), statusLabelRu(pt)),
        ),
        pt.anomaly_title ? el("p", "op-text", `${pt.anomaly_type || ""} — ${pt.anomaly_title}`.trim()) : null,
        el("p", "muted", `${scoreText} · ${confText} · ${sqText}`),
        tIds.length ? el("p", "muted", `Заявки ТОиР: ${tIds.join(", ")}`) : null,
        typeof onSelectSession === "function" && vehicleId
          ? el(
              "div",
              "row",
              btn(
                "btn-secondary trend-sess-btn",
                isCurrent ? "Выбрана в рабочем окне" : "Открыть запись в чате",
                () => onSelectSession(vehicleId, pt.session_id),
                { dataset: { openSession: pt.session_id } },
              ),
            )
          : null,
      );
    });

    nodes.push(
      el(
        "div",
        "stack",
        el("h4", "trend-subhead", `Проверки в окне (${points.length})`),
        el("ol", { className: "trend-list", dataset: { role: "history-checks" } }, listItems),
      ),
    );
  }

  if (tickets !== null) {
    const ticketBody = tickets.length
      ? el(
          "ul",
          { className: "trend-tickets", dataset: { role: "history-tickets" } },
          tickets.map((t) =>
            el(
              "li",
              "trend-ticket-item",
              el("strong", null, t.external_ticket_id || t.submission_id),
              el(
                "span",
                "muted",
                ` · сессия ${t.session_id || "—"} · ${t.status || "SUBMITTED"} · ${formatFullDate(t.created_at)}`,
              ),
            ),
          ),
        )
      : el("p", { className: "muted", dataset: { role: "history-tickets-empty" } }, "Подтверждённых заявок ТОиР по этому ТС нет.");

    nodes.push(
      el(
        "div",
        "stack",
        el("h4", "trend-subhead", `Заявки ТОиР (${tickets.length})`),
        ticketBody,
      ),
    );
  }

  replaceNodes(container, nodes);
}
