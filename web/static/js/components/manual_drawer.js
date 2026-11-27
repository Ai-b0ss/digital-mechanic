import { clearNode, el } from "../state.js";

function renderTable(tbl) {
  const rows = Array.isArray(tbl?.rows) ? tbl.rows : (Array.isArray(tbl) ? tbl : []);
  if (!rows.length) return null;
  const t = el("table", "manual-table");
  if (Array.isArray(tbl?.headers) && tbl.headers.length) t.appendChild(el("thead", null, el("tr", null, tbl.headers.map((h) => el("th", { scope: "col" }, String(h ?? ""))))));
  t.appendChild(el("tbody", null, rows.filter(Array.isArray).map((r) => el("tr", null, r.map((c) => el("td", null, String(c ?? "")))))));
  return el("div", "tbl-wrap", t);
}

export function renderManualDrawer(bodyEl, view, { onRetry = () => {} } = {}) {
  clearNode(bodyEl);
  if (!view || view.status === "idle") return bodyEl.appendChild(el("p", "muted", "Нажмите «По руководству (стр. N)» для просмотра страницы."));
  if (view.status === "loading") return bodyEl.appendChild(el("div", { className: "turn-progress", role: "status" }, el("span", { className: "spinner", "aria-hidden": "true" }), el("span", null, `Загрузка стр. ${view.pdfPage}...`)));
  if (view.status === "error") {
    const denied = view.error?.code === "MANUAL_PAGE_NOT_CITED";
    bodyEl.appendChild(el("div", { className: `banner ${denied ? "banner-warn" : "banner-danger"}`, role: "alert" },
      el("strong", null, denied ? "Доступ ограничен подтверждёнными ссылками" : "Ошибка загрузки страницы"),
      el("p", null, view.error?.messageRu || "Не удалось загрузить страницу.")
    ));
    if (!denied && view.documentId && view.pdfPage) bodyEl.appendChild(el("button", { type: "button", className: "btn btn-secondary", onClick: () => onRetry(view.documentId, view.pdfPage, view.quote) }, "Повторить"));
    return;
  }
  const p = view.page;
  if (!p) return;
  bodyEl.appendChild(el("div", "diag-sec",
    el("div", "conflict-doc", p.manual_citation || p.manual || view.documentId),
    el("div", "row", el("span", "pill", `Стр. ${p.pdf_page}`), p.engine_group ? el("span", "pill", `Группа ${p.engine_group}`) : null, p.extraction_mode ? el("span", "pill", `Режим: ${p.extraction_mode}`) : null)
  ));
  if (p.numeric_norms_eligible === false) bodyEl.appendChild(el("div", "banner banner-warn", "Точность распознавания цифр снижена — сверьте допуски по оригиналу."));
  if (p.has_visual_diagram) bodyEl.appendChild(el("div", "banner banner-info", `На странице есть рисунок${Array.isArray(p.diagram_labels) && p.diagram_labels.length ? ` (${p.diagram_labels.join(", ")})` : ""}. Сверьте схему по стр. ${p.pdf_page}.`));
  if (view.quote) bodyEl.appendChild(el("div", "banner banner-info", el("strong", null, "Цитата: "), view.quote));
  bodyEl.appendChild(el("div", "diag-sec", el("h3", null, "Текст страницы"), el("div", "manual-excerpt", p.text || "Текст отсутствует.")));
  if (Array.isArray(p.tables) && p.tables.length) {
    const box = el("div", "diag-sec", el("h3", null, "Таблицы"), p.tables.map(renderTable));
    if (box.childNodes.length > 1) bodyEl.appendChild(box);
  }
}
