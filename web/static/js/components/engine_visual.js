import { ENGINES, CODE_TO_ZONE, CODE_TITLES_V6 } from "./engine_data.js";

/* Engine visualization (TGK v4). Pure view: fault code comes from server diagnosis, labels from
 * GET /api/v1/fault-types (with canonical v6 fallback). Hidden/external/inapplicable mechanisms
 * are never drawn as confirmed damage locations. */
const SVG_NS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs = {}) => {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  return n;
};
const h = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};

const preloadedViews = new Set();
function preloadEngineViews(engine) {
  if (!engine?.views || typeof Image === "undefined") return;
  for (const v of Object.values(engine.views)) {
    if (!v?.img || preloadedViews.has(v.img)) continue;
    preloadedViews.add(v.img);
    const pre = new Image();
    pre.src = v.img;
  }
}

export function isCodeApplicable(code, engine) {
  if (!engine || !code) return true;
  if (code === "F07") return false;
  if (code === "F08" && engine.fuelKind !== "diesel") return false;
  if (code === "F09" && !engine.turbocharged) return false;
  if (code === "F11" && !engine.hasEgr) return false;
  if ((code === "F12" || code === "F13") && engine.fuelKind !== "gasoline") return false;
  if (code === "F14" && !engine.hasTimingChain) return false;
  return true;
}

export function resolveVisualization(designation, fault, faultTypes = []) {
  const engine = ENGINES.get(designation) || null;
  if (!engine) return { engine: null, viewKey: null, view: null, zone: null, hasInset: false, faultInfo: null };
  const defKey = engine.defaultView || "default";
  const defView = engine.views[defKey];
  const code = String(fault?.code || "").trim().toUpperCase();
  const catalogTitle = faultTypes.find((f) => f.code === code)?.title || fault?.title || fault?.name || CODE_TITLES_V6[code] || code;
  const base = { engine, viewKey: defKey, view: defView, zone: null, hasInset: false, faultInfo: null };
  if (!code) {
    if (fault?.active) {
      return { ...base, faultInfo: { code: "", zone: null, inapplicable: false, label: catalogTitle || "Требуется очная локализация узла", note: "Код узла не указан — требуется очная локализация" } };
    }
    return base;
  }
  if (!Object.hasOwn(CODE_TO_ZONE, code)) {
    return { ...base, faultInfo: { code, zone: null, inapplicable: false, label: catalogTitle, note: "Требуется очная локализация узла" } };
  }
  const zoneKey = CODE_TO_ZONE[code];
  if (!zoneKey) {
    return { ...base, faultInfo: { code, zone: null, inapplicable: false, label: catalogTitle, note: "Узел вне блока двигателя — подсветка не показывается" } };
  }
  if (!isCodeApplicable(code, engine)) {
    return { ...base, faultInfo: { code, zone: null, inapplicable: true, label: catalogTitle, note: "Не применимо к данному двигателю — подсветка не показывается" } };
  }
  const raw = engine.zones[zoneKey];
  if (!raw || raw.hidden || !raw.path) {
    return { ...base, faultInfo: { code, zone: null, inapplicable: false, label: catalogTitle, note: raw?.reason || "Узел не виден на изображении — место не показывается" } };
  }
  const viewKey = engine.views[raw.view] ? raw.view : defKey;
  return {
    engine,
    viewKey,
    view: engine.views[viewKey],
    zone: raw,
    hasInset: true,
    faultInfo: {
      code,
      zone: zoneKey,
      inapplicable: false,
      label: raw.label || catalogTitle,
      note: raw.insetNote || "Предполагаемая зона по акустике · увеличенный фрагмент ДВС",
    },
  };
}

if (typeof globalThis.window !== "undefined") {
  globalThis.window.__dmEngineVisualization = Object.freeze({
    resolve: resolveVisualization,
    engines: [...ENGINES.keys()],
    viewsFor: (designation) => Object.keys(ENGINES.get(designation)?.views || {}),
    faultCatalog: Object.fromEntries(Object.entries(CODE_TO_ZONE).map(([k, z]) => [k, [z, CODE_TITLES_V6[k] || k]])),
    isApplicable: (designation, code) => isCodeApplicable(String(code || "").trim().toUpperCase(), ENGINES.get(designation) || null),
  });
}

function pathBox(path, z) {
  const nums = (path.match(/-?\d+(?:\.\d+)?/g) || []).map(Number);
  let x0 = z.x - 100, x1 = z.x + 100, y0 = z.y - 70, y1 = z.y + 70;
  if (nums.length >= 4) {
    x0 = y0 = Infinity; x1 = y1 = -Infinity;
    for (let i = 0; i + 1 < nums.length; i += 2) {
      x0 = Math.min(x0, nums[i]); x1 = Math.max(x1, nums[i]);
      y0 = Math.min(y0, nums[i + 1]); y1 = Math.max(y1, nums[i + 1]);
    }
  }
  return { x0, x1, y0, y1 };
}

const pulseGroup = (z, fillOpacity, strokeW) => {
  const g = svg("g", { class: "fault-surface-pulse" });
  g.append(
    svg("path", { d: z.path, fill: "#E30613", "fill-opacity": fillOpacity, "fill-rule": "evenodd", class: "fault-zone-glow" }),
    svg("path", { d: z.path, fill: "none", stroke: "#FF2A36", "stroke-width": strokeW, "stroke-linejoin": "round", "stroke-opacity": 0.92, class: "fault-zone-ring" }),
  );
  return g;
};

export function renderEngineVisual(box, st) {
  if (!box) return;
  const veh = st.vehicles.find((v) => v.vehicle_id === st.vehicleId) || null;
  const d = st.diagnosis;
  const blocked = st.state === "RECORDING_FAILURE" || st.state === "NORMAL" || st.state === "SERVICE_ERROR" || st.state === "CANCELLED" || d?.status === "check_failed" || d?.signal_quality === "bad";
  const active = !blocked && d?.status === "anomaly" && Boolean(d.anomaly_type);
  const designation = veh?.engine_model || null;
  const key = JSON.stringify([designation, active ? d.anomaly_type : null, st.state || "", (st.faultTypes || []).length]);
  if (box.dataset.renderKey === key && box.firstChild) return;
  box.dataset.renderKey = key;
  box.replaceChildren();
  box.hidden = false;

  if (!veh) {
    const empty = h("div", "engine-empty-card");
    empty.append(
      h("h3", "engine-empty-title", "Двигатель не выбран"),
      h("p", "engine-empty", "Выберите транспортное средство и запись, чтобы увидеть компоновку двигателя."),
    );
    box.append(empty);
    return;
  }

  const vis = resolveVisualization(designation, active ? { active: true, code: d.anomaly_type, title: d.anomaly_title } : null, st.faultTypes);
  if (!vis.engine) {
    const empty = h("div", "engine-empty-card");
    empty.append(h("h3", "engine-empty-title", designation || "Двигатель"), h("p", "engine-empty", `Изображение двигателя ${designation} не подключено.`));
    box.append(empty);
    return;
  }

  preloadEngineViews(vis.engine);
  const { engine, view, zone: z, faultInfo } = vis;
  const stage = h("div", z ? "engine-stage engine-visual-stage has-inset" : "engine-stage engine-visual-stage");
  Object.assign(stage.dataset, {
    engine: designation,
    view: vis.viewKey,
    faultCode: faultInfo?.code || "",
    zone: faultInfo?.zone || "",
    approximate: z?.approximate ? "true" : "false",
  });
  const canvas = h("div", "engine-canvas engine-canvas-box");
  const alt = `Двигатель ${designation} (${engine.type}) — ${view.label}`;

  const photo = h("img", z ? "engine-photo hidden" : "engine-photo");
  photo.src = view.img;
  photo.alt = alt;
  if (view.provenance) photo.title = view.provenance;

  if (z) {
    photo.hidden = true;
    canvas.append(photo);
    const vb = { x: 260, y: 20, w: 1120, h: 860 }, pinY = vb.y + vb.h / 2, edge = vb.x + vb.w;
    const s = svg("svg", {
      viewBox: `${vb.x} ${vb.y} ${vb.w} ${vb.h}`,
      preserveAspectRatio: "xMaxYMid meet",
      class: "engine-svg engine-cad-svg",
      role: "img",
      "aria-label": `${alt}. Предполагаемый узел: ${faultInfo.label}`,
    });
    s.append(svg("image", { href: view.img, x: 0, y: 0, width: 1600, height: 900, preserveAspectRatio: "xMidYMid meet" }));
    const dy = pinY - z.y;
    const elbow = Math.max(z.x + 24, Math.min(edge - 52, Math.max(z.x + 58, z.x + Math.round(Math.abs(dy) * 0.72))));
    const pts = `${z.x},${z.y} ${elbow},${pinY} ${edge},${pinY}`;
    const main = pulseGroup(z, 0.46, 3.4);
    const leader = svg("g", { class: "fault-leader fault-leader-group" });
    leader.append(
      svg("polyline", { points: pts, fill: "none", stroke: "rgba(255,255,255,.92)", "stroke-width": 6.5, "stroke-linejoin": "round" }),
      svg("polyline", { points: pts, fill: "none", stroke: "#111", "stroke-width": 2.6, "stroke-linejoin": "round" }),
      svg("circle", { cx: z.x, cy: z.y, r: 7.5, fill: "#E30613", stroke: "#fff", "stroke-width": 2.5 }),
    );
    s.append(main, leader);
    canvas.append(s);

    const b = pathBox(z.path, z);
    const pad = z.cropPad || 1.48;
    const cw = Math.max(340, Math.min(780, Math.round(Math.max((b.x1 - b.x0 || 80) * pad, (b.y1 - b.y0 || 60) * pad * 1.5))));
    const ch = Math.round(cw * 2 / 3);
    const cx = Math.max(0, Math.min(1600 - cw, Math.round((b.x0 + b.x1) / 2 - cw / 2)));
    const cy = Math.max(0, Math.min(900 - ch, Math.round((b.y0 + b.y1) / 2 - ch / 2)));
    const inset = h("aside", "engine-inset engine-detail-inset");
    inset.setAttribute("aria-label", `Увеличенный фрагмент предполагаемого узла ${faultInfo.code}: ${faultInfo.label}`);
    const head = h("div", "engine-inset-head");
    head.append(h("span", "engine-code engine-fault-code", faultInfo.code), h("span", "engine-scale engine-inset-scale mono", `×${(1120 / cw).toFixed(1)} · фрагмент`));
    const zoom = h("div", "engine-zoom engine-inset-zoom");
    const zs = svg("svg", { viewBox: `${cx} ${cy} ${cw} ${ch}`, class: "engine-zoom-svg engine-inset-zoom-svg", "aria-hidden": "true" });
    const zp = pulseGroup(z, 0.42, 2.4);
    zs.append(svg("image", { href: view.img, x: 0, y: 0, width: 1600, height: 900 }), zp);
    zoom.append(zs);
    const body = h("div", "engine-inset-body");
    body.append(h("div", "engine-label engine-fault-label", faultInfo.label), h("div", "engine-note engine-inset-note", faultInfo.note));
    inset.append(head, zoom, body);
    stage.append(canvas, inset);

    // Overlays stay hidden until the angle photo decodes so no red mask floats over an empty canvas.
    const overlays = [main, leader, zp];
    if (photo.complete && photo.naturalWidth > 0) {
      stage.dataset.imageReady = "true";
    } else {
      stage.dataset.imageReady = "false";
      overlays.forEach((g) => { g.style.visibility = "hidden"; });
      const reveal = () => {
        if (!stage.isConnected) return;
        overlays.forEach((g) => { g.style.visibility = ""; });
        stage.dataset.imageReady = "true";
      };
      photo.addEventListener("load", () => {
        if (typeof photo.decode === "function") photo.decode().catch(() => {}).finally(reveal);
        else reveal();
      }, { once: true });
      photo.addEventListener("error", () => { stage.dataset.imageReady = "error"; }, { once: true });
    }
  } else {
    canvas.append(photo);
    stage.append(canvas);
    if (photo.complete && photo.naturalWidth > 0) stage.dataset.imageReady = "true";
    else {
      stage.dataset.imageReady = "false";
      photo.addEventListener("load", () => { if (stage.isConnected) stage.dataset.imageReady = "true"; }, { once: true });
      photo.addEventListener("error", () => { if (stage.isConnected) stage.dataset.imageReady = "error"; }, { once: true });
    }
    if (faultInfo) {
      const n = h("div", "engine-neutral engine-fault-callout is-neutral");
      if (faultInfo.code) n.append(h("span", "engine-code engine-fault-code", faultInfo.code));
      n.append(h("span", "engine-label engine-fault-label", `${faultInfo.label} — ${faultInfo.note}`));
      stage.append(n);
    }
  }

  const passport = h("div", "engine-passport engine-passport-bar");
  passport.append(
    h("h3", "engine-passport-title", designation),
    h("span", "engine-passport-meta", `${engine.type} · ${engine.arrangement} · порядок ${engine.firing}`),
  );
  const auth = engine.views[vis.viewKey]?.authenticity;
  if (auth && auth !== "exact") {
    passport.append(h("span", "engine-passport-meta", auth === "family_only" ? "Изображение семейства двигателей" : "Изображение силового агрегата семейства"));
  }
  box.append(stage, passport);
}
