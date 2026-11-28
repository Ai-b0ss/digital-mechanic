// Use the existing lightweight DOM test harness and the actual workspace HTML.
const prototype = FakeElement.prototype;
const appendChild = prototype.appendChild;
const removeChild = prototype.removeChild;
prototype.appendChild = function (child) {
  child.parent = this;
  return appendChild.call(this, child);
};
prototype.removeChild = function (child) {
  child.parent = null;
  return removeChild.call(this, child);
};
prototype.prepend = function (child) {
  child.parent = this;
  this.children.unshift(child);
};
prototype.replaceChildren = function (...nodes) {
  while (this.firstChild) this.removeChild(this.firstChild);
  this.append(...nodes);
};
prototype.contains = function (node) {
  for (; node; node = node.parent) if (node === this) return true;
  return false;
};
prototype.removeAttribute = function (name) { delete this.attributes[name]; };
prototype.focus = function () { if (!this.disabled) document.activeElement = this; };
prototype.matches = function (selector) {
  if (selector.startsWith("#")) return this.id === selector.slice(1);
  if (selector.startsWith(".")) return this.classList.contains(selector.slice(1));
  if (selector === '[role="tab"][data-nav-target]') return this.getAttribute("role") === "tab";
  if (selector.startsWith("[")) return this.getAttribute(selector.slice(1, -1)) !== null;
  return this.tagName === selector.toUpperCase();
};
prototype.closest = function (selector) {
  for (let node = this; node; node = node.parent) if (node.matches(selector)) return node;
  return null;
};
prototype.querySelectorAll = function (selector) {
  const target = selector.split(" ").at(-1);
  return this.findAll((node) => node !== this && node.matches(target));
};
prototype.querySelector = function (selector) { return this.querySelectorAll(selector)[0] || null; };
Object.defineProperties(prototype, {
  isConnected: {get() { return root.contains(this); }},
  options: {get() { return this.children.filter((node) => node.tagName === "OPTION"); }},
  classList: {set(list) {
    list.add = (name) => list.toggle(name, true);
    list.remove = (name) => list.toggle(name, false);
    Object.defineProperty(this, "classList", {value: list});
  }},
});

function build([tag, attributes, children]) {
  const node = new FakeElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    node.setAttribute(name, value ?? "");
    if (name === "class") node.className = value;
    if (name === "value") node.value = value;
    if (name.startsWith("data-")) {
      const key = name.slice(5).replace(/-([a-z])/g, (_, letter) => letter.toUpperCase());
      node.dataset[key] = value;
    }
  }
  for (const child of children) {
    node.appendChild(typeof child === "string" ? document.createTextNode(child) : build(child));
  }
  return node;
}
const root = build(HTML_TREE);
const $ = (id) => root.querySelector("#" + id);
Object.assign(document, {
  querySelector: (selector) => root.querySelector(selector),
  querySelectorAll: (selector) => root.querySelectorAll(selector),
  getElementById: $,
  activeElement: root,
  readyState: "complete",
  addEventListener: (event, listener) => root.addEventListener(event, listener),
});
globalThis.HTMLElement = globalThis.Element = FakeElement;
globalThis.window = globalThis;
const storage = () => ({
  values: new Map(),
  getItem(key) { return this.values.get(key) ?? null; },
  setItem(key, value) { this.values.set(key, value); },
  removeItem(key) { this.values.delete(key); },
});
globalThis.sessionStorage = storage();
globalThis.localStorage = storage();

const vehicles = ["A", "B", "C", "EMPTY"].map((vehicle) => ({
  vehicle_id: vehicle,
  model: "Машина " + vehicle,
  engine_model: "Двигатель " + vehicle,
  session_count: vehicle === "EMPTY" ? 0 : 2,
}));
const sessions = (vehicle) => vehicle === "EMPTY" ? [] : [1, 2].map((i) => ({
  vehicle_id: vehicle, session_id: vehicle + i, status: "normal",
}));
const requests = [];
const gates = [];
const snapshots = new Map();
let server = {
  chat_id: "chat", vehicle_id: null, session_id: null, state: "IDLE", context_version: 1, messages: [],
};
const response = (data, status = 200) => new Response(JSON.stringify(data), { status });
const queued = (match) => {
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  gates.push({match, gate});
  return release;
};
let failedMessage = false;
globalThis.fetch = async (path, init = {}) => {
  const request = {path, body: init.body ? JSON.parse(init.body) : null, headers: init.headers};
  requests.push(request);
  const i = gates.findIndex((g) => g.match(request));
  if (i >= 0) {
    const [entry] = gates.splice(i, 1);
    const override = await entry.gate;
    if (override) return override;
  }
  if (path.endsWith("/health")) return response({status: "ok", capabilities: {}});
  if (path.endsWith("/vehicles")) return response({vehicles});
  if (path.endsWith("/fault-types")) return response({fault_types: []});
  if (path.endsWith("/auth/session")) return response(server);
  if (path.endsWith("/sessions")) return response({sessions: sessions(path.split("/").at(-2))});
  if (path.endsWith("/select")) {
    const {vehicle_id, session_id} = request.body;
    const saved = snapshots.get(session_id);
    server = {...server, ...saved, vehicle_id, session_id, context_version: server.context_version + 1,
      state: saved?.state ?? "SELECTED", diagnosis: saved?.diagnosis ?? null, messages: saved?.messages ?? []};
    return response(server);
  }
  if (path.endsWith("/diagnose")) {
    request.activePair = [server.vehicle_id, server.session_id];
    const diagnosis = {status: "normal", signal_quality: "good"};
    const content = "Диагноз " + server.session_id;
    server = {...server, state: "NORMAL", diagnosis, messages: [{role: "assistant", content}]};
    snapshots.set(server.session_id, server);
    return response({state: server.state, context_version: server.context_version, diagnosis, content});
  }
  if (path.endsWith("/messages")) {
    if (failedMessage) throw new TypeError("Network unavailable");
    return response({state: server.state, context_version: server.context_version, content: "Ответ"});
  }
  throw new Error("Unmapped request: " + path);
};
const tick = () => new Promise((resolve) => setImmediate(resolve));
const start = async () => { await import(JS_ROOT + "main.js"); await tick(); };
const change = (id, value) => { $(id).value = value; $(id).dispatch("change"); };
const click = (id) => { if (!$(id).disabled) $(id).dispatch("click"); };
const input = (value) => { $("chat-input").value = value; $("chat-input").dispatch("input"); };
const send = () => $("chat-form").dispatch("submit");
const quick = () => $("quick-prompts").dispatch("click", {target: $("quick-prompts").querySelector("button")});
const byEndpoint = (endpoint) => requests.filter((request) => request.path.endsWith("/" + endpoint));
