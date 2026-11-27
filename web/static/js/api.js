import { UNKNOWN_SUBMIT_TEXT } from "./state.js";

const CODE_MSG = Object.freeze({
  UNAUTHORIZED: "Сессия недействительна. Обновите страницу.",
  FORBIDDEN: "Доступ запрещён для текущей сессии.",
  MANUAL_PAGE_NOT_CITED: "Страница не цитировалась в диалоге. Доступны только подтверждённые источники.",
  WARNING_ACK_REQUIRED: "Отметьте подтверждение осмотра с учётом предупреждения.",
  DRAFT_VERSION_CONFLICT: "Черновик обновлён на сервере. Загружена актуальная версия.",
  DUPLICATE_SUBMISSION: "Заявка по этой записи уже отправлена.",
  SUBMISSION_OUTCOME_UNKNOWN: UNKNOWN_SUBMIT_TEXT,
  TOIR_OUTCOME_UNKNOWN: UNKNOWN_SUBMIT_TEXT,
  TOIR_REJECTED: "ТОиР отклонил заявку. Проверьте поля и повторите.",
  INSUFFICIENT_EVIDENCE: "Недостаточно процедур в руководстве по двигателю.",
  CANCEL_NOT_ALLOWED_DURING_SUBMIT: "Отмена невозможна при отправке заявки.",
  BUDGET_EXHAUSTED: "Исчерпан суточный лимит модели.",
  LLM_UNAVAILABLE: "Сервис модели временно недоступен.",
  NOT_FOUND: "Ресурс не найден.",
});

export class ApiError extends Error {
  constructor({ status = 0, code = "REQUEST_FAILED", messageRu, retryable = false, details = {}, correlationId = "" }) {
    super(messageRu);
    Object.assign(this, { name: "ApiError", status, code, messageRu, retryable: Boolean(retryable), details: details || {}, correlationId: correlationId || "" });
  }
}

export function generateCorrelationId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  const h = () => Math.floor((1 + Math.random()) * 0x10000).toString(16).slice(1);
  return `${h()}${h()}-${h()}-4${h().slice(1)}-8${h().slice(1)}-${h()}${h()}${h()}`;
}

const isRawJson = (t) => { const s = String(t || "").trim(); return (s[0] === "{" && s.at(-1) === "}") || (s[0] === "[" && s.at(-1) === "]"); };

export function resolveRussianErrorMessage(status, code, serverMsg) {
  if (code === "TOIR_OUTCOME_UNKNOWN" || code === "SUBMISSION_OUTCOME_UNKNOWN" || status === 504) return UNKNOWN_SUBMIT_TEXT;
  if (typeof serverMsg === "string" && serverMsg.trim() && !isRawJson(serverMsg)) return serverMsg.trim();
  if (code && CODE_MSG[code]) return CODE_MSG[code];
  return ({ 401: CODE_MSG.UNAUTHORIZED, 403: CODE_MSG.FORBIDDEN, 404: CODE_MSG.NOT_FOUND, 409: "Конфликт состояния сессии.", 422: "Данные не прошли проверку.", 429: "Слишком много запросов.", 502: CODE_MSG.TOIR_REJECTED, 503: CODE_MSG.LLM_UNAVAILABLE })[status] || "Не удалось выполнить запрос к серверу.";
}

export function createApiClient({ baseUrl = "", fetchImpl = globalThis.fetch } = {}) {
  let token = null;
  async function req(method, path, { body = null, auth = false, signal } = {}) {
    const cid = generateCorrelationId(), headers = { Accept: "application/json", "X-Correlation-ID": cid };
    if (auth && token) headers["X-Chat-Token"] = token;
    const init = { method, headers, signal };
    if (body != null) { headers["Content-Type"] = "application/json"; init.body = JSON.stringify(body); }
    let res;
    try { res = await fetchImpl(`${baseUrl}${path}`, init); } catch (err) {
      if (err?.name === "AbortError") throw err;
      throw new ApiError({ status: 0, code: "NETWORK_ERROR", messageRu: "Нет связи с сервером диагностики.", retryable: true, correlationId: cid });
    }
    const respCid = res.headers?.get?.("X-Correlation-ID") || cid;
    let data = null;
    try { const txt = await res.text(); if (txt) data = JSON.parse(txt); } catch {}
    if (!res.ok) {
      const code = typeof data?.code === "string" ? data.code : `HTTP_${res.status}`;
      throw new ApiError({ status: res.status, code, messageRu: resolveRussianErrorMessage(res.status, code, data?.message_ru), retryable: typeof data?.retryable === "boolean" ? data.retryable : res.status >= 500 && res.status !== 504, details: data?.details && typeof data.details === "object" ? data.details : {}, correlationId: data?.correlation_id || respCid });
    }
    return { data, status: res.status, correlationId: respCid };
  }
  const e = encodeURIComponent, arr = (d, k) => (Array.isArray(d) ? d : (d?.[k] ?? []));
  const g = async (p, auth = false) => (await req("GET", p, { auth })).data;
  const post = async (p, body = {}, opts = {}) => (await req("POST", p, { auth: true, body, ...opts })).data;
  return {
    setToken(t) { token = t || null; }, getToken: () => token,
    getHealth: () => g("/api/v1/health"),
    listVehicles: async () => arr(await g("/api/v1/vehicles"), "vehicles"),
    listSessions: async (v) => arr(await g(`/api/v1/vehicles/${e(v)}/sessions`), "sessions"),
    listFaultTypes: async () => arr(await g("/api/v1/fault-types"), "fault_types"),
    createChat: async () => { const { data } = await req("POST", "/api/v1/chats"); if (data?.chat_token) token = data.chat_token; return data; },
    getChat: (c) => g(`/api/v1/chats/${e(c)}`, true),
    selectContext: (c, vehicle_id, session_id) => post(`/api/v1/chats/${e(c)}/select`, { vehicle_id, session_id }),
    diagnose: (c, o) => post(`/api/v1/chats/${e(c)}/diagnose`, {}, o),
    sendMessage: (c, content, o) => post(`/api/v1/chats/${e(c)}/messages`, { content }, o),
    cancelTurn: (c) => post(`/api/v1/chats/${e(c)}/cancel`, {}),
    createTicketDraft: (c, o) => post(`/api/v1/chats/${e(c)}/ticket-drafts`, {}, o),
    patchTicketDraft: async (c, d, body) => (await req("PATCH", `/api/v1/chats/${e(c)}/ticket-drafts/${e(d)}`, { auth: true, body })).data,
    confirmTicketDraft: (c, d, body) => req("POST", `/api/v1/chats/${e(c)}/ticket-drafts/${e(d)}/confirm`, { auth: true, body }),
    getManualPage: (doc, p) => g(`/api/v1/manuals/${e(doc)}/pages/${e(String(p))}`, true),
  };
}
