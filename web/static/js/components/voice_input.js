import { clearNode, el } from "../state.js";

const ERR_RU = { "not-allowed": "Нет доступа к микрофону. Введите текст.", "service-not-allowed": "Распознавание отключено. Введите текст.", "no-speech": "Речь не распознана. Введите текст.", "audio-capture": "Микрофон не найден. Введите текст.", network: "Сбой сети. Введите текст.", aborted: "Голосовой ввод отменён." };
const CMDS = [["cancel", /^(отмен(?:а|и|ить)|стоп|останови(?:ть)?)$/], ["clear", /^(очист(?:и|ить)|сотри|стереть|удали(?:ть)?\s+текст)$/], ["diagnose", /^(?:запусти(?:ть)?\s+)?(?:провер(?:ь|ить|ка)|диагностик[ау])(?:\s+(?:запись|машину|двигатель))?$/], ["open_draft", /^(?:открой|покажи|подготовь)?\s*(?:черновик(?:\s+заявки)?|заявк[уа])$/]];

export const getSpeechRecognitionCtor = (w = globalThis.window) => (w ? (w.SpeechRecognition || w.webkitSpeechRecognition || null) : null);
export const isSpeechRecognitionSupported = (w = globalThis.window) => typeof getSpeechRecognitionCtor(w) === "function";
export const normalizeVoiceText = (s) => String(s || "").toLowerCase().replaceAll("ё", "е").replace(/[.,!?;:«»"()—-]+/g, " ").replace(/\s+/g, " ").trim();
export function matchVoiceCommand(raw) { const n = normalizeVoiceText(raw); for (const [c, r] of CMDS) if (n && r.test(n)) return c; return null; }

export function createVoiceController({ enabled = false, buttonEl = null, panelEl = null, win = globalThis.window, onTranscript = () => {}, onCommand = () => {}, onEvent = () => {} } = {}) {
  const Ctor = enabled ? getSpeechRecognitionCtor(win) : null;
  let consent = false, listening = false, rec = null;
  const emit = (type, d = {}) => onEvent({ type, ...d });
  const show = (nodes, recMode = false) => { if (!panelEl) return; clearNode(panelEl); panelEl.classList.toggle("voice-rec", recMode); panelEl.hidden = !nodes.length; panelEl.append(...nodes); };
  const sync = () => { if (buttonEl) { buttonEl.setAttribute("aria-pressed", String(listening)); buttonEl.textContent = listening ? "Стоп" : "Голос"; } };

  if (!Ctor) {
    if (buttonEl) buttonEl.hidden = true;
    show([]); emit("unsupported", { enabled });
    return { isAvailable: false, isListening: () => false, trigger: () => emit("unsupported", { enabled }), acceptPrivacy() {}, cancel() {}, destroy() {} };
  }
  if (buttonEl) { buttonEl.hidden = false; sync(); }

  const cancel = () => { const a = rec; listening = false; rec = null; sync(); show([]); try { a?.abort?.(); } catch {} emit("cancel"); };
  const cBtn = () => el("div", "row", el("button", { type: "button", className: "btn btn-danger", onClick: cancel }, "Отменить"));
  const fail = (errorCode, messageRu) => { listening = false; rec = null; sync(); show([el("div", null, messageRu)]); emit("error", { errorCode, messageRu }); };

  function start() {
    if (listening) return;
    rec = new Ctor();
    Object.assign(rec, { lang: "ru-RU", continuous: false, interimResults: true, maxAlternatives: 1 });
    rec.onstart = () => { listening = true; sync(); show([el("div", null, "Запись голоса (ru-RU). Назовите вопрос или команду."), cBtn()], true); emit("start"); };
    rec.onresult = (ev) => {
      let interim = "", fin = "";
      for (let i = ev?.resultIndex || 0, l = ev?.results || []; i < l.length; i += 1) { const t = l[i]?.[0]?.transcript || ""; if (l[i]?.isFinal) fin += t; else interim += t; }
      if (interim.trim()) { show([el("div", null, `Распознавание: ${interim.trim()}`), cBtn()], true); emit("interim", { text: interim.trim() }); }
      if (fin.trim()) { const text = fin.trim(), command = matchVoiceCommand(text); emit("result", { text, command }); if (command) onCommand(command, text); else onTranscript(text); }
    };
    rec.onerror = (ev) => { const c = ev?.error || "unknown"; fail(c, ERR_RU[c] || "Не удалось распознать речь. Введите текст."); };
    rec.onend = () => { const was = listening; listening = false; rec = null; sync(); if (was) show([]); emit("end"); };
    try { rec.start(); } catch { fail("start_failed", "Не удалось запустить голос. Введите текст."); }
  }

  const acceptPrivacy = () => { consent = true; emit("privacy_accepted"); start(); };
  const trigger = () => {
    if (listening) return cancel();
    if (!consent) {
      show([el("div", null, "Голосовой ввод использует службу распознавания речи браузера (ru-RU). Аудио двигателя не отправляется; заявки голосом не подтверждаются."), el("div", "row", el("button", { type: "button", className: "btn btn-primary", onClick: acceptPrivacy }, "Продолжить"), el("button", { type: "button", className: "btn btn-secondary", onClick: cancel }, "Текст"))]);
      return emit("privacy_prompt");
    }
    start();
  };
  buttonEl?.addEventListener("click", trigger);
  return { isAvailable: true, isListening: () => listening, trigger, acceptPrivacy, cancel, destroy() { cancel(); buttonEl?.removeEventListener("click", trigger); } };
}
