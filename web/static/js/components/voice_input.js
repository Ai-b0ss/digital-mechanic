import { btn, clearNode, el } from "../state.js";

const ER={"not-allowed":"Нет доступа к микрофону. Введите текст.","service-not-allowed":"Распознавание отключено. Введите текст.","no-speech":"Речь не распознана. Введите текст.","audio-capture":"Микрофон не найден. Введите текст.",network:"Сбой сети. Введите текст.",aborted:"Ввод отменён."};
const CM=[["cancel",/^(отмен(?:а|и|ить)|стоп|останови(?:ть)?)$/],["clear",/^(очист(?:и|ить)|сотри|стереть|удали(?:ть)?\s+текст)$/],["diagnose",/^(?:запусти(?:ть)?\s+)?(?:провер(?:ь|ить|ка)|диагностик[ау])(?:\s+(?:запись|машину|двигатель))?$/],["open_draft",/^(?:открой|покажи|подготовь)?\s*(?:черновик(?:\s+заявки)?|заявк[уа])$/]];

export const getSpeechRecognitionCtor=(w=globalThis.window)=>(w?(w.SpeechRecognition||w.webkitSpeechRecognition||null):null);
export const isSpeechRecognitionSupported=(w=globalThis.window)=>typeof getSpeechRecognitionCtor(w)==="function";
export const normalizeVoiceText=(s)=>String(s||"").toLowerCase().replaceAll("ё","е").replace(/[.,!?;:«»"()—-]+/g," ").replace(/\s+/g," ").trim();
export function matchVoiceCommand(raw){const n=normalizeVoiceText(raw);for(const[c,r]of CM)if(n&&r.test(n))return c;return null;}

export function createVoiceController({enabled=false,buttonEl=null,panelEl=null,win=globalThis.window,onTranscript=()=>{},onCommand=()=>{},onEvent=()=>{}}={}){
  const Ctor=enabled?getSpeechRecognitionCtor(win):null;
  let ok=false,on=false,rec=null;
  const em=(type,d={})=>onEvent({type,...d});
  const sh=(ns,rm=false)=>{if(!panelEl)return;clearNode(panelEl);panelEl.classList.toggle("voice-rec",rm);panelEl.hidden=!ns.length;panelEl.append(...ns);};
  const sy=()=>{if(buttonEl){buttonEl.setAttribute("aria-pressed",String(on));buttonEl.textContent=on?"Стоп":"Голос";}};
  if(!Ctor){if(buttonEl)buttonEl.hidden=true;sh([]);em("unsupported",{enabled});return{isAvailable:false,isListening:()=>false,trigger:()=>em("unsupported",{enabled}),acceptPrivacy(){},cancel(){},destroy(){}};}
  if(buttonEl){buttonEl.hidden=false;sy();}

  const cancel=()=>{const a=rec;on=false;rec=null;sy();sh([]);try{a?.abort?.();}catch{}em("cancel");};
  const cb=()=>el("div","row",btn("btn-danger","Отменить",cancel));
  const fail=(errorCode,messageRu)=>{on=false;rec=null;sy();sh([el("div",null,messageRu)]);em("error",{errorCode,messageRu});};
  function start(){
    if(on)return;
    rec=new Ctor();
    Object.assign(rec,{lang:"ru-RU",continuous:false,interimResults:true,maxAlternatives:1});
    rec.onstart=()=>{on=true;sy();sh([el("div",null,"Запись голоса (ru-RU)."),cb()],true);em("start");};
    rec.onresult=(ev)=>{
      let im="",fn="";
      for(let i=ev?.resultIndex||0,l=ev?.results||[];i<l.length;i+=1){const t=l[i]?.[0]?.transcript||"";if(l[i]?.isFinal)fn+=t;else im+=t;}
      if(im.trim()){sh([el("div",null,`Распознавание: ${im.trim()}`),cb()],true);em("interim",{text:im.trim()});}
      if(fn.trim()){const text=fn.trim(),command=matchVoiceCommand(text);em("result",{text,command});if(command)onCommand(command,text);else onTranscript(text);}
    };
    rec.onerror=(ev)=>{const c=ev?.error||"unknown";fail(c,ER[c]||"Сбой распознавания. Введите текст.");};
    rec.onend=()=>{const w=on;on=false;rec=null;sy();if(w)sh([]);em("end");};
    try{rec.start();}catch{fail("start_failed","Не удалось запустить голос. Введите текст.");}
  }
  const acceptPrivacy=()=>{ok=true;em("privacy_accepted");start();};
  const trigger=()=>{
    if(on)return cancel();
    if(!ok){sh([el("div",null,"Голосовой ввод использует службу распознавания речи браузера (ru-RU). Заявки голосом не подтверждаются."),el("div","row",btn("btn-primary","Продолжить",acceptPrivacy),btn("btn-secondary","Текст",cancel))]);return em("privacy_prompt");}
    start();
  };
  buttonEl?.addEventListener("click",trigger);
  return{isAvailable:true,isListening:()=>on,trigger,acceptPrivacy,cancel,destroy(){cancel();buttonEl?.removeEventListener("click",trigger);}};
}
