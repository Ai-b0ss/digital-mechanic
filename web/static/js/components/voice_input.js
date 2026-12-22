import { btn, clearNode, el } from "../state.js";
import * as I from "./inspection_panel.js";

const CM=[["cancel",/^(отмен(?:а|и|ить)|стоп|останови(?:ть)?)$/],["clear",/^(очист(?:и|ить)|сотри|стереть|удали(?:ть)?\s+текст)$/],["diagnose",/^(?:запусти(?:ть)?\s+)?(?:провер(?:ь|ить|ка)|диагностик[ау])(?:\s+(?:запись|машину|двигатель))?$/],["open_draft",/^(?:открой|покажи|подготовь)?\s*(?:черновик(?:\s+заявки)?|заявк[уа])$/]];
export const {inspectVoiceCapability,isBlockedVoiceSubmitCommand,probeMicrophonePermission}=I;
export const getSpeechRecognitionCtor=(w=globalThis.window)=>(w?(w.SpeechRecognition||w.webkitSpeechRecognition||null):null);
export const isSpeechRecognitionSupported=(w=globalThis.window)=>typeof getSpeechRecognitionCtor(w)==="function";
export const normalizeVoiceText=I.normalizeVoicePhrase;
export function matchVoiceCommand(raw){const n=normalizeVoiceText(raw);for(const[c,r]of CM)if(n&&r.test(n))return c;return null;}

export function createVoiceController({enabled=false,buttonEl=null,panelEl=null,win=globalThis.window,doc=globalThis.document,onTranscript=()=>{},onCommand=()=>{},onEvent=()=>{}}={}){
  const cap=I.inspectVoiceCapability({enabled,win,doc}),Ctor=cap.canDictate?getSpeechRecognitionCtor(win):null;
  let ok=false,on=false,rec=null,keep=false,perm="unknown";
  const em=(type,d={})=>onEvent({type,...d});
  const sh=(ns,rm=false)=>{if(!panelEl)return;clearNode(panelEl);panelEl.classList.toggle("voice-rec",rm);panelEl.hidden=!ns.length;panelEl.append(...ns);};
  const sy=()=>{if(!buttonEl)return;buttonEl.setAttribute("aria-pressed",String(on));buttonEl.classList?.toggle?.("is-listening",on);if(buttonEl.dataset)buttonEl.dataset.voiceState=on?"listening":"idle";const lb=buttonEl.querySelector?.(".voice-button-label");if(lb)lb.textContent=on?"Стоп":"Голос";else buttonEl.textContent=on?"Стоп":"Голос";};
  const notify=(m)=>{keep=true;sh([el("div",null,m),el("div","row",btn("btn-secondary","Понятно",()=>{keep=false;sh([]);}))]);};
  if(!Ctor)return I.createUnsupportedVoiceHandle({enabled,cap,buttonEl,notify,sh,em});
  if(buttonEl){buttonEl.hidden=false;sy();}
  if(cap.permissionsApiSupported)win.navigator.permissions.query({name:"microphone"}).then((s)=>{if(typeof s?.state==="string")perm=s.state;if(s&&"onchange"in s)s.onchange=()=>{if(typeof s.state==="string")perm=s.state;};}).catch(()=>{});

  const cancel=()=>{const a=rec;on=false;rec=null;keep=false;sy();sh([]);try{a?.abort?.();}catch{}em("cancel");};
  const cb=()=>el("div","row",btn("btn-danger","Отменить",cancel));
  const fail=(errorCode,messageRu)=>{on=false;rec=null;keep=true;sy();sh([el("div",null,messageRu)]);em("error",{errorCode,messageRu});};
  function start(){
    if(on)return;
    if(perm==="denied")return fail("not-allowed",I.VOICE_ERRORS["not-allowed"]);
    if(win?.navigator?.onLine===false)return fail("network",I.VOICE_ERRORS.network||"Нет подключения к сети для голосового ввода браузера.");
    keep=false;rec=new Ctor();
    Object.assign(rec,{lang:"ru-RU",continuous:false,interimResults:true,maxAlternatives:1});
    rec.onstart=()=>{on=true;sy();sh([el("div",null,I.VOICE_MESSAGES.listening),cb()],true);em("start");};
    rec.onresult=(ev)=>{
      let im="",fn="";
      for(let i=ev?.resultIndex||0,l=ev?.results||[];i<l.length;i+=1){const t=l[i]?.[0]?.transcript||"";if(l[i]?.isFinal)fn+=t;else im+=t;}
      if(im.trim()){sh([el("div",null,`Распознавание: ${im.trim()}`),cb()],true);em("interim",{text:im.trim()});}
      if(fn.trim()){
        const text=fn.trim();
        if(I.isBlockedVoiceSubmitCommand(text)){notify(I.VOICE_MESSAGES.submitBlocked);em("submit_blocked",{text,messageRu:I.VOICE_MESSAGES.submitBlocked});return;}
        const command=matchVoiceCommand(text);em("result",{text,command});
        if(command)onCommand(command,text);else onTranscript(text);
      }
    };
    rec.onerror=(ev)=>{const c=ev?.error||"unknown";fail(c,I.VOICE_ERRORS[c]||I.VOICE_MESSAGES.unknownError);};
    rec.onend=()=>{const w=on;on=false;rec=null;sy();if(w&&!keep)sh([]);keep=false;em("end");};
    try{rec.start();}catch{fail("start_failed",I.VOICE_MESSAGES.startFailed);}
  }
  const acceptPrivacy=()=>{ok=true;em("privacy_accepted");start();};
  const trigger=()=>{if(on)return cancel();if(!ok){sh([el("div",null,I.VOICE_MESSAGES.consent),el("div","row",btn("btn-primary","Продолжить",acceptPrivacy),btn("btn-secondary","Текст",cancel))]);return em("privacy_prompt");}start();};
  buttonEl?.addEventListener("click",trigger);
  return{isAvailable:true,capability:cap,isListening:()=>on,trigger,acceptPrivacy,cancel,notify,destroy(){cancel();buttonEl?.removeEventListener("click",trigger);}};
}
