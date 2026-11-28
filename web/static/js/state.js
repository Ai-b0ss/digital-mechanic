import { VEHICLE_MAKES } from "./vehicle-makes.js?v=1";
const F=Object.freeze,A=Array.isArray;
export const STATE_LABELS=F({IDLE:"Ожидание",SELECTED:"Выбрана запись",FETCHING_DIAGNOSIS:"Диагностика",NORMAL:"Норма",RECORDING_FAILURE:"Сбой записи",DIAGNOSED_ANOMALY:"Отклонение",DRAFT_READY:"Черновик готов",NEEDS_ACK:"Требуется осмотр",INSUFFICIENT_EVIDENCE:"Нет инструкции",SUBMITTING:"Отправка",SUBMITTED:"Отправлена",SUBMIT_FAILED:"Ошибка отправки",SUBMIT_UNKNOWN:"Статус неизвестен",SERVICE_ERROR:"Ошибка сервиса",CANCELLED:"Отменено",CLOSED:"Закрыто"});
export const SESSION_STATES=F(Object.fromEntries(Object.keys(STATE_LABELS).map((s)=>[s,s])));
const S=SESSION_STATES;
export const CANCELLABLE_STATES=new Set([S.SELECTED,S.FETCHING_DIAGNOSIS,S.DIAGNOSED_ANOMALY,S.DRAFT_READY,S.NEEDS_ACK]);
export const CHAT_ALLOWED_STATES=new Set([S.SELECTED,S.NORMAL,S.RECORDING_FAILURE,S.DIAGNOSED_ANOMALY,S.DRAFT_READY,S.NEEDS_ACK,S.INSUFFICIENT_EVIDENCE,S.SUBMITTED,S.SUBMIT_FAILED,S.SUBMIT_UNKNOWN]);
const DRAFT_STATES=new Set([S.DIAGNOSED_ANOMALY,S.DRAFT_READY,S.NEEDS_ACK,S.SUBMIT_FAILED,S.SUBMITTED,S.SUBMIT_UNKNOWN]);
export const URGENCY_LABELS=F({high:"Высокий",medium:"Средний",low:"Низкий"});
export const URGENCY_MEANINGS=F({high:"машина ставится на дефектовку до выпуска в рейс",medium:"дефектовка планируется на ближайшее ТО, машина работает под наблюдением",low:"машина работает, узел проверяется на следующей проверке"});
export const GAP_LABELS=F({NO_APPLICABLE_PROCEDURE:"Нет применимой процедуры",PHYSICALLY_IMPOSSIBLE:"Не соответствует конструкции",NOT_COVERED_IN_ENGINE_MANUAL:"Нет в руководстве",INSUFFICIENT_CITATIONS:"Нет ссылок"});
export const UNKNOWN_SUBMIT_TEXT="Ответ от ТОиР не получен (статус неизвестен). Повторная отправка заблокирована во избежание дубля — проверьте заявку в ТОиР";

export function el(t,p=null,...k){
  const n=document.createElement(t);
  if(typeof p==="string")n.className=p;
  else if(p)for(const[a,v]of Object.entries(p)){
    if(v==null||v===false)continue;
    if(a==="className")n.className=String(v);
    else if(a==="textContent")n.textContent=String(v);
    else if(a==="dataset")Object.entries(v).forEach(([x,y])=>{if(y!=null)n.dataset[x]=String(y);});
    else if(a.startsWith("on")&&typeof v==="function")n.addEventListener(a.slice(2).toLowerCase(),v);
    else n.setAttribute(a,v===true?"":String(v));
  }
  for(const c of k.flat())if(c!=null&&c!==false)n.appendChild(typeof c==="string"||typeof c==="number"?document.createTextNode(String(c)):c);
  return n;
}
export const btn=(c,t,onClick,ex={})=>el("button",{type:"button",className:`btn ${c}`,onClick,...ex},t);
export const clearNode=(n)=>{while(n.firstChild)n.removeChild(n.firstChild);};
export const createCitationBtn=(r,f)=>el("button",{type:"button",className:"citation-pill",dataset:{documentId:r.document_id,pdfPage:r.pdf_page},onClick:()=>f(r.document_id,r.pdf_page,r.verbatim_quote||null)},`По руководству (стр. ${r.pdf_page}): ${r.manual}`);
export const dedupRefBtns=(rs,f)=>{const s=new Set();return rs.filter((r)=>{const k=`${r.document_id}:${r.pdf_page}`;return s.has(k)?false:Boolean(s.add(k));}).map((r)=>createCitationBtn(r,f));};
export const renderConditions=(l)=>(A(l)&&l.length?el("div","row",l.map((c)=>el("span","cond-tag",`Условие: ${c}`))):null);
export const renderGapCard=(g,t="Заявка недоступна")=>el("div",{className:"banner banner-gap",dataset:{evidenceGap:g?.reason_code||S.INSUFFICIENT_EVIDENCE}},el("strong",null,t),el("p",null,(g&&GAP_LABELS[g.reason_code])||"Нет процедуры."),g?.recommendation_text?el("p",null,g.recommendation_text):null,g?.engine_model?el("p","muted",`${g.engine_model}: ${A(g.checked_documents)&&g.checked_documents.length?g.checked_documents.join(", "):"нет"}`):null);
export function renderUrgencyBanner(d,f){
  const r=d?.urgency_rationale||{urgency:d?.urgency,operational_meaning:URGENCY_MEANINGS[d?.urgency]||""};
  if(r.explicit_dispatch_prohibition&&r.prohibition_reference)return el("div",{className:"banner banner-danger",dataset:{dispatchProhibition:"true"}},el("strong",null,`Запрет эксплуатации по руководству (стр. ${r.prohibition_reference.pdf_page})`),el("p",null,r.operational_meaning||URGENCY_MEANINGS[d.urgency]||""),el("div","row",createCitationBtn(r.prohibition_reference,f)));
  return el("div",{className:"banner banner-info",dataset:{dispatchProhibition:"false"}},el("strong",null,`Рекомендация по дефектовке (${URGENCY_LABELS[d.urgency]||d.urgency})`),el("p",null,r.operational_meaning||URGENCY_MEANINGS[d.urgency]||""),r.score_adjustment_note?el("p","muted",r.score_adjustment_note):null);
}

export const selectNewestSession=(l)=>(A(l)&&l.length?l.at(-1):null);
export const formatVehicleModel=(m)=>(typeof m==="string"&&m.trim()?m.trim():"Модель не указана");
export const formatVehicleLabel=(v)=>{const model=typeof v?.model==="string"?v.model.trim():"";if(model)return model;const make=typeof v?.make==="string"?v.make.trim():"";const id=v?.vehicle_id||v?.plate;return make||(Object.hasOwn(VEHICLE_MAKES,id)?VEHICLE_MAKES[id]:null)||"Модель не указана";};
export const formatVehicleOption=(v)=>`${v.plate||v.vehicle_id} — ${formatVehicleLabel(v)} (${v.engine_model})`;
export const formatSessionOption=(s)=>{const dt=s.recorded_at?` (${String(s.recorded_at).slice(0,16).replace("T"," ")})`:"",st={normal:"норма",anomaly:s.anomaly_type?`отклонение ${s.anomaly_type}`:"отклонение",check_failed:"сбой записи"}[s.status];return `${s.session_id}${dt}${st?` — ${st}`:""}`;};
export const formatMetric=(v)=>(v==null||Number.isNaN(Number(v))?"—":Number(v).toFixed(2));
export const needsConfidenceWarning=(d,t=0.65)=>Boolean(d&&(d.signal_quality==="warning"||(d.status==="anomaly"&&((typeof d.confidence==="number"&&d.confidence<t)||(typeof d.anomaly_score==="number"&&d.anomaly_score<0.5)))));
export const extractDraft=(p)=>(p&&typeof p==="object"?(p.active_draft||p.draft||p.prepared_draft||null):null);
export const resolveNextDraft=(d,p=null)=>{const x=extractDraft(d);return x!==null?x:(d&&typeof d==="object"&&(d.active_draft===null||d.draft===null||d.prepared_draft===null)?null:p);};
export const extractGap=(d,dr)=>d?.evidence_gap??d?.message?.sections?.evidence_gap??d?.sections?.evidence_gap??dr?.evidence_gap??null;

export function extractAssistantMessage(d,cv=1){
  if(!d||typeof d!=="object")return null;
  const w=A(d.warnings)?d.warnings:[];
  if(d.message&&typeof d.message==="object")return{...d.message,context_version:d.message.context_version??cv,...(w.length&&!d.message.warnings?{warnings:w}:{})};
  if(d.sections||(typeof d.content==="string"&&d.content.trim()))return{message_id:Date.now(),role:"assistant",context_version:cv,content:d.content||"",sections:d.sections||null,warnings:w,created_at:new Date().toISOString()};
  return null;
}
export function selectActiveSubmission(subs,one,{vehicleId:v=null,sessionId:s=null,draftId:d=null,state:st=null}={}){
  const isT=(x)=>x===S.SUBMITTED||x===S.SUBMIT_UNKNOWN;
  const ok=(r)=>{
    if(!r||typeof r!=="object")return false;
    if(r.vehicle_id||r.session_id){
      if((!v&&!s)||(v&&r.vehicle_id&&r.vehicle_id!==v)||(s&&r.session_id&&r.session_id!==s))return false;
      return !(d&&r.draft_id&&r.draft_id!==d&&!isT(r.status));
    }
    return r.draft_id?Boolean(d&&r.draft_id===d):(isT(st)||st===S.SUBMIT_FAILED);
  };
  const l=A(subs)?subs.filter(ok):[];
  if(l.length)return l.filter((r)=>r.status===st).at(-1)||l.filter((r)=>isT(r.status)).at(-1)||(st===S.SUBMIT_FAILED?l.at(-1):null);
  return ok(one)?one:null;
}

export const canDiagnose=(x)=>!x.busy&&!x.ticketBusy&&x.state!==S.SUBMITTING&&Boolean(x.chatId&&x.vehicleId&&x.sessionId);
export const canOpenDraft=(x)=>x.state!==S.SUBMITTING&&Boolean(x.draft||x.gap||DRAFT_STATES.has(x.state));
export const canSendChat=(x)=>!x.busy&&!x.ticketBusy&&x.state!==S.SUBMITTING&&Boolean(x.chatId&&x.vehicleId&&x.sessionId)&&CHAT_ALLOWED_STATES.has(x.state);
export const canCancelTurn=(x,ab=false)=>x.state!==S.SUBMITTING&&Boolean(x.busy||ab)&&(CANCELLABLE_STATES.has(x.state)||ab);

export function createDrawerStack(){
  const q=[];
  return{current:()=>q.at(-1)?.name||null,depth:()=>q.length,clear(){q.length=0;},open(name,opener=null,ref=null){if(q.at(-1)?.name===name)return false;const i=q.findIndex((x)=>x.name===name);if(i>=0)q.splice(i+1);else q.push({name,opener,ref});return true;},close:()=>(q.length?{closed:q.pop(),next:q.at(-1)||null}:null)};
}
export function createStore(init={}){
  let cur={health:null,healthErr:false,caps:{history_enabled:false,b3_fleet_enabled:false,voice_enabled:false},policy:{warning_threshold:0.65,repeat_first_threshold:0.5,min_ticket_confidence:0,min_ticket_confidence_enabled:false,score_escalation_threshold:0.85},vehicles:[],sessions:[],faultTypes:[],chatId:null,chatToken:null,state:S.IDLE,cv:1,vehicleId:null,sessionId:null,diagnosis:null,messages:[],draft:null,draftStale:false,draftForm:null,warnings:[],gap:null,sub:null,subs:[],ack:false,ticketErr:null,ticketBusy:false,busy:false,progress:"",alert:null,drawer:null,checkedSteps:{},obs:{outcome:"",note:""},vehicleMemory:null,manual:{status:"idle",documentId:null,pdfPage:null,quote:null,page:null,error:null},...init};
  const s=new Set();
  return{getState:()=>cur,setState(p){cur=typeof p==="function"?p(cur):{...cur,...p};s.forEach((f)=>f(cur));return cur;},subscribe(f){s.add(f);return()=>s.delete(f);}};
}
