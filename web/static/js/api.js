import { UNKNOWN_SUBMIT_TEXT } from "./state.js";

export const CHAT_CONTENT_LIMIT = 4000;
// Same edge whitespace as Python str.strip() in the message validator.
const CHAT_EDGE_WHITESPACE = /^[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+|[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+$/g;
export const normalizeChatContent = (raw) => String(raw ?? "").replace(CHAT_EDGE_WHITESPACE, "").normalize("NFC");
export const chatContentLength = (content) => [...content].length;

const CM={UNAUTHORIZED:"Сессия недействительна.",FORBIDDEN:"Доступ запрещён.",MANUAL_PAGE_NOT_CITED:"Страница не цитировалась.",WARNING_ACK_REQUIRED:"Подтвердите осмотр.",DRAFT_VERSION_CONFLICT:"Черновик обновлён.",DUPLICATE_SUBMISSION:"Заявка уже отправлена.",SUBMISSION_OUTCOME_UNKNOWN:UNKNOWN_SUBMIT_TEXT,TOIR_OUTCOME_UNKNOWN:UNKNOWN_SUBMIT_TEXT,TOIR_REJECTED:"ТОиР отклонил заявку.",INSUFFICIENT_EVIDENCE:"Недостаточно данных в руководстве.",CANCEL_NOT_ALLOWED_DURING_SUBMIT:"Отмена при отправке запрещена.",TURN_TIMEOUT:"Таймаут операции. Повторите.",DRAFT_TIMEOUT:"Таймаут черновика. Повторите.",INVALID_RESPONSE:"Некорректный ответ сервера.",BUDGET_EXHAUSTED:"Лимит модели исчерпан.",LLM_UNAVAILABLE:"Модель недоступна.",NOT_FOUND:"Не найдено."};
const SM={401:CM.UNAUTHORIZED,403:CM.FORBIDDEN,404:CM.NOT_FOUND,409:"Конфликт состояния.",422:"Ошибка проверки.",429:"Слишком много запросов.",502:"Связь с сервером прервалась. Проверьте состояние операции.",503:CM.LLM_UNAVAILABLE,504:CM.TURN_TIMEOUT};

export class ApiError extends Error{
  constructor({status=0,code="REQUEST_FAILED",messageRu,retryable=false,details={},correlationId=""}){super(messageRu);Object.assign(this,{name:"ApiError",status,code,messageRu,retryable:Boolean(retryable),details:details||{},correlationId:correlationId||""});}
}
export function generateCorrelationId(){
  if(globalThis.crypto?.randomUUID)return globalThis.crypto.randomUUID();
  const h=()=>Math.floor((1+Math.random())*0x10000).toString(16).slice(1);
  return `${h()}${h()}-${h()}-4${h().slice(1)}-8${h().slice(1)}-${h()}${h()}${h()}`;
}
const isJson=(t)=>{const s=String(t||"").trim();return(s[0]==="{"&&s.at(-1)==="}")||(s[0]==="["&&s.at(-1)==="]");};
const isUnk=(c,st,cf)=>c==="TOIR_OUTCOME_UNKNOWN"||c==="SUBMISSION_OUTCOME_UNKNOWN"||(cf&&st===504&&c!=="TURN_TIMEOUT"&&c!=="DRAFT_TIMEOUT");

export function resolveRussianErrorMessage(status,code,serverMsg,{confirm=false}={}){
  if(isUnk(code,status,confirm))return UNKNOWN_SUBMIT_TEXT;
  if(typeof serverMsg==="string"&&serverMsg.trim()&&!isJson(serverMsg))return serverMsg.trim();
  return(code&&CM[code])||SM[status]||"Ошибка запроса.";
}
const bad=(status,cid,retryable=true,msg=CM.INVALID_RESPONSE)=>new ApiError({status,code:"INVALID_RESPONSE",messageRu:msg,retryable,correlationId:cid});

export function createApiClient({baseUrl="",fetchImpl=globalThis.fetch}={}){
  let tok=null,asyncTurns=false;
  async function req(method,path,{body=null,auth=false,signal,confirm=false,allowArray=false,contextVersion}={}){
    const cid=generateCorrelationId(),headers={Accept:"application/json","X-Correlation-ID":cid};
    if(auth&&tok)headers["X-Chat-Token"]=tok;
    if(contextVersion!=null)headers["X-Context-Version"]=String(contextVersion);
    const init={method,headers,signal,credentials:"same-origin"};
    if(body!=null){headers["Content-Type"]="application/json";init.body=JSON.stringify(body);}
    let res;
    try{res=await fetchImpl(`${baseUrl}${path}`,init);}catch(err){if(err?.name==="AbortError")throw err;throw new ApiError({status:0,code:"NETWORK_ERROR",messageRu:"Нет связи с сервером.",retryable:!confirm,correlationId:cid});}
    const rCid=res.headers?.get?.("X-Correlation-ID")||cid;
    let data=null,okJ=false;
    try{const t=await res.text();if(t&&t.trim()){data=JSON.parse(t);okJ=true;}}catch{}
    if(!res.ok){
      const code=typeof data?.code==="string"?data.code:`HTTP_${res.status}`,unk=isUnk(code,res.status,confirm);
      throw new ApiError({status:res.status,code,messageRu:resolveRussianErrorMessage(res.status,code,data?.message_ru,{confirm}),retryable:unk?false:(typeof data?.retryable==="boolean"?data.retryable:res.status>=500),details:data?.details&&typeof data.details==="object"?data.details:{},correlationId:data?.correlation_id||rCid});
    }
    if(res.status!==204&&(!okJ||data===null||typeof data!=="object"||(!allowArray&&Array.isArray(data))))throw bad(res.status,rCid,!confirm);
    return{data,status:res.status,correlationId:rCid};
  }
  const e=encodeURIComponent,cp=(c,s="")=>`/api/v1/chats/${e(c)}${s}`,g=async(p,a=false)=>(await req("GET",p,{auth:a})).data;
  const arr=async(p,k)=>{const r=await req("GET",p,{allowArray:true}),o=Array.isArray(r.data)?r.data:r.data?.[k];if(!Array.isArray(o))throw bad(r.status,r.correlationId);return o;};
  const post=async(p,body={},o={})=>(await req("POST",p,{auth:true,body,...o})).data;
  const wait=(ms,signal)=>new Promise((resolve,reject)=>{
    if(signal?.aborted){reject(new DOMException("Aborted","AbortError"));return;}
    let timer;const done=()=>{signal?.removeEventListener("abort",abort);resolve();};
    const abort=()=>{clearTimeout(timer);signal?.removeEventListener("abort",abort);reject(new DOMException("Aborted","AbortError"));};
    timer=setTimeout(done,ms);signal?.addEventListener("abort",abort,{once:true});
  });
  const retryableTransport=(err)=>err?.name!=="AbortError"&&(err?.status===0||[429,502,503,504].includes(err?.status))&&(!err?.code||/^(HTTP_|NETWORK_ERROR|RATE_LIMITED)/.test(err.code));
  async function pollJob(path,signal){
    const deadline=Date.now()+360000;let failures=0;
    while(Date.now()<deadline){
      await wait(failures?Math.min(5000,2000+failures*500):2500,signal);
      try{const r=await req("GET",path,{auth:true,signal});failures=0;if(r.status!==202)return r.data;}
      catch(e){if(!retryableTransport(e)||++failures>8)throw e;}
    }
    throw new ApiError({status:504,code:"TURN_TIMEOUT",messageRu:"Операция выполняется дольше ожидаемого. Обновите состояние сессии.",retryable:false});
  }
  async function startJob(c,kind,content,o={}){
    const body={kind,request_id:generateCorrelationId(),...(kind==="message"?{content}:{})};
    let r;
    for(let attempt=0;attempt<3;attempt++){
      try{r=await req("POST",cp(c,"/turn-jobs"),{auth:true,body,signal:o.signal,contextVersion:o.contextVersion});break;}
      catch(e){if(attempt===2||!retryableTransport(e))throw e;await wait(1500,o.signal);}
    }
    if(r.status!==202)return r.data;
    return pollJob(cp(c,"/turn-jobs/"+e(body.request_id)),o.signal);
  }
  return{
    enableAsyncTurns(v){asyncTurns=Boolean(v);},
    resumeTurn:(c,jobId,o={})=>pollJob(cp(c,"/turn-jobs/"+e(jobId)),o.signal),
    setToken(t){tok=t||null;},getToken:()=>tok,getHealth:()=>g("/api/v1/health"),
    listVehicles:()=>arr("/api/v1/vehicles","vehicles"),listSessions:(v)=>arr(`/api/v1/vehicles/${e(v)}/sessions`,"sessions"),listFaultTypes:()=>arr("/api/v1/fault-types","fault_types"),
    createChat:async()=>{const r=await req("POST","/api/v1/chats");if(typeof r.data?.chat_id!=="string"||!r.data.chat_id||typeof r.data?.chat_token!=="string"||!r.data.chat_token)throw bad(r.status,r.correlationId);tok=r.data.chat_token;return r.data;},
    getChat:(c)=>g(cp(c),true),selectContext:(c,vehicle_id,session_id)=>post(cp(c,"/select"),{vehicle_id,session_id}),
    diagnose:(c,o)=>asyncTurns?startJob(c,"diagnose",null,o):post(cp(c,"/diagnose"),{},o),sendMessage:(c,content,o)=>asyncTurns?startJob(c,"message",normalizeChatContent(content),o):post(cp(c,"/messages"),{content:normalizeChatContent(content)},o),
    cancelTurn:(c,o)=>post(cp(c,"/cancel"),{},o),createTicketDraft:(c,b={},o={})=>post(cp(c,"/ticket-drafts"),b&&typeof b==="object"&&!("signal" in b)?b:{},b&&"signal" in b?b:o),
    patchTicketDraft:async(c,d,body)=>(await req("PATCH",cp(c,`/ticket-drafts/${e(d)}`),{auth:true,body})).data,
    confirmTicketDraft:async(c,d,body)=>{const r=await req("POST",cp(c,`/ticket-drafts/${e(d)}/confirm`),{auth:true,body,confirm:true}),tid=String(r.data?.ticket_id||r.data?.external_ticket_id||"").trim();if((r.data?.status!=="SUBMITTED"&&r.data?.state!=="SUBMITTED")||!tid)throw bad(r.status,r.correlationId,false,"Некорректный ответ подтверждения.");return r;},
    getManualPage:async(doc,p)=>{const r=await req("GET",`/api/v1/manuals/${e(doc)}/pages/${e(String(p))}`,{auth:true});if(typeof r.data?.pdf_page!=="number"||(typeof r.data?.text!=="string"&&!Array.isArray(r.data?.tables)))throw bad(r.status,r.correlationId);return r.data;},
    getVehicleHistory:(v,lim=5)=>{const q=new URLSearchParams({limit:String(lim)});return g(`/api/v1/vehicles/${e(v)}/history?${q}`,true);},
    getFleetSummary:({status,engine_group,q:qry}={})=>{const sp=new URLSearchParams();if(status)sp.set("status",status);if(engine_group)sp.set("engine_group",engine_group);if(qry)sp.set("q",qry);const s=sp.toString();return g(`/api/v1/fleet/summary${s?`?${s}`:""}`,true);},
  };
}
