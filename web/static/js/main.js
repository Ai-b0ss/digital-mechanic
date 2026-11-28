import { ApiError, createApiClient } from "./api.js";
import { renderChatTimeline, renderVerdictCard } from "./components/chat_panel.js";
import * as I from "./components/inspection_panel.js";
import { renderManualDrawer } from "./components/manual_drawer.js";
import { renderTicketDrawer } from "./components/ticket_drawer.js";
import { createVoiceController } from "./components/voice_input.js";
import { renderEngineVisual } from "./components/engine_visual.js";
import * as T from "./components/tgk_workspace.js";
import * as U from "./state.js?v=vehicle-make-1";

const {SESSION_STATES:S,el}=U,$=(i)=>document.getElementById(i),tx=(i,t)=>{const n=$(i);if(n)n.textContent=t;},em=(e,fb)=>(e instanceof ApiError?e.messageRu:fb);
const FS='button:not([disabled]),[href],input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex="-1"])';

function initApp(){
  const api=createApiClient(),st0=U.createStore(),get=st0.getState,set=st0.setState,ss=sessionStorage,ds=U.createDrawerStack(),vCtx=new Map();
  let ac=null,voice=null,fc=null,optCtrl=null,polKey="";
  const authReq=async(m,p)=>{const r=await fetch(p,{method:m,credentials:"same-origin",headers:{Accept:"application/json"}});const d=await r.json().catch(()=>null);if(!r.ok||!d)throw new ApiError({status:r.status,code:d?.code||`HTTP_${r.status}`,messageRu:d?.message_ru||"Ошибка сессии."});return d;};

  const setAlert=(messageRu,tone="danger")=>set({alert:messageRu?{messageRu,tone}:null});
  const setOpt=(s,m)=>{U.clearNode(s);s.appendChild(el("option",{value:""},m));};
  const syncBg=(o)=>[".skip-link","header","main","footer"].forEach((q)=>{const n=document.querySelector(q);if(n){n.inert=o;if(o)n.setAttribute("aria-hidden","true");else n.removeAttribute("aria-hidden");}});
  const openDrawer=(n,ref=null)=>{const ch=ds.open(n,document.activeElement instanceof HTMLElement?document.activeElement:null,ref);set({drawer:ds.current()});if(ch)$(`${n}-drawer`)?.focus();};
  const closeDrawers=()=>{
    const p=ds.close();if(!p)return;
    const nx=p.next?.name||null;set({drawer:nx});
    if(nx&&p.closed.ref){const b=$(`${nx}-drawer`),r=p.closed.ref;([...(b?.querySelectorAll(".citation-pill")||[])].find((x)=>x.dataset.documentId===r.docId&&String(x.dataset.pdfPage)===String(r.page))||b)?.focus?.();}
    else if(p.closed.opener?.isConnected&&!p.closed.opener.disabled&&!p.closed.opener.closest("[hidden]"))p.closed.opener.focus();
    else if(nx)$(`${nx}-drawer`)?.focus();
  };
  const openTicket=async()=>{if(!U.canOpenDraft(get()))return;openDrawer("ticket");if(!get().draft&&[S.DRAFT_READY,S.NEEDS_ACK,S.SUBMIT_FAILED].includes(get().state))await refresh();};
  const nav=T.bindTgkNavigation({onSelectFleet:()=>optCtrl?.refresh?.(),onSwitchView:()=>voice?.cancel?.()});

  function render(st){
    I.renderServiceStatusPills($("service-status"),st.health,st.healthErr);
    tx("policy-chip",I.formatPolicyChipText(st.policy));
    const pk=JSON.stringify(st.policy||{}),ps=$("policy-details-slot");
    if(ps&&pk!==polKey){polKey=pk;U.clearNode(ps);ps.appendChild(I.renderConfidencePolicyDetails(st.policy));}
    const v=st.vehicles.find((x)=>x.vehicle_id===st.vehicleId);
    tx("meta-model",v?U.formatVehicleLabel(v):"—");tx("meta-engine",v?v.engine_model:"—");tx("meta-group",v?v.engine_group:"—");tx("meta-sessions",v?String(v.session_count??st.sessions.length):"0");
    tx("fsm-state-badge",U.STATE_LABELS[st.state]||st.state);
    const busy=st.busy||st.state===S.SUBMITTING,cOk=U.canSendChat(st),kOk=U.canCancelTurn(st,ac!==null);
    $("vehicle-select").disabled=busy||!st.vehicles.length;$("session-select").disabled=busy||!st.sessions.length;
    $("btn-diagnose").disabled=!U.canDiagnose(st);$("btn-open-draft").disabled=!U.canOpenDraft(st);
    $("btn-send").disabled=$("chat-input").disabled=!cOk;
    $("quick-prompts").querySelectorAll("button").forEach((b)=>{b.disabled=!cOk;});
    $("turn-progress").hidden=!st.busy;tx("turn-progress-text",st.progress||"Запрос...");
    $("btn-cancel-turn").disabled=!kOk;$("btn-cancel-rail").hidden=!kOk;
    const a=$("global-alert");a.hidden=!st.alert;
    if(st.alert){a.className=`alert-bar alert-strip ${st.alert.tone==="warn"?"alert-warn":st.alert.tone==="info"?"alert-info":""}`.trim();tx("global-alert-text",st.alert.messageRu);}
    renderVerdictCard($("verdict-card"),st,{onOpenDraft:openTicket,onOpenManual});
    T.syncHeroDiagState(st);
    renderEngineVisual($("engine-slot"),st);
    T.renderNextStepSlot($("next-step-slot"),st,{onOpenDraft:openTicket,onCreateDraft:createDraft,onOpenChat:()=>{$("chat-input")?.scrollIntoView?.({behavior:"smooth",block:"center"});$("chat-input")?.focus?.();},onFocusSession:()=>{$("session-select")?.focus?.();}});
    T.renderChatVerdictBanner($("chat-verdict-banner"),st);
    I.renderOptionalMemorySlot($("optional-memory-slot"),st.vehicleMemory);
    T.renderLedgerSlot($("tgk-ledger-slot"),st);
    const tl=$("chat-timeline"),ae0=document.activeElement,kid0=ae0&&tl.contains(ae0)?ae0.id:"";
    renderChatTimeline(tl,st,{onOpenManual,onOpenDraft:openTicket,onRequestDraft:createDraft,onToggleStep:(i,c)=>I.saveScopedObservation(ss,set((p)=>({...p,checkedSteps:{...p.checkedSteps,[i]:c}}))),onOutcomeChange:(o)=>I.saveScopedObservation(ss,set((p)=>({...p,obs:{...p.obs,outcome:o}}))),onNoteChange:(n)=>I.saveScopedObservation(ss,set((p)=>({...p,obs:{...p.obs,note:n}}))),onSendObservation:sendMsg,onApplyToDraft:applyObsToDraft});
    if(kid0){const k=$(kid0);if(k&&tl.contains(k)&&!k.disabled)k.focus();}
    syncBg(Boolean(st.drawer));
    $("drawer-backdrop").hidden=!st.drawer;$("ticket-drawer").hidden=st.drawer!=="ticket";$("manual-drawer").hidden=st.drawer!=="manual";
    if(st.drawer==="ticket"){
      const td=$("ticket-drawer"),ae=document.activeElement,kid=ae&&td.contains(ae)?ae.id:"";
      renderTicketDrawer($("ticket-drawer-body"),{...st,draftForm:fc},{onDraftFormInput:(f)=>{fc=f;},onPatchDraft:patchDraft,onConfirmDraft:confirmDraft,onAckChange:(ack)=>set({ack,ticketErr:null}),onRequestDraft:createDraft,onOpenManual});
      if(kid){const k=$(kid);if(k&&td.contains(k)&&!k.disabled)k.focus();}
    }else if(st.drawer==="manual")renderManualDrawer($("manual-drawer-body"),st.manual,{onRetry:onOpenManual});
  }
  st0.subscribe(render);

  function applyTurn(d){
    if(!d||typeof d!=="object")return;
    const p=get(),nSt=d.state||d.session?.state||p.state,nCv=d.context_version??d.session?.context_version??p.cv,hasM=Array.isArray(d.messages);
    const vid=d.vehicle_id!==undefined?d.vehicle_id:(d.session?.vehicle_id??p.vehicleId),sid=d.session_id!==undefined?d.session_id:(d.session?.session_id??p.sessionId);
    const msgs=hasM?[...d.messages]:[...p.messages];
    if(!hasM){const am=U.extractAssistantMessage(d,nCv);if(am)msgs.push(am);}
    const nd=U.resolveNextDraft(d,p.draft),same=Boolean(p.draft?.version_hash&&nd?.version_hash===p.draft.version_hash);
    if(!same)fc=null;
    const sc={vehicleId:vid,sessionId:sid,draftId:nd?.draft_id??d.active_draft_id??null,state:nSt};
    const nSub=(Array.isArray(d.submissions)||d.submission!==undefined)?U.selectActiveSubmission(d.submissions,d.submission,sc):U.selectActiveSubmission(null,p.sub,sc);
    const ctxCh=vid!==p.vehicleId||sid!==p.sessionId||nCv!==p.cv,ob=ctxCh?I.loadScopedObservation(ss,d.chat_id||p.chatId,vid,sid,nCv):{checkedSteps:p.checkedSteps,obs:p.obs};
    const mem=d.vehicle_memory!==undefined?d.vehicle_memory:(d.memory_summary!==undefined?d.memory_summary:(ctxCh?null:p.vehicleMemory));
    set({vehicleId:vid,sessionId:sid,state:nSt,cv:nCv,diagnosis:d.diagnosis!=null?d.diagnosis:(hasM||nCv!==p.cv?null:p.diagnosis),messages:msgs,draft:nd,draftStale:Boolean(d.draft_stale),ack:nd?(same?p.ack:Boolean(nd.inspection_acknowledged)):false,warnings:Array.isArray(d.warnings)?d.warnings:p.warnings,gap:U.extractGap(d,nd),sub:nSub,subs:Array.isArray(d.submissions)?d.submissions:p.subs,checkedSteps:ob.checkedSteps,obs:ob.obs,vehicleMemory:mem,ticketErr:null});
    const tl=$("chat-timeline"),lm=[...tl.querySelectorAll(".msg-assistant")].at(-1);
    tl.scrollTop=lm?Math.max(0,lm.offsetTop-tl.offsetTop):tl.scrollHeight;
  }
  const refresh=async()=>{if(get().chatId)try{applyTurn(await api.getChat(get().chatId));}catch(e){if(e instanceof ApiError)setAlert(e.messageRu);}};
  async function applyObsToDraft(obsText){
    if(!obsText||!U.canOpenDraft(get()))return;
    if(!get().draft&&get().state===S.DIAGNOSED_ANOMALY)await createDraft();else await openTicket();
    const d=get().draft;if(d){fc=I.mergeObservationDraftForm(d,fc,obsText);render(get());}
  }

  async function ensureChat(){
    try{sessionStorage.removeItem("dm_chat_token");sessionStorage.removeItem("dm_chat_id");localStorage.removeItem("dm_chat_token");}catch{}
    api.setToken(null);
    const sn=await authReq("POST","/api/v1/auth/session");
    T.syncVehicleContexts(sn.vehicle_contexts,vCtx);
    if(sn.vehicle_id&&sn.session_id)vCtx.set(sn.vehicle_id,sn.session_id);
    set({chatId:sn.chat_id,chatToken:null,state:sn.state||S.IDLE,cv:sn.context_version??1});
    applyTurn(sn);return sn;
  }
  async function bindSelection(v,s){
    const {chatId:c,cv}=get();if(!c||!v||!s)return;
    setAlert(null);fc=null;ds.clear();vCtx.set(v,s);
    try{const d=await api.selectContext(c,v,s);T.syncVehicleContexts(d?.vehicle_contexts,vCtx);set({drawer:null,ticketErr:null,warnings:[]});applyTurn({...d,vehicle_id:d?.vehicle_id??v,session_id:d?.session_id??s,context_version:d?.context_version??cv+1,messages:Array.isArray(d?.messages)?d.messages:[],active_draft:d?.active_draft??null,submissions:Array.isArray(d?.submissions)?d.submissions:[],draft_stale:Boolean(d?.draft_stale),vehicle_memory:d?.vehicle_memory??null});optCtrl?.setActiveVehicle?.(v,s);}catch(e){setAlert(em(e,"Ошибка выбора."));}
  }
  async function loadSessions(v,pref=null,skip=false){
    const sel=$("session-select");setOpt(sel,"Загрузка...");set(skip?{vehicleId:v,sessionId:null,sessions:[]}:{vehicleId:v,sessionId:null,sessions:[],diagnosis:null});
    try{
      const ls=await api.listSessions(v);U.clearNode(sel);
      if(!ls.length){setOpt(sel,"Нет записей");return set({sessions:[],sessionId:null});}
      ls.forEach((s)=>sel.appendChild(el("option",{value:s.session_id},U.formatSessionOption(s))));
      const want=pref||vCtx.get(v),ch=(want&&ls.find((s)=>s.session_id===want))||U.selectNewestSession(ls);
      sel.value=ch.session_id;set({sessions:ls,sessionId:ch.session_id});if(!skip)await bindSelection(v,ch.session_id);
    }catch(e){setOpt(sel,"Ошибка");setAlert(em(e,"Ошибка загрузки записей."));}
  }
  async function runTurn(progress,fn,cMsg){
    const {chatId:c,busy}=get();if(!c||busy)return null;
    setAlert(null);ac=new AbortController();set({busy:true,progress});
    try{const r=await fn(c,ac.signal);applyTurn(r);return r;}
    catch(e){const ab=e?.name==="AbortError";setAlert(ab?cMsg:em(e,"Ошибка запроса."),ab?"info":"danger");return null;}
    finally{ac=null;set({busy:false,progress:""});}
  }
  const diagnose=()=>(U.canDiagnose(get())?runTurn("Диагностика...",(c,s)=>api.diagnose(c,{signal:s}),"Отменено."):null);
  async function sendMsg(raw){
    const t=String(raw||"").trim();if(!t||!U.canSendChat(get()))return;
    const tid=`opt-${Date.now()}-${Math.random().toString(36).slice(2,6)}`;
    $("chat-input").value="";
    set((p)=>({...p,messages:[...p.messages,{message_id:tid,context_version:p.cv,role:"user",content:t,created_at:new Date().toISOString()}]}));
    const r=await runTurn("Поиск...",(c,s)=>api.sendMessage(c,t,{signal:s}),"Отменено.");
    if(!r){set((p)=>({...p,messages:p.messages.filter((m)=>m.message_id!==tid)}));if(!$("chat-input").value.trim())$("chat-input").value=t;}
    else if(r.prepared_draft===null&&[S.DRAFT_READY,S.NEEDS_ACK,S.SUBMIT_FAILED].includes(r.state)&&!get().draft)await refresh();
  }
  async function cancelTurn(){
    const st=get();if(st.state===S.SUBMITTING)return setAlert("Отмена при отправке запрещена.","warn");
    if(!U.canCancelTurn(st,ac!==null))return;
    ac?.abort();ac=null;set({busy:false,progress:""});
    if(st.chatId)try{set({state:(await api.cancelTurn(st.chatId))?.state||S.CANCELLED});}catch(e){if(e instanceof ApiError)setAlert(e.messageRu,"warn");}
  }
  async function createDraft(){
    const {obs}=get(),n=I.formatObservationForDraft(obs||{}),b=obs?.outcome==="confirmed"?{inspection_confirmed:true,inspection_note:n}:obs?.outcome==="marks_matched"?{inspection_confirmed:false,inspection_note:n}:obs?.note?.trim()?{inspection_note:obs.note.trim()}:{};
    set({ticketBusy:true});const r=await runTurn("Черновик...",(c,s)=>api.createTicketDraft(c,b,{signal:s}),"Отменено.");set({ticketBusy:false});if(r)openDrawer("ticket");
  }
  async function patchDraft(b){
    const {chatId:c,draft:dr}=get();if(!c||!dr)return;
    set({ticketBusy:true,ticketErr:null});
    try{const d=await api.patchTicketDraft(c,dr.draft_id,b),u=U.extractDraft(d)||(d?.draft_id?d:dr);fc=null;set({draft:u,state:d?.state||get().state,ack:Boolean(u.inspection_acknowledged),ticketBusy:false});T.showToast("Черновик сохранён");}
    catch(err){const e=err instanceof ApiError?err:new ApiError({messageRu:"Ошибка сохранения."});set({ticketBusy:false,ticketErr:e});if(e.code==="DRAFT_VERSION_CONFLICT")await refresh();}
  }
  async function confirmDraft(b){
    const {chatId:c,draft:dr}=get();if(!c||!dr)return;
    const done=(p)=>set({ticketBusy:false,...p}),ctx={vehicle_id:dr.vehicle_id,session_id:dr.session_id,draft_id:dr.draft_id};
    set({ticketBusy:true,ticketErr:null,state:S.SUBMITTING});
    try{const {data}=await api.confirmTicketDraft(c,dr.draft_id,b),tid=String(data.ticket_id||data.external_ticket_id||"").trim(),sub={...ctx,status:S.SUBMITTED,ticket_id:tid,external_ticket_id:tid};done({state:S.SUBMITTED,sub,subs:[...get().subs.filter((x)=>x.draft_id!==dr.draft_id),sub]});optCtrl?.refresh?.();T.showToast(`Заявка ${tid} отправлена в ТОиР`);}
    catch(err){
      const e=err instanceof ApiError?err:new ApiError({messageRu:"Ошибка отправки."}),k=e.code;
      if(e.status===504||k==="TOIR_OUTCOME_UNKNOWN"||k==="SUBMISSION_OUTCOME_UNKNOWN")done({state:S.SUBMIT_UNKNOWN,sub:{...ctx,status:S.SUBMIT_UNKNOWN,error_code:k}});
      else if(e.status===502||k==="TOIR_REJECTED")done({state:S.SUBMIT_FAILED,sub:{...ctx,status:S.SUBMIT_FAILED,error_code:k},ticketErr:e});
      else if(e.status===409&&k==="WARNING_ACK_REQUIRED"){done({state:S.NEEDS_ACK,ack:false,ticketErr:e});openDrawer("ticket");$("ticket-ack-checkbox")?.focus();}
      else if(e.status===409&&k==="DRAFT_VERSION_CONFLICT"){done({state:S.DRAFT_READY,ticketErr:e});await refresh();}
      else if(e.status===409&&k==="DUPLICATE_SUBMISSION")done({state:S.SUBMITTED,sub:{...ctx,status:S.SUBMITTED,ticket_id:e.details?.ticket_id||""},ticketErr:e});
      else done({state:e.status===422&&k==="INSUFFICIENT_EVIDENCE"?S.INSUFFICIENT_EVIDENCE:(dr.requires_ack?S.NEEDS_ACK:S.DRAFT_READY),ticketErr:e});
    }
  }
  async function onOpenManual(doc,pg,q=null){
    const m=(status,ex)=>set({manual:{status,documentId:doc,pdfPage:pg,quote:q,page:null,error:null,...ex}});
    m("loading");openDrawer("manual",{docId:doc,page:pg});
    try{m("loaded",{page:await api.getManualPage(doc,pg)});}catch(e){m("error",{error:e instanceof ApiError?e:new ApiError({messageRu:"Ошибка загрузки."})});}
  }
  async function loadOpt(caps){
    nav.syncCaps(caps);
    if(!caps?.b3_fleet_enabled&&!caps?.history_enabled)return;
    try{const [fl,tr]=await Promise.all([import("./components/fleet_dashboard.js?v=vehicle-make-1"),import("./components/trend_chart.js")]),sl=$("optional-fleet-slot");sl.hidden=false;optCtrl=fl?.mountFleetDashboard?.(sl,{api,trendChart:tr,capabilities:caps,getSelectedVehicle:()=>get().vehicleId,onSelectVehicle:(v,s=null)=>{$("vehicle-select").value=v;return loadSessions(v,s);},onOpenWorkspace:(v,s=null)=>{$("vehicle-select").value=v;nav.switchView("work");return loadSessions(v,s);}})||null;}catch{$("optional-fleet-slot").hidden=true;}
  }

  const on=(i,ev,f)=>$(i)?.addEventListener(ev,f);
  [["btn-diagnose",diagnose],["btn-open-draft",openTicket],["btn-cancel-turn",cancelTurn],["btn-cancel-rail",cancelTurn],["btn-dismiss-alert",()=>setAlert(null)],["btn-close-ticket",closeDrawers],["btn-close-manual",closeDrawers],["drawer-backdrop",closeDrawers]].forEach(([i,f])=>on(i,"click",f));
  on("vehicle-select","change",(e)=>e.target.value&&loadSessions(e.target.value));
  on("session-select","change",(e)=>e.target.value&&bindSelection(get().vehicleId,e.target.value));
  on("chat-form","submit",(e)=>{e.preventDefault();sendMsg($("chat-input").value);});
  on("chat-input","keydown",(e)=>{if(e.key==="Enter"&&!e.shiftKey){if(e.isComposing||e.keyCode===229)return;e.preventDefault();sendMsg($("chat-input").value);}});
  on("quick-prompts","click",(e)=>{const b=e.target instanceof Element?e.target.closest("[data-prompt]"):null;if(b&&!b.disabled)sendMsg(b.getAttribute("data-prompt"));});
  document.addEventListener("keydown",(e)=>{
    const cd=get().drawer;
    if(e.key==="Escape"){if(cd)closeDrawers();else if(voice?.isListening())voice.cancel();return;}
    if(e.key==="Tab"&&cd){
      const box=$(`${cd}-drawer`);if(!box)return;
      const ls=[...box.querySelectorAll(FS)].filter((n)=>!n.hidden&&!n.closest("[hidden]"));
      if(!ls.length){e.preventDefault();box.focus();return;}
      const f=ls[0],l=ls.at(-1),c=document.activeElement;
      if(e.shiftKey){if(c===f||c===box||!box.contains(c)){e.preventDefault();l.focus();}}
      else if(c===l||!box.contains(c)){e.preventDefault();f.focus();}
    }
  });

  (async()=>{
    render(get());
    try{
      const [health,vehicles]=await Promise.all([api.getHealth(),api.listVehicles()]);
      const caps=health?.capabilities||{history_enabled:false,b3_fleet_enabled:false,voice_enabled:false},policy=health?.confidence_policy||{warning_threshold:0.65,repeat_first_threshold:0.5,min_ticket_confidence:0};
      set({health,healthErr:false,caps,policy,vehicles});api.listFaultTypes().then((faultTypes)=>set({faultTypes})).catch(()=>{});
      voice=createVoiceController({enabled:Boolean(caps.voice_enabled),buttonEl:$("btn-voice"),panelEl:$("voice-panel"),...I.buildVoiceCallbacks({get,getAc:()=>ac,getVoice:()=>voice,inputEl:$("chat-input"),diagnose,openTicket,cancelTurn})});
      const chat=await ensureChat(),vs=$("vehicle-select");U.clearNode(vs);
      if(!vehicles.length)setOpt(vs,"Нет машин");
      else{vehicles.forEach((v)=>vs.appendChild(el("option",{value:v.vehicle_id},U.formatVehicleOption(v))));const rv=chat?.vehicle_id||chat?.session?.vehicle_id,rs=chat?.session_id||chat?.session?.session_id,iv=rv&&vehicles.some((v)=>v.vehicle_id===rv)?rv:vehicles[0].vehicle_id;vs.value=iv;await loadSessions(iv,rv?rs:null,Boolean(rv&&rs));}
      await loadOpt(caps);
    }catch(e){set({healthErr:true});setAlert(em(e,"Ошибка запуска."));}
  })();
}
if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",initApp);else initApp();
