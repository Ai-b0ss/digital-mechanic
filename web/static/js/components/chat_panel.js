import * as U from "../state.js?v=workspace-pr27-live-1";
import * as I from "./inspection_panel.js?v=workspace-pr27-live-1";

const {el,btn,SESSION_STATES:S}=U;
const ul=(xs)=>el("ul","plain-list",xs.map((t)=>el("li",null,t)));
const sec=(id,t,b,body,ex="")=>el("section",{className:`diag-sec ${ex}`.trim(),dataset:{section:id}},el("div","row-between",el("h3",null,t),b),body);
const grounded=(xs,f,chk=null,onTog=null)=>el("ol","step-list",xs.map((i,idx)=>{
  const id=onTog?I.inspectionCheckId(i):null;
  const txt=el("p","op-text",i.text),hd=onTog?el("label","step-check",el("input",{type:"checkbox",checked:chk?.[id]===true,dataset:{stepIndex:idx},onChange:(e)=>onTog(id,Boolean(e.target.checked))}),txt):txt;
  return el("li","step-item",i.item_kind==="norm"?el("span","pill","Норма"):null,hd,U.renderConditions(i.required_conditions),i.references?.length?el("div","row",i.references.map((r)=>U.createCitationBtn(r,f))):null);
}));
const conflictCard=(c,f)=>{
  const sd=(s,cl)=>el("div","conflict-side",el("div","conflict-doc",`${s.manual}, стр. ${s.pdf_page}`),el("p","op-text",cl),el("div","row",U.createCitationBtn(s,f)));
  return el("div",{className:"conflict-card",dataset:{conflictKind:c.conflict_kind}},el("strong",null,`Расхождение: ${c.topic}`),el("div","conflict-grid",sd(c.source_a,c.claim_a),sd(c.source_b,c.claim_b)),el("div","conflict-guidance",c.conservative_guidance),c.requires_specialist_clarification!==false?el("p","muted","Уточните у специалиста."):null);
};

export const renderVerdictCard=I.renderVerdictCardImpl;

export function renderChatTimeline(box,st,{onOpenManual=()=>{},onOpenDraft=()=>{},onRequestDraft=()=>{},onToggleStep=null,onOutcomeChange=null,onNoteChange=null,onSendObservation=null,onApplyToDraft=null}={}){
  U.clearNode(box);
  if(!st.messages.length)return box.appendChild(el("div","empty-chat",el("h3",null,"Рабочий диалог"),el("p","muted","Выберите запись и нажмите «Проверить запись» или введите вопрос.")));
  const pol=I.normalizeConfidencePolicy(st.policy),cw=U.needsConfidenceWarning(st.diagnosis,pol.warningThreshold);
  const firstObs=cw?st.messages.find((m)=>m.role!=="user"&&m.sections?.observations?.length&&(m.context_version==null||m.context_version===st.cv)):null;
  const activeMsg=[...st.messages].reverse().find((m)=>m.role!=="user"&&m.sections?.manual_checks?.length&&(m.context_version==null||m.context_version===st.cv))||null;
  let activeChk=[];
  for(const m of st.messages){
    if(m.role==="user"){box.appendChild(el("article","msg-item",el("div","msg-user",m.content)));continue;}
    const art=el("article","msg-item msg-assistant",el("div","msg-meta",el("strong",null,m.role==="system"?"Система":"Ассистент"),m.created_at?el("span",null,String(m.created_at).slice(11,19)):null)),s=m.sections;
    if(s&&typeof s==="object"){
      const obs=s.observations||[],ws=Array.isArray(m.warnings)?m.warnings:[];
      if(obs.length||m.content)art.appendChild(sec("observations","Наблюдения",null,obs.length?ul(obs):el("p","op-text",m.content)));
      if(ws.length||m===firstObs)art.appendChild(el("div",{className:"banner banner-warn",dataset:{section:"warnings"}},(ws.length?ws:[`Предупреждение качества или уверенности (< ${pol.warningThreshold.toFixed(2)}).`]).map((w)=>el("p","op-text",w))));
      if(s.engineering_hypotheses?.length)art.appendChild(sec("engineering_hypotheses","Инженерные гипотезы",el("span","badge-hyp","Инженерная гипотеза (не из руководства)"),ul(s.engineering_hypotheses),"sec-hyp"));
      const chk=(s.manual_checks||[]).filter((i)=>i&&i.item_kind!=="repair_action"),act=Boolean(onToggleStep&&m===activeMsg);
      if(act)activeChk=chk;
      if(chk.length)art.appendChild(sec("manual_checks","Проверки по руководству",el("span","badge-man","По руководству"),grounded(chk,onOpenManual,act?st.checkedSteps:null,act?onToggleStep:null)));
      if(s.manual_repair_actions?.length)art.appendChild(sec("manual_repair_actions","Возможный ремонт",el("span","badge-man","По руководству"),grounded(s.manual_repair_actions,onOpenManual)));
      s.source_conflicts?.forEach((c)=>art.appendChild(conflictCard(c,onOpenManual)));
      if(s.citations?.length)art.appendChild(sec("citations","Источники",null,el("div","row",U.dedupRefBtns(s.citations,onOpenManual))));
      if(s.limitations?.length)art.appendChild(sec("limitations","Ограничения",null,ul(s.limitations)));
      if(s.evidence_gap)art.appendChild(I.renderRefusalGapCard(s.evidence_gap));
    }else art.appendChild(el("p","op-text",m.content||""));
    box.appendChild(art);
  }
  if(onSendObservation&&st.diagnosis?.status==="anomaly"&&st.state!==S.INSUFFICIENT_EVIDENCE&&st.state!==S.RECORDING_FAILURE){
    box.appendChild(I.renderObservationCapture({checks:activeChk,checkedSteps:st.checkedSteps||{},obs:st.obs||{outcome:"",note:""},canSend:U.canSendChat(st),canOpenDraft:U.canOpenDraft(st),onOutcomeChange:onOutcomeChange||(()=>{}),onNoteChange:onNoteChange||(()=>{}),onSendObservation,onApplyToDraft:onApplyToDraft||(()=>{})}));
  }
  if(st.state===S.DIAGNOSED_ANOMALY&&!st.draft)box.appendChild(el("div","row",btn("btn-secondary","Подготовить черновик",onRequestDraft)));
  else if(st.draft?.can_submit&&st.state!==S.SUBMITTED&&st.state!==S.SUBMIT_UNKNOWN)box.appendChild(el("div","row",btn("btn-primary","Открыть черновик заявки",onOpenDraft)));
}
