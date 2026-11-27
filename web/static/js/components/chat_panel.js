import * as U from "../state.js";

const {el,btn,SESSION_STATES:S}=U;
const ul=(xs)=>el("ul","plain-list",xs.map((t)=>el("li",null,t)));
const sec=(id,t,b,body,ex="")=>el("section",{className:`diag-sec ${ex}`.trim(),dataset:{section:id}},el("div","row-between",el("h3",null,t),b),body);
const grounded=(xs,f)=>el("ol","step-list",xs.map((i)=>el("li","step-item",i.item_kind==="norm"?el("span","pill","Норма"):null,el("p","op-text",i.text),U.renderConditions(i.required_conditions),i.references?.length?el("div","row",i.references.map((r)=>U.createCitationBtn(r,f))):null)));
const conflictCard=(c,f)=>{
  const sd=(s,cl)=>el("div","conflict-side",el("div","conflict-doc",`${s.manual}, стр. ${s.pdf_page}`),el("p","op-text",cl),el("div","row",U.createCitationBtn(s,f)));
  return el("div",{className:"conflict-card",dataset:{conflictKind:c.conflict_kind}},el("strong",null,`Расхождение: ${c.topic}`),el("div","conflict-grid",sd(c.source_a,c.claim_a),sd(c.source_b,c.claim_b)),el("div","conflict-guidance",c.conservative_guidance),c.requires_specialist_clarification!==false?el("p","muted","Уточните у специалиста."):null);
};

export function renderVerdictCard(box,st,{onOpenDraft=()=>{},onOpenManual=()=>{}}={}){
  U.clearNode(box);
  const {diagnosis:d,state:ss,draft,gap,sub,policy}=st;
  if(!d&&ss===S.IDLE)return box.append(el("span","verdict-badge","Ожидание проверки"),el("p","muted","Выберите запись и нажмите «Проверить запись»."));
  let cls="",badge="Ожидание проверки",title="Готово к диагностике";
  if(ss===S.RECORDING_FAILURE||d?.status==="check_failed"||d?.signal_quality==="bad"){cls="badge-failure";badge="✕ Сбой записи";title=d?.description||"Повторите запись";}
  else if(ss===S.INSUFFICIENT_EVIDENCE||gap){badge="◌ Недостаточно данных";title=d?.anomaly_title||"Нет процедуры в руководстве";}
  else if(d?.status==="normal"||ss===S.NORMAL){cls="badge-normal";badge="✓ Норма";title="Отклонений не выявлено";}
  else if(d?.status==="anomaly"){cls="badge-anomaly";badge=`! Отклонение ${d.anomaly_type||""}`.trim();title=d.anomaly_title||d.description||"Выявлено отклонение";}
  box.append(el("div","row-between",el("span",`verdict-badge ${cls}`.trim(),badge),d?.signal_quality?el("span","pill",`Сигнал: ${d.signal_quality}`):null),el("p","verdict-title",title));
  if(d){const c=(k,v)=>el("div","metric-cell",el("span","metric-label",k),el("span","metric-value",v));box.appendChild(el("div","metric-row",c("Оценка",U.formatMetric(d.anomaly_score)),c("Уверенность",U.formatMetric(d.confidence)),c("Код",d.anomaly_type||"—")));}
  if(U.needsConfidenceWarning(d,policy.warning_threshold))box.appendChild(el("div",{className:"banner banner-warn",dataset:{roleWarning:"confidence"}},`Предупреждение: сигнал «${d.signal_quality}» или уверенность < ${policy.warning_threshold}. Требуется осмотр.`));
  if(draft?.urgency_rationale)box.appendChild(U.renderUrgencyBanner(draft,onOpenManual));
  if(sub?.status==="SUBMITTED"||ss===S.SUBMITTED)box.appendChild(el("div","banner banner-ok",`Заявка отправлена в ТОиР: ${sub?.ticket_id||sub?.external_ticket_id||"создана"}`));
  else if(sub?.status==="SUBMIT_UNKNOWN"||ss===S.SUBMIT_UNKNOWN)box.appendChild(el("div","banner banner-unknown",U.UNKNOWN_SUBMIT_TEXT));
  else if(draft?.can_submit)box.appendChild(btn("btn-primary",draft.requires_ack?"Проверить и подтвердить заявку":"Открыть черновик заявки",onOpenDraft));
}

export function renderChatTimeline(box,st,{onOpenManual=()=>{},onOpenDraft=()=>{},onRequestDraft=()=>{}}={}){
  U.clearNode(box);
  if(!st.messages.length)return box.appendChild(el("div","empty-chat",el("h3",null,"Рабочий диалог"),el("p","muted","Выберите запись и нажмите «Проверить запись» или введите вопрос.")));
  const cw=U.needsConfidenceWarning(st.diagnosis,st.policy.warning_threshold);
  const firstObs=cw?st.messages.find((m)=>m.role!=="user"&&m.sections?.observations?.length&&(m.context_version==null||m.context_version===st.cv)):null;
  for(const m of st.messages){
    if(m.role==="user"){box.appendChild(el("article","msg-item",el("div","msg-user",m.content)));continue;}
    const art=el("article","msg-item msg-assistant",el("div","msg-meta",el("strong",null,m.role==="system"?"Система":"Ассистент"),m.created_at?el("span",null,String(m.created_at).slice(11,19)):null)),s=m.sections;
    if(s&&typeof s==="object"){
      const obs=s.observations||[],ws=Array.isArray(m.warnings)?m.warnings:[];
      if(obs.length||m.content)art.appendChild(sec("observations","Наблюдения",null,obs.length?ul(obs):el("p","op-text",m.content)));
      if(ws.length||m===firstObs)art.appendChild(el("div",{className:"banner banner-warn",dataset:{section:"warnings"}},(ws.length?ws:[`Предупреждение качества или уверенности (< ${st.policy.warning_threshold}).`]).map((w)=>el("p","op-text",w))));
      if(s.engineering_hypotheses?.length)art.appendChild(sec("engineering_hypotheses","Инженерные гипотезы",el("span","badge-hyp","Инженерная гипотеза (не из руководства)"),ul(s.engineering_hypotheses),"sec-hyp"));
      const chk=(s.manual_checks||[]).filter((i)=>i&&i.item_kind!=="repair_action");
      if(chk.length)art.appendChild(sec("manual_checks","Проверки по руководству",el("span","badge-man","По руководству"),grounded(chk,onOpenManual)));
      if(s.manual_repair_actions?.length)art.appendChild(sec("manual_repair_actions","Возможный ремонт",el("span","badge-man","По руководству"),grounded(s.manual_repair_actions,onOpenManual)));
      s.source_conflicts?.forEach((c)=>art.appendChild(conflictCard(c,onOpenManual)));
      if(s.citations?.length)art.appendChild(sec("citations","Источники",null,el("div","row",U.dedupRefBtns(s.citations,onOpenManual))));
      if(s.limitations?.length)art.appendChild(sec("limitations","Ограничения",null,ul(s.limitations)));
      if(s.evidence_gap)art.appendChild(U.renderGapCard(s.evidence_gap));
    }else art.appendChild(el("p","op-text",m.content||""));
    box.appendChild(art);
  }
  if(st.state===S.DIAGNOSED_ANOMALY&&!st.draft)box.appendChild(el("div","row",btn("btn-secondary","Подготовить черновик",onRequestDraft)));
  else if(st.draft?.can_submit&&st.state!==S.SUBMITTED&&st.state!==S.SUBMIT_UNKNOWN)box.appendChild(el("div","row",btn("btn-primary","Открыть черновик заявки",onOpenDraft)));
}
