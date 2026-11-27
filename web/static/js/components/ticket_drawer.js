import * as U from "../state.js";

const {el,btn,SESSION_STATES:S}=U;
const toLines=(r)=>String(r||"").split(/\r?\n/).map((s)=>s.trim()).filter(Boolean);
const fld=(id,lbl,inp)=>el("div","field",el("label",{for:id},lbl),inp);

export function renderTicketDrawer(body,st,{onDraftFormInput=()=>{},onPatchDraft=()=>{},onConfirmDraft=()=>{},onAckChange=()=>{},onRequestDraft=()=>{},onOpenManual=()=>{}}={}){
  U.clearNode(body);
  const {draft:d,draftForm:df,state:ss,sub,gap,ack,ticketErr:err,ticketBusy:busy}=st;
  if(err)body.appendChild(el("div",{className:"banner banner-danger",role:"alert",dataset:{ticketError:err.code||"ERROR"}},el("strong",null,"Ошибка: "),err.messageRu||"Сбой операции."));
  const isUnk=sub?.status==="SUBMIT_UNKNOWN"||ss===S.SUBMIT_UNKNOWN,isSub=sub?.status==="SUBMITTED"||ss===S.SUBMITTED,isFail=sub?.status==="SUBMIT_FAILED"||ss===S.SUBMIT_FAILED;
  if(isUnk)body.appendChild(el("div",{className:"banner banner-unknown",role:"alert",dataset:{submissionStatus:"SUBMIT_UNKNOWN"}},U.UNKNOWN_SUBMIT_TEXT));
  else if(isSub)body.appendChild(el("div",{className:"banner banner-ok",role:"status",dataset:{submissionStatus:"SUBMITTED"}},el("strong",null,`Заявка зарегистрирована в ТОиР: ${sub?.ticket_id||sub?.external_ticket_id||"создана"}`),el("p",null,"Повторная отправка отключена.")));
  else if(isFail)body.appendChild(el("div",{className:"banner banner-warn",role:"alert",dataset:{submissionStatus:"SUBMIT_FAILED"}},"ТОиР отклонил отправку. Проверьте поля и повторите."));

  if(!d){
    if(gap||ss===S.INSUFFICIENT_EVIDENCE)body.appendChild(U.renderGapCard(gap,"Заявка не сформирована"));
    else if(ss===S.RECORDING_FAILURE)body.appendChild(el("div","banner banner-warn","Запись отбракована. Повторите запись."));
    else if(ss===S.NORMAL)body.appendChild(el("p","muted","Отклонений нет — заявка не требуется."));
    else{body.appendChild(el("p","muted","Черновик не подготовлен."));if(ss===S.DIAGNOSED_ANOMALY)body.appendChild(btn("btn-primary","Подготовить черновик",onRequestDraft,{disabled:busy}));}
    return;
  }

  body.appendChild(U.renderUrgencyBanner(d,onOpenManual));
  if(!d.can_submit||d.evidence_gap)body.appendChild(U.renderGapCard(d.evidence_gap,"Отправка заблокирована"));
  const locked=isSub||isUnk||ss===S.SUBMITTING,dis=locked||busy;
  const f=df?.versionHash===d.version_hash?df:{versionHash:d.version_hash,conclusion:d.conclusion||"",urgency:d.urgency||"medium",operationsText:(d.operations||[]).join("\n"),partsText:(d.spare_parts||[]).join("\n"),dirty:false};
  let dirty=Boolean(f.dirty),ackV=Boolean(ack);
  const mt=(k,v)=>el("div",null,el("dt",null,k),el("dd",null,v));
  body.appendChild(el("dl","meta-grid",mt("Машина",d.vehicle_id),mt("Запись",d.session_id),mt("Код",d.anomaly_type),mt("Версия",`v${d.draft_version}${d.human_edited?" (изм.)":""}`)));

  const ta=(id,rows,v)=>{const x=el("textarea",{id,rows,disabled:dis});x.value=v;return x;};
  const cEl=ta("draft-conclusion",3,f.conclusion),oEl=ta("draft-operations",4,f.operationsText),pEl=ta("draft-parts",2,f.partsText);
  const uEl=el("select",{id:"draft-urgency",disabled:dis},el("option",{value:"low"},"Низкий — следующий осмотр"),el("option",{value:"medium"},"Средний — ближайшее ТО"),el("option",{value:"high"},"Высокий — до выпуска в рейс"));uEl.value=f.urgency;
  const note=el("p",{className:"muted",hidden:!dirty},"Сохраните изменения перед отправкой.");
  const canC=Boolean(d.can_submit)&&!d.evidence_gap&&!locked&&!busy;
  const syncC=()=>{cBtn.disabled=!canC||dirty||(Boolean(d.requires_ack)&&!ackV);};
  const cBtn=btn("btn-primary",isFail?"Повторить отправку в ТОиР":"Подтвердить и отправить заявку",()=>onConfirmDraft({draft_version:d.draft_version,version_hash:d.version_hash,inspection_acknowledged:ackV}),{id:"btn-confirm-ticket",disabled:!canC||dirty||(Boolean(d.requires_ack)&&!ackV)});
  const sync=()=>{dirty=true;note.hidden=false;syncC();onDraftFormInput({versionHash:d.version_hash,conclusion:cEl.value,urgency:uEl.value,operationsText:oEl.value,partsText:pEl.value,dirty:true});};
  [cEl,uEl,oEl,pEl].forEach((x)=>{x.addEventListener("input",sync);x.addEventListener("change",sync);});

  body.appendChild(el("div","diag-sec",fld("draft-conclusion","Заключение",cEl),fld("draft-urgency","Срочность",uEl),fld("draft-operations","Операции",oEl),fld("draft-parts","Запчасти",pEl),note));
  if(d.operation_evidence?.length)body.appendChild(el("div","diag-sec",el("h3",null,"Основания"),el("ol","step-list",d.operation_evidence.map((i)=>el("li","step-item",el("p","op-text",i.text),U.renderConditions(i.required_conditions))))));
  if(d.references?.length)body.appendChild(el("div","diag-sec",el("h3",null,"Источники"),el("div","row",U.dedupRefBtns(d.references,onOpenManual))));
  if(d.requires_ack&&!locked){
    const cb=el("input",{type:"checkbox",id:"ticket-ack-checkbox",checked:ackV,disabled:busy,onChange:(e)=>{ackV=Boolean(e.target.checked);syncC();onAckChange(ackV);}});
    body.append(el("div",{className:"banner banner-warn",dataset:{requiresAck:"true"}},"Перед отправкой подтвердите осмотр."),el("label",{className:"ack-box",for:"ticket-ack-checkbox"},cb,el("span",null,"Ознакомлен с предупреждением качества записи / уверенности и подтверждаю осмотр")));
  }
  const sBtn=btn("btn-secondary","Сохранить изменения",()=>{const ops=toLines(oEl.value),prev=d.operations||[],pl={draft_version:d.draft_version,version_hash:d.version_hash,conclusion:cEl.value.trim(),urgency:uEl.value,spare_parts:toLines(pEl.value),inspection_acknowledged:ackV};if(ops.length!==prev.length||ops.some((v,i)=>v!==prev[i]))pl.operations=ops;onPatchDraft(pl);},{disabled:dis});
  body.appendChild(el("div","row actions",sBtn,cBtn));
}
