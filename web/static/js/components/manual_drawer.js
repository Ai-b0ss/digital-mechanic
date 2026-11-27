import { btn, clearNode, el } from "../state.js";

function renderTable(tbl){
  const rows=Array.isArray(tbl?.rows)?tbl.rows:(Array.isArray(tbl)?tbl:[]);
  if(!rows.length)return null;
  const t=el("table","manual-table");
  if(Array.isArray(tbl?.headers)&&tbl.headers.length)t.appendChild(el("thead",null,el("tr",null,tbl.headers.map((h)=>el("th",{scope:"col"},String(h??""))))));
  t.appendChild(el("tbody",null,rows.filter(Array.isArray).map((r)=>el("tr",null,r.map((c)=>el("td",null,String(c??"")))))));
  return el("div","tbl-wrap",t);
}
export function renderManualDrawer(body,v,{onRetry=()=>{}}={}){
  clearNode(body);
  if(!v||v.status==="idle")return body.appendChild(el("p","muted","Нажмите на ссылку руководства."));
  if(v.status==="loading")return body.appendChild(el("div",{className:"turn-progress",role:"status"},el("span",{className:"spinner","aria-hidden":"true"}),el("span",null,`Загрузка стр. ${v.pdfPage}...`)));
  if(v.status==="error"){
    const den=v.error?.code==="MANUAL_PAGE_NOT_CITED";
    body.appendChild(el("div",{className:`banner ${den?"banner-warn":"banner-danger"}`,role:"alert"},el("strong",null,den?"Доступ ограничен подтверждёнными ссылками":"Ошибка загрузки"),el("p",null,v.error?.messageRu||"Не удалось загрузить.")));
    if(!den&&v.documentId&&v.pdfPage)body.appendChild(btn("btn-secondary","Повторить",()=>onRetry(v.documentId,v.pdfPage,v.quote)));
    return;
  }
  const p=v.page;if(!p)return;
  body.appendChild(el("div","diag-sec",el("div","conflict-doc",p.manual_citation||p.manual||v.documentId),el("div","row",el("span","pill",`Стр. ${p.pdf_page}`),p.engine_group?el("span","pill",`Группа ${p.engine_group}`):null,p.extraction_mode?el("span","pill",p.extraction_mode):null)));
  if(p.numeric_norms_eligible===false)body.appendChild(el("div","banner banner-warn","Точность распознавания цифр снижена — сверьте допуски по оригиналу."));
  if(p.has_visual_diagram)body.appendChild(el("div","banner banner-info",`На странице есть рисунок${Array.isArray(p.diagram_labels)&&p.diagram_labels.length?` (${p.diagram_labels.join(", ")})`:""}. Сверьте схему по стр. ${p.pdf_page}.`));
  if(v.quote)body.appendChild(el("div","banner banner-info",el("strong",null,"Цитата: "),v.quote));
  body.appendChild(el("div","diag-sec",el("h3",null,"Текст"),el("div","manual-excerpt",p.text||"Текст отсутствует.")));
  if(Array.isArray(p.tables)&&p.tables.length){const b=el("div","diag-sec",el("h3",null,"Таблицы"),p.tables.map(renderTable));if(b.childNodes.length>1)body.appendChild(b);}
}
