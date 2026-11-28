/* Engine visualization registry (TGK v4): designations, views, F01-F14 SVG masks, leader anchors.
 * Data only. Fault codes come from server diagnosis/fixtures/fault_types.json, never from free text.
 * Photos live in /static/engines/ (supplied locally, see docs/LOCAL_ASSETS.md). */
const zmz409Source = 'https://uazbuka.ru/lib/zmz_eng/ZMZ40905-40904%2808%29-2023.pdf';

const createZmz409Zones = () => ({
  crankshaft: { view: 'default', x: 945, y: 638, path: 'M772,608 L895,575 L1018,542 L1132,535 L1172,612 L1152,668 L1038,692 L895,718 L782,742 L765,692 Z' },
  valvetrain: { view: 'default', x: 830, y: 235, path: 'M565,252 L728,202 L908,146 L1038,176 L1094,200 L1098,228 L915,278 L722,330 L562,296 Z' },
  fuel:       { view: 'default', x: 665, y: 152, path: 'M488,162 L625,105 L785,62 L842,88 L835,148 L675,205 L505,248 Z' },
  ignition:   { view: 'default', x: 855, y: 205, path: 'M695,212 L1005,155 L1022,198 L712,258 Z' },
  timing:     { view: 'default', x: 655, y: 495, path: 'M552,375 L735,345 L758,615 L635,638 L552,555 Z' },
  belt:       { view: 'default', x: 615, y: 485, path: 'M422,368 L475,355 L765,442 L825,522 L685,612 L412,535 Z' },
  alternator: { view: 'default', x: 498, y: 358, path: 'M425,315 L545,295 L575,392 L452,418 Z' },
  clutch:     {
    view: 'default',
    x: 1166,
    y: 572,
    label: 'Сцепление (корзина и маховик)',
    insetNote: 'Край корзины сцепления на заднем торце ДВС',
    path: 'M1140,480 L1152,482 L1168,512 L1178,548 L1184,586 L1182,622 L1172,650 L1158,668 L1146,672 L1150,642 L1158,608 L1162,568 L1156,528 L1144,498 Z'
  },
  lubrication:{
    view: 'default',
    x: 925,
    y: 762,
    approximate: true,
    insetNote: 'Ориентировочная зона: масляный картер (фильтр слева)',
    path: 'M765,738 L1085,682 L1075,785 L905,838 L785,815 Z'
  },
  cooling:    {
    view: 'default',
    x: 682,
    y: 542,
    path: 'M648,492 L686,476 L722,488 L742,524 L740,566 L712,598 L672,608 L638,592 L622,558 L626,518 Z'
  },
  accessories:{ view: 'default', x: 792, y: 488, path: 'M735,442 L808,422 L855,468 L845,535 L778,552 L732,505 Z' },
  piston:     { view: 'default', x: 905, y: 468, path: 'M745,425 L1045,365 L1068,512 L768,572 Z' },
  general:    { view: 'default', x: 835, y: 455, path: 'M555,225 L1125,205 L1145,675 L625,725 Z' }
});

export const ENGINES = new Map([
  ['ЯМЗ-536', {
    defaultView: 'default',
    views: {
      default: {
        img: '/static/engines/yamz-536.jpg',
        label: 'Левая сторона (топливная аппаратура, ГРМ, генератор, пневмокомпрессор)',
        authenticity: 'exact',
        provenance: 'Заводская 3D-модель ЯМЗ-536, левая сторона (yamz-536_rk_2013.pdf, стр. 6)'
      },
      right: {
        img: '/static/engines/yamz-536-right.jpg',
        label: 'Правая выпускная сторона (турбокомпрессор, EGR, масляный фильтр, водяной насос)',
        authenticity: 'exact',
        provenance: 'Заводская 3D-модель ЯМЗ-536, правая сторона (yamz-536_rk_2013.pdf, стр. 5)'
      },
      clutch: {
        img: '/static/engines/yamz-536-clutch.jpg',
        label: 'Силовой агрегат в сборе со сцеплением (картер сцепления)',
        authenticity: 'family_powertrain',
        provenance: 'Официальная 3D-модель силового агрегата семейства ЯМЗ-536 (53623.1000016-А02, ПАО «Автодизель»)'
      }
    },
    img: '/static/engines/yamz-536.jpg',
    type: 'R6 · турбодизель',
    firing: '1–5–3–6–2–4',
    arrangement: 'Рядный, 6 цил.',
    fuelKind: 'diesel',
    turbocharged: true,
    hasEgr: true,
    hasTimingChain: false,
    authenticity: 'exact',
    provenance: 'Заводская 3D-модель ЯМЗ-536 (yamz-536_rk_2013.pdf, стр. 5–6; ymzmarket.ru)',
    rows: [[1, 2, 3, 4, 5, 6]],
    source: 'https://www.ymzmotor.ru/catalog/dvigateli/ymz-530/536/euro-4-536/ymz-536/',
    zones: {
      crankshaft: { view: 'default', x: 892, y: 602, path: 'M822,548 L872,548 L915,532 L954,534 L962,558 L962,608 L935,622 L904,636 L872,660 L838,672 L832,650 L820,602 Z' },
      valvetrain: { view: 'default', x: 960, y: 132, path: 'M705,108 L900,86 L1065,76 L1152,84 L1166,108 L1164,152 L1050,162 L900,178 L832,186 L822,148 L745,128 Z' },
      fuel:       { view: 'default', x: 1055, y: 230, path: 'M940,168 L1135,142 L1172,225 L1145,288 L972,305 L938,242 Z' },
      timing:     { view: 'default', x: 1185, y: 455, path: 'M1125,360 L1235,352 L1265,485 L1175,555 L1115,490 Z' },
      belt:       { view: 'default', x: 838, y: 412, path: 'M785,295 L865,288 L885,430 L852,528 L800,522 L812,415 Z' },
      alternator: { view: 'default', x: 885, y: 492, path: 'M825,435 L928,420 L952,480 L942,545 L845,562 L818,505 Z' },
      clutch:     {
        view: 'clutch',
        x: 1088,
        y: 378,
        approximate: true,
        label: 'Сцепление (картер сцепления)',
        insetNote: 'Ориентировочная зона: узел внутри картера',
        path: 'M1014,264 L1062,262 L1092,288 L1112,320 L1124,354 L1126,412 L1122,462 L1096,492 L1068,514 L1060,498 L1070,460 L1072,410 L1058,358 L1036,306 Z'
      },
      turbo:      {
        view: 'right',
        x: 476,
        y: 350,
        path: 'M372,315 L384,272 L406,250 L436,246 L458,254 L488,266 L496,294 L514,316 L544,344 L552,378 L548,412 L538,434 L520,448 L488,454 L468,444 L464,424 L458,408 L432,404 L404,394 L382,368 L372,340 Z'
      },
      egr:        {
        view: 'right',
        x: 664,
        y: 148,
        path: 'M333,134 L358,118 L366,106 L396,110 L406,116 L406,128 L392,152 L392,198 L384,210 L362,202 L340,180 L334,152 Z M414,96 L422,82 L462,82 L476,94 L472,110 L418,110 Z M598,104 L622,102 L624,122 L658,120 L692,130 L748,144 L778,162 L768,180 L734,162 L688,154 L668,166 L640,164 L624,154 L622,138 L600,136 Z'
      },
      lubrication:{
        view: 'right',
        x: 594,
        y: 560,
        path: 'M554,464 L564,446 L588,444 L596,456 L614,478 L628,518 L634,626 L622,650 L596,656 L572,648 L558,634 L555,510 Z'
      },
      cooling:    {
        view: 'right',
        x: 694,
        y: 512,
        path: 'M652,442 L674,434 L708,444 L724,474 L728,524 L724,562 L752,620 L744,644 L718,652 L696,626 L678,574 L658,554 L652,516 L648,476 Z'
      },
      accessories:{
        view: 'default',
        x: 1166,
        y: 466,
        path: 'M1142,376 L1180,362 L1216,364 L1218,412 L1208,444 L1212,492 L1192,524 L1164,540 L1142,566 L1110,564 L1088,542 L1084,502 L1106,476 L1134,466 L1144,440 L1138,404 Z'
      },
      piston:     { view: 'default', x: 970, y: 348, path: 'M835,285 L1085,255 L1105,405 L855,442 Z' },
      general:    { view: 'default', x: 920, y: 410, path: 'M745,165 L1145,135 L1175,545 L775,625 Z' }
    }
  }],
  ['ЯМЗ-236М2', {
    defaultView: 'default',
    views: {
      default: {
        img: '/static/engines/yamz-236m2.jpg',
        label: 'Передний левый ракурс (ТНВД, генератор, фильтры масла, водяной насос, привод компрессора)',
        authenticity: 'exact',
        provenance: 'Официальная 3D-модель ЯМЗ-236М2 (ymzmarket.ru, ПАО «Автодизель»)'
      },
      clutch: {
        img: '/static/engines/yamz-236m2-clutch.jpg',
        label: 'Силовой агрегат ЯМЗ-236М2 в сборе со сцеплением и КПП (236М2-1000016)',
        authenticity: 'exact',
        provenance: 'Официальная 3D-модель силового агрегата ЯМЗ-236М2 со сцеплением (236М2-1000016, ymzmarket.ru, ПАО «Автодизель»)'
      }
    },
    img: '/static/engines/yamz-236m2.jpg',
    type: 'V6 · дизель (атмосферный)',
    firing: '1–4–2–5–3–6',
    arrangement: 'V-образный, 6 цил.',
    fuelKind: 'diesel',
    turbocharged: false,
    hasEgr: false,
    hasTimingChain: false,
    authenticity: 'exact',
    provenance: 'Официальная 3D-модель ЯМЗ-236М2 (ymzmarket.ru, ПАО «Автодизель»)',
    rows: [[4, 5, 6], [1, 2, 3]],
    source: 'https://www.ymzmotor.ru/catalog/dvigateli/ymz-v6/236/euro-0-236/yamz-236m2/',
    zones: {
      crankshaft: { view: 'default', x: 815, y: 642, path: 'M698,605 L818,595 L955,552 L968,602 L878,668 L858,702 L712,718 L688,682 Z' },
      valvetrain: { view: 'default', x: 995, y: 372, path: 'M824,414 L855,488 L895,496 L1048,408 L1158,342 L1168,304 L1136,250 L1104,248 L1062,270 L1060,238 L1022,238 L1020,282 L914,344 L832,394 Z' },
      fuel:       { view: 'default', x: 950, y: 186, path: 'M892,158 L954,124 L986,138 L998,162 L996,204 L982,238 L948,256 L922,250 L912,216 L902,190 L888,174 Z' },
      timing:     { view: 'default', x: 590, y: 635, path: 'M530,575 L645,578 L648,682 L538,700 Z' },
      belt:       { view: 'default', x: 575, y: 495, path: 'M545,328 L628,312 L642,578 L555,688 L475,605 L530,455 Z' },
      alternator: { view: 'default', x: 640, y: 308, path: 'M575,275 L678,248 L705,332 L612,368 Z' },
      clutch:     {
        view: 'clutch',
        x: 964,
        y: 534,
        approximate: true,
        label: 'Сцепление (картер сцепления)',
        insetNote: 'Ориентировочная зона: узел внутри картера',
        path: 'M1010,294 L1038,302 L1062,322 L1076,350 L1076,392 L1056,424 L1042,414 L1030,382 L1038,352 L1032,324 L1012,304 Z M968,492 L1014,466 L1026,480 L1020,502 L1006,528 L984,554 L956,570 L918,578 L884,570 L892,542 L926,514 Z'
      },
      lubrication:{ view: 'default', x: 745, y: 478, path: 'M664,415 L710,362 L758,382 L764,458 L825,478 L842,522 L738,592 L702,555 L702,508 L664,475 Z' },
      cooling:    { view: 'default', x: 538, y: 525, path: 'M422,495 L498,422 L578,435 L648,548 L605,638 L495,595 L425,522 Z' },
      accessories:{
        view: 'default',
        x: 524,
        y: 356,
        approximate: true,
        label: 'Пневмокомпрессор (привод и площадка)',
        insetNote: 'Ориентировочная зона: кронштейн и натяжитель привода',
        path: 'M502,290 L544,278 L572,296 L574,318 L564,348 L544,368 L534,394 L534,424 L518,444 L498,440 L484,418 L482,388 L496,368 L510,350 L500,322 Z'
      },
      piston:     { view: 'default', x: 1005, y: 448, path: 'M865,455 L1125,342 L1148,425 L910,552 Z' },
      general:    { view: 'default', x: 815, y: 435, path: 'M555,235 L1085,225 L1105,545 L625,675 Z' }
    }
  }],
  ['ЗМЗ-5234.10', {
    defaultView: 'default',
    views: {
      default: {
        img: '/static/engines/zmz-5234.jpg',
        label: 'Передний ракурс (карбюратор К-135, генератор, помпа, трамблёр, маслофильтр)',
        authenticity: 'exact',
        provenance: 'Реальное фото ЗМЗ-5234.10 в сборе с навесным (К-135, генератор, ремень, задний трамблёр)'
      },
      clutch: {
        img: '/static/engines/zmz-5234-clutch.jpg',
        label: 'Задний левый ракурс со стороны картера сцепления',
        authenticity: 'exact',
        provenance: 'Реальное фото ЗМЗ-5234.10 со стороны картера сцепления (pulscen.ru, студийная обработка)'
      }
    },
    img: '/static/engines/zmz-5234.jpg',
    type: 'V8 · бензин (карбюратор)',
    firing: '1–5–4–2–6–3–7–8',
    arrangement: 'V-образный, 8 цил.',
    fuelKind: 'gasoline',
    turbocharged: false,
    hasEgr: false,
    hasTimingChain: false,
    authenticity: 'exact',
    provenance: 'Реальное фото ЗМЗ-5234.10 в сборе с навесным и вид со стороны картера сцепления',
    rows: [[5, 6, 7, 8], [1, 2, 3, 4]],
    source: 'https://uazbuka.ru/lib/zmz_eng/ZMZ_PP5234%285%29-2025.pdf',
    zones: {
      crankshaft: { view: 'default', x: 855, y: 730, path: 'M765,672 L918,655 L948,735 L932,805 L815,785 L758,745 Z' },
      valvetrain: { view: 'default', x: 622, y: 412, path: 'M502,338 L538,308 L658,368 L768,432 L738,492 L696,512 L565,442 L482,385 Z' },
      fuel:       { view: 'default', x: 805, y: 210, path: 'M738,148 L868,155 L862,272 L752,265 Z' },
      ignition:   { view: 'default', x: 602, y: 245, path: 'M548,205 L638,195 L655,282 L565,292 Z' },
      timing:     { view: 'default', x: 958, y: 615, path: 'M882,542 L1035,542 L1035,688 L882,688 Z' },
      belt:       { view: 'default', x: 828, y: 526, path: 'M625,655 L978,408 L1085,465 L1085,738 L968,818 L615,755 L612,718 L948,782 L1052,705 L1052,485 L972,445 L652,672 Z' },
      alternator: { view: 'default', x: 615, y: 678, path: 'M528,645 L625,585 L702,645 L702,742 L615,765 L525,702 Z' },
      clutch:     {
        view: 'clutch',
        x: 958,
        y: 636,
        approximate: true,
        label: 'Сцепление (картер сцепления)',
        insetNote: 'Ориентировочная зона: узел внутри картера',
        path: 'M892,474 L938,464 L982,462 L1018,480 L1052,512 L1082,542 L1140,584 L1142,624 L1136,678 L1130,710 L1106,742 L1068,768 L1020,796 L986,826 L952,842 L924,844 L902,832 L878,808 L830,794 L794,772 L780,730 L778,684 L790,636 L810,584 L838,542 L866,506 Z'
      },
      lubrication:{ view: 'default', x: 928, y: 215, path: 'M870,98 L915,70 L975,85 L988,165 L982,345 L872,345 L864,165 Z' },
      cooling:    { view: 'default', x: 1015, y: 488, path: 'M942,418 L1068,425 L1095,512 L1022,562 L942,518 Z' },
      accessories:{ hidden: true, reason: 'Компрессор / насос ГУР — навесной узел шасси ПАЗ (не установлен на базовом ДВС)' },
      piston:     { view: 'default', x: 618, y: 518, path: 'M515,435 L735,515 L698,605 L495,525 Z' },
      general:    { view: 'default', x: 785, y: 475, path: 'M520,265 L1035,285 L1045,735 L545,715 Z' }
    }
  }],
  ['ЗМЗ-40904.10', {
    defaultView: 'default',
    views: {
      default: {
        img: '/static/engines/zmz-409.jpg',
        label: 'Передний правый ракурс (ГРМ, помпа, насос ГУР, катушки, корзина сцепления)',
        authenticity: 'family_only',
        provenance: 'Заводская 3D-модель семейства ЗМЗ-40905.10 (zmz-40904-40905_rk_2025.pdf, стр. 5)'
      }
    },
    img: '/static/engines/zmz-409.jpg',
    type: 'R4 · бензин DOHC (Евро-3)',
    firing: '1–3–4–2',
    arrangement: 'Рядный, 4 цил.',
    fuelKind: 'gasoline',
    turbocharged: false,
    hasEgr: false,
    hasTimingChain: true,
    authenticity: 'family_only',
    provenance: 'Заводская 3D-модель семейства ЗМЗ-40905.10 (zmz-40904-40905_rk_2025.pdf, стр. 5)',
    rows: [[1, 2, 3, 4]],
    source: zmz409Source,
    zones: createZmz409Zones()
  }],
  ['ЗМЗ-40905.10', {
    defaultView: 'default',
    views: {
      default: {
        img: '/static/engines/zmz-409.jpg',
        label: 'Передний правый ракурс (ГРМ, помпа, насос ГУР, катушки, корзина сцепления)',
        authenticity: 'exact',
        provenance: 'Заводская 3D-модель ЗМЗ-40905.10 (zmz-40904-40905_rk_2025.pdf, стр. 5)'
      }
    },
    img: '/static/engines/zmz-409.jpg',
    type: 'R4 · бензин DOHC (Евро-4)',
    firing: '1–3–4–2',
    arrangement: 'Рядный, 4 цил.',
    fuelKind: 'gasoline',
    turbocharged: false,
    hasEgr: false,
    hasTimingChain: true,
    authenticity: 'exact',
    provenance: 'Заводская 3D-модель ЗМЗ-40905.10 (zmz-40904-40905_rk_2025.pdf, стр. 5)',
    rows: [[1, 2, 3, 4]],
    source: zmz409Source,
    zones: createZmz409Zones()
  }]
]);

/* F01-F14 -> engine zone key. Labels come from the server fault catalog (GET /api/v1/fault-types). */
export const CODE_TO_ZONE = Object.freeze({
  F01: 'valvetrain', F02: 'lubrication', F03: 'cooling', F04: 'belt', F05: 'alternator',
  F06: 'clutch', F07: null, F08: 'fuel', F09: 'turbo', F10: 'accessories',
  F11: 'egr', F12: 'ignition', F13: 'fuel', F14: 'timing',
});

/* Canonical v6 Russian fallback titles used only before GET /api/v1/fault-types resolves. */
export const CODE_TITLES_V6 = Object.freeze({
  F01: 'Клапанный механизм',
  F02: 'Низкое давление масла',
  F03: 'Перегрев, охлаждающая жидкость в масле',
  F04: 'Ремённый привод агрегатов',
  F05: 'Генератор',
  F06: 'Сцепление',
  F07: 'Коробка передач (вне блока ДВС)',
  F08: 'Дизельная топливоподача',
  F09: 'Турбокомпрессор, наддув',
  F10: 'Компрессор пневмотормозов, насос ГУР',
  F11: 'Рециркуляция отработавших газов',
  F12: 'Зажигание',
  F13: 'Подача бензина',
  F14: 'Цепь ГРМ, гидронатяжитель',
});
