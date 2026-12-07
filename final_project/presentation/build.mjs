import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { spawnSync } from 'node:child_process';

// Editable native PowerPoint charts, tables, diagrams and text.
// The runtime paths can be overridden when rebuilding elsewhere.
const HERE=path.dirname(fileURLToPath(import.meta.url));
const REPO=path.resolve(HERE,'../..');
const RUNTIME=process.env.CODEX_PRESENTATION_RUNTIME || 'C:/Users/Office/.cache/codex-runtimes/codex-primary-runtime/dependencies';
process.env.RUNTIME_NODE_MODULES ??= path.join(RUNTIME,'node/node_modules');
const SKILL=process.env.CODEX_PRESENTATION_SKILL || 'C:/Users/Office/.codex/plugins/cache/openai-primary-runtime/presentations/26.1205.12249/skills/presentations';
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(RUNTIME,'node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs')));
const {makeSpeakerNotesParagraphs,applyPresentationChartFont,finalizePresentation}=await import(pathToFileURL(path.join(SKILL,'container_tools/artifact_tool_utils.mjs')));
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(path.join(SKILL,'container_tools/native_layout_slots.mjs')));
const OUT=path.join(HERE,'.build'); await fs.mkdir(OUT,{recursive:true});
await fs.mkdir(path.join(OUT,'finalized'),{recursive:true});
const hw1FigurePdf=path.join(REPO,'report/figures/architecture-stages-v5.pdf');
const hw1FigurePng=path.join(OUT,'hw1-architecture.png');
const poppler=process.env.PDFTOPPM || path.join(RUNTIME,'native/poppler/Library/bin/pdftoppm.exe');
const hw1Render=spawnSync(poppler,['-png','-singlefile','-scale-to','3200',hw1FigurePdf,path.join(OUT,'hw1-architecture')],{encoding:'utf8',timeout:30000});
if(hw1Render.status!==0)throw new Error(`Cannot render the original HW1 architecture figure: ${hw1Render.stderr}`);
const C={bg:'#F7F5EF',navy:'#183443',teal:'#087D78',pale:'#E2F0EB',blue:'#467C9F',light:'#E8EEF1',muted:'#536774',orange:'#D48A45',line:'#D7DFDE',white:'#FFFFFF'};
const p=Presentation.create({slideSize:{width:1280,height:720}});
const font='Arial'; const charts=[];
const readJson=async s=>JSON.parse(await fs.readFile(path.join(REPO,s),'utf8'));
const pilot=await readJson('results/pilot/summary.json');
const conv=await readJson('results/pilot/layers/summary.json');
const stages=await readJson('results/android_ptq/stages/summary.json');
const rows=(await fs.readFile(path.join(REPO,'results/hw2/report_metrics.csv'),'utf8')).trim().split(/\r?\n/).map(l=>l.split(','));
const models=rows.slice(1).map(r=>Object.fromEntries(rows[0].map((k,i)=>[k,i>1&&i<12?Number(r[i]):r[i]])));
const [teacher,ce,kd,int8]=models;
const f=(v,d=2)=>Number(v).toFixed(d).replace('.',',');
const empty={style:'solid',fill:'none',width:0};
function box(s,x,y,w,h,fill=C.white,stroke='none',radius=false,name='Panel'){return s.shapes.add({name,geometry:radius?'roundRect':'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:stroke,width:stroke==='none'?0:1.5}});}
function text(s,t,x,y,w,h,size=20,color=C.navy,bold=false,name='Body',align='left'){
 const a=box(s,x,y,w,h,'none','none',false,name); a.text=t;
 a.text.style={typeface:font,fontSize:`${size}pt`,color,bold,alignment:align,verticalAlignment:'top',insets:0,autoFit:'none'};return a;
}
function line(s,x,y,w,color=C.line){box(s,x,y,w,1.4,color);}
function arrow(s,x,y,w,color=C.teal){const a=s.shapes.add({name:'Flow arrow',geometry:'rightArrow',position:{left:x,top:y,width:w,height:15},fill:color,line:empty});return a;}
const layout=p.layouts.add('Body');
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:54,top:40,width:1172,height:58},style:{typeface:font,fontSize:'32pt',bold:true,color:C.navy,insets:0}});
const subSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:54,top:106,width:1172,height:55},style:{typeface:font,fontSize:'18pt',color:C.muted,insets:0}});
addSlideNumber(layout,{position:{left:1174,top:675,width:45,height:26},style:{typeface:font,fontSize:'17pt',color:C.muted,alignment:'right',insets:0}});
function slide(title,subtitle){const s=p.slides.add({layout:'Body'});s.background.fill=C.bg;const th=fillLayoutSlot(s,titleSlot,title);const sh=fillLayoutSlot(s,subSlot,subtitle);th.text.style={typeface:font,fontSize:'32pt',bold:true,color:C.navy,insets:0};sh.text.style={typeface:font,fontSize:'18pt',color:C.muted,insets:0};return s;}
function notes(s,cues,sources){s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});}
function caption(s,t,y=620){text(s,t,54,y,1140,48,17,C.muted);}
function chart(s,type,cfg,source){const c=s.charts.add(type,{chartFill:'none',plotAreaFill:'none',chartLine:empty,plotAreaLine:empty,titleTextStyle:{typeface:font,fontSize:'19pt',bold:true,fill:C.navy},...cfg});applyPresentationChartFont(c,{fontFamily:font});charts.push({c,source,slide:p.slides.items.length});return c;}
const tx={typeface:font,fontSize:'17pt',fill:C.muted};
const axis={textStyle:tx,line:empty,majorGridlines:{style:'solid',fill:C.line,width:1}};
function bars(s,title,cats,values,x,y,w,h,max,colors,source,number='0.00'){
 const cs=[...cats].reverse(),vs=[...values].reverse(),cols=[...(colors||values.map(()=>C.teal))].reverse();
 return chart(s,'bar',{position:{left:x,top:y,width:w,height:h},title,categories:cs,series:[{name:title,values:vs,fill:C.teal,points:vs.map((_,i)=>({idx:i,fill:cols[i]})),valuesFormatCode:number}],hasLegend:false,barOptions:{direction:'bar',grouping:'clustered',gapWidth:80},xAxis:{textStyle:tx,line:empty,majorGridlines:null},yAxis:{...axis,min:0,max,majorUnit:max===1?0.2:max>120?50:max>90?20:10,numberFormatCode:max===1?'0%':'0'},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:number,textStyle:{...tx,bold:true,fill:C.navy}}},source);
}
async function picture(s,filename,x,y,w,h,fit='contain'){const b=await fs.readFile(filename);return s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:filename.endsWith('.jpg')?'image/jpeg':'image/png',alt:path.basename(filename),fit,position:{left:x,top:y,width:w,height:h}});}

// 1. Dedicated cover with a real dataset photograph.
{
const s=p.slides.add();s.background.fill=C.navy;
await picture(s,path.join(REPO,'android/app/src/main/assets/photos/076.jpg'),640,0,640,720,'cover');
text(s,'Распознавание блюд\nна Android',54,115,555,215,42,C.white,true,'Title');
text(s,'От профилирования ResNet-50\nк компактной модели INT8',54,340,545,105,24,'#B8DCD4',false,'Subtitle');
text(s,'Назаров\nДистилляция и ускорение моделей\nИтоговый проект',54,560,555,105,18,C.white);
notes(s,['Проект решает задачу трёх подсказок названия блюда на телефоне без обращения к серверу.','На обложке реальная фотография pizza/2406842 из фиксированного набора демонстрации.'],['report/HW2_Food101.md','android/app/src/main/assets/reference.json','android/app/src/main/assets/photos/076.jpg']);
}
// 2. Actual screenshots are supplied by the device capture pass.
{
const s=slide('Один снимок — три подсказки','Сценарий офлайн-дневника: несколько запросов за приём пищи от одного пользователя');
const shotDir=path.join(REPO,'final_project/screenshots');
const shotConfig=[['gallery.png','Выбрать фото'],['results.png','Сравнить предсказания'],['metrics.png','Сравнить модели']];
for(let i=0;i<3;i++){
 const x=74+i*400;
 const sp=path.join(shotDir,shotConfig[i][0]);
 if(await fs.stat(sp).catch(()=>false))await picture(s,sp,x+65,163,245,465);
 else{if(process.env.RELEASE==='1')throw new Error(`Required real phone screenshot missing: ${sp}`);box(s,x+75,175,225,440,C.light,C.line,true);text(s,'Реальный скриншот\nбудет добавлен\nпосле проверки\nна телефоне',x+90,310,195,170,19,C.muted,false,'Screenshot placeholder','center');}
 text(s,shotConfig[i][1],x,633,375,32,19,C.navy,true,'Panel heading','center');
}
notes(s,['Встроенный набор фотографий позволяет показать приложение без копирования личных снимков.','Демонстрация запускает исходную и финальную модель на одном фото; единичные времена в интерфейсе не заменяют контролируемый бенчмарк.','В новом приложении обе модели воспроизвели собственные упорядоченные top-3 эталоны Python на всех 101 встроенном JPEG.','Также предусмотрены системный выбор файла и запуск камеры.'],['final_project/screenshots/gallery.png','final_project/screenshots/results.png','final_project/screenshots/metrics.png','final_project/verification/all_101.json','android']);
}
// 3. Begin with only the original model, before introducing the student.
{
const s=slide('Сначала нашли узкое место ResNet-50','Intel CPU Core i7-1165G7, FP32, 4 потока, batch 1, после прогрева');
const shares=['forward','decode','preprocess','top3'].map(k=>pilot.models.teacher.stages[k].percent_of_elapsed/100);
chart(s,'pie',{position:{left:55,top:185,width:510,height:385},title:'Этапы обработки JPEG',categories:['Сеть','JPEG','Тензор','Top-3'],series:[{name:'Доля времени',values:shares,points:[{idx:0,fill:C.blue},{idx:1,fill:C.orange},{idx:2,fill:C.teal},{idx:3,fill:C.muted}],valuesFormatCode:'0.00%'}],hasLegend:true,legend:{position:'bottom',textStyle:tx},dataLabels:{showPercent:false}},'results/pilot/summary.json; teacher.stages percent_of_elapsed, 505 images');
text(s,'93,62%',645,194,500,70,42,C.blue,true);
text(s,'всего времени обработки\nзанимал прямой проход сети',645,275,530,75,22);
text(s,'73,1% собственного времени CPU\nв профиле пришлось на свёртки',645,377,540,80,21);
text(s,'36 свёрток 1×1 → 42,8 мс\nна все вызовы за снимок',645,477,540,75,23,C.teal,true);
caption(s,'Пилот на 505 JPEG. Возник вопрос: что даст архитектура с меньшим числом преобразований 1×1?');
notes(s,['Диаграмма показывает доли суммарного времени 505 фотографий, а не сумму медиан.','73,1% — self CPU в отдельной трассе PyTorch. 42,8 мс относится ко всем 36 свёрткам 1×1 исходного профиля.','Профиль на Intel CPU помог выбрать архитектуру; на Galaxy эффект проверен отдельно на XNNPACK.'],['results/pilot/summary.json','results/pilot/teacher-operators.txt','report/HW2_Food101.md']);
}
// 4. Exact submitted HW1 source figure, preserved without redrawing.
{
const archLayout=p.layouts.add('HW1 architecture');
const archTitle=defineLayoutSlot(archLayout,{name:'Title',type:'title',index:0,position:{left:20,top:45,width:280,height:58},style:{typeface:font,fontSize:'32pt',bold:true,color:C.navy,insets:0}});
addSlideNumber(archLayout,{position:{left:1174,top:675,width:45,height:26},style:{typeface:font,fontSize:'17pt',color:C.muted,alignment:'right',insets:0}});
const s=p.slides.add({layout:'HW1 architecture'});s.background.fill=C.white;box(s,0,0,295,720,C.bg);
const title=fillLayoutSlot(s,archTitle,'Архитектура');title.text.style={typeface:font,fontSize:'32pt',bold:true,color:C.navy,insets:0};
text(s,'Схема из HW1',30,132,240,30,17,C.muted);
text(s,'Меньше блоков\nи свёрток 1×1\nв основной ветви',30,246,248,116,20,C.navy);
text(s,'Стадия 3',30,417,245,35,22,C.teal,true,'Panel heading');
text(s,'−18,85 мс',30,465,245,50,30,C.teal,true);
text(s,'−74,3%',30,522,245,45,26,C.teal,true);
text(s,'Intel CPU\nFP32, 4 потока\nbatch 1',30,612,245,83,17,C.muted);
await picture(s,hw1FigurePng,306,25,950,650);
notes(s,['По просьбе автора используется полная исходная схема из уже сданного HW1: сохранены все подписи, размеры, ветви и измеренные времена.','Файл report/figures/architecture-stages-v5.pdf побайтно совпадает по потоку содержимого со схемой /ReportFigure2 на странице 2 сданного HW1_Report_Nazarov.pdf.','Тайминги стадий включают BatchNorm, ReLU, shortcut и сложение; это отдельный замер на границах модулей.','Наибольшая экономия полного времени стадии — 18,85 мс на стадии 3, или 74,3%. Входной блок и MaxPool в исходной схеме показывают время учителя, как в HW1.'],['HW1_Report_Nazarov.pdf, страница 2','report/figures/architecture-stages-v5.pdf','results/pilot/components/components.csv']);
}
// 5. Native grouped convolution chart, layer-name attribution.
{
const s=slide('На каких свёртках выиграли время','Повторный профиль с именами модулей, Intel CPU: 16 одинаковых входов, 4 потока, FP32');
const keys=['stem_7x7','block_3x3','shortcut_1x1','main_1x1'];
chart(s,'bar',{position:{left:54,top:175,width:1160,height:395},title:'Среднее время свёрток за проход, мс',categories:['Входная 7×7','3×3 в блоках','1×1 остаточная ветвь','1×1 основная ветвь'],series:[{name:'ResNet-50',values:keys.map(k=>conv.groups.resnet50[k].mean_ms_per_forward),fill:C.blue,valuesFormatCode:'0.00'},{name:'ResNet-18',values:keys.map(k=>conv.groups.resnet18[k].mean_ms_per_forward),fill:C.teal,valuesFormatCode:'0.00'}],hasLegend:true,legend:{position:'bottom',textStyle:tx},barOptions:{direction:'bar',grouping:'clustered',gapWidth:65},xAxis:{textStyle:tx,line:empty},yAxis:{...axis,min:0,max:55,majorUnit:10,numberFormatCode:'0'},dataLabels:{showValue:true,numberFormatCode:'0.00',position:'outEnd',textStyle:{...tx,bold:true,fill:C.navy}}},'results/pilot/layers/summary.json; unique aten::mkldnn_convolution durations; 16 forwards/model');
text(s,'Самая большая экономия: основная ветвь 1×1, 48,61 → 0 мс',54,590,1165,40,22,C.teal,true);
caption(s,'Вызовы за проход: [32, 4, 16, 1] → [0, 3, 16, 1]. Каждая свёртка учтена один раз.',641);
notes(s,['Это не исходный профиль с 42,8 мс: в повторном замере разделены основная (48,61) и остаточная (10,69) ветви.','Свёртки привязаны к полным именам Conv2d; вложенные операции не суммируются повторно.','Эти миллисекунды нельзя переносить на Galaxy: там иной CPU и XNNPACK.'],['results/pilot/layers/layers.csv','results/pilot/layers/summary.json']);
}
// 6. Controlled distillation.
{
const s=slide('Дистилляция вернула часть точности','Food-101: 101 класс, 101 000 изображений; полный тест — 25 250 изображений');
const qualityChart=bars(s,'Top-3',['Исходная R50','R18 CE','R18 KD'],[teacher.top3_percent/100,ce.top3_percent/100,kd.top3_percent/100],54,185,735,355,1,[C.blue,'#6D868D',C.teal],'results/hw2/report_metrics.csv; full Food-101 test split','0.000%');
qualityChart.dataLabels={position:'inEnd',textStyle:{...tx,bold:true,fill:C.white}};
text(s,'+164',835,211,360,70,40,C.teal,true);
text(s,'дополнительных попадания\nв top-3 против обучения\nтолько по меткам',835,292,360,120,21);
text(s,'L = 0,5 CE + 0,5 T² KL\nT = 2',835,448,360,80,22,C.navy,true);
caption(s,'CE и KD: одинаковые стартовые веса, данные и 4 эпохи. Учитель заморожен; аугментированные изображения общие.',604);
notes(s,['Food-101: 101 000 изображений, 101 категория. Официальный test состоит из 25 250 фото.','Из train выделено 70 700 fit и 5 050 validation. Одинаковая ImageNet инициализация, 4 эпохи, AdamW, batch96; checkpoint выбран по validation.','KD: KL направлена от распределения учителя к студенту, temperature2, T² масштабирование. 487 восстановленных и323 потерянных попадания дают164 в сумме.'],['results/hw2/report_metrics.csv','report/HW2_Food101.md']);
}
// 7. PTQ process and negligible net quality difference.
{
const s=slide('INT8: сжали готовую модель без переобучения','Статическая посттренировочная квантизация для ExecuTorch / XNNPACK CPU');
const nodes=[['Готовый ResNet-18','Дистиллированные веса'],['Калибровка','505 train-фото, 5 на класс'],['Экспорт INT8','Поканальные веса']];
for(let i=0;i<3;i++){let x=54+i*405;box(s,x,190,360,105,i===2?C.pale:C.white,C.line,true);text(s,nodes[i][0],x+18,207,324,31,21,C.navy,true,'Panel heading','center');text(s,nodes[i][1],x+15,253,330,31,17,C.muted,false,'Body','center');if(i<2)arrow(s,x+369,234,27);}
line(s,54,335,1168);
text(s,'93,628% → 93,620%',54,375,750,70,37,C.teal,true);
text(s,'Top-3 на всех 25 250 тестовых фото',54,454,740,40,22);
text(s,'−2',902,372,250,75,44,C.orange,true);
text(s,'чистых попадания\nпосле квантизации',902,459,300,85,21);
text(s,'В экспортированном графе проверены INT8: 20 свёрток и 1 линейный слой',54,562,1170,58,22,C.navy,true);
notes(s,['Калибровка использует только тренировочную выборку, не тест. Eval preprocessing 224×224 одинаков.','60 фотографий стали правильными, 62 — неправильными по top-3, итого минус2. Есть детерминированное разрешение одинаковых значений top-3.','Статические активации и поканальные веса. PT2E prepare→calibration→convert, затем XNNPACK export.'],['results/hw2/report_metrics.csv','report/HW2_Food101.md','results/ptq']);
}
// 8. The common-series deployment latency comparison.
{
const s=slide('На Galaxy полный запрос ускорился в 5,53 раза','Galaxy S24+, XNNPACK CPU, 4 потока, batch 1; 303 запроса на каждый вариант');
bars(s,'Медиана прямого прохода, мс',['ResNet-50','R18 INT8'],[teacher.median_forward_ms,int8.median_forward_ms],54,190,560,345,65,[C.blue,C.teal],'results/hw2/report_metrics.csv; 303 warmed requests/model');
bars(s,'p95 JPEG → top-3, мс',['ResNet-50','R18 INT8'],[teacher.p95_jpeg_to_top3_ms,int8.p95_jpeg_to_top3_ms],665,190,560,345,85,[C.blue,C.teal],'results/hw2/report_metrics.csv; 303 warmed requests/model');
text(s,'−48,80 мс / −89,3%',96,560,500,42,26,C.teal,true);
text(s,'−57,80 мс / −81,9%',710,560,500,42,26,C.teal,true);
caption(s,'Общая серия: 3 прохода по одним 101 JPEG, 20 прогревов, смена порядка моделей, без отладчика.',635);
notes(s,['Сравнение использует только общую серию HW2, не смешивает прежние пилоты.','Модели загружены заранее; измеряется прогретый сценарий. Устройство SM-S926B, Android16, энергосбережение отключено.','Разница в ускорении forward и e2e ожидаема: JPEG decode и подготовка тензора выполняются при каждом запросе.'],['results/hw2/report_metrics.csv','report/HW2_Food101.md']);
}
// 9. Resource envelope, distinct from just parameter count.
{
const s=slide('Уменьшились и файл модели, и память процесса','Исходная ResNet-50 FP32 → финальная ResNet-18 KD INT8');
bars(s,'Экспорт .pte, МБ',['ResNet-50','R18 INT8'],[teacher.export_mb,int8.export_mb],54,190,560,345,110,[C.blue,C.teal],'results/hw2/report_metrics.csv; decimal MB');
bars(s,'PSS процесса, МиБ',['ResNet-50','R18 INT8'],[teacher.sampled_peak_pss_mib_mean,int8.sampled_peak_pss_mib_mean],665,190,560,345,240,[C.blue,C.teal],'results/hw2/report_metrics.csv; mean of three sampled lifecycle peaks');
text(s,'−83,49 МБ / −88,1%',96,560,500,42,26,C.teal,true);
text(s,'−86,93 МиБ / −42,3%',710,560,500,42,26,C.teal,true);
caption(s,'PSS: среднее трёх измеренных максимумов в чистом процессе с одной моделью. Это не размер весов.',630);
notes(s,['PSS получен при отдельном запуске каждой модели, 3 повтора. Учтены загрузка, прогрев, inference и освобождение.','Это максимум дискретных сэмплов, не гарантированный мгновенный пик. Реальный интервал мониторинга около79,5мс.','Размер файла измеряется в десятичных MB; PSS — MiB. Диапазоны: teacher205,125–206,212; INT8117,554–120,499MiB.'],['results/hw2/report_metrics.csv','report/HW2_Food101.md']);
}
// 10. Why the request speedup is smaller than the network speedup.
{
const s=slide('После ускорения сети важен путь JPEG → тензор','Разбор этапов на Galaxy S24+: отдельный инструментированный проход по 101 JPEG');
const keys=['decode_rgb_ms','resize_crop_norm_tensor_ms','forward_ms','top3_readback_labels_ms'];
const labels=['JPEG','Тензор','Сеть','Top-3'];const colors=[C.orange,'#97B7AD',C.teal,C.muted];
chart(s,'bar',{position:{left:54,top:185,width:1160,height:330},title:'Среднее время этапов, мс',categories:['R18 INT8','R18 FP32'],series:keys.map((k,i)=>({name:labels[i],values:[stages.models.resnet18_int8.mean_ms[k],stages.models.resnet18_fp32.mean_ms[k]],fill:colors[i],valuesFormatCode:'0.00'})),hasLegend:true,legend:{position:'bottom',textStyle:tx},barOptions:{direction:'bar',grouping:'stacked',gapWidth:80},xAxis:{textStyle:tx,line:empty},yAxis:{...axis,min:0,max:30,majorUnit:5,numberFormatCode:'0'},dataLabels:{showValue:false}},'results/android_ptq/stages/summary.json; arithmetic means over 101 photos/model');
text(s,'43,4%',54,545,255,67,38,C.orange,true);
text(s,'времени запроса INT8 осталось вне сети:\nJPEG, подготовка тензора и top-3',310,544,890,82,23);
caption(s,'Оптимизация пути JPEG → тензор — следующий шаг; он выходит за рамки работы по данному курсу.',640);
notes(s,['Средние: FP32 decode2,287 + tensor1,828 + forward21,413 + top30,047 =25,575мс; INT82,174+1,820+5,277+0,047=9,319мс.','Не путать эти средние с p95 общей серии на предыдущих слайдах. Это отдельный инструментированный замер, который объясняет структуру накладных расходов.'],['results/android_ptq/stages/summary.json']);
}
// 11. Full controlled comparison in one editable native table.
{
const s=slide('Сводное сравнение моделей','Качество — 25 250 тестовых фото; задержка — общая серия на Galaxy S24+');
const headers=['Модель','Top-1, %','Top-3, %','Forward, мс','p95, мс','Файл, МБ','PSS, МиБ'];
const names=['R50 FP32','R18 CE FP32','R18 KD FP32','R18 KD INT8'];
const values=[headers,...models.map((m,i)=>[names[i],f(m.top1_percent,3),f(m.top3_percent,3),f(m.median_forward_ms),f(m.p95_jpeg_to_top3_ms),f(m.export_mb),f(m.sampled_peak_pss_mib_mean)])];
const t=s.tables.add({rows:5,columns:7,left:54,top:205,width:1170,height:310,columnWidths:[228,145,145,177,148,164,163],values});
t.borders.assign({style:'solid',fill:C.bg,width:2});
for(let r=0;r<5;r++){t.rows[r].height=62;for(let c=0;c<7;c++){let cell=t.getCell(r,c);cell.fill=r===0?C.navy:r===4?C.pale:r%2?C.white:C.light;cell.text.style={typeface:font,fontSize:'17pt',color:r===0?C.white:C.navy,bold:r===0||r===4,alignment:c===0?'left':'center',verticalAlignment:'middle',insets:8};}}
text(s,'CE — контроль обучения, KD — дистилляция знаний',54,558,1170,38,21);
caption(s,'Forward — медиана; p95 — JPEG → top-3. PSS — среднее трёх измеренных максимумов процесса.',628);
notes(s,['Эта таблица позволяет отделить эффект дистилляции от выбора архитектуры и от квантизации.','CE и KD FP32 имеют одинаковые размеры и почти одинаковую скорость; KD улучшает точность.','Все цифры непосредственно прочитаны из сохранённого report_metrics.csv при сборке презентации.'],['results/hw2/report_metrics.csv']);
}
// 12. Final deployment decision, transparent cost.
{
const s=slide('Итог: компактная модель для офлайн-приложения','Для демонстрации выбрана ResNet-18 KD INT8');
text(s,'12,77 мс',54,206,500,85,46,C.teal,true);
text(s,'p95 полного запроса',54,299,540,42,23);
text(s,'11,31 МБ',705,206,520,85,46,C.teal,true);
text(s,'файл модели на телефоне',705,299,520,42,23);
line(s,54,378,1170);
text(s,'Цена ускорения: −1,56 п.п. top-3',54,421,1170,60,30,C.navy,true);
text(s,'Исходная модель дала на 393 правильные тройки больше\nиз 25 250 фотографий; финальная сохранила 93,620% top-3.',54,503,1170,90,24);
caption(s,'Получен рабочий Android-демонстратор: выбор фото, два предсказания и сравнение метрик.',641);
notes(s,['Forward ускорился9,38×, полный запрос по p95 5,53×. Файл модели меньше на88,1%, измеренный PSS меньше на42,3%.','Обе модели проходят заданные пороги, поэтому финальный выбор основан на совокупности задержки, размера и потери качества.','Тест охватывает Food-101 и прогретый сценарий JPEG на Galaxy S24+, не произвольные личные фото и не холодный запуск.','Полные протоколы, контрольные суммы экспортов и данные находятся в репозитории.'],['results/hw2/report_metrics.csv','report/HW2_Food101.md','final_project/screenshots']);
}

const stamp=process.env.BUILD_STAMP || new Date().toISOString().replace(/[:.]/g,'-');
const candidate=path.join(OUT,`candidate-${stamp}.pptx`);
await (await PresentationFile.exportPptx(p)).save(candidate);
const chartSources=Object.fromEntries(charts.map((r,i)=>[`ppt/slides/charts/chart${i+1}.xml`,r.source]));
await fs.writeFile(path.join(OUT,'chart-sources.json'),JSON.stringify(chartSources,null,2));
const sourceAttach=spawnSync(path.join(RUNTIME,'python/python.exe'),[path.join(HERE,'attach_chart_sources.py'),candidate,path.join(OUT,'chart-sources.json')],{encoding:'utf8'});if(sourceAttach.status!==0)throw new Error(sourceAttach.stderr);
await fs.writeFile(path.join(OUT,`deck-${stamp}.json`),JSON.stringify(p.toProto()));
for(let i=0;i<p.slides.items.length;i++){
 const png=await p.export({slide:p.slides.items[i],format:'png',scale:Number(process.env.RENDER_SCALE||1)});
 await fs.writeFile(path.join(OUT,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
const pdfPath=path.join(OUT,`Final_Project_Nazarov-${stamp}.pdf`);
const py=spawnSync(path.join(RUNTIME,'python/python.exe'),[path.join(HERE,'render_pdf.py'),OUT,pdfPath],{encoding:'utf8'});if(py.status!==0)throw new Error(py.stderr);console.log(py.stdout);
if(process.env.FINALIZE==='1'){
const finalPptx=path.join(OUT,'finalized',`Final_Project_Nazarov-${stamp}.pptx`);
const result=await finalizePresentation({workspaceDir:HERE,candidatePath:candidate,finalPath:finalPptx,explicitTotalSlideCount:12,pythonExecutable:path.join(RUNTIME,'python/python.exe'),integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--require-native-table-slide','11'],requiredNativeTableOwnerSlides:[11],requiredNativeChartOwnerSlides:[3,5,6,8,9,10],fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,receiptPath:path.join(OUT,`validation-${stamp}.json`)});
console.log(JSON.stringify({finalPath:result.finalPath,receiptPath:result.receiptPath,sha256:result.finalSha256,slides:12,nativeCharts:8,nativeTables:1,validation:'passed'}));
if(process.env.RELEASE==='1'){
const releasedPdf=path.join(REPO,'Final_Project_Nazarov.pdf');
await fs.copyFile(finalPptx,path.join(HERE,'Final_Project_Nazarov.pptx'));
await fs.copyFile(pdfPath,releasedPdf);
if(process.platform==='win32' && process.env.POWERPOINT_PDF!=='0'){
 const nativePdf=spawnSync('powershell.exe',['-NoProfile','-ExecutionPolicy','Bypass','-File',path.join(HERE,'export_powerpoint.ps1'),'-PptxPath',path.join(HERE,'Final_Project_Nazarov.pptx'),'-PdfPath',releasedPdf],{encoding:'utf8',timeout:90000});
 if(nativePdf.status===0)console.log(nativePdf.stdout); else console.warn('PowerPoint PDF export unavailable; retaining faithful raster PDF preview.',nativePdf.stderr);
}
const vectorFigure=spawnSync(path.join(RUNTIME,'python/python.exe'),[path.join(HERE,'place_hw1_vector.py'),releasedPdf,hw1FigurePdf],{encoding:'utf8'});
if(vectorFigure.status!==0)throw new Error(vectorFigure.stderr);console.log(vectorFigure.stdout);
}
} else console.log(JSON.stringify({candidate,pdf:path.join(OUT,`Final_Project_Nazarov-${stamp}.pdf`),slides:p.slides.items.length}));
