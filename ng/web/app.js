"use strict";
const by = id => document.getElementById(id);
const modulesV1 = ["Sensory", "Recurrent", "Value", "Motor"];
const modulesV2 = ["Sensory", "Working Mem", "Motor WTA"];
const deviceNames = ["Air conditioner", "Heater", "Light", "Sound device"];
const views = {live:["Autonomous Neural Organism", "Thermal chamber"], neural:["Spiking Dynamics & Interventions","Neural Lab"], archive:["Multi-Seed Evolution & Evaluation","Run Archive"]};
let state, archive, view="live", epoch="", animationStart=0, animationId, pollBusy=false, edgeSelection=false;
const reduce = matchMedia("(prefers-reduced-motion: reduce)");
const fmt = (v, places=2) => v == null ? "—" : Number(v).toLocaleString(undefined, {maximumFractionDigits:places});
function actionName(a){return a==null?"Awaiting first step":a===0?"Wait":"Button "+String.fromCharCode(64+a);}
function text(id, v){const el=by(id); if(el) el.textContent=v;}
function element(tag, value){const node=document.createElement(tag);node.textContent=value;return node;}
function status(message){const p=by("message");p.textContent=message;p.hidden=!message;}
async function api(path, data){
    const request=data===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)};
    const res=await fetch("/api/"+path,request), reply=await res.json();
    if(!res.ok)throw Error(reply.error || "Simulator request failed");
    return reply;
}
async function control(path,data={}){const frame=await api(path,data);update(frame);}
function setView(next){
    view=next;
    for(const key of Object.keys(views)){
        by(key).hidden=key!==view;
        const tab=by("tab-"+key);
        tab.classList.toggle("active",key===view);
        tab.setAttribute("aria-pressed",String(key===view));
    }
    text("context",views[next][0]);text("title",views[next][1]);
    by("liveControls").hidden=next==="archive";by("speedControl").hidden=next==="archive";
    if(next==="archive")readArchive().catch(e=>status(e.message));
    else if(state){drawAll();inspect();displayLog();renderV2Panels();}
}
function guarded(fn){return async event=>{try{status("");await fn(event);}catch(e){status(e.message);}};}
document.querySelectorAll("[data-view]").forEach(b=>b.onclick=()=>setView(b.dataset.view));
by("run").onclick=guarded(()=>control(state.running?"pause":"run"));
by("step").onclick=guarded(()=>control("step"));
by("switchMode").onclick=guarded(()=>control("switch_mode",{mode:state.mode==="v2"?"v1":"v2"}));
by("rate").onchange=guarded(()=>control("speed",{speed:+by("rate").value}));
by("openInspector").onclick=()=>setView("neural");
by("btnResetWM").onclick=guarded(()=>control("reset_wm"));
by("btnEraseFast").onclick=guarded(()=>control("erase_fast_memory"));
by("btnApplyRoom").onclick=guarded(()=>control("set_room",{temp:+by("setTempInput").value,delay:+by("setDelayInput").value}));
by("btnDemo").onclick=guarded(()=>control("demonstrate",{action:+by("demoActInput").value,delta_temp:+by("demoDtInput").value}));
by("btnEditSyn").onclick=guarded(()=>control("edit_synapse",{pop:by("synPop").value,pre:+by("synPre").value,post:+by("synPost").value,weight:+by("synWeight").value}));
by("configure").onclick=()=>{
    const box=by("controls");box.replaceChildren();
    function field(key,label,v,min,max,step){
        const l=element("label",label),input=document.createElement("input");
        Object.assign(input,{type:"number",name:key,min,max,step,value:v,required:true});l.append(input);box.append(l);
    }
    field("seed","Room & agent seed",state.seed,0,2147483647,1);
    for(const [k,[label,lo,hi,step]] of Object.entries(state.fields)){
        if(k in state.genome)field(k,label,state.genome[k],lo,hi,"any");
    }
    by("settings").showModal();
};
by("dismiss").onclick=()=>by("settings").close();
by("settingsForm").onsubmit=guarded(async e=>{
    e.preventDefault();
    const values=Object.fromEntries(new FormData(e.target)),seed=values.seed;delete values.seed;
    await control("reset",{seed,genome:values});by("settings").close();
});
by("neuronId").oninput=()=>{edgeSelection=false;inspect();drawAll();};
by("edgeId").oninput=()=>{edgeSelection=true;inspect();drawAll();};

function update(frame){
    const id=frame.session+"/"+frame.step+"/"+frame.mode,changed=id!==epoch;
    if(changed){epoch=id;animationStart=performance.now();}
    state=frame;
    if(frame.error)status(frame.error);
    text("modeBadge", (frame.mode||"v1").toUpperCase());
    text("roomTemp",Number(frame.current.temperature).toFixed(1)+" °C");
    text("sessionStatus",frame.running?"Running":"Paused");
    by("sessionStatus").classList.toggle("running",frame.running);
    text("run",frame.running?"Pause simulation":"Run simulation");by("run").classList.toggle("playing",frame.running);
    text("nCells",fmt(frame.network.membrane.length,0));text("nEdges",fmt(frame.network.weight.length,0));
    text("nSpikes",fmt(frame.stats.spikes,0));text("seedText","Seed "+frame.seed+" · "+(frame.mode||"v1").toUpperCase());
    text("traceRange","Steps "+frame.history[0].t+"–"+frame.step);
    text("lastAction",actionName(frame.current.action));text("reward",fmt(frame.current.reward));
    text("neuralStep","Interaction "+frame.step);
    text("sessionId","Session "+frame.session.slice(0,8)+" · "+frame.step+" / "+frame.limit+" · "+(frame.mode||"v1").toUpperCase()+(frame.checkpoint?" · "+frame.checkpoint:""));
    by("rate").value=String(frame.speed);
    by("devices").replaceChildren(...deviceNames.map((name,i)=>{
        const li=element("li",name), badge=element("strong",frame.devices[i]?"On":"Off");
        badge.className=frame.devices[i]?"on":"";li.append(badge);return li;
    }));
    renderV2Panels();
    if(changed){drawAll();if(view==="neural"){inspect();displayLog();}startAnimation();}
}

function renderV2Panels(){
    const v2 = state && state.v2;
    const bars = by("v2Bars");
    if(!v2 || !v2.neuromod){bars.replaceChildren(); return;}
    const nm = v2.neuromod;
    bars.innerHTML = `<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-bottom:6px">
      <div><b>DA</b> ${fmt(nm.DA,2)}</div><div><b>NE</b> ${fmt(nm.NE,2)}</div>
      <div><b>ACh</b> ${fmt(nm.ACh,2)}</div><div><b>5-HT</b> ${fmt(nm["5HT"],2)}</div></div>
      <div style="color:#4b6156">Rule: <b>${v2.fast_rule}</b> · Total units: <b>${state.stats.total_units||"—"}</b> · Delay: <b>${v2.room_delay}</b></div>`;
    const mbox = by("motorBars");
    if(mbox && v2.motor_counts){
        const mc = v2.motor_counts, el = v2.eligibility||[], wm = v2.wm_bistable||[], pd = v2.pred_dT||[];
        mbox.innerHTML = mc.map((c,i)=>`<div style="display:flex;justify-content:space-between;border-bottom:1px solid #e6ede7;padding:2px 0">
          <span>${actionName(i)}</span><span>Spikes: <b>${fmt(c,0)}</b> · ΔT̂: ${fmt(pd[i],2)} · WM: ${fmt(wm[i],1)} · Elig: ${fmt(el[i],2)}</span></div>`).join("");
    }
    const itools = by("interventionTools");
    if(itools && v2.toggle_flags){
        itools.replaceChildren(...v2.toggle_flags.map(flag=>{
            const b = document.createElement("button");
            const on = Boolean(v2.interventions && v2.interventions[flag]);
            b.textContent = (on ? "✓ " : "") + flag.replaceAll("_"," ");
            b.style.fontSize = "11px";
            if(on){b.style.background="#b35c1e";b.style.color="#fff";}
            b.onclick = guarded(()=>control("toggle_intervention",{flag}));
            return b;
        }));
    }
}

function canvas(id){
    const el=by(id); if(!el) return null;
    const bounds=el.getBoundingClientRect();
    if(!bounds.width||!bounds.height)return null;
    const dpr=Math.min(2,window.devicePixelRatio||1);
    const w=bounds.width,h=bounds.height,W=Math.round(w*dpr),H=Math.round(h*dpr);
    if(el.width!==W||el.height!==H){el.width=W;el.height=H;}
    const cx=el.getContext("2d");cx.setTransform(dpr,0,0,dpr,0,0);cx.clearRect(0,0,w,h);
    return {cx,w,h};
}
function room(){
    const measure=canvas("chamber");if(!measure)return;
    const {cx,w,h}=measure;
    cx.fillStyle="#12372f";cx.fillRect(0,0,w,h);
    cx.strokeStyle="#204239";cx.lineWidth=.65;
    for(let x=10;x<w;x+=24){cx.beginPath();cx.moveTo(x,0);cx.lineTo(x,h);cx.stroke();}
    for(let y=10;y<h;y+=24){cx.beginPath();cx.moveTo(0,y);cx.lineTo(w,y);cx.stroke();}
    const scale=Math.min((w-20)/415,(h-25)/221);
    cx.save();cx.translate(w*.52,h*.53+5);cx.scale(scale,scale);
    const project=(x,y,z=0)=>[(x-y)*.92,(x+y)*.405-z];
    function poly(p,fill,stroke="#83ad96",width=1){
        cx.beginPath();p.forEach(([x,y,z],i)=>{const [X,Y]=project(x,y,z);if(!i)cx.moveTo(X,Y);else cx.lineTo(X,Y);});
        cx.closePath();if(fill){cx.fillStyle=fill;cx.fill();}
        if(stroke){cx.lineWidth=width;cx.strokeStyle=stroke;cx.stroke();}
    }
    function line(p,q,col,width=1){const a=project(...p),b=project(...q);cx.beginPath();cx.moveTo(...a);cx.lineTo(...b);cx.strokeStyle=col;cx.lineWidth=width;cx.stroke();}
    function box(x,y,z,dx,dy,dz,top,front,side){
        poly([[x,y,z+dz],[x+dx,y,z+dz],[x+dx,y+dy,z+dz],[x,y+dy,z+dz]],top);
        poly([[x,y+dy,z+dz],[x+dx,y+dy,z+dz],[x+dx,y+dy,z],[x,y+dy,z]],front);
        poly([[x+dx,y,z+dz],[x+dx,y+dy,z+dz],[x+dx,y+dy,z],[x+dx,y,z]],side);
    }
    const on=state.devices,active="#c8f991",dim="#88ad98",face="#366452",size=92;
    poly([[-size,-size,0],[size,-size,0],[size,size,0],[-size,size,0]],"#325848");
    for(let i=-80;i<92;i+=20){line([i,-size,0],[i,size,0],"#436957",.6);line([-size,i,0],[size,i,0],"#436957",.6);}
    poly([[-size,-size,0],[size,-size,0],[size,-size,44],[-size,-size,44]],"#3d6955");
    poly([[-size,-size,0],[-size,size,0],[-size,size,44],[-size,-size,44]],"#305c49");
    box(-91,-17,22,5,54,11,on[0]?active:dim,face,"#5c8972");
    box(-27,-89,1,43,6,19,on[1]?active:dim,on[1]?"#b68850":"#5a8068","#71987c");
    box(47,-88,0,18,14,24,on[3]?active:dim,face,"#4a745d");
    box(-64,-83,31,16,5,3,on[2]?"#fff1ab":"#acb89b",on[2]?"#f7d864":"#909f88",face);
    const [x,y]=project(6,9,0);
    cx.beginPath();cx.ellipse(x,y-4,10,5,0,0,Math.PI*2);cx.fillStyle="#b7e381";cx.fill();
    cx.fillStyle="#d6faae";cx.fillRect(x-7,y-9,14,6);cx.beginPath();cx.ellipse(x,y-9,7,3.5,0,0,Math.PI*2);cx.fill();
    const rowX=[-38,-18,2,22];rowX.forEach((bx,i)=>{
        const selected=state.current.action===i+1;
        box(bx,54,0,13,10,3,selected?active:dim,face,"#587e65");
        const [px,py]=project(bx+6,60,3);cx.fillStyle="#183b2e";cx.font="7px monospace";cx.textAlign="center";cx.fillText(String.fromCharCode(65+i),px,py+2);
    });
    cx.restore();
}
function curModules(){return state && state.mode==="v2" ? modulesV2 : modulesV1;}
function points(n,w,h){
    const mods=curModules(), groups=mods.map(()=>[]);
    n.module.forEach((m,i)=>{if(groups[m])groups[m].push(i);});
    const coords=[];
    groups.forEach((ids,j)=>{
        const columns=Math.max(1,Math.ceil(Math.sqrt(ids.length*.40))),rows=Math.ceil(ids.length/columns);
        ids.forEach((id,k)=>{
            const col=k%columns,row=Math.floor(k/columns);
            const x=(j+.5)*w/mods.length+(col-(columns-1)/2)*Math.min(w/(mods.length*columns)*.66,16);
            const y=(row+.5)*(h-35)/Math.max(rows,1)+8;
            coords[id]=[x,y];
        });
    });
    return coords;
}
function net(id, progress=1){
    const measure=canvas(id);if(!measure)return;
    const {cx,w,h}=measure,n=state.network,pts=points(n,w,h),mods=curModules();
    cx.fillStyle="#f8fbf5";cx.fillRect(0,0,w,h);
    const focusN=Number(by("neuronId").value),focusE=Number(by("edgeId").value),inspectMode=id==="network";
    for(let pass=0;pass<2;pass++){
        n.pre.forEach((pre,i)=>{
            const post=n.post[i],a=pts[pre],b=pts[post];if(!a||!b)return;
            const selected=inspectMode&&(edgeSelection?focusE===i:pre===focusN||post===focusN);
            if(Number(selected)!==pass)return;
            cx.beginPath();cx.moveTo(...a);cx.lineTo(...b);
            cx.lineWidth=(selected?1.15:.32)+Math.min(2,Math.abs(n.weight[i]))*(selected?1.3:.65);
            cx.strokeStyle=selected?"#257a53":n.weight[i]<0?"rgba(64,101,143,.16)":"rgba(50,91,69,.13)";cx.stroke();
        });
    }
    n.arrivals.forEach((f,i)=>{
        if(!f)return;
        const a=pts[n.pre[i]],b=pts[n.post[i]]; if(!a||!b)return;
        cx.beginPath();cx.arc(a[0]+(b[0]-a[0])*progress,a[1]+(b[1]-a[1])*progress,1.65,0,2*Math.PI);
        cx.fillStyle="#c7802e";cx.fill();
    });
    pts.forEach(([x,y],i)=>{
        const chosen=inspectMode&&!edgeSelection&&i===focusN;
        const r=(inspectMode?2.8:2.1)+(n.spikes[i]?1.35:0);
        cx.beginPath();cx.arc(x,y,r,0,2*Math.PI);cx.fillStyle=n.spikes[i]?"#b96b22":n.excitatory[i]?"#427b55":"#557ba5";cx.fill();
        if(chosen){cx.beginPath();cx.arc(x,y,r+3.2,0,2*Math.PI);cx.strokeStyle="#183c2d";cx.lineWidth=1.4;cx.stroke();}
    });
    cx.font="11px Arial";cx.textAlign="center";cx.fillStyle="#53675c";
    mods.forEach((m,i)=>cx.fillText(m,(i+.5)*w/mods.length,h-7));
}
function drawRaster(){
    const measure=canvas("rasterCanvas");if(!measure||!state||!state.raster)return;
    const {cx,w,h}=measure, rast=state.raster, N=Math.max(1,state.network.membrane.length);
    cx.fillStyle="#f8fbf5";cx.fillRect(0,0,w,h);
    if(!rast.length){cx.fillStyle="#556b5d";cx.font="11px Arial";cx.textAlign="center";cx.fillText("Step simulation to see live spike raster",w/2,h/2);return;}
    const dx=(w-24)/Math.max(1,rast.length), dy=(h-20)/N;
    cx.fillStyle="#1d6b52";
    rast.forEach((ids,t)=>{ids.forEach(nid=>{cx.fillRect(14+t*dx, 8+nid*dy, Math.max(2,dx*.7), Math.max(1.5,dy));});});
}
by("network").onclick=e=>{
    if(!state)return;
    const r=e.target.getBoundingClientRect(),pts=points(state.network,r.width,r.height);
    const x=e.clientX-r.left,y=e.clientY-r.top;
    let distance=12,id=-1;
    pts.forEach(([px,py],i)=>{const d=Math.hypot(x-px,y-py);if(d<distance){distance=d;id=i;}});
    if(id>=0){by("neuronId").value=id;edgeSelection=false;inspect();drawAll();}
};
function startAnimation(){
    cancelAnimationFrame(animationId);
    if(reduce.matches||!state.network.arrivals.some(Boolean)||view==="archive")return;
    function animate(ts){
        const progress=Math.min(1,(ts-animationStart)/Math.min(400,900/state.speed));
        net(view==="live"?"miniNet":"network",Math.max(0,progress));
        if(progress<1)animationId=requestAnimationFrame(animate);
    }
    animationId=requestAnimationFrame(animate);
}
function plot(id,series,names,colors,xlabel,band=null){
    const measure=canvas(id);if(!measure)return;
    const {cx,w,h}=measure;
    cx.font="11px Arial";cx.fillStyle="#556b5d";cx.textAlign="center";
    if(!series.length){cx.fillText("No recorded generations",w/2,h/2);return;}
    const left=44,right=15,top=14,bottom=29;
    const values=series.flatMap(p=>names.map(k=>p[k])).filter(v=>typeof v==="number"&&Number.isFinite(v));
    if(!values.length){cx.fillText("No recorded values",w/2,h/2);return;}
    let min=Math.min(...values,...(band||[])),max=Math.max(...values,...(band||[]));
    const margin=Math.max((max-min)*.09,band?1:.01);min-=margin;max+=margin;
    const xs=series.map(p=>p[xlabel]);
    const first=Math.min(...xs),last=Math.max(...xs);
    const X=v=>left+(v-first)/Math.max(last-first,1)*(w-right-left);
    const Y=v=>top+(max-v)/(max-min)*(h-top-bottom);
    if(band){cx.fillStyle="#e0eddd";cx.fillRect(left,Y(band[1]),w-left-right,Y(band[0])-Y(band[1]));}
    for(let j=0;j<=3;j++){
        const v=min+(max-min)*j/3,y=Y(v);
        cx.strokeStyle="#e0e7de";cx.beginPath();cx.moveTo(left,y);cx.lineTo(w-right,y);cx.stroke();
        cx.fillStyle="#596c61";cx.textAlign="right";cx.fillText(fmt(v,band?0:2),left-6,y+3);
    }
    cx.textAlign="left";cx.fillText(String(first),left,h-9);
    if(first!==last){cx.textAlign="right";cx.fillText(String(last),w-right,h-9);}
    cx.textAlign="center";cx.fillText(xlabel==="t"?"Interaction":"Generation",w/2,h-8);
    names.forEach((k,j)=>{
        const valid=series.filter(d=>d[k]!=null);
        if(!valid.length)return;
        cx.strokeStyle=colors[j];cx.lineWidth=1.8;cx.beginPath();
        valid.forEach((p,i)=>{if(i===0)cx.moveTo(X(p[xlabel]),Y(p[k]));else cx.lineTo(X(p[xlabel]),Y(p[k]));});
        cx.stroke();
    });
}
function drawAll(){
    if(view==="archive"&&archive){drawArchive();return;}
    if(!state)return;
    if(view==="live"){room();net("miniNet");plot("trajectory",state.history,["temperature"],["#27734d"],"t",[23,25]);}
    if(view==="neural"){net("network");drawRaster();}
}
function details(id,obj){const list=by(id);list.replaceChildren();for(const [k,v] of Object.entries(obj)){list.append(element("dt",k),element("dd",v));}}
function inspect(){
    if(!state)return;const n=state.network,mods=curModules();
    const ni=by("neuronId"),ei=by("edgeId");
    ni.max=Math.max(0,n.membrane.length-1);ei.max=Math.max(0,n.weight.length-1);
    const i=Math.min(Math.max(0,Number(ni.value)||0),Number(ni.max)),j=Math.min(Math.max(0,Number(ei.value)||0),Number(ei.max));
    if(ni!==document.activeElement)ni.value=i;if(ei!==document.activeElement)ei.value=j;
    details("neuronData",{"Population":mods[n.module[i]]||"Unit","Type":n.excitatory[i]?"Excitatory":"Inhibitory",
        "Membrane V":fmt(n.membrane[i],4),"Spike":n.spikes[i]?"Fired":"Silent","STP u/x":n.stp_u?fmt(n.stp_u[i],2)+" / "+fmt(n.stp_x[i],2):"—"});
    details("edgeData",!n.weight.length?{"Synapses":"None"}:{"Pre → Post":n.pre[j]+" → "+n.post[j],
        "Weight":fmt(n.weight[j],5),"Transmission":n.arrivals[j]?"Arrived":"Silent"});
}
function displayLog(){
    if(!state)return;const log=by("memoryLog");
    log.replaceChildren();
    if(!state.events.length){log.append(element("p","Events appear after the first interaction."));return;}
    for(const row of state.events){
        const wrap=document.createElement("details");
        wrap.append(element("summary","Step "+row.t+" · "+actionName(row.action)),element("pre",JSON.stringify(row.event||{},null,2)));
        log.append(wrap);
    }
}
function options(id,values,prefer){
    const box=by(id),keep=prefer||box.value;
    box.replaceChildren(...values.map(v=>{const o=element("option",v);o.value=v;return o;}));
    if(values.includes(keep))box.value=keep;box.disabled=!values.length;
}
async function readArchive(requested=by("studySelect").value){
    archive=await api("archive"+(requested?"?run="+encodeURIComponent(requested):""));
    options("studySelect",archive.runs,archive.run);options("checkpointSelect",archive.checkpoints);
    by("loadCheckpoint").disabled=!archive.checkpoints.length;
    text("archiveNotice",archive.run?`${archive.version.toUpperCase()} study (${archive.generations.length} gen records). Loading clones the saved agent without modifying archived data.`:"No studies recorded.");
    const phases=[...new Set(archive.models.map(m=>m.phase))];
    options("phaseSelect",phases,phases.includes("cold_start")?"cold_start":(phases.includes("test")?"test":undefined));
    experiments();drawArchive();
    const ip=by("intvPanel"), ib=by("intvBody");
    if(archive.interventions && archive.interventions.length){
        ip.hidden=false;
        ib.replaceChildren(...archive.interventions.map(r=>{
            const tr=document.createElement("tr");
            [r.intervention,fmt(r.L1_thermal_success*100,1)+"%",fmt(r.delta_L1_pp,1),fmt(r.L2_oneshot_recall*100,1)+"%",fmt(r.L4_delayed_interleaved_ac*100,1)+"%",fmt(r.L1_mean_spikes,0)].forEach(x=>tr.append(element("td",x)));
            return tr;
        }));
    }else ip.hidden=true;
}
function experiments(){
    if(!archive)return;const rows=archive.models.filter(r=>r.phase===by("phaseSelect").value);
    const names=[...new Set(rows.map(r=>r.experiment))];options("experimentSelect",names);comparisons();
}
function comparisons(){
    const rows=archive.models.filter(r=>r.phase===by("phaseSelect").value&&r.experiment===by("experimentSelect").value);
    by("comparisons").replaceChildren(...rows.map(row=>{const tr=document.createElement("tr");
        [row.model,fmt(row.episodes,0),row.success==null?"—":fmt(row.success*100,1)+"%"].forEach(x=>tr.append(element("td",x)));return tr;}));
}
function drawArchive(){
    const rows=archive.generations;
    if(archive.version==="v2" && rows.length){
        // Aggregate across seeds by generation for clean overlay
        const byGen={};
        rows.forEach(r=>{const g=byGen[r.gen]||(byGen[r.gen]={gen:r.gen,best:0,mean:0,val:0,div:0,n:0});
            g.best=Math.max(g.best,r.best);g.mean+=r.mean;g.val+=r.val_l1_success;g.div+=r.diversity;g.n++;});
        const agg=Object.values(byGen).sort((a,b)=>a.gen-b.gen).map(g=>({gen:g.gen,best:g.best,mean:g.mean/g.n,val_l1:g.val/g.n,diversity:g.div/g.n}));
        plot("fitness",agg,["best","mean","val_l1"],["#28734f","#a66829","#2b5b84"],"gen");
        plot("diversity",agg,["diversity"],["#28734f"],"gen");
    }else{
        plot("fitness",rows,["best","mean","worst"],["#28734f","#a66829","#82918a"],"gen");
        plot("diversity",rows,["diversity"],["#28734f"],"gen");
    }
}
by("studySelect").onchange=guarded(()=>readArchive());by("refreshArchive").onclick=guarded(()=>readArchive());
by("phaseSelect").onchange=experiments;by("experimentSelect").onchange=comparisons;
by("loadCheckpoint").onclick=guarded(async()=>{await control("load",{run:archive.run,checkpoint:by("checkpointSelect").value});setView("live");});
by("searchForm").onsubmit=guarded(async e=>{e.preventDefault();const data=Object.fromEntries(new FormData(e.target));const result=await api("search",data);text("searchStatus","Search started · PID "+result.pid+" · "+result.log);});
window.addEventListener("resize",drawAll);
async function poll(){
    if(pollBusy||document.hidden||view==="archive")return;
    pollBusy=true;try{update(await api("state"));}catch(e){status(e.message);}finally{pollBusy=false;}
}
poll();setInterval(poll,380);
