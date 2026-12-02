#!/usr/bin/env python3
"""One self-contained replay page for a whole pinpush run (user, 2026-11-19): <run>/replay.html.

Open it in a browser (file://, no server). One timeline over the run (wall clock) with play / pause / speed / scrub:
  top-down table view   the current run plan (pin_plan.py plan.json: numbered pins, graspable green / red, planned
                        pushes as numbered arrows), during a push the goal (green), the tracked pin (blue) + its trail,
                        the measured pusher (green dot) + trail, the set-point (orange), the latest C3+ plan (object
                        knots violet, pusher knots magenta, sent path orange) and the candidate pusher spots
  ZED video             <run>/zed_video.mp4 (zed_publisher.py --video, converted after the run), synced by frame wall times
  HUD / events          push, mode, position error, force, track age; scans, plans, stops, goal results
  run_replay.py <run dir> [--out replay.html]      (replay.html#t=120 opens at 120 s, #t=120&play also starts playing)
Data: push_N/dash.jsonl (states 20 Hz, plans per solve, events), scan_N/ and push_N/ plan.json (+ mtime as time),
zed_video.avi.frames.csv. Everything except the video is embedded (~0.2 MB per push).
"""
import argparse
import glob
import json
import os
import re


def jl(path):
    out = []
    if os.path.exists(path):
        for ln in open(path):
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    return out


def r4(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, list):
        return [r4(x) for x in v]
    if isinstance(v, dict):
        return {k: r4(x) for k, x in v.items()}
    return v


def build(run):
    data = dict(run=os.path.basename(os.path.normpath(run)), pushes=[], plans=[], scans=[], videos=[])
    for d in sorted((p for p in glob.glob(os.path.join(run, "push_*")) if re.search(r"push_\d+$", p)),
                    key=lambda p: int(re.findall(r"\d+$", p)[0])):
        D = jl(os.path.join(d, "dash.jsonl"))
        st = [dict(ts=m["ts"], **{k: m["data"].get(k) for k in ("box", "half", "goal", "ee", "sp", "fn", "pos_err",
                                                                 "ang_err", "track_age", "held", "cmd_mode")})
              for m in D if m["type"] == "state"]
        pl = [dict(ts=m["ts"], **{k: m["data"].get(k) for k in ("mode", "reason", "obj", "ee", "path", "cands",
                                                                 "lookahead")}) for m in D if m["type"] == "plan"]
        ev = [dict(ts=m["ts"], text=m["data"].get("text", str(m["data"])) if isinstance(m["data"], dict) else str(m["data"]))
              for m in D if m["type"] == "event"]
        summ = {}
        try:
            s = json.load(open(os.path.join(d, "summary.json")))
            summ = dict(stop=s.get("stop"), declutter=s.get("declutter"), results=s.get("results"),
                        aborted=s.get("aborted"))
        except (OSError, ValueError):
            pass
        try:   # phantom_annotate.py: honest pin path + cost split per C3 plan
            ph = {round(r["ts"], 3): r for r in json.load(open(os.path.join(d, "phantom.json")))}
            for q in pl:
                r = ph.get(round(q["ts"], 3))
                if r and "forecast" in r:
                    q["honest"], q["pcost"], q["a8"], q["src"] = r["honest"], r["cost"], r.get("admm8"), r.get("source")
        except (OSError, ValueError):
            pass
        if st:
            data["pushes"].append(dict(name=os.path.basename(d), t0=st[0]["ts"], t1=st[-1]["ts"], states=st, plans=pl,
                                       events=ev, summary=summ))
    for f in glob.glob(os.path.join(run, "scan_*", "plan.json")) + glob.glob(os.path.join(run, "push_*", "plan.json")):
        try:
            p = json.load(open(f))
        except (OSError, ValueError):
            continue
        data["plans"].append(dict(ts=os.path.getmtime(f), where=os.path.relpath(f, run), pins=p["pins"], ids=p["ids"],
                                  steps=p["steps"], graspable=p["graspable"], clearance=p.get("clearance_mm"),
                                  why=p.get("replanned", "")))
    for d in (p for p in glob.glob(os.path.join(run, "scan_*")) if re.search(r"scan_\d+$", p)):
        fs = [os.path.getmtime(os.path.join(r, f)) for r, _, F in os.walk(d) for f in F]
        pj = os.path.join(d, "pinsee", "pins.json")
        if fs:
            det = ""
            try:
                det = json.load(open(pj)).get("detector", "")
            except (OSError, ValueError):
                pass
            data["scans"].append(dict(name=os.path.basename(d), t0=min(fs), t1=max(fs), detector=det))
    data["plans"].sort(key=lambda p: p["ts"])
    data["scans"].sort(key=lambda s: s["t0"])
    data["videos"] = []
    for name, base in [("ZED", "zed_video")] + [(os.path.basename(f)[4:-15], os.path.basename(f)[:-15])
                                                 for f in sorted(glob.glob(os.path.join(run, "cam_*.avi.frames.csv")))]:
        csv = os.path.join(run, base + ".avi.frames.csv")
        src = next((base + e for e in (".mp4", ".webm") if os.path.exists(os.path.join(run, base + e))), None)
        if src and os.path.exists(csv):
            rows = [ln.split(",") for ln in open(csv).read().splitlines()[1:] if ln.count(",") >= 1]
            if len(rows) > 1:
                data["videos"].append(dict(name=name, src=src, wall=[round(float(r[1]), 3) for r in rows]))
    zv = next((v for v in data["videos"] if v["name"] == "ZED"), None)
    if zv:                               # zoom window: the pins' pixel box in the ZED image (calibrated ZED pose)
        try:
            import sys
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import numpy as np
            import pin_detect_zed as PD
            cams = os.path.join(run, "push_cams_real_at_capture.yaml")
            cam = PD.Cam(os.path.join(run, "zed", "zed_calib.json"), cams if os.path.exists(cams) else PD.CAMS_YAML)
            P = np.array([q[:2] for p in data["plans"] for q in p["pins"]] +
                         [s["box"][:2] for p in data["pushes"] for s in p["states"][::20]])
            if len(P):
                lo, hi = P.min(0) - 0.05, P.max(0) + 0.05
                C = np.array([[x, y, 0.0033] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
                uv = cam.project(C)
                calib = json.load(open(os.path.join(run, "zed", "zed_calib.json")))
                zv["zoom"] = [float(uv[:, 0].min() / calib["width"]), float(uv[:, 1].min() / calib["height"]),
                              float(uv[:, 0].max() / calib["width"]), float(uv[:, 1].max() / calib["height"])]
        except Exception as e:                                 # noqa: BLE001
            print(f"run_replay: no video zoom ({e})")
    ts = [p["t0"] for p in data["pushes"]] + [s["t0"] for s in data["scans"]] + [p["ts"] for p in data["plans"]]
    te = [p["t1"] for p in data["pushes"]] + [s["t1"] for s in data["scans"]] + [p["ts"] for p in data["plans"]]
    for v in data["videos"]:
        ts.append(v["wall"][0])
        te.append(v["wall"][-1])
    data["t0"], data["t1"] = (min(ts), max(te)) if ts else (0, 1)
    return r4(data)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>Run replay</title>
<style>
body{margin:0;font:13px system-ui,sans-serif;background:#f4f4f2;color:#222}
#top{display:flex;gap:10px;padding:8px;flex-wrap:wrap}
canvas{background:#fff;border:1px solid #ccc}
video{max-width:100%;border:1px solid #ccc;background:#000}
#side{flex:1;min-width:320px;display:flex;flex-direction:column;gap:8px}
#bar{padding:6px 8px;display:flex;gap:8px;align-items:center;background:#fff;border-top:1px solid #ccc;position:sticky;bottom:0}
#tl{flex:1}
#hud{background:#fff;border:1px solid #ccc;padding:6px;white-space:pre;font-family:ui-monospace,monospace;font-size:12px}
#ev{background:#fff;border:1px solid #ccc;padding:6px;height:180px;overflow:auto;font-size:12px}
#ev div{cursor:pointer}#ev div.cur{background:#ffe9a8}
button,select{font:inherit}
.vb{position:relative}.vb span{position:absolute;left:4px;top:2px;color:#fff;font-size:11px;text-shadow:0 0 3px #000}
.vb video{width:100%;display:block}
.k{display:inline-block;width:10px;height:10px;margin:0 3px 0 8px;vertical-align:middle}
</style></head><body>
<div id="top"><div><canvas id="cv" width="640" height="640"></canvas>
<div style="font-size:12px;margin-top:4px">
<span class="k" style="background:#2a2"></span>graspable <span class="k" style="background:#d33"></span>not
<span class="k" style="background:#c80"></span>planned push <span class="k" style="background:#36c"></span>tracked pin
<span class="k" style="background:#0a0"></span>goal <span class="k" style="background:#1b1"></span>pusher
<span class="k" style="background:#f80"></span>set-point <span class="k" style="background:#a4e"></span>C3 pin horizon (line = knot centres, outline = last knot) <span class="k" style="background:#0a0"></span>goal + straight line from the push start
<span class="k" style="background:#e3c"></span>C3 pusher plan
<span class="k" style="background:#d22"></span>same pusher plan through the exact contact model (phantom_annotate.py)
<span class="k" style="background:#0bb"></span>8-ADMM plan from the same state (pin / pusher)<br>
forecast pin motion by cause (arrows from the pin, x3): <span class="k" style="background:#1a1"></span>pushed by the tip
<span class="k" style="background:#e70"></span>by the table (forward = propulsion artefact: real friction only resists) <span class="k" style="background:#888"></span>by the neighbour</div></div>
<div id="side"><div id="vids" style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px"></div>
<div id="zoomw" style="display:none;position:relative;overflow:hidden;width:560px;height:300px;border:1px solid #ccc;background:#000">
<video id="vz" muted playsinline preload="auto" style="position:absolute;left:0;top:0;transform-origin:0 0;max-width:none;border:0"></video>
<span style="position:absolute;left:6px;top:4px;color:#fff;font-size:12px">ZED, zoomed on the pins</span></div><div id="hud"></div><div id="ev"></div></div></div>
<div id="bar"><button id="play">Play</button><select id="spd"><option>0.5</option><option selected>1</option><option>2</option>
<option>4</option><option>8</option></select><input id="tl" type="range" min="0" max="1000" value="0" step="1">
<span id="tt"></span><label><input type="checkbox" id="cands"> candidates</label> <label><input type="checkbox" id="hz" checked> pin horizon</label> <label><input type="checkbox" id="hon" checked> honest pin</label> <label><input type="checkbox" id="a8"> 8-ADMM plan</label> <label><input type="checkbox" id="src" checked> forecast by cause</label></div>
<script>
const R=__DATA__;
const cv=document.getElementById('cv'),cx=cv.getContext('2d');
let t=R.t0,playing=false,spd=1,last=null;
// videos: each {name, src, wall[] (frame wall times)}; the first one playing in range is the replay clock
const V=R.videos.map(v=>{const b=document.createElement('div');b.className='vb';const e=document.createElement('video');
 e.muted=true;e.playsInline=true;e.preload='auto';e.src=v.src;const l=document.createElement('span');l.textContent=v.name;
 b.appendChild(e);b.appendChild(l);document.getElementById('vids').appendChild(b);return Object.assign({el:e},v)});
const ZV=V.find(v=>v.zoom);
// view: centre on all pins of all plans (else on the pushes)
let P=[];R.plans.forEach(p=>p.pins.forEach(q=>P.push(q)));R.pushes.forEach(p=>p.states.slice(0,1).forEach(s=>P.push(s.box)));
let cxm=0,cym=0;P.forEach(q=>{cxm+=q[0];cym+=q[1]});cxm/=Math.max(P.length,1);cym/=Math.max(P.length,1);
let ext=0.06;P.forEach(q=>{ext=Math.max(ext,Math.abs(q[0]-cxm)+0.04,Math.abs(q[1]-cym)+0.04)});
const SC=300/ext;
function px(x,y){return [320-(y-cym)*SC,320-(x-cxm)*SC]}          // robot front view: +x up, +y left
function poly(pts,stroke,fill,w){cx.beginPath();pts.forEach((p,i)=>{const q=px(p[0],p[1]);i?cx.lineTo(q[0],q[1]):cx.moveTo(q[0],q[1])});
 cx.closePath();if(fill){cx.fillStyle=fill;cx.fill()}if(stroke){cx.strokeStyle=stroke;cx.lineWidth=w||1;cx.stroke()}}
function rect(c,h,yaw){const co=Math.cos(yaw),si=Math.sin(yaw);return [[-1,-1],[1,-1],[1,1],[-1,1]].map(s=>[c[0]+co*s[0]*h[0]-si*s[1]*h[1],c[1]+si*s[0]*h[0]+co*s[1]*h[1]])}
function pin(p,stroke,fill,w){const co=Math.cos(p[2]),si=Math.sin(p[2]);
 poly(rect([p[0]+co*0.006,p[1]+si*0.006],[0.010,0.005],p[2]),stroke,fill,w);
 poly(rect([p[0]-co*0.0135,p[1]-si*0.0135],[0.0095,0.004],p[2]),stroke,fill,w)}
function line(pts,c,w,dash){cx.beginPath();cx.setLineDash(dash||[]);pts.forEach((p,i)=>{const q=px(p[0],p[1]);i?cx.lineTo(q[0],q[1]):cx.moveTo(q[0],q[1])});
 cx.strokeStyle=c;cx.lineWidth=w||1;cx.stroke();cx.setLineDash([])}
function dot(p,r,c,fill){const q=px(p[0],p[1]);cx.beginPath();cx.arc(q[0],q[1],r,0,7);if(fill){cx.fillStyle=c;cx.fill()}else{cx.strokeStyle=c;cx.lineWidth=2;cx.stroke()}}
function text(s,p,c,dx,dy){const q=px(p[0],p[1]);cx.fillStyle=c;cx.fillText(s,q[0]+(dx||0),q[1]+(dy||0))}
function lastBefore(a,ts){let lo=0,hi=a.length-1,k=-1;while(lo<=hi){const m=(lo+hi)>>1;if(a[m].ts<=ts){k=m;lo=m+1}else hi=m-1}return k}
// events list
const EV=[];R.scans.forEach(s=>EV.push({ts:s.t0,text:`${s.name} (${s.detector||'?'} detector)`}));
R.plans.forEach(p=>EV.push({ts:p.ts,text:`plan ${p.where}: ${p.graspable.filter(x=>x).length}/${p.pins.length} graspable, ${p.steps.length} pushes [${p.steps.map(s=>'#'+s.id).join(' ')}] ${p.why}`}));
R.pushes.forEach(p=>{EV.push({ts:p.t0,text:`${p.name} start`});p.events.forEach(e=>EV.push({ts:e.ts,text:`${p.name}: ${e.text}`}));
 const s=p.summary||{};EV.push({ts:p.t1,text:`${p.name} end: ${s.stop?('stop '+s.stop.reason):(s.results&&s.results[0]?(s.results[0].success?'reached':'timeout'):(s.aborted?'aborted':''))}`})});
EV.sort((a,b)=>a.ts-b.ts);
const evd=document.getElementById('ev');EV.forEach((e,i)=>{const d=document.createElement('div');d.textContent=`${(e.ts-R.t0).toFixed(1).padStart(7)} s  ${e.text}`;
 d.onclick=()=>{seek(e.ts)};evd.appendChild(d)});
function draw(){
 cx.clearRect(0,0,640,640);cx.font='12px system-ui';
 const pk=lastBefore(R.plans,t),pl=pk>=0?R.plans[pk]:null;
 const pu=R.pushes.find(p=>t>=p.t0-0.5&&t<=p.t1+0.5);
 if(pl){pl.steps.forEach((s,k)=>{pin(s.target,'#c80',null,1);const a=pl.pins[s.pin];line([a,s.target],'#c80',2,[6,4]);
   text(String(k+1),s.target,'#c80',6,-6)});
  pl.pins.forEach((p,i)=>{const ok=pl.graspable[i];pin(p,ok?'#2a2':'#d33',pu&&pl.steps[0]&&pl.steps[0].pin===i?'rgba(80,80,80,.25)':'rgba(120,120,120,.55)',2);
   text('#'+pl.ids[i]+(pl.clearance?` ${pl.clearance[i].toFixed(1)}`:''),p,ok?'#2a2':'#d33',8,14)})}
 let hud=`run ${R.run}   t = ${(t-R.t0).toFixed(1)} s\n`;
 const sc=R.scans.find(s=>t>=s.t0&&t<=s.t1);if(sc)hud+=`SCANNING (${sc.name})\n`;
 if(pl)hud+=`plan: ${pl.where} - ${pl.graspable.filter(x=>x).length}/${pl.pins.length} graspable, next ${pl.steps.length?'#'+pl.steps[0].id:'none'}\n`;
 if(pu){const k=lastBefore(pu.states,t);
  if(k>=0){const s=pu.states[k];const tr=pu.states.slice(Math.max(0,k-400),k+1);
   if(s.goal){pin(s.goal,'#0a0',null,2);line([pu.states[0].box,s.goal],'#0a0',1.5,[3,3])}   // straight line pin start -> goal
   line(tr.map(q=>q.box),'#36c',1.5);line(tr.map(q=>q.ee),'#1b1',1.5);
   const j=lastBefore(pu.plans,t);if(j>=0){const c=pu.plans[j];
    if(c.obj&&document.getElementById('hz').checked){   // C3 pin horizon: centre line over all knots + outline at the last knot
     if(c.mode==='repos'){   // repositioning: C3 is only scored from the lifted tip (honest rollout ranks it); never executed
      line(c.obj,'rgba(160,70,230,.25)',1,[3,4]);pin(c.obj[c.obj.length-1],'rgba(160,70,230,.25)',null,1)}
     else{line(c.obj,'#a4e',2.5);c.obj.forEach((o,i)=>{dot(o,2,'#a4e',true);if(i%3==0)pin(o,'rgba(160,70,230,.45)',null,1)});
     pin(c.obj[c.obj.length-1],'#a4e','rgba(160,70,230,.15)',2)}}
    if(c.path)line(c.path,'#f80',2);if(c.ee)c.ee.forEach(e=>dot(e,2,'#e3c',true));
    if(document.getElementById('cands').checked&&c.cands)c.cands.forEach(q=>{dot(q,4,q[2]=='curr'?'#36c':'#999',false);text(Math.round(q[3]),q,'#888',5,-4)});
    hud+=`C3: ${c.mode} ${c.reason||''}${c.mode==='repos'?'  (horizon = plan scored from the lifted tip, NOT executed)':''}\n`;
    if(c.honest&&document.getElementById('hon').checked){line(c.honest,'#d22',2.5,[5,3]);pin(c.honest[c.honest.length-1],'#d22','rgba(220,30,30,.12)',2)}
    if(c.a8&&document.getElementById('a8').checked){line(c.a8.pin,'#0bb',2);pin(c.a8.pin[c.a8.pin.length-1],'#0bb',null,1.5);c.a8.tip.forEach(e=>dot(e,2,'#0bb',true))}
    if(c.src&&c.obj&&document.getElementById('src').checked){const o=c.obj[0],K=3;   // cause arrows, scaled x3
     [['tip','#1a1'],['table','#e70'],['neighbour','#888']].forEach(([g,col])=>{const v=c.src[g][c.src[g].length-1];
      line([o,[o[0]+K*v[0],o[1]+K*v[1]]],col,3);dot([o[0]+K*v[0],o[1]+K*v[1]],3,col,true)})}
    if(c.src&&c.obj){const f=[c.obj[c.obj.length-1][0]-c.obj[0][0],c.obj[c.obj.length-1][1]-c.obj[0][1]],n=Math.hypot(f[0],f[1]);
     if(n>1e-4){const a=g=>{const v=c.src[g][c.src[g].length-1];return 1e3*(v[0]*f[0]+v[1]*f[1])/n};
      const tb=a('table');hud+=`forecast pin ${(1e3*n).toFixed(1)} mm = tip ${a('tip').toFixed(1)} + table ${tb.toFixed(1)} + neighbour ${a('neighbour').toFixed(1)} mm${tb>0.5?'  <- TABLE PROPELS THE PIN':''}\n`}}
    if(c.honest&&c.obj){const d=(a,b)=>1e3*Math.hypot(b[0]-a[0],b[1]-a[1]);
     const f=d(c.obj[0],c.obj[c.obj.length-1]),h=d(c.honest[0],c.honest[c.honest.length-1]),tp=c.ee?d(c.ee[0],c.ee[c.ee.length-1]):0;
     const ph=f>=2&&h<1;
     hud+=`${ph?'PHANTOM: ':''}forecast pin ${f.toFixed(1)} mm, planned pusher ${tp.toFixed(1)} mm, same plan with real contact: pin ${h.toFixed(1)} mm\n`;
     if(c.pcost)hud+=`C3 cost: pin ${c.pcost.pin.toFixed(1)} (forecast) vs ${c.pcost.pin_honest.toFixed(1)} (real contact), pusher ${c.pcost.pusher.toFixed(1)}`+(c.a8?`  | 8-ADMM: pin ${c.a8.cost.pin.toFixed(1)}, pusher ${c.a8.cost.pusher.toFixed(1)}`:'')+`\n`}}
   pin(s.box,'#36c','rgba(50,100,220,.35)',2);dot(s.ee,Math.max(3,0.0031*SC),'#1b1',true);if(s.sp)dot(s.sp,3,'#f80',false);
   hud+=`${pu.name}: mode ${s.cmd_mode}  pos err ${(1e3*s.pos_err).toFixed(1)} mm  |F| ${s.fn!=null?s.fn.toFixed(1):'-'} N  track age ${s.track_age!=null?s.track_age.toFixed(2):'-'} s${s.held?'  HELD':''}\n`;
   const sm=pu.summary||{};if(sm.stop)hud+=`push end: stop (${sm.stop.reason}) after ${sm.stop.t.toFixed(1)} s\n`}}
 // 2 cm scale
 line([[cxm-ext+0.01,cym+ext-0.01],[cxm-ext+0.01,cym+ext-0.03]],'#000',2);text('2 cm',[cxm-ext+0.016,cym+ext-0.01],'#000',0,0);
 document.getElementById('hud').textContent=hud;
 document.getElementById('tt').textContent=`${(t-R.t0).toFixed(1)} / ${(R.t1-R.t0).toFixed(1)} s`;
 document.getElementById('tl').value=Math.round(1000*(t-R.t0)/(R.t1-R.t0));
 const ek=lastBefore(EV,t);[...evd.children].forEach((d,i)=>d.className=i===ek?'cur':'');
}
function inRange(v,ts){return ts>=v.wall[0]&&ts<=v.wall[v.wall.length-1]}
function vTime(v,ts){const w=v.wall,d=v.el.duration;if(!isFinite(d))return null;let lo=0,hi=w.length-1;
 while(hi-lo>1){const m=(lo+hi)>>1;if(w[m]<=ts)lo=m;else hi=m}const f=lo+(ts-w[lo])/Math.max(w[hi]-w[lo],1e-6);return Math.min(f/(w.length-1)*d,d)}
function vWall(v,ct){const w=v.wall,d=v.el.duration;const f=ct/d*(w.length-1),k=Math.min(Math.floor(f),w.length-2);return w[k]+(f-k)*(w[k+1]-w[k])}
function syncAll(force){V.forEach(v=>{const e=v.el;if(!inRange(v,t)){if(!e.paused)e.pause();return}const vt=vTime(v,t);if(vt==null)return;
  if(playing){e.playbackRate=Math.min(spd,16);if(e.paused)e.play().catch(()=>{})}else if(!e.paused)e.pause();
  if(!e.seeking&&(force||Math.abs(e.currentTime-vt)>(playing?0.6:0.05)))e.currentTime=vt});syncZoom()}
function seek(ts){t=Math.min(Math.max(ts,R.t0),R.t1);syncAll(true);draw()}
const vz=document.getElementById('vz'),zw=document.getElementById('zoomw');
if(ZV){vz.src=ZV.src}
function syncZoom(){if(!ZV||!ZV.el.videoWidth)return;zw.style.display='';const z=ZV.zoom,W=ZV.el.videoWidth,H=ZV.el.videoHeight;
 let x0=z[0]*W,y0=z[1]*H,w=(z[2]-z[0])*W,h=(z[3]-z[1])*H;const ar=560/300;if(w/h<ar){const w2=h*ar;x0-=(w2-w)/2;w=w2}else{const h2=w/ar;y0-=(h2-h)/2;h=h2}
 vz.style.width=W+'px';vz.style.height=H+'px';vz.style.transform=`scale(${560/w}) translate(${-x0}px,${-y0}px)`;
 if(playing&&!ZV.el.paused){vz.playbackRate=ZV.el.playbackRate;if(vz.paused)vz.play().catch(()=>{})}else if(!vz.paused)vz.pause();
 if(!vz.seeking&&Math.abs(vz.currentTime-ZV.el.currentTime)>(playing?0.6:0.05))vz.currentTime=ZV.el.currentTime}
V.forEach(v=>{v.el.addEventListener('loadedmetadata',()=>syncAll(true));v.el.addEventListener('seeked',syncZoom)});
let timer=null;
function tick(){if(!playing)return;const now=performance.now();
 const m=V.find(v=>inRange(v,t)&&!v.el.paused&&!v.el.seeking&&v.el.readyState>=3);   // master clock: a playing video
 if(m){const tw=vWall(m,m.el.currentTime);if(isFinite(tw)&&Math.abs(tw-t)<2)t=tw;else if(last!=null)t+=(now-last)/1000*spd}
 else if(last!=null)t+=(now-last)/1000*spd;
 last=now;if(t>=R.t1){t=R.t1;toggle()}syncAll(false);draw()}
function toggle(){playing=!playing;document.getElementById('play').textContent=playing?'Pause':'Play';last=null;syncAll(true);
 clearInterval(timer);if(playing)timer=setInterval(tick,40)}
document.getElementById('play').onclick=toggle;
document.getElementById('spd').onchange=e=>{spd=+e.target.value;syncAll(false)};
document.getElementById('tl').oninput=e=>seek(R.t0+(+e.target.value)/1000*(R.t1-R.t0));
document.getElementById('cands').onchange=draw;document.getElementById('hz').onchange=draw;
document.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();toggle()}if(e.code==='ArrowRight')seek(t+1);if(e.code==='ArrowLeft')seek(t-1)});
const hm=location.hash.match(/t=([\d.]+)/);if(hm)t=R.t0+(+hm[1]);
draw();
if(/play/.test(location.hash))setTimeout(toggle,500);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    data = build(a.run)
    out = a.out or os.path.join(a.run, "replay.html")
    open(out, "w").write(PAGE.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    print(f"run_replay: {len(data['pushes'])} pushes, {len(data['scans'])} scans, {len(data['plans'])} plans, "
          f"videos {[v['name'] for v in data['videos']]} -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
