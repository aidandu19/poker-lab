// Films site/arena.html into a 1080x1920 reveal clip. Serve site/ on :8765, run, then ffmpeg -framerate 30 -i /tmp/vid/%04d.jpg.
const {chromium}=require('playwright');
const FPS=30;
(async()=>{
const b=await chromium.launch();
const p=await b.newPage({viewport:{width:540,height:960},deviceScaleFactor:2});
await p.goto('http://localhost:8765/arena.html');await p.waitForTimeout(1000);
await p.addStyleTag({content:`
#cap{position:fixed;pointer-events:none;left:18px;right:18px;bottom:28px;background:#14201b;color:#fff;font:650 21px/1.3 'Mona Sans',system-ui;padding:16px 20px;border-radius:14px;opacity:0;transition:none;z-index:99}
#endc{position:fixed;inset:0;pointer-events:none;background:#0f5c3a;color:#fff;display:flex;flex-direction:column;justify-content:center;padding:44px;opacity:0;z-index:100;font-family:'Mona Sans',system-ui}
#endc h1{font-size:44px;line-height:1.05;margin:0 0 22px;font-weight:800}
#endc p{font-size:22px;line-height:1.4;margin:0 0 14px;opacity:.92}
#endc small{font-size:16px;opacity:.7;margin-top:28px}
::-webkit-scrollbar{display:none}`});
await p.evaluate(()=>{const c=document.createElement('div');c.id='cap';document.body.append(c);
 const e=document.createElement('div');e.id='endc';e.innerHTML=`<h1>Poker Lab Arena</h1><p>16 Claude agents build poker bots for a game none has seen.</p><p>Every try goes in a tamper-evident build log. Bots are scored on sealed decks, then against opponents nobody studied.</p><p>Winning the leaderboard and being good are different tests.</p><small>Private build, Dec 2026</small>`;document.body.append(e);
 window.__anims=[];});
const top=async id=>p.evaluate(i=>document.getElementById(i).getBoundingClientRect().top+scrollY,id);
let f=0;
const shot=async()=>{await p.screenshot({path:`/tmp/vid/${String(f++).padStart(4,'0')}.jpg`,type:'jpeg',quality:88});};
const ease=t=>t<.5?4*t*t*t:1-Math.pow(-2*t+2,3)/2;
const setT=async ms=>p.evaluate(ms=>window.__anims.forEach(([a,t0])=>{a.currentTime=Math.max(0,ms-t0)}),ms);
let clock=0; // ms
const frames=async(n,fn)=>{for(let i=0;i<n;i++){if(fn)await fn(i/(n-1||1),i);await setT(clock);await shot();clock+=1000/FPS;}};
const cap=async(txt,o)=>p.evaluate(([t,o])=>{const c=document.getElementById('cap');if(t!=null)c.textContent=t;c.style.opacity=o},[txt,o]);
const scrollTween=async(from,to,n)=>frames(n,async t=>{await p.evaluate(y=>scrollTo(0,y),from+(to-from)*ease(t))});
// 1 headline
await p.evaluate(()=>scrollTo(0,0));
await frames(Math.round(3.6*FPS));
// press button
await frames(8,async t=>p.evaluate(s=>document.getElementById('reveal').style.transform=`scale(${s})`,1-0.06*Math.sin(Math.PI*t)));
// reveal: click, capture css transitions
const r0=clock;
await p.evaluate(()=>{document.getElementById('reveal').click();});
await p.waitForTimeout(100);
await p.evaluate(t0=>{document.getAnimations().forEach(a=>{a.pause();window.__anims.push([a,t0])})},r0);
// fallback if transitions not yet started: force styles to start state handled by page
const lanesY=(await top('lanes'))+ (await p.evaluate(()=>{const l=[...document.querySelectorAll('#lanes .lane')];const i=l.findIndex(x=>x.textContent.includes('g2log-solver'));return l[Math.max(0,i-3)].offsetTop-document.getElementById('lanes').offsetTop}))-60;
await cap('Sealed decks, drawn from a secret locked in before any agent started. Scores barely moved: card luck was not the problem.',0);
// scroll while dots drop (re-start transitions after scroll so they're visible)
await scrollTween(0,lanesY,Math.round(1.4*FPS));
// restart reveal animations now
await p.evaluate(()=>{window.__anims=[];document.querySelectorAll('.sd').forEach(e=>{e.style.transition='none';e.style.opacity=0;e.style.transform='translateY(-14px)'});});
await p.evaluate(()=>document.body.offsetHeight);
const r1=clock;
await p.evaluate(t0=>{document.querySelectorAll('.sd').forEach((e,i)=>{const a=e.animate([{opacity:0,transform:'translateY(-14px)'},{opacity:1,transform:'none'}],{duration:700,delay:i*90,fill:'both',easing:'cubic-bezier(.23,1,.32,1)'});a.pause();window.__anims.push([a,t0])})},r1);
await frames(10,async t=>cap(null,t));
await frames(Math.round(2.6*FPS));
await frames(8,async t=>cap(null,1-t));
// slope
const sy=(await top('slope-title'))-30;
const cur=await p.evaluate(()=>scrollY);
await p.evaluate(()=>{window.__anims=[];});
await scrollTween(cur,sy,Math.round(1.2*FPS));
// draw slope lines
const s0=clock;
await p.evaluate(t0=>{document.querySelectorAll('#slope line, #slope path, #slope polyline').forEach(l=>{let L;try{L=l.getTotalLength()}catch(e){return}if(!L)return;l.style.strokeDasharray=L;const red=/c0|accent|down|b4|red/i.test(l.getAttribute('stroke')||'');const a=l.animate([{strokeDashoffset:L},{strokeDashoffset:0}],{duration:red?1400:900,delay:red?900:0,fill:'both',easing:'cubic-bezier(.65,0,.35,1)'});a.pause();window.__anims.push([a,t0])});document.querySelectorAll('#slope text').forEach(t=>{const x=+t.getAttribute('x');if(x>400){const a=t.animate([{opacity:0},{opacity:1}],{duration:400,delay:1300,fill:'both'});a.pause();window.__anims.push([a,t0])}})},s0);
await cap('Ranked 1st against the bots whose code it read. 7th against four it never saw.',0);
await frames(Math.round(1.2*FPS));
await frames(10,async t=>cap(null,t));
await frames(Math.round(2.8*FPS));
await frames(8,async t=>cap(null,1-t));
// final
const fy=(await top('cum-title'))-260;
const c2=await p.evaluate(()=>scrollY);
await p.evaluate(()=>{window.__anims=[];});
await scrollTween(c2,fy,Math.round(1.1*FPS));
const k0=clock;
await p.evaluate(t0=>{document.querySelectorAll('#cum path, #cum polyline').forEach(l=>{let L;try{L=l.getTotalLength()}catch(e){return}if(L<50)return;l.style.strokeDasharray=L;const a=l.animate([{strokeDashoffset:L},{strokeDashoffset:0}],{duration:2600,fill:'both',easing:'cubic-bezier(.45,0,.55,1)'});a.pause();window.__anims.push([a,t0])})},k0);
await cap('Then the top six played each other. The leaderboard winner lost to all five.',0);
await frames(10,async t=>cap(null,t));
await frames(Math.round(4.6*FPS));
// end card
await frames(14,async t=>{await cap(null,1-t);await p.evaluate(o=>document.getElementById('endc').style.opacity=o,t)});
await frames(Math.round(3.4*FPS));
console.log('frames',f);
await b.close();})();
