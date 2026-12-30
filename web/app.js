'use strict';
const $ = id=>document.getElementById(id);
const show = (id,on)=>$(id).hidden=!on;
const bytes = id=>Uint8Array.from(atob($(id).textContent.trim()),c=>c.charCodeAt(0));
const icon = name=>'<svg aria-hidden="true"><use href="#'+name+'"/></svg>';
const player = new Audio();
const canvas = $('wave'), ctx = canvas.getContext('2d');
const two = i=>String(i).padStart(2,'0');
function time(t,precision=true){
  const hundredths = Math.max(0,Math.round(t*100));
  const secs = Math.floor(hundredths/100);
  return Math.floor(secs/60)+':'+two(secs%60)+(precision?'.'+two(hundredths%100):'');
}
let data=null, current=-1, preview=-1, until=0, generation=0, worker=null;
let originalPage, timer, animation, pageSize=20, localUrl=null;
const workerCode = new Blob([$('engine').textContent,'\n',$('worker').textContent],{type:'text/javascript'});
const workerUrl = URL.createObjectURL(workerCode);
const controls = () => ({threshold:+$('th').value/100, minimum:+$('min').value/100, guard:+$('pad').value/100});

function note(message){
  $('toast').textContent=message;show('toast',true);clearTimeout(timer);
  timer=setTimeout(()=>show('toast',false),2200);
}
function fail(message){ $('error').textContent=message; show('error',true); }

async function load(file){
  const id = ++generation;
  pause();
  if(worker) {worker.terminate();worker=null;}
  show('error',false);
  $('state').textContent='Decoding…';
  try{
    if(file && file.size>180*1024*1024) throw Error('Try an audio file smaller than 180 MB.');
    const audio=file || new Blob([bytes('lesson')],{type:'audio/mpeg'});
    const decoder=new OfflineAudioContext(1,1,16000);
    const sound=await decoder.decodeAudioData(await audio.arrayBuffer());
    if(id!==generation)return;
    if(sound.duration>1200)throw Error('Use a clip up to 20 minutes in this browser, or use the Python CLI.');
    if(!sound.length)throw Error('Could not find audio in this file.');
    const pcm=new Float32Array(sound.length);
    for(let c=0;c<sound.numberOfChannels;c++){
      const channel=sound.getChannelData(c);
      for(let i=0;i<pcm.length;i++) pcm[i]+=channel[i]/sound.numberOfChannels;
    }
    worker=new Worker(workerUrl);
    function failed(){if(id!==generation)return;worker.terminate();worker=null;$('state').textContent=data?'Ready':'Error';fail('Analysis failed. Check that this browser supports WebAssembly and local workers.');}
    worker.onerror=failed;
    worker.onmessage=({data:reply})=>{
      if(id!==generation)return;
      if(reply.error){failed();return;}
      if(reply.progress!=null){$('state').textContent='Analysing '+Math.round(reply.progress*100)+'%';return;}
      worker.terminate();worker=null;
      pause();
      if(localUrl) URL.revokeObjectURL(localUrl);
      localUrl=URL.createObjectURL(audio);
      player.src=localUrl;
      const name=file?file.name:'Studio check';
      data={name,duration:sound.duration,scores:reply.scores,peaks:reply.peaks,gaps:[]};
      current=-1;
      $('filename').textContent=name;$('filename').title=name;show('sample',!file);show('demo',!!file);
      $('duration').textContent=time(data.duration);
      $('toggle').disabled=false;
      $('state').textContent='Analysed';
      redraw();updateClock(0);
    };
    worker.postMessage({pcm,wasm:bytes('wasm'),model:bytes('model')},[pcm.buffer]);
  } catch(e) {
    if(id!==generation)return;
    $('state').textContent=data?'Ready':'Error';
    fail(e.name==='EncodingError'?'Could not decode the file. Try a WAV or MP3.':e.message);
  }
}

function draw(){
  if(!data)return;
  const {width:w,height:h}=$('scope').getBoundingClientRect();
  if(w<=0 || h<=0)return;
  const dpr=window.devicePixelRatio||1;
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  ctx.setTransform(dpr,0,0,dpr,0,0);
  const {duration,gaps,peaks}=data, base=h-29, half=(base-34)/2, mid=34+half;
  const intervals=[1,2,5,10,15,30,60,120,300,600];
  const tick=intervals.find(t=>w*t/duration>=(w<480?60:78))||600;
  ctx.font='11px ui-monospace,monospace';ctx.textBaseline='middle';
  for(let t=0;t<duration;t+=tick){
    const x=w*t/duration;
    ctx.fillStyle='#315044';ctx.fillRect(x,12,1,base-12);
    if(w-x<35)continue;
    ctx.textAlign=t?'center':'left';ctx.fillStyle='#aec2b9';ctx.fillText(time(t,false),x,h-10);
  }
  let lastLabel=-50;
  for(const [i,g] of gaps.entries()){
    const x=w*g.start/duration, width=w*(g.end-g.start)/duration, pick=w*g.cue/duration;
    ctx.fillStyle=i===current?'#4a683c':'#2c5039';
    ctx.fillRect(x,20,Math.max(1,width),base-20);
    ctx.fillStyle='#b9e774';ctx.fillRect(pick-.5,15,1,base-15);
    const lx=Math.min(w-12,Math.max(12,pick));
    if((lx-lastLabel>30 || i===current) && (i===current || !gaps[current] || Math.abs(pick-w*gaps[current].cue/duration)>29)){
      ctx.fillStyle=i===current?'#ffb391':'#ccfa6f';ctx.beginPath();
      const label=two(i+1), lw=label.length>2?30:24;
      ctx.roundRect(lx-lw/2,2,lw,17,5);ctx.fill();
      ctx.fillStyle='#102c24';ctx.textAlign='center';ctx.fillText(label,lx,11);lastLabel=lx;
    }
  }
  let max=.001;
  for(let k=0;k<peaks.length;k++)max=Math.max(max,peaks[k]);
  const step=w<520?2:3;
  let gap=0;
  for(let x=0;x<w;x+=step){
    const from=Math.floor(peaks.length*x/w), to=Math.min(peaks.length,Math.ceil(peaks.length*(x+step)/w));
    let amp=0;
    for(let i=from;i<to;i++)amp=Math.max(amp,peaks[i]);
    const y=Math.max(1.05,Math.pow(amp/max,.62)*half);
    const t=x/w*duration;
    while(gap<gaps.length && gaps[gap].end<t)gap++;
    ctx.fillStyle=(gap<gaps.length && gaps[gap].start<=t)?'#ccfa6f':'#acd1c0';
    ctx.fillRect(x,mid-y,step-1,2*y);
  }
}

function redraw(){
  const options=controls();
  $('thV').value=options.threshold.toFixed(2);
  $('minV').value=options.minimum.toFixed(2)+' s';
  $('padV').value=options.guard.toFixed(2)+' s';
  if(!data)return;
  if(preview>=0)pause();
  data.gaps=detectGaps(data.scores,data.peaks,data.duration,options.threshold,options.minimum,options.guard);
  current=-1;pageSize=20;
  $('count').textContent=data.gaps.length;
  for(const id of ['previous','following','export'])$(id).disabled=!data.gaps.length;
  hideMenu();list();draw();
}
function list(){
  const box=$('list');box.replaceChildren();
  const gaps=data.gaps;
  if(!gaps.length){
    const el=document.createElement('p');
    el.textContent=data.peaks.some(v=>v>=1e-5)?'No gaps found. Try a shorter minimum gap or a higher maximum voice score.':'No audible signal. Try another file.';
    box.append(el);
  }
  const maxWidth=gaps.reduce((m,g)=>Math.max(m,g.end-g.start),.01);
  gaps.slice(0,pageSize).forEach((g,i)=>{
    const s=g.end-g.start,row=document.createElement('div');
    row.className='row'+(current===i?' current':'');
    row.dataset.i=i;
    row.innerHTML='<span class="no">'+two(i+1)+'</span>'+
      '<button class="cue" title="Jump to cue">'+time(g.cue)+'</button>'+
      '<span class="interval">'+time(g.start)+' – '+time(g.end)+'</span>'+
      '<span class="length">'+s.toFixed(2)+'s<i style="width:'+Math.round(s/maxWidth*48)+'%"></i></span>'+
      '<button class="preview" aria-label="Preview cue '+(i+1)+'">'+icon('headphones')+'Preview</button>'+
      '<button class="copy" title="Copy timestamp" aria-label="Copy cue '+(i+1)+' timestamp">'+icon('copy')+'</button>';
    row.querySelector('.cue').onclick=()=>jump(i);
    row.querySelector('.preview').onclick=()=>audition(i);
    row.querySelector('.copy').onclick=async()=>{
      try{await navigator.clipboard.writeText(time(g.cue));note('Copied '+time(g.cue));}
      catch{window.prompt('Copy this cue',time(g.cue));}
    };
    box.append(row);
  });
  show('more',pageSize<gaps.length);
  refreshRow();
}
function refreshRow(){
  document.querySelectorAll('.row').forEach(el=>{
    el.classList.toggle('current',+el.dataset.i===current);
    const button=el.querySelector('.preview'), active=+el.dataset.i===preview;
    if(active!==button.classList.contains('active')){
      button.classList.toggle('active',active);
      button.innerHTML=icon(active?'pause':'headphones')+(active?'Stop':'Preview');
      button.setAttribute('aria-label',(active?'Stop':'Preview')+' cue '+(+el.dataset.i+1));
    }
  });
}
function updateClock(t=player.currentTime){
  if(!data)return;
  const p=Math.max(0,Math.min(100,t/data.duration*100));
  $('elapsed').textContent=time(t);
  $('cursor').style.left=p+'%';
  $('scope').setAttribute('aria-valuenow',p.toFixed(2));
  $('scope').setAttribute('aria-valuetext',time(t));
}
function playback(active){
  $('playicon').setAttribute('href',active?'#pause':'#play');
  $('toggle').setAttribute('aria-label',active?'Pause':'Play');
}
function tick(){
  if(until && player.currentTime>=until){pause();return;}
  updateClock();
  if(!player.paused)animation=requestAnimationFrame(tick);
}
function pause(){
  cancelAnimationFrame(animation);player.pause();playback(false);
  until=0;preview=-1;refreshRow();updateClock();
}
async function play(){
  try{await player.play();playback(true);cancelAnimationFrame(animation);tick();}
  catch(e){if(e.name!=='AbortError'){pause();fail('Playback unavailable. Try a different audio format.');}}
}
function toggle(){if(!data)return; if(player.paused){if(player.ended)player.currentTime=0;play();}else pause();}
function seek(t){
  if(!data)return;
  if(preview!==-1)pause();
  player.currentTime=Math.max(0,Math.min(data.duration,t));
  updateClock();
}
function select(index){
  current=index;
  if(index>=pageSize){pageSize=Math.ceil((index+1)/20)*20;list();}else refreshRow();
  draw();
}
function jump(index){seek(data.gaps[index].cue);select(index);}
function audition(index){
  if(preview===index){pause();return;}
  pause();select(index);preview=index;refreshRow();
  const at=data.gaps[index].cue;
  player.currentTime=Math.max(0,at-1.6);
  until=Math.min(data.duration,at+1.6);
  play();
}
function cycle(direction){
  if(!data?.gaps.length)return;
  const pos=player.currentTime;
  if(direction>0){
    const next=data.gaps.findIndex(g=>g.cue>pos+.02);
    jump(next<0?0:next);
  }else{
    let i=data.gaps.length-1;
    while(i>=0 && data.gaps[i].cue>=pos-.02)i--;
    jump(i<0?data.gaps.length-1:i);
  }
}
player.onended=()=>pause();
player.ontimeupdate=()=>{if(until&&player.currentTime>=until)pause();};
$('toggle').onclick=toggle;$('previous').onclick=()=>cycle(-1);$('following').onclick=()=>cycle(1);
const scrub=$('scope');
function position(e){const bounds=scrub.getBoundingClientRect(); return Math.max(0,Math.min(1,(e.clientX-bounds.left)/bounds.width));}
scrub.onpointermove=e=>{
  if(!data)return;
  const p=position(e);
  if(e.pointerType==='mouse'){
    show('hover',true);$('hover').style.left=Math.max(10,Math.min(90,p*100))+'%';$('hover').textContent=time(p*data.duration);
  }
  if(scrub.hasPointerCapture(e.pointerId))seek(p*data.duration);
};
scrub.onpointerleave=()=>show('hover',false);
scrub.onpointerdown=e=>{
  if(!data)return;
  const p=position(e);
  const i=data.gaps.findIndex(g=>Math.abs(g.cue/data.duration-p)*scrub.clientWidth<13);
  if(i>=0 && e.clientY-scrub.getBoundingClientRect().top<30){jump(i);return;}
  scrub.setPointerCapture(e.pointerId);select(-1);seek(p*data.duration);
};
scrub.onkeydown=e=>{
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault();seek(player.currentTime+(e.key==='ArrowRight'?1:-1)*(e.shiftKey?5:.25));
  }
};
document.addEventListener('keydown',e=>{
  if(e.key==='Escape') hideMenu();
  if(e.code==='Space' && !$('info').open && !e.target.closest('button,input,a')){
    e.preventDefault(); toggle();
  }
});
$('open').onclick=()=>$('file').click();
$('file').onchange=e=>{const file=e.target.files[0];e.target.value='';if(file)load(file);};
$('demo').onclick=()=>load();
$('about').onclick=()=>$('info').showModal();
$('close').onclick=()=>$('info').close();
$('more').onclick=()=>{pageSize+=40;list();};
for(const id of ['th','min','pad'])$(id).oninput=redraw;
$('reset').onclick=()=>{$('th').value=35;$('min').value=40;$('pad').value=12;redraw();};
$('tune').onclick=()=>{show('settings',$('settings').hidden);$('tune').setAttribute('aria-expanded',String(!$('settings').hidden));};
function save(name, type, content){
  const url=URL.createObjectURL(new Blob([content],{type}));
  const a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
function hideMenu(){show('formats',false);$('export').setAttribute('aria-expanded','false');}
$('export').onclick=()=>{show('formats',$('formats').hidden);$('export').setAttribute('aria-expanded',String(!$('formats').hidden));};
document.addEventListener('click',e=>{if(!e.target.closest('.export'))hideMenu();});
$('offline').onclick=()=>save('VocalGap.html','text/html;charset=utf-8',originalPage);
$('formats').onclick=e=>{
  const fmt=e.target.dataset.format;
  if(!data || !fmt)return;
  hideMenu();
  const base=data.name.replace(/\.[^.]+$/,'')+'-cues',gaps=data.gaps;
  if(fmt==='csv')save(base+'.csv','text/csv','start,end,cue,score\n'+gaps.map(g=>[g.start,g.end,g.cue,g.score].join(',')).join('\n')+'\n');
  if(fmt==='labels')save(base+'.txt','text/plain',gaps.map((g,i)=>g.start.toFixed(6)+'\t'+g.end.toFixed(6)+'\tGap '+two(i+1)+' at '+g.cue.toFixed(3)+'s').join('\n')+'\n');
  if(fmt==='json')save(base+'.json','application/json',JSON.stringify({model:'vocalgap-0.1.0',duration:+data.duration.toFixed(6),fps:50,...controls(),gaps},null,2)+'\n');
};
document.ondragover=e=>{e.preventDefault();if(e.dataTransfer.types.includes('Files'))show('drop',true);};
document.ondragleave=e=>{if(!e.relatedTarget)show('drop',false);};
document.ondrop=e=>{e.preventDefault();show('drop',false);if(e.dataTransfer.files.length)load(e.dataTransfer.files[0]);};
new ResizeObserver(draw).observe(scrub);
document.addEventListener('DOMContentLoaded',()=>{
  originalPage='<!doctype html>\n'+document.documentElement.outerHTML;
  load();
});
