// Runs inside the browser worker. No models or audio leave the device.
function analyzePCM(pcm, wasm, model, progress = () => {}) {
  const module = new WebAssembly.Module(wasm);
  const core = new WebAssembly.Instance(module, {env: Math}).exports;
  const memory = core.memory.buffer;
  core.init();
  if (model.byteLength !== core.weight_count() * 4) throw Error("Unexpected model size");
  new Uint8Array(memory, core.weights(), model.byteLength).set(model);
  const total = Math.ceil(pcm.length / 320);
  const scores = new Float32Array(total);
  const peaks = new Float32Array(total);
  const span = core.capacity();
  const audio = new Float32Array(memory, core.samples(), span*320+512);
  // 33 is the radius of the network. Extra samples complete the final FFT frame.
  const margin = 33;
  for (let offset = 0; offset < total; offset += span-2*margin) {
    const first = Math.max(0, offset-margin);
    const stop = Math.min(total, offset+span-2*margin);
    const count = Math.min(total, stop+margin) - first;
    audio.fill(0);
    audio.set(pcm.subarray(first*320, first*320+count*320+192));
    if (core.infer(count) !== count) throw Error("Frame computation failed");
    scores.set(new Float32Array(memory, core.predictions()+4*(offset-first), stop-offset), offset);
    peaks.set(new Float32Array(memory, core.peaks()+4*(offset-first), stop-offset), offset);
    progress(stop/total);
  }
  return {scores,peaks};
}

function detectGaps(scores, peaks, duration, threshold=.35, minimum=.4, guard=.12) {
  const gaps = [], margin = Math.ceil(guard*50);
  let start = -1;
  for(let i=0; i<=scores.length; i++){
    if(i<scores.length && scores[i]<threshold) {
      if(start<0) start=i;
      continue;
    }
    if(start<0) continue;
    const a=start+(start?margin:0);
    const b=i-(i<scores.length?margin:0);
    const end=Math.min(duration,b/50);
    start=-1;
    if(end-a/50+1e-8<minimum || b<=a) continue;
    let best=Infinity, ix=a, signal=0;
    for(let k=a;k<b;k++) {
      signal=Math.max(signal,peaks[k]);
      const cost=scores[k]+.14*Math.abs(k-(a+b-1)/2)/(b-a);
      if(cost<best){ best=cost; ix=k; }
    }
    if(signal<1e-5) continue;
    gaps.push({start:a/50,end:+end.toFixed(6),cue:+Math.min((ix+.5)/50,end).toFixed(6),score:+scores[ix].toFixed(5)});
  }
  return gaps;
}

if (typeof module !== 'undefined' && module.exports) module.exports = {analyzePCM,detectGaps};
