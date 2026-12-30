self.onmessage = ({data}) => {
  try {
    const {scores,peaks} = analyzePCM(data.pcm, data.wasm, data.model, progress=>self.postMessage({progress}));
    self.postMessage({scores,peaks},[scores.buffer,peaks.buffer]);
  } catch (err) {
    self.postMessage({error:err.message || 'Audio analysis failed.'});
  }
};
