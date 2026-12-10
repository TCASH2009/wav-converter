// Runs DeepFilterNet (github.com/Rikorose/DeepFilterNet, MIT/Apache) off the page's main thread.
// Input: mono 48 kHz Float32Array. Output: the same length, noise removed, in time with the input.
importScripts('df.js');

// DeepFilterNet3 output lags its input by one FFT window minus a hop, plus 2 hops of lookahead: 480 + 960 samples
// (30 ms at 48 kHz, confirmed by cross-correlating input and output)
const DELAY = 1440;
let state;

onmessage = async ({ data: { samples } }) => {
  try {
    state ??= (async () => {
      await wasm_bindgen('df_bg.wasm');
      const res = await fetch('DeepFilterNet3_onnx.tar.gz');
      if (!res.ok) throw new Error('could not load the noise model');
      return wasm_bindgen.df_create(new Uint8Array(await res.arrayBuffer()), 100);
    })();
    const st = await state, hop = wasm_bindgen.df_get_frame_length(st);
    const out = new Float32Array(samples.length), frame = new Float32Array(hop);
    for (let pos = 0, at = -DELAY; at < samples.length; pos += hop, at += hop) {
      frame.fill(0); frame.set(samples.subarray(pos, pos + hop));
      const y = wasm_bindgen.df_process_frame(st, frame);
      const skip = Math.max(0, -at);
      if (skip < hop) out.set(y.subarray(skip, Math.min(hop, samples.length - at)), at + skip);
      if (pos % (hop * 200) === 0) postMessage({ progress: Math.min(1, pos / samples.length) });
    }
    postMessage({ out }, [out.buffer]);
  } catch (e) {
    state = undefined;
    postMessage({ error: String(e && e.message || e) });
  }
};
