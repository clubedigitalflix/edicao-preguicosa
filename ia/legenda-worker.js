// Legenda automática: IA de fala (Whisper base ou small) rodando no próprio aparelho.
// Tudo vem desta pasta (ia/); nada é enviado para a internet.
import { pipeline, env } from './transformers.min.js';

const BASE = new URL('./', import.meta.url).href;
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = BASE;
env.useBrowserCache = false;
env.backends.onnx.wasm.wasmPaths = BASE;
env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

// o arquivo maior da IA vem em 2 partes (limite de tamanho por arquivo); aqui elas são juntadas de novo
// base = rápida; small = mais precisa (erra menos números e nomes), baixa mais e demora mais
const MODELOS = {
  base:  { pasta: 'whisper-base',  parts: [27000000, 26712708], resto: 23159167 + 2480466 + 282682 + 8000 },
  small: { pasta: 'whisper-small', parts: [80000000, 76795750], resto: 92240498 + 2480466 + 282683 + 8000 }
};
const BIG = 'decoder_model_merged_quantized.onnx';
let M = MODELOS.base;
let gotBig = 0, gotSmall = {};
const report = () => {
  const small = Object.values(gotSmall).reduce((a, b) => a + b, 0);
  const all = M.parts[0] + M.parts[1] + M.resto;
  postMessage({ type: 'dl', p: Math.min(1, (gotBig + small) / all) });
};

env.useCustomCache = true;
env.customCache = {
  async match(key) {
    key = String(key && key.url ? key.url : key);
    if (!key.endsWith(BIG)) return undefined;
    const url = key.startsWith('http') ? key : new URL(key, BASE).href;
    const bufs = [];
    for (let i = 0; i < M.parts.length; i++) {
      const r = await fetch(url + '.part' + i);
      if (!r.ok) throw new Error('Falha ao baixar a IA (parte ' + i + ')');
      const rd = r.body.getReader(), chunks = [];
      for (;;) {
        const { done, value } = await rd.read();
        if (done) break;
        chunks.push(value); gotBig += value.length; report();
      }
      bufs.push(new Blob(chunks));
    }
    return new Response(new Blob(bufs));
  },
  async put() {}
};

let asr = null;
async function load() {
  if (asr) return asr;
  asr = await pipeline('automatic-speech-recognition', M.pasta, {
    dtype: { encoder_model: 'q8', decoder_model_merged: 'q8' },
    device: 'wasm',
    progress_callback: p => {
      if (p.status === 'progress' && p.file) { gotSmall[p.file] = p.loaded || 0; report(); }
    }
  });
  return asr;
}

self.onmessage = async e => {
  const m = e.data;
  if (m.type !== 'run') return;
  M = MODELOS[m.modelo] || MODELOS.base;
  try {
    postMessage({ type: 'stage', stage: 'load' });
    const run = await load();
    postMessage({ type: 'stage', stage: 'run' });
    const words = [];
    for (let i = 0; i < m.pieces.length; i++) {
      const pc = m.pieces[i];
      const out = await run(pc.audio, {
        language: 'portuguese', task: 'transcribe',
        return_timestamps: 'word', chunk_length_s: 30, stride_length_s: 5
      });
      for (const c of out.chunks || []) {
        const w = (c.text || '').trim();
        if (!w) continue;
        let [s, en] = c.timestamp || [0, 0];
        if (en == null) en = s + 0.3;
        words.push({ w, s: pc.offset + s, e: pc.offset + en });
      }
      postMessage({ type: 'piece', done: i + 1, total: m.pieces.length });
    }
    postMessage({ type: 'done', words });
  } catch (err) {
    postMessage({ type: 'error', msg: String(err && err.message || err) });
  }
};
