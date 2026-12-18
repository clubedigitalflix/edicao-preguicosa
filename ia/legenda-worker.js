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
// base = simples (automática, ~80 MB); small = mais precisa (só se a pessoa pedir, ~250 MB)
const MODELOS = {
  base:  { pasta: 'whisper-base',  cache: 'ep-legenda-base-v1',  parts: [27000000, 26712708], resto: 23159167 + 2480466 + 282682 + 8000 },
  small: { pasta: 'whisper-small', cache: 'ep-legenda-small-v1', parts: [80000000, 76795750], resto: 92240498 + 2480466 + 282683 + 8000 }
};
const BIG = 'decoder_model_merged_quantized.onnx';
let M = MODELOS.base;
let got = {};
const report = () => {
  const n = Object.values(got).reduce((a, b) => a + b, 0);
  const all = M.parts[0] + M.parts[1] + M.resto;
  postMessage({ type: 'dl', p: Math.min(1, n / all) });
};

// A IA fica GUARDADA no aparelho (Cache Storage): baixa uma vez só; nas próximas vem direto do celular.
// Só some se a pessoa limpar os dados do navegador ou apagar o app.
async function baixar(url, nome) {
  const r = await fetch(url);
  if (!r.ok) return null;
  const rd = r.body.getReader(), chunks = [];
  for (;;) {
    const { done, value } = await rd.read();
    if (done) break;
    chunks.push(value); got[nome] = (got[nome] || 0) + value.length; report();
  }
  return new Blob(chunks);
}
env.useCustomCache = true;
env.customCache = {
  async match(key) {
    key = String(key && key.url ? key.url : key);
    const url = key.startsWith('http') ? key : new URL(key, BASE).href;
    if (!url.startsWith(BASE)) return undefined;
    let cache = null;
    try { cache = await caches.open(M.cache); const hit = await cache.match(url); if (hit) return hit; } catch (e) { cache = null; }
    let blob;
    if (url.endsWith(BIG)) {
      // o arquivo maior vem em 2 partes (limite de tamanho por arquivo); aqui elas são juntadas de novo
      const bufs = [];
      for (let i = 0; i < M.parts.length; i++) {
        const b = await baixar(url + '.part' + i, 'big' + i);
        if (!b) throw new Error('Falha ao baixar a IA (parte ' + i + ')');
        bufs.push(b);
      }
      blob = new Blob(bufs);
    } else {
      blob = await baixar(url, url);
      if (!blob) return undefined;   // arquivo opcional que não existe
    }
    if (cache) {
      try { await cache.put(url, new Response(blob)); const hit = await cache.match(url); if (hit) return hit; } catch (e) {}
    }
    return new Response(blob);
  },
  async put() {}
};

let asr = null;
async function load() {
  if (asr) return asr;
  asr = await pipeline('automatic-speech-recognition', M.pasta, {
    dtype: { encoder_model: 'q8', decoder_model_merged: 'q8' },
    device: 'wasm'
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
    const ouvir = async (audio, off, cortes, nivel) => {
      const len = audio.length / 16000, ws = [];
      const out = await run(audio, {
        language: 'portuguese', task: 'transcribe',
        return_timestamps: 'word', chunk_length_s: 30, stride_length_s: 5
      });
      for (const c of out.chunks || []) {
        const t = (c.text || '').trim();
        if (!t) continue;
        let [s, en] = c.timestamp || [0, 0];
        if (en == null) en = s + 0.3;
        ws.push({ w: t, s: off + s, e: off + en });
      }
      // tempos depois do fim = a IA se perdeu (e costuma largar a última frase): ouve de novo em duas partes
      const ruins = ws.filter(x => x.s >= off + len - 0.02).length;
      const dentro = cortes.filter(c => c > off + 0.8 && c < off + len - 0.8);
      if (nivel < 2 && dentro.length && (!ws.length || ruins > Math.max(1, ws.length * 0.25))) {
        const meio = off + len / 2, c = dentro.reduce((a, b) => Math.abs(b - meio) < Math.abs(a - meio) ? b : a), k = Math.round((c - off) * 16000);
        return (await ouvir(audio.slice(0, k), off, dentro, nivel + 1)).concat(await ouvir(audio.slice(k), c, dentro, nivel + 1));
      }
      if (ruins > 1) {   // não dá para dividir: espalha as palavras pela duração da fala
        const tot = ws.reduce((q, x) => q + x.w.length + 1, 0); let ac = 0;
        ws.forEach(x => { x.s = off + len * ac / tot; ac += x.w.length + 1; x.e = off + len * ac / tot - 0.02; });
      }
      return ws;
    };
    for (let i = 0; i < m.pieces.length; i++) {
      const pc = m.pieces[i];
      for (const x of await ouvir(pc.audio, 0, pc.cortes || [], 0)) words.push({ w: x.w, s: pc.offset + x.s, e: pc.offset + x.e, i });
      postMessage({ type: 'piece', done: i + 1, total: m.pieces.length });
    }
    postMessage({ type: 'done', words });
  } catch (err) {
    postMessage({ type: 'error', msg: String(err && err.message || err) });
  }
};
