// Melhorar voz: limpa o barulho de fundo com IA (DeepFilterNet3, licença MIT/Apache) dentro do aparelho. Nada é enviado.
import * as ort from './ort.min.mjs';
import { trata } from './voz-dsp.js';
const BASE = new URL('./', import.meta.url).href;
ort.env.wasm.wasmPaths = BASE; ort.env.wasm.numThreads = 1; ort.env.logLevel = 'error';
const H = 480, ATRASO = 1440, LIM = 30;   // LIM: quanto o fundo pode abaixar (dB); um resto de ambiente deixa a voz natural
let sess = null;
async function abre() {
  const r = await fetch(BASE + 'voz/dfn3.onnx'); if (!r.ok) throw new Error('modelo ' + r.status);
  const tot = +r.headers.get('content-length') || 16104687, rd = r.body.getReader(), ps = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; ps.push(value); n += value.length; postMessage({ baixa: Math.min(1, n / tot) }); }
  const b = new Uint8Array(n); let o = 0; for (const p of ps) { b.set(p, o); o += p.length; }
  return ort.InferenceSession.create(b, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
}
// x = pedaço com "aquecimento" antes (pre amostras) e uma sobra depois; devolve só o miolo (n amostras)
async function limpa({ x, pre, n, nivel, id }) {
  sess = sess || await abre();
  const tam = Math.ceil((pre + n + ATRASO) / H) * H, y = new Float32Array(tam), fr = new Float32Array(H);
  let st = new ort.Tensor('float32', new Float32Array(45304), [45304]); const lim = new ort.Tensor('float32', new Float32Array([LIM]), []);
  for (let i = 0, k = 0; i < tam; i += H, k++) {
    fr.fill(0); if (i < x.length) fr.set(x.subarray(i, Math.min(i + H, x.length)));
    const r = await sess.run({ input_frame: new ort.Tensor('float32', fr.slice(), [H]), states: st, atten_lim_db: lim });
    y.set(r.enhanced_audio_frame.data, i); st = r.new_states;
    if (k % 50 === 49) postMessage({ id, feito: Math.min(1, (i + H) / tam) });
  }
  const z = trata(y.slice(ATRASO), nivel).slice(pre, pre + n);
  for (let i = 0; i < z.length; i++) if (!(z[i] > -2 && z[i] < 2)) throw new Error('som inválido');
  postMessage({ id, y: z }, [z.buffer]);
}
let fila = Promise.resolve();
onmessage = e => { fila = fila.then(() => limpa(e.data)).catch(err => postMessage({ id: e.data.id, erro: String(err && err.message || err) })); };
