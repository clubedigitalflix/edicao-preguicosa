// Tratamento da voz depois da limpeza: tira o grave da sala, dá corpo e clareza, deixa o volume parejo e nunca estoura.
// Tudo em 48 kHz, mono. Cada pedaço é tratado sozinho, com um trecho de "aquecimento" antes dele.
export const SR = 48000;
function biquad(x, tipo, f, q, db) {
  const A = Math.pow(10, (db || 0) / 40), w = 2 * Math.PI * f / SR, c = Math.cos(w), al = Math.sin(w) / (2 * q);
  let b0, b1, b2, a0, a1, a2;
  if (tipo === 'hp') { b0 = (1 + c) / 2; b1 = -(1 + c); b2 = b0; a0 = 1 + al; a1 = -2 * c; a2 = 1 - al; }
  else if (tipo === 'pico') { b0 = 1 + al * A; b1 = -2 * c; b2 = 1 - al * A; a0 = 1 + al / A; a1 = -2 * c; a2 = 1 - al / A; }
  else { const s = 2 * Math.sqrt(A) * al; b0 = A * ((A + 1) + (A - 1) * c + s); b1 = -2 * A * ((A - 1) + (A + 1) * c); b2 = A * ((A + 1) + (A - 1) * c - s); a0 = (A + 1) - (A - 1) * c + s; a1 = 2 * ((A - 1) - (A + 1) * c); a2 = (A + 1) - (A - 1) * c - s; }   // prateleira de agudos
  b0 /= a0; b1 /= a0; b2 /= a0; a1 /= a0; a2 /= a0;
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  for (let i = 0; i < x.length; i++) { const v = x[i], y = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2; x2 = x1; x1 = v; y2 = y1; y1 = y; x[i] = y; }
}
// nivel = volume da fala no vídeo inteiro (dB): o mesmo para todos os pedaços, para o som não mudar de um para o outro
export function trata(x, nivel) {
  biquad(x, 'hp', 80, 0.707);
  biquad(x, 'pico', 160, 0.8, 1.5);
  biquad(x, 'pico', 380, 1, -2);
  biquad(x, 'pico', 3500, 0.8, 2.5);
  biquad(x, 'prat', 8000, 0.707, 2);
  const ALVO = -20, g0 = Math.pow(10, Math.max(-12, Math.min(24, ALVO - nivel)) / 20);
  // compressor suave: segura os gritos e deixa a fala baixa mais presente
  const at = Math.exp(-1 / (0.006 * SR)), rl = Math.exp(-1 / (0.15 * SR)), TH = -24, R = 3, K = 8, mk = Math.pow(10, 14.5 / 20);
  let env = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i] * g0, p = v * v; env = p > env ? at * env + (1 - at) * p : rl * env + (1 - rl) * p;
    const d = 10 * Math.log10(env + 1e-12) - TH;
    const red = d <= -K / 2 ? 0 : d >= K / 2 ? d * (1 - 1 / R) : (1 - 1 / R) * (d + K / 2) * (d + K / 2) / (2 * K);
    x[i] = v * mk * Math.pow(10, -red / 20);
  }
  // limitador com 4 ms de antecedência: o pico nunca passa de -1 dB
  const C = 0.89, L = Math.round(0.004 * SR), n = x.length, gs = new Float32Array(n), rs = 1 - Math.exp(-1 / (0.08 * SR));
  for (let i = 0; i < n; i++) { const a = Math.abs(x[i]); gs[i] = a > C ? C / a : 1; }
  const q = new Int32Array(n); let h = 0, t = 0, g = 1, soma = 0; const mn = new Float32Array(n);
  for (let i = 0; i < n + L; i++) {   // menor ganho dos próximos L
    if (i < n) { while (t > h && gs[q[t - 1]] >= gs[i]) t--; q[t++] = i; }
    const o = i - L; if (o >= 0) { while (q[h] < o) h++; g = Math.min(gs[q[h]], g + (1 - g) * rs); mn[o] = g; }
  }
  for (let i = 0; i < L; i++) soma += mn[0];
  for (let i = 0; i < n; i++) { soma += mn[i] - (i >= L ? mn[i - L] : mn[0]); x[i] = Math.max(-C, Math.min(C, x[i] * soma / L)); }
  return x;
}
