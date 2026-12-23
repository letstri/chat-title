// chat-title: names a chat from its first message. Mirrors SPEC.md; model/title.bin is in weights.js.
import weights from "./weights.js";

const STRIP = new Set('.,:;!?()[]{}"\'«»“”‘’*`<>');
const BLANK = new Set(" \t\r\n");
const OFF = { pre: 4096, suf: 5120, shape: 6144, len: 6176, pos: 6183, lead: 6193, trail: 6202, line: 6211, sent: 6213 };

let model = null;

/** Reads model/title.bin: the header, then each tensor's int8 values times its scale. */
function load() {
  if (model) return model;
  const bin = typeof atob === "function" ? Uint8Array.from(atob(weights), (c) => c.charCodeAt(0)) : new Uint8Array(Buffer.from(weights, "base64"));
  const v = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
  const magic = String.fromCharCode(...bin.subarray(0, 4));
  if (magic !== "CTTL" || v.getUint32(4, true) !== 1) throw new Error("chat-title: not a version 1 model");
  const [D, layers, rows, maxTokens, maxWords, n] = [8, 12, 16, 20, 24, 28].map((at) => v.getUint32(at, true));
  const tensors = [];
  let at = 32 + n * 8;
  for (let i = 0; i < n; i++) {
    const len = v.getUint32(32 + i * 8, true);
    const scale = v.getFloat32(36 + i * 8, true);
    const t = new Float32Array(len);
    for (let k = 0; k < len; k++) t[k] = v.getInt8(at + k) * scale;
    tensors.push(t);
    at += len;
  }
  let next = 0;
  const take = () => tensors[next++];
  const emb = take();
  const scans = [];
  for (let l = 0; l < layers; l++) {
    scans.push({ inW: take(), inB: take(), backW: take(), backB: take(), decF: take(), decB: take(), mixW: take(), mixB: take() });
  }
  model = { D, rows, maxTokens, maxWords, emb, scans, outW: take(), outB: take() };
  return model;
}

/** The message's first words: text without surrounding punctuation, the marks around it, and whether it starts a line. */
export function words(text) {
  const { maxTokens } = load();
  const cs = Array.from(text);
  const out = [];
  let line = true;
  let i = 0;
  while (i < cs.length && out.length < maxTokens) {
    if (BLANK.has(cs[i])) {
      if (cs[i] === "\n") line = true;
      i++;
      continue;
    }
    let j = i;
    while (j < cs.length && !BLANK.has(cs[j])) j++;
    let a = i, z = j;
    while (a < z && STRIP.has(cs[a])) a++;
    while (z > a && STRIP.has(cs[z - 1])) z--;
    if (a < z) {
      out.push({ core: cs.slice(a, z).join(""), lead: cs.slice(i, a).join(""), trail: cs.slice(z, j).join(""), line });
      line = false;
    }
    i = j;
  }
  return out;
}

const lower = (c) => (c >= 65 && c <= 90) || (c >= 0x410 && c <= 0x42f) ? c + 32 : c >= 0x400 && c <= 0x40f ? c + 80 : c === 0x490 ? 0x491 : c;
const upper = (c) => (c >= 97 && c <= 122) || (c >= 0x430 && c <= 0x44f) ? c - 32 : c >= 0x450 && c <= 0x45f ? c - 80 : c === 0x491 ? 0x490 : c;
const isUpper = (c) => (c >= 65 && c <= 90) || (c >= 0x400 && c <= 0x42f) || c === 0x490;
const isLower = (c) => (c >= 97 && c <= 122) || (c >= 0x430 && c <= 0x45f);

function fnv(cps, seed) {
  let h = (2166136261 ^ seed) >>> 0;
  for (const c of cps) h = Math.imul((h ^ c) >>> 0, 16777619) >>> 0;
  return h;
}

const bucket = (x, edges) => { const i = edges.findIndex((e) => x < e); return i < 0 ? edges.length : i; };

function punct(s, last) {
  if (!s) return 0;
  const k = ",.:;?!)".indexOf(last ? s[s.length - 1] : s[0]);
  return k < 0 ? 8 : k + 1;
}

/** Each word's ten rows of the feature table. */
function features(ws) {
  let sent = 0;
  return ws.map((w, pos) => {
    const cps = Array.from(w.core, (c) => c.codePointAt(0));
    const low = cps.map(lower);
    let shape = 0;
    if (isUpper(cps[0])) shape |= 1;
    if (cps.length > 1 && !cps.some(isLower) && cps.some(isUpper)) shape |= 2;
    if (cps.some((c) => c >= 48 && c <= 57)) shape |= 4;
    if (cps.some((c) => c > 127)) shape |= 8;
    if (cps.some((c) => [47, 46, 95, 45, 35, 64].includes(c))) shape |= 16;
    const row = [
      fnv(low, 0) % 4096,
      OFF.pre + (fnv(low.slice(0, 3), 1) % 1024),
      OFF.suf + (fnv(low.slice(-3), 2) % 1024),
      OFF.shape + shape,
      OFF.len + bucket(cps.length, [2, 3, 4, 6, 9, 13]),
      OFF.pos + bucket(pos, [1, 2, 3, 4, 6, 9, 13, 21, 36]),
      OFF.lead + punct(w.lead, false),
      OFF.trail + punct(w.trail, true),
      OFF.line + (w.line ? 1 : 0),
      OFF.sent + Math.min(sent, 3),
    ];
    if (w.trail && ".?!:".includes(w.trail[w.trail.length - 1])) sent++;
    return row;
  });
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

/** How likely the title keeps each word, as a logit. */
export function scores(text) {
  const m = load();
  const { D } = m;
  const ws = words(text);
  const n = ws.length;
  let x = new Float64Array(n * D);
  features(ws).forEach((row, t) => {
    for (let d = 0; d < D; d++) {
      let s = 0;
      for (const r of row) s += m.emb[r * D + d];
      x[t * D + d] = Math.tanh(s);
    }
  });
  const scan = (w, b, dec, t, d, h) => {
    let v = b[d];
    for (let k = 0; k < D; k++) v += w[d * D + k] * x[t * D + k];
    const a = sigmoid(dec[d]);
    return a * h + (1 - a) * Math.tanh(v);
  };
  for (const L of m.scans) {
    const f = new Float64Array(n * D), b = new Float64Array(n * D);
    for (let d = 0; d < D; d++) {
      let h = 0;
      for (let t = 0; t < n; t++) f[t * D + d] = h = scan(L.inW, L.inB, L.decF, t, d, h);
      h = 0;
      for (let t = n - 1; t >= 0; t--) b[t * D + d] = h = scan(L.backW, L.backB, L.decB, t, d, h);
    }
    const next = new Float64Array(n * D);
    for (let t = 0; t < n; t++) {
      const cat = [...x.subarray(t * D, t * D + D), ...f.subarray(t * D, t * D + D), ...b.subarray(t * D, t * D + D)];
      for (let o = 0; o < D; o++) {
        let s = L.mixB[o];
        for (let k = 0; k < 3 * D; k++) s += L.mixW[o * 3 * D + k] * cat[k];
        next[t * D + o] = x[t * D + o] + Math.tanh(s);
      }
    }
    x = next;
  }
  const out = [];
  for (let t = 0; t < n; t++) {
    let s = m.outB[0];
    for (let k = 0; k < D; k++) s += m.outW[k] * x[t * D + k];
    out.push(s);
  }
  return out;
}

/** A title for a chat from its first message, or "" for a message with no words. */
export function title(text) {
  const ws = words(text);
  if (!ws.length) return "";
  const s = scores(text);
  const { maxWords } = load();
  let best = [0, 1], top = s[0];
  for (let a = 0; a < s.length; a++) {
    let sum = 0;
    for (let b = a; b < Math.min(a + maxWords, s.length); b++) {
      sum += s[b];
      if (sum > top) { top = sum; best = [a, b + 1]; }
    }
  }
  const t = ws.slice(best[0], best[1]).map((w) => w.core).join(" ");
  const first = t.codePointAt(0);
  return String.fromCodePoint(upper(first)) + t.slice(first > 0xffff ? 2 : 1);
}

export default title;
