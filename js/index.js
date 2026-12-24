// chat-title: names a chat from its first message. Mirrors SPEC.md; model/title.bin is in weights.js.
import { name, split } from "./sql.js";
import weights from "./weights.js";

const STRIP = new Set(Array.from('.,:;!?()[]{}"\'«»“”‘’*`<>', (c) => c.codePointAt(0)));
const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
// Whitespace, and the control and format characters (zero-width spaces, bidi controls, a
// byte-order mark) that must not end up in a title.
const BLANKS = new Set([...range(0, 32), 32, 0x7f, 0x85, 0xa0, 0x1680, ...range(0x2000, 0x200f), 0x2028, 0x2029, ...range(0x202a, 0x202f), 0x205f, ...range(0x2060, 0x2064), ...range(0x2066, 0x2069), 0x3000, 0xfeff]);
const MARKS = new Map(Object.entries({ ",": 1, "，": 1, "、": 1, "،": 1, ".": 2, "。": 2, "।": 2, "۔": 2, "｡": 2, ":": 3, "：": 3, ";": 4, "；": 4, "؛": 4, "?": 5, "？": 5, "؟": 5, "!": 6, "！": 6, ")": 7, "）": 7 }).map(([k, v]) => [k.codePointAt(0), v]));
const OFF = { pre: 4096, suf: 5120, shape: 6144, len: 6208, pos: 6215, lead: 6225, trail: 6234, line: 6243, sent: 6245, glue: 6249, source: 6251, says: 6253, limit: 6260 };
// How keys and tokens start, in small letters.
const KEYS = ["sk-", "sk_", "pk_", "rk_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "glpat-", "xox", "akia", "asia", "eyj", "aiza", "npm_", "whsec_", "hf_"];
const PASSWORDS = ["password", "passwd", "pwd", "пароль"];
const SECRETS = [...PASSWORDS, "secret", "token", "apikey", "api_key", "api-key", "access_key"];

// Words a title may not leave out: without them it says the opposite.
const NEGATIONS = new Set("no not never without cannot nor none не ні без ніколи немає нема нет ни никогда нельзя nie bez nigdy není nikdy nicht kein keine keinen ohne niet geen zonder nooit pas sans jamais ne sin nunca não sem non senza mai nu fără nem nélkül inte utan aldrig ei ilman δεν χωρίς değil olmadan لا لم ليس بدون לא בלי نه नहीं बिना না نہیں không ไม่ tidak tanpa bukan hindi hakuna bila".split(" "));
// From this max length on, a title leaves nothing out and the model is not told of the limit.
const ROOMY = 60;

let model = null;

/** Reads model/title.bin: the header, the Unicode tables, then each tensor's int8 values times its scale. */
function load() {
  if (model) return model;
  const bin = typeof atob === "function" ? Uint8Array.from(atob(weights), (c) => c.charCodeAt(0)) : new Uint8Array(Buffer.from(weights, "base64"));
  const v = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
  const u32 = (at) => v.getUint32(at, true);
  if (String.fromCharCode(...bin.subarray(0, 4)) !== "CTTL" || u32(4) !== 4) throw new Error("chat-title: not a version 4 model");
  const [D, layers, , maxTokens, maxImageTokens, maxCost, maxSkip, n] = [8, 12, 16, 20, 24, 28, 32, 36].map(u32);
  let at = 56;
  const pairs = (k) => { const out = []; for (let i = 0; i < k; i++, at += 8) out.push([u32(at), u32(at + 4)]); return out; };
  const counts = [40, 44, 48, 52].map(u32);
  const lower = new Map(pairs(counts[0]));
  const upper = new Map(pairs(counts[1]));
  const punct = pairs(counts[2]);
  const solo = pairs(counts[3]);
  const heads = at;
  at += n * 8;
  const tensors = [];
  for (let i = 0; i < n; i++) {
    const len = u32(heads + i * 8);
    const scale = v.getFloat32(heads + i * 8 + 4, true);
    const t = new Float32Array(len);
    for (let k = 0; k < len; k++) t[k] = v.getInt8(at + k) * scale;
    tensors.push(t);
    at += len;
  }
  let next = 0;
  const take = () => tensors[next++];
  const emb = take();
  const scans = [];
  for (let l = 0; l < layers; l++) scans.push({ inW: take(), inB: take(), backW: take(), backB: take(), decF: take(), decB: take(), mixW: take(), mixB: take() });
  model = { D, maxTokens, maxImageTokens, maxCost, maxSkip, lower, upper, punct, solo, emb, scans, outW: take(), outB: take() };
  return model;
}

/** Whether `c` is in the sorted inclusive ranges `rs`. */
function within(rs, c) {
  let lo = 0, hi = rs.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (c < rs[mid][0]) hi = mid - 1;
    else if (c > rs[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}

const stripped = (m, c) => STRIP.has(c) || (c > 127 && within(m.punct, c));
/** The text of code points `cs[a..b]`, built in pieces so a huge word cannot overflow the stack. */
function fromCps(cs, a, b) {
  let out = "";
  for (let k = a; k < b; k += 4096) out += String.fromCodePoint(...cs.slice(k, Math.min(b, k + 4096)));
  return out;
}

/**
 * The words the model reads, without the message's SQL: the message's first ones (source 0), then those of each image's text
 * in turn (source 1, 2, ...), up to maxImageTokens in all.
 */
export function words(text, images = []) {
  return read(split(text)[0], images);
}

function read(text, images) {
  const m = load();
  if (images == null) images = [];
  else if (typeof images === "string") images = [images];
  const out = tokens(m, text, m.maxTokens).map((w) => ({ ...w, source: 0 }));
  let room = m.maxImageTokens;
  images.forEach((image, k) => {
    const ws = tokens(m, image, room);
    room -= ws.length;
    for (const w of ws) out.push({ ...w, source: k + 1 });
  });
  return out;
}

/**
 * Words of one text. A chunk between blanks loses the punctuation on its ends; a character of a
 * script written without spaces is a word of its own; a word is glued when no blank comes before it.
 */
function tokens(m, text, limit) {
  const cs = Array.from(text, (c) => c.codePointAt(0));
  const out = [];
  let line = true;
  let i = 0;
  while (i < cs.length && out.length < limit) {
    if (BLANKS.has(cs[i])) {
      if (cs[i] === 10) line = true;
      i++;
      continue;
    }
    let j = i;
    while (j < cs.length && !BLANKS.has(cs[j])) j++;
    let a = i, z = j;
    while (a < z && stripped(m, cs[a])) a++;
    while (z > a && stripped(m, cs[z - 1])) z--;
    if (a < z) {
      const first = out.length;
      let k = a;
      while (k < z && out.length < limit) {
        let e = k + 1;
        if (!within(m.solo, cs[k])) while (e < z && !within(m.solo, cs[e])) e++;
        let pa = k, pz = e;
        while (pa < pz && stripped(m, cs[pa])) pa++;
        while (pz > pa && stripped(m, cs[pz - 1])) pz--;
        if (pa === pz) out[out.length - 1].trail += fromCps(cs, k, e);
        else out.push({ core: fromCps(cs, pa, pz), lead: fromCps(cs, k, pa), trail: fromCps(cs, pz, e), line: line && out.length === first, glued: out.length > first });
        k = e;
      }
      out[first].lead = fromCps(cs, i, a) + out[first].lead;
      out[out.length - 1].trail += fromCps(cs, z, j);
      line = false;
    }
    i = j;
  }
  return out;
}

function fnv(cps, seed) {
  let h = (2166136261 ^ seed) >>> 0;
  for (const c of cps) h = Math.imul((h ^ c) >>> 0, 16777619) >>> 0;
  return h;
}

const bucket = (x, edges) => { const i = edges.findIndex((e) => x < e); return i < 0 ? edges.length : i; };
const lastCp = (s) => { const cs = Array.from(s); return cs[cs.length - 1].codePointAt(0); };
const punct = (s, last) => (s ? MARKS.get(last ? lastCp(s) : s.codePointAt(0)) ?? 8 : 0);

/** Whether a word only stands for an attachment: `Image` or `#3` in "[Image #3]". */
const marker = (core) => core === "Image" || /^#[0-9]+$/.test(core);

/** How many words the message has that are not attachment markers. */
const says = (ws) => ws.filter((w) => w.source === 0 && !marker(w.core)).length;

const lowered = (m, word) => Array.from(word, (c) => String.fromCodePoint(m.lower.get(c.codePointAt(0)) ?? c.codePointAt(0))).join("");

/**
 * Whether the k-th word looks like a secret, which no title may hold: a URL with a user in it, a
 * known kind of key, a long random string, or what follows `password:` or `token=`.
 */
function secret(m, ws, k) {
  const low = lowered(m, ws[k].core);
  const digits = (low.match(/[0-9]/g) ?? []).length;
  const url = low.indexOf("://");
  if (url >= 0 && low.includes("@", url + 3)) return true;
  if (Array.from(low).length >= 16 && digits && KEYS.some((p) => low.startsWith(p))) return true;
  for (const [run] of low.matchAll(/[a-z0-9]{20,}/g)) {
    const found = run.replace(/[^0-9]/g, "").length;
    if (found >= 3 && found < run.length) return true;
  }
  for (const mark of "=:") {
    const at = low.indexOf(mark);
    if (at > 0 && at + 1 < low.length && SECRETS.some((p) => low.slice(0, at).endsWith(p))) return true;
  }
  if (!k || ws[k - 1].source !== ws[k].source || !/^[:=]/.test(ws[k - 1].trail)) return false;
  const before = lowered(m, ws[k - 1].core);
  return PASSWORDS.some((p) => before.endsWith(p)) || (digits > 0 && SECRETS.some((p) => before.endsWith(p)));
}

/**
 * Each word's fourteen rows of the feature table; position and sentences count afresh in each
 * source. Every word also knows how much the message says, and how long the title may be.
 */
function features(m, ws, maxLength) {
  const said = OFF.says + bucket(says(ws), [1, 2, 3, 4, 6, 9]);
  const limit = OFF.limit + bucket(maxLength, [16, 21, 26, 32, 40, ROOMY]);
  let sent = 0, pos = 0, source = 0;
  return ws.map((w) => {
    if (w.source !== source) { sent = 0; pos = 0; source = w.source; }
    const cps = Array.from(w.core, (c) => c.codePointAt(0));
    const low = cps.map((c) => m.lower.get(c) ?? c);
    let shape = 0;
    if (m.lower.has(cps[0])) shape |= 1;
    if (cps.length > 1 && !cps.some((c) => m.upper.has(c)) && cps.some((c) => m.lower.has(c))) shape |= 2;
    if (cps.some((c) => c >= 48 && c <= 57)) shape |= 4;
    if (cps.some((c) => c > 127)) shape |= 8;
    if (cps.some((c) => [47, 46, 95, 45, 35, 64].includes(c))) shape |= 16;
    if (within(m.solo, cps[0])) shape |= 32;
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
      OFF.glue + (w.glued ? 1 : 0),
      OFF.source + (w.source ? 1 : 0),
      said,
      limit,
    ];
    if (w.trail && [2, 3, 5, 6].includes(MARKS.get(lastCp(w.trail)))) sent++;
    pos++;
    return row;
  });
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

/** Two scores a word: for keeping it in the title, and for leaving it out from between two others. */
function run(m, ws, maxLength) {
  const { D } = m;
  const n = ws.length;
  let x = new Float64Array(n * D);
  features(m, ws, maxLength).forEach((row, t) => {
    for (let d = 0; d < D; d++) {
      let s = 0;
      for (const r of row) s += m.emb[r * D + d];
      x[t * D + d] = Math.tanh(s);
    }
  });
  const step = (w, b, dec, t, d, h) => {
    let v = b[d];
    for (let k = 0; k < D; k++) v += w[d * D + k] * x[t * D + k];
    const a = sigmoid(dec[d]);
    return a * h + (1 - a) * Math.tanh(v);
  };
  for (const L of m.scans) {
    const f = new Float64Array(n * D), b = new Float64Array(n * D);
    for (let d = 0; d < D; d++) {
      let h = 0;
      for (let t = 0; t < n; t++) f[t * D + d] = h = step(L.inW, L.inB, L.decF, t, d, h);
      h = 0;
      for (let t = n - 1; t >= 0; t--) b[t * D + d] = h = step(L.backW, L.backB, L.decB, t, d, h);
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
  return [0, 1].map((o) => ws.map((_, t) => {
    let s = m.outB[o];
    for (let k = 0; k < D; k++) s += m.outW[o * D + k] * x[t * D + k];
    return s;
  }));
}

/** How likely the title keeps each of `words(text, images)`, as a logit. */
export function scores(text, images = []) {
  return run(load(), words(text, images), Infinity)[0];
}

/**
 * A title for a chat from its first message and the text read off its images (by OCR, one string
 * an image), or "" when there are no words.
 *
 * `options.maxLength` is the most characters (Unicode code points) the title may have, spaces
 * included. The title is then the best one that fits, never a cut word, or "" when no word of the
 * chat is that short. `options.minLength` is the fewest it should have; when no title is that long,
 * it is the longest one there is. `options.files` are the names of what else came with the message:
 * the first that fits names a message with no words and no text in its images.
 *
 * SQL is not read as words: a message that is only SQL is named after what the statement does.
 * Words that look like secrets are never in a title, but do redact what you must not store.
 * Settings may also come in place of the images: `title(text, options)`.
 */
export function title(text, images = [], options) {
  const m = load();
  // title(text, options): settings in place of the images.
  if (plain(images)) {
    if (options !== undefined) throw new TypeError("chat-title: settings come last, after the images");
    [images, options] = [[], images];
  }
  const { maxLength, minLength, files } = settings(options);
  const [prose, statement] = split(text);
  const ws = read(prose, images);
  const said = says(ws);
  if (statement && said < 2) {
    const named = name(statement, maxLength);
    if (named) return named;
  }
  if (!said && !ws.some((w) => w.source)) {
    const file = files.find((f) => f && Array.from(f).length <= maxLength);
    if (file) return file;
  }
  if (!ws.length) return "";
  const best = bestRun(m, ws, run(m, ws, maxLength), maxLength, minLength);
  if (!best) return "";
  const t = best.map((k, i) => (i === 0 || ws[k].glued ? ws[k].core : " " + ws[k].core)).join("");
  if (!raisedFirst(m, ws[best[0]].core)) return t;
  const first = t.codePointAt(0);
  return String.fromCodePoint(m.upper.get(first)) + t.slice(first > 0xffff ? 2 : 1);
}

/**
 * The words of the best title: words of one source, in order, costing at most maxCost (2 a spaced
 * word, 1 a solo character), none a secret, whose scores add up highest. Without a max length they
 * are consecutive. With one, the title fits it and, below ROOMY, may leave out up to maxSkip words
 * from between its own, but never a glued one, one of a solo script or one that negates. One at
 * least minLength long wins over any shorter, and a longer over a shorter below it.
 */
function bestRun(m, ws, [keep, skip], maxLength, minLength) {
  const costs = ws.map((w) => (within(m.solo, w.core.codePointAt(0)) ? 1 : 2));
  const sizes = ws.map((w) => Array.from(w.core).length);
  const bad = ws.map((_, k) => secret(m, ws, k));
  const stays = ws.map((w, k) => w.glued || costs[k] === 1 || negates(m, w.core));
  let best = null, reach = -1, top = 0;
  const path = [];
  const go = (spent, length, total, skipped) => {
    const r = Math.min(length, minLength);
    if (r > reach || (r === reach && total > top)) { best = [...path]; reach = r; top = total; }
    const from = path[path.length - 1];
    for (let j = from + 1; j < ws.length; j++) {
      const w = ws[j];
      if (bad[j] || w.source !== ws[path[0]].source) return;
      if (j === from + 1 || !w.glued) {
        const size = length + sizes[j] + (w.glued ? 0 : 1);
        if (spent + costs[j] <= m.maxCost && size <= maxLength) {
          path.push(j);
          go(spent + costs[j], size, total + keep[j], skipped);
          path.pop();
        }
      }
      if (maxLength >= ROOMY || skipped === m.maxSkip || stays[j]) return;
      total += skip[j];
      skipped++;
    }
  };
  ws.forEach((_, a) => {
    if (bad[a] || sizes[a] > maxLength) return;
    path.push(a);
    go(costs[a], sizes[a], keep[a], 0);
    path.pop();
  });
  return best;
}

function negates(m, core) {
  const low = Array.from(core, (c) => String.fromCodePoint(m.lower.get(c.codePointAt(0)) ?? c.codePointAt(0))).join("");
  return NEGATIONS.has(low) || low.endsWith("n't") || low.endsWith("n’t");
}

const DEFAULTS = { maxLength: Infinity, minLength: 0, files: [] };
/** Whether `x` is an object written as `{ ... }`, which is how settings are passed. */
const plain = (x) => x != null && typeof x === "object" && [Object.prototype, null].includes(Object.getPrototypeOf(x));

/**
 * `options` over the defaults. Settings that are not an object, a setting this version does not
 * know (a misspelt one), or a length that is not one throw, so none is ever silently ignored.
 */
function settings(options) {
  const out = { ...DEFAULTS };
  if (options == null) return out;
  if (!plain(options)) throw new TypeError("chat-title: settings must be an object");
  for (const key of Object.keys(options)) {
    if (!Object.hasOwn(DEFAULTS, key)) throw new TypeError(`chat-title: unknown setting "${key}"`);
    const n = options[key];
    if (n == null) continue;
    if (key === "files") {
      out.files = typeof n === "string" ? [n] : n;
      if (!Array.isArray(out.files) || out.files.some((f) => typeof f !== "string")) throw new TypeError("chat-title: files must be names");
      continue;
    }
    if (typeof n !== "number") throw new TypeError(`chat-title: ${key} must be a number`);
    if (!(n >= 0)) throw new RangeError(`chat-title: ${key} must be 0 or more`);
    out[key] = n;
  }
  return out;
}

/**
 * Whether a title starting with `word` gets its first letter raised: only when it has an uppercase
 * that folds back to it, and the word reads as a word, not a name or a path: no uppercase letter
 * after the first and none of `/ . _ @ : #` (iPhone, package.json, https://...).
 */
function raisedFirst(m, word) {
  const cps = Array.from(word, (c) => c.codePointAt(0));
  const up = m.upper.get(cps[0]);
  if (up === undefined || m.lower.get(up) !== cps[0]) return false;
  return !cps.slice(1).some((c) => m.lower.has(c)) && !Array.from(word).some((c) => "/._@:#".includes(c));
}

export default title;
