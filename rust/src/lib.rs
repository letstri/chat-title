//! Names a chat from its first message, in any language: a tiny model that picks the words of the
//! title out of the message. Mirrors SPEC.md; the model file (`title.bin`) is compiled in.
//!
//! ```
//! assert_eq!(chat_title::title("fix the build"), "Fix the build");
//! assert_eq!(chat_title::title("  ...  "), "");
//! // The text read off a screenshot (by OCR) can name a chat whose message says little.
//! let name = chat_title::title_with_images("[Image #1]", &["Billing\nPayment failed\nYour card was declined."]);
//! assert!(!name.is_empty());
//! ```

use std::collections::HashMap;
use std::sync::OnceLock;

const BIN: &[u8] = include_bytes!("../title.bin");
const STRIP: &str = ".,:;!?()[]{}\"'«»“”‘’*`<>";
const OFF_PRE: u32 = 4096;
const OFF_SUF: u32 = 5120;
const OFF_SHAPE: u32 = 6144;
const OFF_LEN: u32 = 6208;
const OFF_POS: u32 = 6215;
const OFF_LEAD: u32 = 6225;
const OFF_TRAIL: u32 = 6234;
const OFF_LINE: u32 = 6243;
const OFF_SENT: u32 = 6245;
const OFF_GLUE: u32 = 6249;
const OFF_SOURCE: u32 = 6251;
const OFF_SAYS: u32 = 6253;

/// One word: its text without the punctuation around it, the marks before and after it, whether
/// it starts a line, whether it follows the word before with no blank, and where it comes from (0
/// the message, k its k-th image).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    pub core: String,
    pub lead: String,
    pub trail: String,
    pub line: bool,
    pub glued: bool,
    pub source: usize,
}

struct Scan {
    in_w: Vec<f32>,
    in_b: Vec<f32>,
    back_w: Vec<f32>,
    back_b: Vec<f32>,
    a_f: Vec<f32>,
    a_b: Vec<f32>,
    mix_w: Vec<f32>,
    mix_b: Vec<f32>,
}

struct Model {
    d: usize,
    max_tokens: usize,
    max_image_tokens: usize,
    max_cost: u32,
    lower: HashMap<u32, u32>,
    upper: HashMap<u32, u32>,
    punct: Vec<(u32, u32)>,
    solo: Vec<(u32, u32)>,
    emb: Vec<f32>,
    scans: Vec<Scan>,
    out_w: Vec<f32>,
    out_b: f32,
}

fn u32_at(at: usize) -> u32 {
    u32::from_le_bytes(BIN[at..at + 4].try_into().unwrap())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Reads title.bin: the header, the Unicode tables, then each tensor's int8 values times its scale.
fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        assert!(&BIN[0..4] == b"CTTL" && u32_at(4) == 3, "chat-title: not a version 3 model");
        let (d, layers, max_tokens, max_image_tokens, max_cost, n) = (u32_at(8) as usize, u32_at(12) as usize, u32_at(20) as usize, u32_at(24) as usize, u32_at(28), u32_at(32) as usize);
        let counts = [u32_at(36), u32_at(40), u32_at(44), u32_at(48)].map(|c| c as usize);
        let mut at = 52;
        let mut pairs = |k: usize| {
            let v: Vec<(u32, u32)> = (0..k).map(|i| (u32_at(at + 8 * i), u32_at(at + 8 * i + 4))).collect();
            at += 8 * k;
            v
        };
        let lower = pairs(counts[0]).into_iter().collect();
        let upper = pairs(counts[1]).into_iter().collect();
        let punct = pairs(counts[2]);
        let solo = pairs(counts[3]);
        let heads = at;
        let mut data = heads + 8 * n;
        let mut tensors = Vec::with_capacity(n);
        for i in 0..n {
            let len = u32_at(heads + 8 * i) as usize;
            let scale = f32::from_le_bytes(BIN[heads + 8 * i + 4..heads + 8 * i + 8].try_into().unwrap());
            tensors.push(BIN[data..data + len].iter().map(|&b| (b as i8) as f32 * scale).collect::<Vec<f32>>());
            data += len;
        }
        let mut it = tensors.into_iter();
        let emb = it.next().unwrap();
        let scans = (0..layers)
            .map(|_| {
                let mut t = || it.next().unwrap();
                let (in_w, in_b, back_w, back_b, dec_f, dec_b, mix_w, mix_b) = (t(), t(), t(), t(), t(), t(), t(), t());
                Scan { in_w, in_b, back_w, back_b, a_f: dec_f.iter().map(|&x| sigmoid(x)).collect(), a_b: dec_b.iter().map(|&x| sigmoid(x)).collect(), mix_w, mix_b }
            })
            .collect();
        let out_w = it.next().unwrap();
        let out_b = it.next().unwrap()[0];
        Model { d, max_tokens, max_image_tokens, max_cost, lower, upper, punct, solo, emb, scans, out_w, out_b }
    })
}

fn within(rs: &[(u32, u32)], c: u32) -> bool {
    let i = rs.partition_point(|r| r.0 <= c);
    i > 0 && c <= rs[i - 1].1
}

/// Whitespace, and the control and format characters (zero-width spaces, bidi controls, a
/// byte-order mark) that must not end up in a title.
fn blank(c: u32) -> bool {
    matches!(c, 0..=32 | 0x7F | 0x85 | 0xA0 | 0x1680 | 0x2000..=0x200F | 0x2028..=0x202E | 0x202F | 0x205F | 0x2060..=0x2064 | 0x2066..=0x2069 | 0x3000 | 0xFEFF)
}

impl Model {
    fn stripped(&self, c: u32) -> bool {
        if c < 128 { STRIP.contains(char::from_u32(c).unwrap()) } else { STRIP.chars().any(|s| s as u32 == c) || within(&self.punct, c) }
    }

    fn solo(&self, c: u32) -> bool {
        within(&self.solo, c)
    }
}

fn text(cs: &[char]) -> String {
    cs.iter().collect()
}

/// The words the model reads: the message's first 96 (source 0), then up to 64 from the text of
/// its images in turn (source 1, 2, ...), without the punctuation around them; a Han or kana
/// character is a word of its own.
pub fn words(message: &str, images: &[&str]) -> Vec<Word> {
    let m = model();
    let mut out = tokens(m, message, m.max_tokens, 0);
    let mut room = m.max_image_tokens;
    for (k, image) in images.iter().enumerate() {
        let ws = tokens(m, image, room, k + 1);
        room -= ws.len();
        out.extend(ws);
    }
    out
}

fn tokens(m: &Model, message: &str, limit: usize, source: usize) -> Vec<Word> {
    let cs: Vec<char> = message.chars().collect();
    let code = |i: usize| cs[i] as u32;
    let (mut out, mut line, mut i): (Vec<Word>, bool, usize) = (Vec::new(), true, 0);
    while i < cs.len() && out.len() < limit {
        if blank(code(i)) {
            if code(i) == 10 { line = true; }
            i += 1;
            continue;
        }
        let mut j = i;
        while j < cs.len() && !blank(code(j)) { j += 1; }
        let (mut a, mut z) = (i, j);
        while a < z && m.stripped(code(a)) { a += 1; }
        while z > a && m.stripped(code(z - 1)) { z -= 1; }
        if a < z {
            let first = out.len();
            let mut k = a;
            while k < z && out.len() < limit {
                let mut e = k + 1;
                if !m.solo(code(k)) { while e < z && !m.solo(code(e)) { e += 1; } }
                let (mut pa, mut pz) = (k, e);
                while pa < pz && m.stripped(code(pa)) { pa += 1; }
                while pz > pa && m.stripped(code(pz - 1)) { pz -= 1; }
                if pa == pz {
                    // Only punctuation between solo characters: it trails the word before.
                    out.last_mut().unwrap().trail.push_str(&text(&cs[k..e]));
                } else {
                    let glued = out.len() > first;
                    out.push(Word { core: text(&cs[pa..pz]), lead: text(&cs[k..pa]), trail: text(&cs[pz..e]), line: line && !glued, glued, source });
                }
                k = e;
            }
            out[first].lead.insert_str(0, &text(&cs[i..a]));
            out.last_mut().unwrap().trail.push_str(&text(&cs[z..j]));
            line = false;
        }
        i = j;
    }
    out
}

fn fnv(cps: &[u32], seed: u32) -> u32 {
    cps.iter().fold(2166136261 ^ seed, |h, &c| (h ^ c).wrapping_mul(16777619))
}

fn bucket(x: usize, edges: &[usize]) -> u32 {
    edges.iter().position(|&e| x < e).unwrap_or(edges.len()) as u32
}

fn mark(c: char) -> u32 {
    match c {
        ',' | '，' | '、' | '،' => 1,
        '.' | '。' | '।' | '۔' | '｡' => 2,
        ':' | '：' => 3,
        ';' | '；' | '؛' => 4,
        '?' | '？' | '؟' => 5,
        '!' | '！' => 6,
        ')' | '）' => 7,
        _ => 8,
    }
}

fn punct(s: &str, last: bool) -> u32 {
    let c = if last { s.chars().last() } else { s.chars().next() };
    c.map_or(0, mark)
}

/// Whether a word only stands for an attachment: `Image` or `#3` in "[Image #3]".
fn marker(core: &str) -> bool {
    core == "Image" || (core.len() > 1 && core.starts_with('#') && core[1..].bytes().all(|b| b.is_ascii_digit()))
}

/// Each word's thirteen rows of the feature table; position and sentences count afresh in each
/// source. Every word also knows how much the message says: its words that are not attachment
/// markers.
fn features(m: &Model, ws: &[Word]) -> Vec<[u32; 13]> {
    let says = OFF_SAYS + bucket(ws.iter().filter(|w| w.source == 0 && !marker(&w.core)).count(), &[1, 2, 3, 4, 6, 9]);
    let (mut sent, mut pos, mut source) = (0, 0, 0);
    ws.iter()
        .map(|w| {
            if w.source != source { (sent, pos, source) = (0, 0, w.source); }
            let cps: Vec<u32> = w.core.chars().map(|c| c as u32).collect();
            let low: Vec<u32> = cps.iter().map(|c| *m.lower.get(c).unwrap_or(c)).collect();
            let n = cps.len();
            let mut shape = 0;
            if m.lower.contains_key(&cps[0]) { shape |= 1; }
            if n > 1 && !cps.iter().any(|c| m.upper.contains_key(c)) && cps.iter().any(|c| m.lower.contains_key(c)) { shape |= 2; }
            if cps.iter().any(|&c| (48..=57).contains(&c)) { shape |= 4; }
            if cps.iter().any(|&c| c > 127) { shape |= 8; }
            if cps.iter().any(|c| [47, 46, 95, 45, 35, 64].contains(c)) { shape |= 16; }
            if m.solo(cps[0]) { shape |= 32; }
            let row = [
                fnv(&low, 0) % 4096,
                OFF_PRE + fnv(&low[..n.min(3)], 1) % 1024,
                OFF_SUF + fnv(&low[n.saturating_sub(3)..], 2) % 1024,
                OFF_SHAPE + shape,
                OFF_LEN + bucket(n, &[2, 3, 4, 6, 9, 13]),
                OFF_POS + bucket(pos, &[1, 2, 3, 4, 6, 9, 13, 21, 36]),
                OFF_LEAD + punct(&w.lead, false),
                OFF_TRAIL + punct(&w.trail, true),
                OFF_LINE + w.line as u32,
                OFF_SENT + sent.min(3),
                OFF_GLUE + w.glued as u32,
                OFF_SOURCE + (w.source > 0) as u32,
                says,
            ];
            if matches!(w.trail.chars().last().map(mark), Some(2 | 3 | 5 | 6)) { sent += 1; }
            pos += 1;
            row
        })
        .collect()
}

fn run(m: &Model, ws: &[Word]) -> Vec<f32> {
    let (d, n) = (m.d, ws.len());
    let mut x = vec![0f32; n * d];
    for (t, row) in features(m, ws).iter().enumerate() {
        for k in 0..d {
            x[t * d + k] = row.iter().map(|&r| m.emb[r as usize * d + k]).sum::<f32>().tanh();
        }
    }
    let dot = |w: &[f32], v: &[f32]| w.iter().zip(v).map(|(a, b)| a * b).sum::<f32>();
    for s in &m.scans {
        let (mut f, mut b) = (vec![0f32; n * d], vec![0f32; n * d]);
        for k in 0..d {
            let mut h = 0.0;
            for t in 0..n {
                h = s.a_f[k] * h + (1.0 - s.a_f[k]) * (dot(&s.in_w[k * d..k * d + d], &x[t * d..t * d + d]) + s.in_b[k]).tanh();
                f[t * d + k] = h;
            }
            h = 0.0;
            for t in (0..n).rev() {
                h = s.a_b[k] * h + (1.0 - s.a_b[k]) * (dot(&s.back_w[k * d..k * d + d], &x[t * d..t * d + d]) + s.back_b[k]).tanh();
                b[t * d + k] = h;
            }
        }
        let mut next = vec![0f32; n * d];
        let mut cat = vec![0f32; 3 * d];
        for t in 0..n {
            cat[..d].copy_from_slice(&x[t * d..t * d + d]);
            cat[d..2 * d].copy_from_slice(&f[t * d..t * d + d]);
            cat[2 * d..].copy_from_slice(&b[t * d..t * d + d]);
            for o in 0..d {
                next[t * d + o] = x[t * d + o] + (dot(&s.mix_w[o * 3 * d..(o + 1) * 3 * d], &cat) + s.mix_b[o]).tanh();
            }
        }
        x = next;
    }
    (0..n).map(|t| dot(&m.out_w, &x[t * d..t * d + d]) + m.out_b).collect()
}

/// How likely the title keeps each of [`words`], as a logit.
pub fn scores(message: &str, images: &[&str]) -> Vec<f32> {
    run(model(), &words(message, images))
}

/// A title for a chat from its first message, or `""` for a message with no words.
pub fn title(message: &str) -> String {
    title_with_images(message, &[])
}

/// A title for a chat from its first message and the text read off its images (by OCR, one
/// string an image), or `""` when there are no words.
pub fn title_with_images(message: &str, images: &[&str]) -> String {
    title_with_options(message, images, &Options::default())
}

/// Settings for a title; the default is what [`title`] and [`title_with_images`] use. Build one
/// from [`Options::new`], so that settings added later do not break your code.
///
/// ```
/// let options = chat_title::Options::new().max_length(10);
/// assert!(chat_title::title_with_options("fix the build on CI", &[], &options).chars().count() <= 10);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Options {
    /// The most characters (Unicode code points) the title may have, spaces included; `None` is
    /// no limit. The title is the best one that fits, never a cut word, or `""` when no word of
    /// the chat is that short.
    pub max_length: Option<usize>,
    /// The fewest characters the title should have; `None` is no minimum. When no title is that
    /// long (a short message, or a lower `max_length`), it is the longest one there is.
    pub min_length: Option<usize>,
}

impl Options {
    /// The default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets [`Options::max_length`].
    pub fn max_length(mut self, characters: usize) -> Self {
        self.max_length = Some(characters);
        self
    }

    /// Sets [`Options::min_length`].
    pub fn min_length(mut self, characters: usize) -> Self {
        self.min_length = Some(characters);
        self
    }
}

/// [`title_with_images`] with [`Options`].
pub fn title_with_options(message: &str, images: &[&str], options: &Options) -> String {
    let m = model();
    let ws = words(message, images);
    if ws.is_empty() { return String::new(); }
    let s = run(m, &ws);
    let max_length = options.max_length.unwrap_or(usize::MAX);
    let sizes: Vec<usize> = ws.iter().map(|w| w.core.chars().count()).collect();
    // The run of words costing at most max_cost (2 a spaced word, 1 a solo character) and no
    // longer than max_length that scores highest, among those of at least min_length (or, when none
    // is, among the longest).
    let mut runs = Vec::new();
    for a in 0..s.len() {
        let (mut sum, mut spent, mut length) = (0f32, 0, 0usize);
        for b in a..s.len() {
            spent += if m.solo(ws[b].core.chars().next().unwrap() as u32) { 1 } else { 2 };
            length = length.saturating_add(sizes[b] + (b > a && !ws[b].glued) as usize);
            if spent > m.max_cost || length > max_length || ws[b].source != ws[a].source { break; }
            sum += s[b];
            runs.push((a, b + 1, sum, length));
        }
    }
    let Some(longest) = runs.iter().map(|r| r.3).max() else { return String::new() };
    let floor = options.min_length.unwrap_or(0).min(longest);
    let best = runs.into_iter().filter(|r| r.3 >= floor).reduce(|top, r| if r.2 > top.2 { r } else { top }).unwrap();
    let mut out = String::new();
    for (k, w) in ws[best.0..best.1].iter().enumerate() {
        if k > 0 && !w.glued { out.push(' '); }
        out.push_str(&w.core);
    }
    if !raised_first(m, &ws[best.0].core) { return out; }
    let first = out.chars().next().unwrap();
    let up = char::from_u32(m.upper[&(first as u32)]).unwrap();
    format!("{up}{}", &out[first.len_utf8()..])
}

/// Whether a title starting with `word` gets its first letter raised: only when it has an
/// uppercase that folds back to it, and the word reads as a word, not a name or a path: no
/// uppercase letter after the first and none of `/ . _ @ : #` (iPhone, package.json, https://...).
fn raised_first(m: &Model, word: &str) -> bool {
    let c = word.chars().next().unwrap() as u32;
    match m.upper.get(&c) {
        Some(up) if m.lower.get(up) == Some(&c) => {}
        _ => return false,
    }
    !word.chars().skip(1).any(|x| m.lower.contains_key(&(x as u32))) && !word.chars().any(|x| "/._@:#".contains(x))
}
