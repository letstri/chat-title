"""Words and sparse features for the title model (SPEC.md). title.blood and js/index.js mirror
this file exactly; train/ imports it.

The Unicode tables (case pairs, punctuation, scripts written without spaces) live in the model
file, so every runtime cuts and folds text the same way whatever Unicode version it has."""
import bisect
import struct

MAX_TOKENS = 96
# Words read from the text of a message's images (what OCR reads off them), after its own.
MAX_IMAGE_TOKENS = 64
# A title is the best run of words costing at most MAX_COST: a word written with spaces costs 2,
# a character of a script written without them (a Han character, a kana) costs 1.
MAX_COST = 16

STRIP = set(ord(c) for c in '.,:;!?()[]{}"\'«»“”‘’*`<>')
BLANKS = {9, 10, 13, 32, 0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000} | set(range(0x2000, 0x200B))
# Control and format characters (zero-width spaces, bidi controls, a byte-order mark) cut words
# too, so none of them can end up in a title.
BLANKS |= set(range(0, 32)) | {0x7F, 0xFEFF} | set(range(0x200B, 0x2010)) | set(range(0x202A, 0x202F)) | set(range(0x2060, 0x2065)) | set(range(0x2066, 0x206A))
# Marks that end a clause, by class: 1 `,` 2 `.` 3 `:` 4 `;` 5 `?` 6 `!` 7 `)`, in any script.
MARKS = {',': 1, '，': 1, '、': 1, '،': 1, '.': 2, '。': 2, '।': 2, '۔': 2, '｡': 2, ':': 3, '：': 3,
         ';': 4, '；': 4, '؛': 4, '?': 5, '？': 5, '؟': 5, '!': 6, '！': 6, ')': 7, '）': 7}
MARKS = {ord(k): v for k, v in MARKS.items()}

WORD, PRE, SUF = 4096, 1024, 1024
OFF_PRE = WORD
OFF_SUF = OFF_PRE + PRE
OFF_SHAPE = OFF_SUF + SUF
OFF_LEN = OFF_SHAPE + 64
OFF_POS = OFF_LEN + 7
OFF_LEAD = OFF_POS + 10
OFF_TRAIL = OFF_LEAD + 9
OFF_LINE = OFF_TRAIL + 9
OFF_SENT = OFF_LINE + 2
OFF_GLUE = OFF_SENT + 4
OFF_SOURCE = OFF_GLUE + 2
OFF_SAYS = OFF_SOURCE + 2
ROWS = OFF_SAYS + 7
FEATURES = 13


class Tables:
    """lower and upper: simple one-to-one case maps; punct: non-ASCII punctuation; solo: scripts
    written without spaces, each character its own word. Both sets are sorted inclusive ranges."""
    def __init__(self, lower, upper, punct, solo):
        self.lower, self.upper, self.punct, self.solo = lower, upper, punct, solo
        self._p, self._s = [a for a, _ in punct], [a for a, _ in solo]

    def stripped(self, c):
        return c in STRIP or (c > 127 and within(self.punct, self._p, c))

    def is_solo(self, c):
        return within(self.solo, self._s, c)


def within(rs, starts, c):
    i = bisect.bisect_right(starts, c) - 1
    return i >= 0 and c <= rs[i][1]


def build_tables():
    """The tables from this Python's Unicode database, as the exporter writes them."""
    import unicodedata
    lower, upper, punct = {}, {}, set()
    for c in range(0x110000):
        ch = chr(c)
        if 0xD800 <= c <= 0xDFFF: continue
        lo, up = ch.lower(), ch.upper()
        if len(lo) == 1 and lo != ch: lower[c] = ord(lo)
        if len(up) == 1 and up != ch: upper[c] = ord(up)
        if c > 127 and unicodedata.category(ch).startswith('P'): punct.add(c)
    solo = set()
    for a, b in [(0x3040, 0x30FF), (0x31F0, 0x31FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0xFF66, 0xFF9F), (0x20000, 0x3FFFF)]:
        solo |= set(range(a, b + 1))
    solo -= punct
    return Tables(lower, upper, ranges(punct), ranges(solo))


def ranges(s):
    out, c = [], sorted(s)
    for x in c:
        if out and out[-1][1] == x - 1: out[-1][1] = x
        else: out.append([x, x])
    return out


def pack_tables(t):
    """The tables' part of title.bin: counts, then pairs and inclusive ranges."""
    lo, up, pu, so = sorted(t.lower.items()), sorted(t.upper.items()), t.punct, t.solo
    out = struct.pack('<4I', len(lo), len(up), len(pu), len(so))
    for xs in (lo, up, pu, so):
        out += b''.join(struct.pack('<2I', a, b) for a, b in xs)
    return out


def unpack_tables(blob, at):
    n = struct.unpack_from('<4I', blob, at); at += 16
    parts = []
    for k in n:
        parts.append([struct.unpack_from('<2I', blob, at + 8 * i) for i in range(k)]); at += 8 * k
    return Tables(dict(parts[0]), dict(parts[1]), [list(r) for r in parts[2]], [list(r) for r in parts[3]]), at


def words(text, images, t):
    """The words the model reads: (core, lead, trail, line, glued, source). The message's first
    MAX_TOKENS come first (source 0), then those of each image's text in turn (source 1, 2, ...)
    up to MAX_IMAGE_TOKENS in all."""
    out = [w + (0,) for w in tokens(text, t, MAX_TOKENS)]
    room = MAX_IMAGE_TOKENS
    for k, image in enumerate(images or []):
        ws = tokens(image, t, room)
        out += [w + (k + 1,) for w in ws]
        room -= len(ws)
    return out


def tokens(text, t, limit=MAX_TOKENS):
    """Words of one text: (core, lead, trail, line, glued). A chunk between blanks loses the
    punctuation on its ends; a character of a solo script is a word of its own; a word is glued
    when no blank comes before it."""
    out, line = [], True
    cs = [ord(c) for c in text]
    i, n = 0, len(cs)
    while i < n and len(out) < limit:
        if cs[i] in BLANKS:
            if cs[i] == 10: line = True
            i += 1
            continue
        j = i
        while j < n and cs[j] not in BLANKS: j += 1
        a, z = i, j
        while a < z and t.stripped(cs[a]): a += 1
        while z > a and t.stripped(cs[z - 1]): z -= 1
        if a < z:
            first = len(out)
            k = a
            while k < z and len(out) < limit:
                if t.is_solo(cs[k]):
                    e = k + 1
                else:
                    e = k
                    while e < z and not t.is_solo(cs[e]): e += 1
                pa, pz = k, e
                while pa < pz and t.stripped(cs[pa]): pa += 1
                while pz > pa and t.stripped(cs[pz - 1]): pz -= 1
                if pa == pz:
                    # Only punctuation between solo characters: it trails the word before.
                    w = out[-1]; out[-1] = (w[0], w[1], w[2] + text_of(cs, k, e), w[3], w[4])
                else:
                    out.append((text_of(cs, pa, pz), text_of(cs, k, pa), text_of(cs, pz, e), line and len(out) == first, len(out) > first))
                k = e
            out[first] = (out[first][0], text_of(cs, i, a) + out[first][1]) + out[first][2:]
            out[-1] = (out[-1][0], out[-1][1], out[-1][2] + text_of(cs, z, j)) + out[-1][3:]
            line = False
        i = j
    return out


def text_of(cs, a, b):
    return ''.join(map(chr, cs[a:b]))


def fnv(cps, seed):
    h = (2166136261 ^ seed) & 0xFFFFFFFF
    for c in cps:
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return h


def bucket(x, edges):
    """Index of the first edge `x` is below, else the count of edges."""
    for i, e in enumerate(edges):
        if x < e: return i
    return len(edges)


def punct(s, last):
    if not s: return 0
    return MARKS.get(ord(s[-1] if last else s[0]), 8)


def marker(core):
    """Whether a word only stands for an attachment: `Image` or `#3` in "[Image #3]"."""
    return core == 'Image' or (core[0] == '#' and len(core) > 1 and all('0' <= c <= '9' for c in core[1:]))


def features(ws, t):
    """FEATURES rows of the table for each of words(); position and sentences count afresh in
    each source. Every word also knows how much the message says: its words that are not
    attachment markers."""
    says = OFF_SAYS + bucket(sum(1 for w in ws if w[5] == 0 and not marker(w[0])), [1, 2, 3, 4, 6, 9])
    rows, sent, pos, source = [], 0, 0, 0
    for core, lead, trail, nl, glued, src in ws:
        if src != source: sent, pos, source = 0, 0, src
        cps = [ord(c) for c in core]
        low = [t.lower.get(c, c) for c in cps]
        shape = 0
        if cps[0] in t.lower: shape |= 1
        if len(cps) > 1 and not any(c in t.upper for c in cps) and any(c in t.lower for c in cps): shape |= 2
        if any(48 <= c <= 57 for c in cps): shape |= 4
        if any(c > 127 for c in cps): shape |= 8
        if any(c in (47, 46, 95, 45, 35, 64) for c in cps): shape |= 16
        if t.is_solo(cps[0]): shape |= 32
        rows.append([
            fnv(low, 0) % WORD,
            OFF_PRE + fnv(low[:3], 1) % PRE,
            OFF_SUF + fnv(low[-3:], 2) % SUF,
            OFF_SHAPE + shape,
            OFF_LEN + bucket(len(cps), [2, 3, 4, 6, 9, 13]),
            OFF_POS + bucket(pos, [1, 2, 3, 4, 6, 9, 13, 21, 36]),
            OFF_LEAD + punct(lead, False),
            OFF_TRAIL + punct(trail, True),
            OFF_LINE + (1 if nl else 0),
            OFF_SENT + min(sent, 3),
            OFF_GLUE + (1 if glued else 0),
            OFF_SOURCE + (1 if src else 0),
            says,
        ])
        if trail and MARKS.get(ord(trail[-1]), 0) in (2, 3, 5, 6): sent += 1
        pos += 1
    return rows


def cost(word, t):
    return 1 if t.is_solo(ord(word[0][0])) else 2


def runs(scores, words, t, max_length=None, min_length=None):
    """Every run of words a title may be, as (start, end, sum of scores), in scan order: words of
    one source costing at most MAX_COST and, with max_length, whose title has at most that many
    characters (the spaces between its words too). With min_length, only those with at least that
    many, or only the longest ones when none has."""
    out = []
    for a in range(len(scores)):
        total, spent, length = 0.0, 0, 0
        for b in range(a, len(scores)):
            spent += cost(words[b], t)
            length += len(words[b][0]) + (1 if b > a and not words[b][4] else 0)
            if spent > MAX_COST or words[b][5] != words[a][5]: break
            if max_length is not None and length > max_length: break
            total += scores[b]
            out.append((a, b + 1, total, length))
    floor = min(min_length or 0, max((r[3] for r in out), default=0))
    return [r[:3] for r in out if r[3] >= floor]


def best_run(scores, words, t, max_length=None, min_length=None):
    """(start, end) of the run of runs() whose scores add up highest: the first one to begin with,
    replaced only by a strictly higher sum. None when there is no run, which only happens when
    not even one word is as short as max_length."""
    best, top = None, 0.0
    for a, b, total in runs(scores, words, t, max_length, min_length):
        if best is None or total > top: top, best = total, (a, b)
    return best


def render(words, a, b, t):
    """The words joined as the message wrote them (a space unless glued), the first letter raised
    unless that would change what the first word means (raised_first)."""
    s = ''.join((w[0] if k == a or w[4] else ' ' + w[0]) for k, w in enumerate(words[a:b], a))
    if not s or not raised_first(words[a][0], t): return s
    return chr(t.upper[ord(s[0])]) + s[1:]


def raised_first(word, t):
    """Whether a title starting with `word` gets its first letter raised: only when it has an
    uppercase that folds back to it, and the word reads as a word, not a name or a path: no
    uppercase letter after the first and none of `/ . _ @ : #` (iPhone, package.json, https://...)."""
    c = ord(word[0])
    if c not in t.upper or t.lower.get(t.upper[c]) != c: return False
    return not any(ord(x) in t.lower for x in word[1:]) and not any(x in '/._@:#' for x in word)
