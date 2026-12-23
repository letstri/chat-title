"""Words and sparse features for the title model (SPEC.md). title.blood and js/index.js mirror
this file exactly; train/ imports it."""

STRIP = set('.,:;!?()[]{}"\'«»“”‘’*`<>')
MAX_TOKENS = 96

WORD, PRE, SUF = 4096, 1024, 1024
SHAPE, LENB, POSB, PUNCT, LINE, SENT = 32, 7, 10, 9, 2, 4
OFF_PRE = WORD
OFF_SUF = OFF_PRE + PRE
OFF_SHAPE = OFF_SUF + SUF
OFF_LEN = OFF_SHAPE + SHAPE
OFF_POS = OFF_LEN + LENB
OFF_LEAD = OFF_POS + POSB
OFF_TRAIL = OFF_LEAD + PUNCT
OFF_LINE = OFF_TRAIL + PUNCT
OFF_SENT = OFF_LINE + LINE
ROWS = OFF_SENT + SENT
FEATURES = 10


def tokens(text):
    """Whitespace chunks with leading and trailing punctuation cut off: (core, lead, trail, newline_before)."""
    out, nl = [], True
    i, n = 0, len(text)
    while i < n and len(out) < MAX_TOKENS:
        if text[i] in ' \t\r\n':
            if text[i] == '\n': nl = True
            i += 1
            continue
        j = i
        while j < n and text[j] not in ' \t\r\n': j += 1
        chunk = text[i:j]
        a, b = 0, len(chunk)
        while a < b and chunk[a] in STRIP: a += 1
        while b > a and chunk[b - 1] in STRIP: b -= 1
        if a < b:
            out.append((chunk[a:b], chunk[:a], chunk[b:], nl))
            nl = False
        i = j
    return out


def lower(c):
    if 65 <= c <= 90: return c + 32
    if 0x410 <= c <= 0x42F: return c + 32
    if 0x400 <= c <= 0x40F: return c + 80
    if c == 0x490: return 0x491
    return c


def is_upper(c):
    return 65 <= c <= 90 or 0x400 <= c <= 0x42F or c == 0x490


def fnv(cps, seed):
    h = (2166136261 ^ seed) & 0xFFFFFFFF
    for c in cps:
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return h


def bucket(x, edges):
    """Index of the first edge `x` is below, else the last index."""
    for i, e in enumerate(edges):
        if x < e: return i
    return len(edges)


def punct(s, last):
    if not s: return 0
    c = s[-1] if last else s[0]
    return {',': 1, '.': 2, ':': 3, ';': 4, '?': 5, '!': 6, ')': 7}.get(c, 8)


def features(text):
    """One row of FEATURES table indices per token."""
    rows, sent = [], 0
    for pos, (core, lead, trail, nl) in enumerate(tokens(text)):
        cps = [ord(c) for c in core]
        low = [lower(c) for c in cps]
        shape = 0
        if is_upper(cps[0]): shape |= 1
        if len(cps) > 1 and all(not (97 <= c <= 122 or 0x430 <= c <= 0x45F) for c in cps) and any(is_upper(c) for c in cps): shape |= 2
        if any(48 <= c <= 57 for c in cps): shape |= 4
        if any(c > 127 for c in cps): shape |= 8
        if any(c in (47, 46, 95, 45, 35, 64) for c in cps): shape |= 16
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
        ])
        if trail and trail[-1] in '.?!:': sent += 1
    return rows


def render(text, keep):
    """The title from the kept tokens: their cores joined by spaces, the first letter raised."""
    words = [t[0] for t, k in zip(tokens(text), keep) if k]
    s = ' '.join(words)
    return s[:1] if not s else chr(upper(ord(s[0]))) + s[1:]


def upper(c):
    if 97 <= c <= 122: return c - 32
    if 0x430 <= c <= 0x44F: return c - 32
    if 0x450 <= c <= 0x45F: return c - 80
    if c == 0x491: return 0x490
    return c
