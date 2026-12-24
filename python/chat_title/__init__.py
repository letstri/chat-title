"""chat-title: names a chat from its first message. Pure Python, no dependencies (SPEC.md)."""
import math
import numbers
import struct
from importlib import resources

from .features import best_run, features, render, unpack_tables, words as _words

__all__ = ["title", "scores", "words"]

_model = None


def _load():
    """Reads title.bin: the header, then each tensor's int8 values times its scale."""
    global _model
    if _model is None:
        blob = resources.files(__package__).joinpath("title.bin").read_bytes()
        magic, version, d, layers, rows, max_tokens, max_image_tokens, max_cost, n = struct.unpack_from("<4s8I", blob)
        if magic != b"CTTL" or version != 3:
            raise ValueError("chat-title: not a version 3 model")
        tables, at = unpack_tables(blob, 36)
        heads, at, tensors = at, at + 8 * n, []
        for i in range(n):
            length, scale = struct.unpack_from("<If", blob, heads + 8 * i)
            q = struct.unpack_from(f"<{length}b", blob, at)
            tensors.append([v * scale for v in q])
            at += length
        it = iter(tensors)
        emb = next(it)

        def rows_of(flat, cols):
            return [flat[i:i + cols] for i in range(0, len(flat), cols)]

        scans = []
        for _ in range(layers):
            in_w, in_b, back_w, back_b, dec_f, dec_b, mix_w, mix_b = (next(it) for _ in range(8))
            scans.append((rows_of(in_w, d), in_b, rows_of(back_w, d), back_b,
                          [1 / (1 + math.exp(-v)) for v in dec_f], [1 / (1 + math.exp(-v)) for v in dec_b],
                          rows_of(mix_w, 3 * d), mix_b))
        _model = (d, rows_of(emb, d), scans, next(it), next(it)[0], tables)
    return _model


def _dot(w, x):
    return sum(a * b for a, b in zip(w, x))


def _images(images):
    """`images` as a list of texts: None is none, and a lone string is one image."""
    if images is None: return []
    if isinstance(images, str): return [images]
    return list(images)


def words(text, images=()):
    """The words the model reads: (core, lead, trail, starts a line, glued to the one before,
    source), where source is 0 for the message and k for its k-th image."""
    return _words(text, _images(images), _load()[5])


def scores(text, images=()):
    """How likely the title keeps each of words(text, images), as a logit."""
    d, emb, scans, out_w, out_b, tables = _load()
    x = [[math.tanh(sum(col)) for col in zip(*(emb[r] for r in row))] for row in features(words(text, images), tables)]
    n = len(x)
    for in_w, in_b, back_w, back_b, a_f, a_b, mix_w, mix_b in scans:
        u_f = [[math.tanh(_dot(w, xt) + b) for w, b in zip(in_w, in_b)] for xt in x]
        u_b = [[math.tanh(_dot(w, xt) + b) for w, b in zip(back_w, back_b)] for xt in x]
        f, b = [None] * n, [None] * n
        h = [0.0] * d
        for t in range(n):
            h = [a * hv + (1 - a) * uv for a, hv, uv in zip(a_f, h, u_f[t])]
            f[t] = h
        h = [0.0] * d
        for t in range(n - 1, -1, -1):
            h = [a * hv + (1 - a) * uv for a, hv, uv in zip(a_b, h, u_b[t])]
            b[t] = h
        x = [[xv + math.tanh(_dot(w, x[t] + f[t] + b[t]) + mb) for xv, w, mb in zip(x[t], mix_w, mix_b)] for t in range(n)]
    return [_dot(out_w, xt) + out_b for xt in x]


def title(text, images=(), *, max_length=None, min_length=None):
    """A title for a chat from its first message and the text read off its images (by OCR, one
    string an image), or "" when there are no words.

    max_length is the most characters (Unicode code points) the title may have, spaces included;
    None is no limit. The title is then the best one that fits, never a cut word, or "" when no
    word of the chat is that short.

    min_length is the fewest characters the title should have. When no title is that long (a short
    message, or a lower max_length), it is the longest one there is.

    A negative number or NaN raises ValueError, and anything but a number TypeError."""
    for name, n in (("max_length", max_length), ("min_length", min_length)):
        if n is None: continue
        if isinstance(n, bool) or not isinstance(n, numbers.Real):
            raise TypeError(f"chat-title: {name} must be a number")
        if not n >= 0:
            raise ValueError(f"chat-title: {name} must be 0 or more")
    tables = _load()[5]
    ws = words(text, images)
    if not ws:
        return ""
    run = best_run(scores(text, images), ws, tables, max_length, min_length)
    return render(ws, *run, tables) if run else ""
