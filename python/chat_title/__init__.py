"""chat-title: names a chat from its first message. Pure Python, no dependencies (SPEC.md)."""
import math
import struct
from importlib import resources

from .features import best_run, features, render, tokens, unpack_tables

__all__ = ["title", "scores", "words"]

_model = None


def _load():
    """Reads title.bin: the header, then each tensor's int8 values times its scale."""
    global _model
    if _model is None:
        blob = resources.files(__package__).joinpath("title.bin").read_bytes()
        magic, version, d, layers, rows, max_tokens, max_cost, n = struct.unpack_from("<4s7I", blob)
        if magic != b"CTTL" or version != 2:
            raise ValueError("chat-title: not a version 2 model")
        tables, at = unpack_tables(blob, 32)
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


def words(text):
    """The words the model reads: (core, lead, trail, starts a line, glued to the one before)."""
    return tokens(text, _load()[5])


def scores(text):
    """How likely the title keeps each word of words(text), as a logit."""
    d, emb, scans, out_w, out_b, tables = _load()
    x = [[math.tanh(sum(col)) for col in zip(*(emb[r] for r in row))] for row in features(text, tables)]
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


def title(text):
    """A title for a chat from its first message, or "" for a message with no words."""
    tables = _load()[5]
    ws = tokens(text, tables)
    if not ws:
        return ""
    return render(ws, *best_run(scores(text), ws, tables), tables)
