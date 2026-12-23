# Model format and inference

This is everything a runtime needs to give the same titles as the shipped ones. The reference is `python/chat_title/` (its `features.py` is also what training uses). `model/fixtures.json` lists messages with their expected titles and per-word scores: a port is right when it matches them, scores within 0.002.

## `model/title.bin`

Little-endian.

| Bytes | Field |
|---|---|
| 4 | magic `CTTL` |
| u32 | format version, `1` |
| u32 | `D`, vector width (32) |
| u32 | `LAYERS`, scan layers (2) |
| u32 | `ROWS`, rows of the feature table (6217) |
| u32 | `MAX_TOKENS`, words read (96) |
| u32 | `MAX_WORDS`, most words in a title (6) |
| u32 | `N`, tensors |
| N × (u32, f32) | each tensor's length and scale |
| … | each tensor's values as int8, in order; a value is `int8 × scale` |

Tensors, in order (matrices row-major, `[out][in]`):

1. `emb` `[ROWS][D]`
2. for each layer: `in_w [D][D]`, `in_b [D]`, `back_w [D][D]`, `back_b [D]`, `dec_f [D]`, `dec_b [D]`, `mix_w [D][3D]`, `mix_b [D]`
3. `out_w [D]`, `out_b [1]`

## Words

Characters are Unicode code points. Blanks are space, tab, CR and LF. Each run of non-blank characters is a chunk. Cut off its leading and trailing characters that are in `. , : ; ! ? ( ) [ ] { } " ' « » “ ” ‘ ’ * ` < >`; what is left is the word's `core`, and what was cut is its `lead` and `trail`. Chunks with an empty core are skipped. `line` is true for the first word and for a word with an LF anywhere in the blanks since the previous word. Only the first `MAX_TOKENS` words are read.

## Features

`lower(c)`: `A-Z` and `U+0410–U+042F` add 32, `U+0400–U+040F` add 80, `U+0490` becomes `U+0491`. Upper letters are `A-Z`, `U+0400–U+042F` and `U+0490`; lower letters are `a-z` and `U+0430–U+045F`.

`fnv(cps, seed)`: 32-bit FNV-1a over code points: `h = 2166136261 xor seed`, then for each `c`: `h = ((h xor c) × 16777619) mod 2³²`.

`bucket(x, edges)`: the index of the first edge that `x` is below, else the count of edges.

`punct(s)`: 0 if `s` is empty; else 1–7 for `, . : ; ? ! )` and 8 for anything else. `lead` uses its first character and `trail` uses its last.

Every word's features are ten row indices. Let `low` be its core lowered, `n` its length in code points and `pos` its index:

| Row | Value |
|---|---|
| word | `fnv(low, 0) mod 4096` |
| prefix | `4096 + fnv(low[0..3], 1) mod 1024` |
| suffix | `5120 + fnv(low[n-3..n], 2) mod 1024` (the whole word if shorter) |
| shape | `6144 + bits`: 1 first char upper; 2 `n > 1`, no lower letter and some upper; 4 a digit; 8 a char above 127; 16 one of `/ . _ - # @` |
| length | `6176 + bucket(n, [2, 3, 4, 6, 9, 13])` |
| position | `6183 + bucket(pos, [1, 2, 3, 4, 6, 9, 13, 21, 36])` |
| lead | `6193 + punct(lead)` |
| trail | `6202 + punct(trail)` |
| line | `6211 + (1 if line else 0)` |
| sentence | `6213 + min(sentences, 3)`, where `sentences` counts the earlier words whose trail ends in `. ? ! :` |

## Model

```
x[t]      = tanh(sum of emb[row] over the word's ten rows)
for each layer:
  a_f     = sigmoid(dec_f);  a_b = sigmoid(dec_b)
  f[t]    = a_f * f[t-1] + (1 - a_f) * tanh(in_w · x[t] + in_b)          f[-1] = 0, t ascending
  b[t]    = a_b * b[t+1] + (1 - a_b) * tanh(back_w · x[t] + back_b)      b[n] = 0, t descending
  x[t]    = x[t] + tanh(mix_w · concat(x[t], f[t], b[t]) + mix_b)
score[t]  = out_w · x[t] + out_b
```

## Title

Over every run of 1 to `MAX_WORDS` consecutive words, take the one whose scores add up highest. Scan by start, then by end, both ascending, and replace the best only when a sum is strictly greater; start with the run made of the first word alone. The title is the cores of that run joined by single spaces, with its first character mapped by `upper` (the inverse of `lower`). A message with no words has the title `""`.
