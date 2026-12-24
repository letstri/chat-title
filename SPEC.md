# Model format and inference

This is everything a runtime needs to give the same titles as the shipped ones. The reference is `python/chat_title/` (its `features.py` is also what training uses). `model/fixtures.json` lists messages in many scripts with their expected titles and per-word scores: a port is right when it matches them, scores within 0.002. Each also has `settings`: objects with a value for some settings (`max_length`, `min_length`) and the `title` they give, left out where two runs score too close to call.

## `model/title.bin` (version 3)

Little-endian.

| Bytes | Field |
|---|---|
| 4 | magic `CTTL` |
| u32 | format version, `3` |
| u32 | `D`, vector width (32) |
| u32 | `LAYERS`, scan layers (2) |
| u32 | `ROWS`, rows of the feature table (6260) |
| u32 | `MAX_TOKENS`, words read from the message (96) |
| u32 | `MAX_IMAGE_TOKENS`, words read from its images, in all (64) |
| u32 | `MAX_COST`, the most a title costs (16) |
| u32 | `N`, tensors |
| 4 × u32 | `NL`, `NU`, `NP`, `NS`: lengths of the four tables |
| NL × (u32, u32) | **lower**: code point → its lowercase, sorted |
| NU × (u32, u32) | **upper**: code point → its uppercase, sorted |
| NP × (u32, u32) | **punct**: inclusive ranges of non-ASCII punctuation |
| NS × (u32, u32) | **solo**: inclusive ranges of characters written without spaces (Han, kana) |
| N × (u32, f32) | each tensor's length and scale |
| … | each tensor's values as int8, in order; a value is `int8 × scale` |

The tables come from Unicode, written by the exporter. Case maps keep only one-to-one mappings (`ß` has no upper; `İ` has no lower). Because they ship in the file, every runtime folds and cuts text the same way, whatever Unicode version it has.

Tensors, in order (matrices row-major, `[out][in]`):

1. `emb` `[ROWS][D]`
2. for each layer: `in_w [D][D]`, `in_b [D]`, `back_w [D][D]`, `back_b [D]`, `dec_f [D]`, `dec_b [D]`, `mix_w [D][3D]`, `mix_b [D]`
3. `out_w [D]`, `out_b [1]`

## Input

A title is made from the message's text and, optionally, the text of its images: one string an image, as OCR reads it off the screenshot (lines separated by LF, top to bottom). How the text is read is up to the host; the model only sees the strings.

## Settings

A host may pass settings with the input. Each is optional, and without it the title is what the model alone gives.

| Setting | Meaning |
|---|---|
| `max_length` | The most code points the title may have, counting the spaces that join its words. Absent means no limit; `0` always gives `""`. Where a runtime's types allow them: a fraction acts as the whole number below it, infinity is no limit, and a value that is not a length (negative, NaN, not a number) is refused with an error, as is a setting that does not exist. Nothing the host passes is silently ignored. |
| `min_length` | The fewest code points the title should have, counted and refused the same way. Absent means no minimum. It never makes a title `""` and never beats `max_length`: when no title is that long, it is the longest there is. |

## Words

Characters are Unicode code points. The words are the message's own (source 0), then those of each image's text in turn (source `k` for the `k`-th image). Each text is cut on its own as below. The message gives at most `MAX_TOKENS` words, and the images give at most `MAX_IMAGE_TOKENS` between them, in order.

**Blanks** are U+0000–U+0020, U+007F, U+0085, U+00A0, U+1680, U+2000–U+200F, U+2028–U+202F, U+205F, U+2060–U+2064, U+2066–U+2069, U+3000 and U+FEFF: whitespace, and the control and format characters (zero-width spaces, bidi controls, a byte-order mark) that must not end up in a title.

**Stripped** characters are the ASCII characters ``. , : ; ! ? ( ) [ ] { } " ' * ` < >`` and every character in **punct**.

1. Each run of non-blank characters is a chunk. Remove its stripped characters from both ends. Skip the chunk if nothing is left.
2. Cut what is left into pieces: each **solo** character is a piece, and so is each maximal run of other characters.
3. Remove each piece's stripped characters from both ends. What is left is the word's `core`, and what was removed is its `lead` and `trail`. A piece with nothing left adds its characters to the `trail` of the word before it.
4. The chunk's own stripped ends go before the first word's `lead` and after the last word's `trail`.
5. `line` is true for the chunk's first word when the chunk is the first one, or when an LF comes in the blanks before it. `glued` is true for every word of a chunk except the first.


## Features

- `lower(c)` and `upper(c)` look `c` up in the tables, and are `c` itself when it is absent.
- `fnv(cps, seed)`: 32-bit FNV-1a over code points. Start with `h = 2166136261 xor seed`, then for each `c` set `h = ((h xor c) × 16777619) mod 2³²`.
- `bucket(x, edges)`: the index of the first edge that `x` is below, else the count of edges.
- `mark(c)`: 1 for `, ， 、 ،`; 2 for `. 。 । ۔ ｡`; 3 for `: ：`; 4 for `; ； ؛`; 5 for `? ？ ؟`; 6 for `! ！`; 7 for `) ）`; else 8.
- `punct(s)`: 0 if `s` is empty, else `mark` of its first character (for `lead`) or its last (for `trail`).

A word is a **marker** when its core is `Image` or `#` followed by digits (what "[Image #3]" leaves). `says` is the number of the message's words (source 0) that are not markers.

Every word's features are thirteen row indices. Let `low` be its core lowered, `n` its length in code points and `pos` its index among the words of its source:

| Row | Value |
|---|---|
| word | `fnv(low, 0) mod 4096` |
| prefix | `4096 + fnv(low[0..3], 1) mod 1024` |
| suffix | `5120 + fnv(low[n-3..n], 2) mod 1024` (the whole word if shorter) |
| shape | `6144 + bits`: 1 the first character is in **lower** (it has a lowercase); 2 `n > 1`, none in **upper** and some in **lower**; 4 a digit `0-9`; 8 a character above 127; 16 one of `/ . _ - # @`; 32 the first character is **solo** |
| length | `6208 + bucket(n, [2, 3, 4, 6, 9, 13])` |
| position | `6215 + bucket(pos, [1, 2, 3, 4, 6, 9, 13, 21, 36])` |
| lead | `6225 + punct(lead)` |
| trail | `6234 + punct(trail)` |
| line | `6243 + (1 if line else 0)` |
| sentence | `6245 + min(sentences, 3)`, where `sentences` counts the earlier words of its source whose `trail` ends in a mark of class 2, 3, 5 or 6 |
| glued | `6249 + (1 if glued else 0)` |
| source | `6251 + (1 if the word comes from an image else 0)` |
| says | `6253 + bucket(says, [1, 2, 3, 4, 6, 9])`, the same for every word |

## Model

```
x[t]      = tanh(sum of emb[row] over the word's thirteen rows)
for each layer:
  a_f     = sigmoid(dec_f);  a_b = sigmoid(dec_b)
  f[t]    = a_f * f[t-1] + (1 - a_f) * tanh(in_w · x[t] + in_b)          f[-1] = 0, t ascending
  b[t]    = a_b * b[t+1] + (1 - a_b) * tanh(back_w · x[t] + back_b)      b[n] = 0, t descending
  x[t]    = x[t] + tanh(mix_w · concat(x[t], f[t], b[t]) + mix_b)
score[t]  = out_w · x[t] + out_b
```

## Title

A word whose core starts with a **solo** character costs 1; any other word costs 2.

1. Over every run of consecutive words from one source costing at most `MAX_COST` in total, take the one whose scores add up highest. A title never mixes the message with an image, or two images.
2. With `max_length`, a run counts only when its title (step 4) has at most that many code points: its cores' lengths, plus one for each word after the first that is not `glued`. Step 5 never changes the length.
   With `min_length`, of the runs that count so far only those whose title has at least `min(min_length, longest)` code points count, where `longest` is the length of the longest title among them.
3. Scan by start, then by end, both ascending. The first run that counts is the best to begin with (without `max_length`, the first word alone). Replace the best only when a sum is strictly greater. When no run counts, because every word is longer than `max_length`, the title is `""`.
4. The title is the run's cores, joined by a space before each word that is not `glued`.
5. Its first character is mapped by `upper` only when the first word reads as a word, not a name or a path. That means: the character is in **upper**, `lower(upper(c)) = c`, no later character of the word is in **lower** (so `iPhone` and `gRPC` stay), and the word has none of `/ . _ @ : #` (so `package.json` and URLs stay).

With no words at all, the title is `""`.
