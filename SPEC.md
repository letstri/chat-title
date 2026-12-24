# Model format and inference

This is everything a runtime needs to give the same titles as the shipped ones. The reference is `python/chat_title/` (its `features.py` is also what training uses). `model/fixtures.json` lists messages in many scripts with their expected titles and per-word scores: a port is right when it matches them, scores within 0.002. Each also has `settings`: objects with a value for some settings (`max_length`, `min_length`) and the `title` they give, left out where two runs score too close to call.

## `model/title.bin` (version 4)

Little-endian.

| Bytes | Field |
|---|---|
| 4 | magic `CTTL` |
| u32 | format version, `4` |
| u32 | `D`, vector width (32) |
| u32 | `LAYERS`, scan layers (2) |
| u32 | `ROWS`, rows of the feature table (6267) |
| u32 | `MAX_TOKENS`, words read from the message (96) |
| u32 | `MAX_IMAGE_TOKENS`, words read from its images, in all (64) |
| u32 | `MAX_COST`, the most a title costs (16) |
| u32 | `MAX_SKIP`, the most words a title leaves out from between its own (4) |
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
3. `out_w [2][D]`, `out_b [2]`

## Input

A title is made from the message's text and, optionally, the text of its images: one string an image, as OCR reads it off the screenshot (lines separated by LF, top to bottom). How the text is read is up to the host; the model only sees the strings.

## Settings

A host may pass settings with the input. Each is optional, and without it the title is what the model alone gives.

| Setting | Meaning |
|---|---|
| `max_length` | The most code points the title may have, counting the spaces that join its words. Absent means no limit; `0` always gives `""`. Where a runtime's types allow them: a fraction acts as the whole number below it, infinity is no limit, and a value that is not a length (negative, NaN, not a number) is refused with an error, as is a setting that does not exist. Nothing the host passes is silently ignored. |
| `files` | The names of what else came with the message. They are read only when the message has no words but markers and its images no text: the title is then the first name that is not empty and fits `max_length`, as it is. |
| `min_length` | The fewest code points the title should have, counted and refused the same way. Absent means no minimum. It never makes a title `""` and never beats `max_length`: when no title is that long, it is the longest there is. |

## SQL

SQL is not read as words. `split` cuts every statement out of the message's first 20000 code points and gives what is left (the *prose*) and the first statement; `name` titles a statement by rule. When the prose has fewer than two words that are not markers and `name` gives a title, that is the title. Otherwise the statement is ignored, and the prose is the message everywhere below. Images are not split.

`python/chat_title/sql.py` is the definition, with its word lists; the other runtimes follow it function by function. In short:

- A statement starts at a word that is a verb (`SELECT`, `INSERT`, `UPDATE`, `DELETE`, `CREATE`, `ALTER`, `DROP`, `TRUNCATE`, `WITH`, `EXPLAIN`), in capitals, or in any case after a line start or one of `` : ` ? ! . , ``. It must have what that verb needs (`SELECT` a `FROM`, `UPDATE` a `SET`, `CREATE` a kind of object), a title by `name` and, unless the verb is in capitals, a symbol, so prose such as "drop the old column" stays prose.
- It ends after `;`, before `—` or the backtick that closes it, or before the first line that is not SQL.
- Each statement leaves an LF in its place, and code fences go when there was one.
- `name` tries forms from the fullest to the shortest and gives the first that fits `max_length`: `SUM(amount) FROM payments, customers BY country`, the same without the second table, without the group, then the table alone; `UPDATE users SET plan`; `ALTER TABLE users ADD deleted_at`; `INSERT INTO orders`. Schemas, quotes and the names of CTEs are left out. Letters are folded in ASCII only.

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

Every word's features are fourteen row indices. Let `low` be its core lowered, `n` its length in code points and `pos` its index among the words of its source:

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
| limit | `6260 + bucket(max_length, [16, 21, 26, 32, 40, 60])`, the same for every word; with no `max_length`, 6266 |

## Model

```
x[t]      = tanh(sum of emb[row] over the word's fourteen rows)
for each layer:
  a_f     = sigmoid(dec_f);  a_b = sigmoid(dec_b)
  f[t]    = a_f * f[t-1] + (1 - a_f) * tanh(in_w · x[t] + in_b)          f[-1] = 0, t ascending
  b[t]    = a_b * b[t+1] + (1 - a_b) * tanh(back_w · x[t] + back_b)      b[n] = 0, t descending
  x[t]    = x[t] + tanh(mix_w · concat(x[t], f[t], b[t]) + mix_b)
keep[t]   = out_w[0] · x[t] + out_b[0]
skip[t]   = out_w[1] · x[t] + out_b[1]
```

`scores` in the fixtures are `keep` with no `max_length`.

## Secrets

A title never holds or steps over a word that looks like a secret. With `low` the word's core lowered, it does when any of these is true:

- `low` has `://` with an `@` somewhere after it.
- `low` has at least 16 characters, a digit, and starts with a known kind of key (`KEYS` in `features.py`).
- `low` has a run of `a-z0-9` at least 20 long with a letter and at least three digits.
- `low`, cut at its first `=` or at its first `:`, has something after it and before it ends in one of `PASSWORDS` or `SECRETS`.
- The word before it, in the same source, has a `trail` that starts with `:` or `=` and ends (lowered) in one of `PASSWORDS`, or in one of `SECRETS` when `low` has a digit.

## Title

A word whose core starts with a **solo** character costs 1; any other word costs 2.

1. A candidate is a list of words of one source, in order, none a secret, costing at most `MAX_COST` in total. A title never mixes the message with an image, or two images. Its words are consecutive, unless `max_length` is below 60: then up to `MAX_SKIP` words may be left out from between its first and last. A word that is `glued`, starts with a **solo** character, is a secret or negates (lowered, it is one of `NEGATIONS` in `features.py` or ends in `n't` or `n’t`) is never left out, and a `glued` word never follows one that is.
2. With `max_length`, a candidate counts only when its title (step 4) has at most that many code points: its cores' lengths, plus one for each word after the first that is not `glued`. Step 5 never changes the length.
   With `min_length`, of those only the ones whose title has at least `min(min_length, longest)` code points count, where `longest` is the length of the longest title among them.
3. The best has the highest sum of `keep` over its words and `skip` over the words it leaves out. Of equal ones, the first counts, in the order of a depth-first search: by first word, then each title before the longer ones it begins, then the nearer next word. When no candidate counts, the title is `""`.
4. The title is the candidate's cores, joined by a space before each word that is not `glued`.
5. Its first character is mapped by `upper` only when the first word reads as a word, not a name or a path. That means: the character is in **upper**, `lower(upper(c)) = c`, no later character of the word is in **lower** (so `iPhone` and `gRPC` stay), and the word has none of `/ . _ @ : #` (so `package.json` and URLs stay).

With no words at all, and no `files`, the title is `""`.
