# chat-title

A tiny model that names a chat from its first message, in any language, and from the text in its screenshots. It has 211k parameters (230 KB with its Unicode tables), runs on the CPU, needs no dependencies and sends nothing anywhere. It was trained on 40 languages, and its tokenizer and case rules cover all of Unicode, including scripts written without spaces.

| Message | Title |
|---|---|
| Can you explain how the server replays chats to the window? | How the server replays chats to the window |
| [Image #1] кнопка зберегти не працює на мобільному, пофікси | Кнопка зберегти не працює на мобільному |
| Bitte füge einen Dark Mode zu den Einstellungen hinzu | Dark Mode zu den Einstellungen hinzu |
| 登录页面在手机上显示不正常，帮我修复一下CSS | 登录页面在手机上显示不正常 |
| Why is this query so slow? SELECT * FROM orders o JOIN customers c ON c.id = o.customer_id | Why is this query so slow |
| 로그인 페이지에서 버튼이 작동하지 않아요, 고쳐주세요 | 로그인 페이지에서 버튼이 작동하지 않아요 |
| [Image #1], with a screenshot of `TypeError: Cannot read properties of undefined (reading 'map')` | Cannot read properties of undefined reading map |
| [Image #1] що це?, with a screenshot of a billing page that says "Payment failed. Your card was declined." | Card was declined |

## Images

The model reads the text in images, not their pixels. In a chat with a coding agent, screenshots are mostly errors, terminals and app screens, and their title is in what they say. So you pass the text that OCR reads off each image, one string an image, and the model decides whether to take the title from the message or from an image. When the message says little ("[Image #1]", "what is this?"), the title usually comes from the image. When it says what it wants, the title comes from the message.

The OCR is up to you, so nothing heavy ships with the model:

- **macOS / iOS:** Vision's `VNRecognizeTextRequest`. This is what final uses; see [`ocr.m`](examples/ocr.m).
- **Windows:** `Windows.Media.Ocr`.
- **Anywhere:** Tesseract (`tesseract shot.png -`), or the OCR your platform has.

Give the lines top to bottom, separated by `\n`.

## Use

The model is one file, [`model/title.bin`](model/title.bin), described in [SPEC.md](SPEC.md). Four runtimes read it. Each is tested against the same fixtures from PyTorch, so they all give the same titles. Each returns `""` when there are no words, so you can fall back to your own title.

| Runtime | Time a title |
|---|---|
| [JavaScript / TypeScript](#javascript--typescript) | ~1.7 ms |
| [Python](#python) | ~27 ms |
| [Rust](#rust) | ~0.4 ms |
| [Blood](#blood) | ~0.4 ms |

### JavaScript / TypeScript

Node, Deno, Bun and browsers; no dependencies; types included.

```sh
npm install chat-title
```

```js
import { title } from "chat-title";

title("Can you explain how the server replays chats to the window?");
// "How the server replays chats to the window"

const screenshot = "localhost:3000\nUnhandled Runtime Error\nTypeError: Cannot read properties of undefined (reading 'map')";
title("[Image #1]", [screenshot]);
// "Cannot read properties of undefined reading map"
```

### Python

Python 3.9+, pure Python, no dependencies.

```sh
pip install "git+https://github.com/letstri/chat-title@v0.6.0#subdirectory=python"
```

```python
from chat_title import title

title("[Image #1] кнопка зберегти не працює на мобільному, пофікси")
# "Кнопка зберегти не працює на мобільному"

billing = "Settings\nBilling\nPayment failed\nYour card was declined. Update your payment method to keep your plan."
title("[Image #1] що це?", [billing])
# "Card was declined"
```

### Rust

No dependencies; the model is compiled into the crate.

```toml
[dependencies]
chat-title = { git = "https://github.com/letstri/chat-title", tag = "v0.6.0" }
```

```rust
fn main() {
    let name = chat_title::title("로그인 페이지에서 버튼이 작동하지 않아요, 고쳐주세요");
    assert_eq!(name, "로그인 페이지에서 버튼이 작동하지 않아요");

    let terminal = "$ npm run build\n> vite build\nerror during build:\nRollupError: Could not resolve \"./utils/date\" from \"src/pages/Report.tsx\"";
    assert_eq!(chat_title::title_with_images("", &[terminal]), "Could not resolve /utils/date");
}
```

### Blood

```sh
blood pkg add github:letstri/chat-title@v0.6.0 --name chat_title
```

```blood
let name = chat_title.of("Bitte füge einen Dark Mode zu den Einstellungen hinzu")
// "Dark Mode zu den Einstellungen hinzu"
let shot = chat_title.with_images("[Image #1]", ["localhost:3000\nUnhandled Runtime Error\nTypeError: Cannot read properties of undefined (reading 'map')"])
// "Cannot read properties of undefined reading map"
```

### Settings

Every runtime takes the same settings, each optional.

| Setting | What it does | Default |
|---|---|---|
| max length | The most characters the title may have, spaces included, counted in Unicode code points. The title is the best one that fits, never a cut word (in Chinese and Japanese, where a character is a word, never a cut character). It is `""` when no word of the chat is that short, so you can fall back to your own. | no limit |
| min length | The fewest characters the title should have, counted the same way. The title is the best one at least that long. When there is none (a short message, or a lower max length, which always wins), it is the longest one there is, so a minimum alone never gives `""`. | none |

JavaScript and Python refuse a value that is not a length (negative, NaN, not a number), and JavaScript a setting it does not know.

```js
title("чому не відкривається модалка після логіну? глянь LoginForm.tsx", { maxLength: 24 });
// "Модалка після логіну"; with images, title(text, images, { maxLength: 24 })
title("SELECT count(*) FROM events", { minLength: 12, maxLength: 60 });
```

```python
title("чому не відкривається модалка після логіну? глянь LoginForm.tsx", max_length=24)
title("SELECT count(*) FROM events", min_length=12, max_length=60)
```

```rust
let options = chat_title::Options::new().min_length(12).max_length(24);
chat_title::title_with_options("чому не відкривається модалка після логіну? глянь LoginForm.tsx", &[], &options);
```

```blood
chat_title.with_options("чому не відкривається модалка після логіну? глянь LoginForm.tsx", [], chat_title.Options { min_length: .Some(12), max_length: .Some(24) })
```

The max length is a cap, for a column in a database or a message that is one long URL, not a way to make titles short. The model was trained to pick whole phrases of three to eight words, so under some 30 characters the best run that fits is often a fragment ("How the server replays" in 24, "Add" in 12). A min length has the same limit the other way: it takes in words the model would leave out ("Add a Settings page to this" for at least 24), so keep it low, to rule out one-word titles. For a title that fits a sidebar, cut the full title on screen (CSS `text-overflow`): code points are not what a reader sees either, since a Han character is two cells wide and a Thai mark none. A title is at most eight spaced words or sixteen Han or kana characters whatever the settings.

### Anywhere else

Port [SPEC.md](SPEC.md) (300 to 450 lines of code in each runtime above) and check it against `model/fixtures.json`.

It names the chats in final, a native Claude Code client, from the message and from what Vision reads off its images.

## How it works

The idea follows [gpu-time](https://github.com/arikchakma/gpu-time). The model does not write text: it picks words out of the message.

1. **Words.** The message is cut into words at whitespace, and the punctuation around each word is set aside. A Han or kana character is a word of its own, since those scripts have no spaces. The model reads the first 96 words.
2. **Features.** Each word gets a sum of learned vectors. Some are for hashes of the lowercased word and of its first and last three characters. The rest are for its shape (case, digits, non-ASCII, inner `/._-#@`, script without spaces), its length and position, the marks around it, whether it starts a line, whether it is glued to the word before, and which sentence it is in. There is no word list. Case and punctuation come from Unicode tables stored in the model file, so every runtime cuts text the same way.
3. **Context.** Two layers of gated linear scans, one each way along the words, give every word its context.
4. **Images.** The words of the images' text follow the message's, up to 64, marked as coming from an image; every word also knows how much the message itself says.
5. **Title.** Each word gets a score for "the title keeps it". The title is the run of words with the highest total score, at most eight spaced words or sixteen Han or kana characters. It never mixes the message with an image, and it is written as in its source, with the first letter raised.

Details, per-language numbers and limits are in [MODEL_CARD.md](MODEL_CARD.md).

## Training

`train/` holds the PyTorch pipeline. You need [uv](https://docs.astral.sh/uv/) and the `claude` CLI, which acts as the teacher.

```sh
cd train
uv run corpus.py data/real.json                                  # your own messages from ~/.claude/projects
uv run label.py data/real.json 0 100000 data/real0.jsonl         # the teacher names each one with words copied from it
uv run synth_agents.py 0 600 data/agents.jsonl                   # synthetic, to database assistants and coding agents, in 40 languages
uv run synth.py 0 100 data/synth.jsonl                           # synthetic messages by topic and style
uv run synth_like.py data/real.json data/test.json 0 100 data/like.jsonl  # synthetic, in the voice of real ones
uv run synth_lang.py data/real.json data/test.json 0 160 data/lang.jsonl  # the same in 40 languages
uv run corpus_images.py ./ocr data/real_images.json              # your own messages with screenshots (ocr: examples/ocr.m, built)
uv run synth_images.py data/real_images.json 0 128 data/images.jsonl     # messages with screenshots' text
# (label the synthetic messages into data/agents*.jsonl, data/synthl*.jsonl, data/lang*.jsonl and data/image_synth*.jsonl the same way;
#  real messages with images, their OCR text in "images", go to data/image_real*.jsonl)
uv run title.py data                                             # train on from model/title.bin, then export
uv run title.py --test ../model/title.bin data                   # score a model on the held-out rows
blood test && (cd js && npm test) && (cd python && python3 -m unittest) && (cd rust && cargo test)
```

`title.py` holds out about a sixth of each kind of message as the test sets. It starts from the shipped weights: run it twice and the second run trains further, and overfits, so restore `model/title.bin` first. The export writes `model/title.bin`, then `model/fixtures.json` with what the int8 model in PyTorch titles a few messages, then the copy each runtime ships (`js/weights.js`, `python/chat_title/title.bin`, `rust/title.bin`, `weights.blood` and `title_tests.blood`). Training imports its features from `python/chat_title/features.py`, so the Python runtime is the reference that `js/index.js`, `rust/src/lib.rs` and `title.blood` mirror.

## License

MIT
