# chat-title

A tiny model that names a chat from its first message, in any language. It has 211k parameters (230 KB with its Unicode tables), runs on the CPU, needs no dependencies and sends nothing anywhere. It was trained on 40 languages, and its tokenizer and case rules cover all of Unicode, including scripts written without spaces.

| Message | Title |
|---|---|
| Can you explain how the server replays chats to the window? | Server replays chats to the window |
| [Image #1] кнопка зберегти не працює на мобільному, пофікси | Кнопка зберегти не працює на мобільному |
| Bitte füge einen Dark Mode zu den Einstellungen hinzu | Dark Mode zu den Einstellungen hinzu |
| أضف وضعًا داكنًا إلى صفحة الإعدادات | أضف وضعًا داكنًا إلى صفحة الإعدادات |
| 登录页面在手机上显示不正常，帮我修复一下CSS | 手机上显示不正常 |
| 로그인 페이지에서 버튼이 작동하지 않아요, 고쳐주세요 | 페이지에서 버튼이 작동하지 않아요 |

The model is one file, [`model/title.bin`](model/title.bin), described in [SPEC.md](SPEC.md). Four runtimes read it. Each is tested against the same fixtures from PyTorch, so they all give the same titles. Each returns `""` for a message with no words, so you can fall back to your own title.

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
// "Server replays chats to the window"
title("登录页面在手机上显示不正常，帮我修复一下CSS");
// "手机上显示不正常"
```

### Python

Python 3.9+, pure Python, no dependencies.

```sh
pip install "git+https://github.com/letstri/chat-title@v0.3.1#subdirectory=python"
```

```python
from chat_title import title

title("[Image #1] кнопка зберегти не працює на мобільному, пофікси")
# "Кнопка зберегти не працює на мобільному"
title("Bitte füge einen Dark Mode zu den Einstellungen hinzu")
# "Dark Mode zu den Einstellungen hinzu"
```

### Rust

No dependencies; the model is compiled into the crate.

```toml
[dependencies]
chat-title = { git = "https://github.com/letstri/chat-title", tag = "v0.3.1" }
```

```rust
fn main() {
    let name = chat_title::title("로그인 페이지에서 버튼이 작동하지 않아요, 고쳐주세요");
    assert_eq!(name, "페이지에서 버튼이 작동하지 않아요");
}
```

### Blood

```sh
blood pkg add github:letstri/chat-title@v0.3.1 --name chat_title
```

```blood
let name = chat_title.of("أضف وضعًا داكنًا إلى صفحة الإعدادات")
// "أضف وضعًا داكنًا إلى صفحة الإعدادات"
```

### Anywhere else

Port [SPEC.md](SPEC.md) (about 250 lines of code in each runtime above) and check it against `model/fixtures.json`.

It names the chats in final, a native Claude Code client.

## How it works

The idea follows [gpu-time](https://github.com/arikchakma/gpu-time). The model does not write text: it picks words out of the message.

1. **Words.** The message is cut into words at whitespace, and the punctuation around each word is set aside. A Han or kana character is a word of its own, since those scripts have no spaces. The model reads the first 96 words.
2. **Features.** Each word gets a sum of learned vectors. Some are for hashes of the lowercased word and of its first and last three characters. The rest are for its shape (case, digits, non-ASCII, inner `/._-#@`, script without spaces), its length and position, the marks around it, whether it starts a line, whether it is glued to the word before, and which sentence it is in. There is no word list. Case and punctuation come from Unicode tables stored in the model file, so every runtime cuts text the same way.
3. **Context.** Two layers of gated linear scans, one each way along the words, give every word its context.
4. **Title.** Each word gets a score for "the title keeps it". The title is the run of words with the highest total score, at most six spaced words or twelve Han or kana characters. It is written as in the message, with the first letter raised.

Details, per-language numbers and limits are in [MODEL_CARD.md](MODEL_CARD.md).

## Training

`train/` holds the PyTorch pipeline. You need [uv](https://docs.astral.sh/uv/) and the `claude` CLI, which acts as the teacher.

```sh
cd train
uv run corpus.py data/real.json                                  # your own messages from ~/.claude/projects
uv run label.py data/real.json 0 100000 data/real0.jsonl         # the teacher names each one with words copied from it
uv run synth.py 0 100 data/synth.jsonl                           # synthetic messages by topic and style
uv run synth_like.py data/real.json data/test.json 0 100 data/like.jsonl  # synthetic, in the voice of real ones
uv run synth_lang.py data/real.json data/test.json 0 160 data/lang.jsonl  # the same in 40 languages
# (label the synthetic messages into data/synthl*.jsonl and data/lang*.jsonl the same way)
uv run title.py data                                             # train, then export
blood test && (cd js && npm test) && (cd python && python3 -m unittest) && (cd rust && cargo test)
```

`title.py` holds out a sixth of the real messages as the test set. The export writes `model/title.bin`, then `model/fixtures.json` with what the int8 model in PyTorch titles a few messages, then the copy each runtime ships (`js/weights.js`, `python/chat_title/title.bin`, `rust/title.bin`, `weights.blood` and `title_tests.blood`). Training imports its features from `python/chat_title/features.py`, so the Python runtime is the reference that `js/index.js`, `rust/src/lib.rs` and `title.blood` mirror.

## License

MIT
