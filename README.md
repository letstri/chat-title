# chat-title

A tiny model that names a chat from its first message. It has 210k parameters (205 KB as int8), runs on the CPU, needs no dependencies and sends nothing anywhere. It handles English and Ukrainian (and Russian, since the Cyrillic case rules are shared).

"Add a Settings page to this app: a nav link, a page with a theme choice…" → **Add a Settings page to**
"[Image #1] кнопка зберегти не працює на мобільному, пофікси" → **Кнопка зберегти не працює на мобільному**
"перенеси логіку оплати в окремий сервіс billing" → **Перенеси логіку оплати в окремий сервіс**

The model is one file, [`model/title.bin`](model/title.bin), described in [SPEC.md](SPEC.md). Three runtimes read it, and each is tested against the same fixtures from PyTorch:

| Runtime | Install | Use | Time a title |
|---|---|---|---|
| JavaScript / TypeScript (Node, Deno, Bun, browsers) | `pnpm add github:letstri/chat-title#path:/js` | `import { title } from "chat-title"` | ~1 ms |
| Python 3.9+ | `pip install "git+https://github.com/letstri/chat-title#subdirectory=python"` | `from chat_title import title` | ~25 ms |
| [Blood](https://github.com/anomalyco/blood) | `blood pkg add github:letstri/chat-title@v0.2.0 --name chat_title` | `chat_title.of(text)` | ~0.4 ms |

Each returns `""` for a message with no words, so you can fall back to your own title. To run it anywhere else, port [SPEC.md](SPEC.md) (about 200 lines) and check it against `model/fixtures.json`.

It names the chats in final, a native Claude Code client.

## How it works

The idea follows [gpu-time](https://github.com/arikchakma/gpu-time). The model does not write text: it picks words out of the message.

1. The message is cut into words at whitespace, and the punctuation around each word is set aside. The model reads the first 96 words.
2. Each word gets a sum of learned vectors: for hashes of the lowercased word, its first and last three letters, and for its shape (case, digits, non-ASCII, inner `/._-#@`), length, position, the marks around it, whether it starts a line, and which sentence it is in. There is no word list.
3. Two layers of gated linear scans, one each way along the words, give every word its context.
4. Each word gets a score for "the title keeps it". The title is the run of at most six words whose scores add up highest, as written in the message, with the first letter raised.

The model has 209,537 parameters, stored as int8 with one scale per tensor.

Details, numbers and limits are in [MODEL_CARD.md](MODEL_CARD.md).

## Training

`train/` holds the PyTorch pipeline. You need [uv](https://docs.astral.sh/uv/) and the `claude` CLI, which acts as the teacher.

```sh
cd train
uv run corpus.py data/real.json                                  # your own messages from ~/.claude/projects
uv run label.py data/real.json 0 100000 data/real0.jsonl         # the teacher names each one with words copied from it
uv run synth.py 0 100 data/synth.jsonl                           # synthetic messages by topic and style
uv run synth_like.py data/real.json data/test.json 0 100 data/like.jsonl  # synthetic, in the voice of real ones
# (label the synthetic messages into data/synthl*.jsonl the same way)
uv run title.py data                                             # train, then export
blood test && (cd js && npm test) && (cd python && python3 -m unittest)
```

`title.py` holds out a sixth of the real messages as the test set. The export writes `model/title.bin`, then `model/fixtures.json` with what the int8 model in PyTorch titles a few messages, then the copy each runtime ships (`js/weights.js`, `python/chat_title/title.bin`, `weights.blood` and `title_tests.blood`). Training imports its features from `python/chat_title/features.py`, so the Python runtime is the reference that `js/index.js` and `title.blood` mirror.

## License

MIT
