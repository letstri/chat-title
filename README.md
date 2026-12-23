# chat-title

A tiny model that names a chat from its first message, written in [Blood](https://github.com/anomalyco/blood). It runs on the CPU in about 0.4 ms, has no dependencies and sends nothing anywhere. It handles English and Ukrainian (and Russian, since the Cyrillic case rules are shared).

```blood
chat_title.of("треба додати можливість щоб інші агенти могли викликати final")
// "Інші агенти могли викликати final"
chat_title.of("You are a subagent spawned by another session. Review GitHub PR #1366 of this repository.")
// "Review GitHub PR #1366"
chat_title.of("  ...  ")
// "" (no words: fall back to your own title)
```

It names the chats in final, a native Claude Code client.

## Install

```sh
blood pkg add github:letstri/chat-title@v0.1.0 --name chat_title
```

## How it works

The idea follows [gpu-time](https://github.com/arikchakma/gpu-time). The model does not write text: it picks words out of the message.

1. The message is cut into words at whitespace, and the punctuation around each word is set aside. The model reads the first 96 words.
2. Each word gets a sum of learned vectors: for hashes of the lowercased word, its first and last three letters, and for its shape (case, digits, non-ASCII, inner `/._-#@`), length, position, the marks around it, whether it starts a line, and which sentence it is in. There is no word list.
3. Two layers of gated linear scans, one each way along the words, give every word its context.
4. Each word gets a score for "the title keeps it". The title is the run of at most six words whose scores add up highest, as written in the message, with the first letter raised.

The model has 209,537 parameters, stored as int8 with one scale per tensor in `weights.blood`.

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
uv run title.py data                                             # train, export weights.blood and title_tests.blood
blood test
```

`title.py` holds out a sixth of the real messages as the test set. It exports the weights, then writes `title_tests.blood` with what the int8 model in PyTorch titles a few messages, so `blood test` checks that the Blood inference matches it. `train/features.py` and `title.blood` must stay identical.

## License

MIT
