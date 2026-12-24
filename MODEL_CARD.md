# Model card

## What it does

Given the first message of a chat with a coding agent or a database assistant, and optionally the text that OCR reads off its images, it returns a short title copied from the message or from one image: up to eight words, or up to sixteen characters in Chinese and Japanese. It is built for a chat list, not for summaries. It works on text in any script.

## Data

It was trained in two rounds, the second starting from the weights of the first.

**Round two** (this version). The teacher was Claude Sonnet, which copied one unbroken phrase from each message. Rows whose phrase was not in the words the model reads, or was longer than a title may be, were dropped (10–17%, by kind; 3% of the synthetic screenshots).

- **Real:** 1,078 messages one developer sent to Claude Code, and 222 more with screenshots, in Ukrainian and English. Private and **not published**: only the trained weights are. Messages that hold a key, a token or a password in a URL were left out.
- **Synthetic, databases and coding agents:** 11,514 messages by Claude Haiku in 40 languages: half to an assistant in a database client (questions, pasted SQL and errors, slow queries, migrations), half to coding agents (stack traces, file mentions, issue links, long briefs, one-word requests).
- **Synthetic, with images:** 1,076 messages with OCR-like text, and those titled from an image once more with a message that says nothing ("що це?", "fix this").

**Round one.** The teacher was Claude Haiku.

- **Real:** 1,208 messages that one developer sent to Claude Code, in Ukrainian and English. These are private and **not published**: only the trained weights are.
- **Synthetic, English and Ukrainian:** 6,587 messages written by Claude Haiku. Some were written by topic and style; others imitate the real messages in the training split, never those in the test split.
- **Real, with images:** 270 of those messages came with screenshots, read with Apple Vision's OCR. The teacher saw the message and the text of each image, and copied the title from one of them.
- **Synthetic, with images:** 3,136 messages with the OCR-like text of one or two screenshots (errors, terminals, app screens, CI logs, mockups), in 24 languages, written by Claude Haiku in the voice of the real ones.
- **Synthetic, 40 languages:** 4,653 messages written by Claude Haiku in the voice of the real messages, about 115 per language. The languages are English, Ukrainian, Russian, Polish, Czech, German, Dutch, French, Spanish, Portuguese, Italian, Romanian, Hungarian, Swedish, Finnish, Greek, Turkish, Arabic, Hebrew, Persian, Hindi, Bengali, Urdu, Tamil, Simplified and Traditional Chinese, Japanese, Korean, Vietnamese, Thai, Indonesian, Malay, Filipino, Swahili, Georgian, Armenian, Kazakh, Serbian, Bulgarian and Lithuanian.

## Results

Word-level F1 against the teacher's titles, and the share of titles that match it exactly, for the shipped int8 models. About a sixth of each kind was held out of round two. The real messages are ones written after round one, so neither model learned from them. The previous version may have seen some of the real screenshots.

| Held-out test set | Rows | v0.5.0: F1, exact | This model: F1, exact |
|---|---|---|---|
| Real messages (Ukrainian, English) | 216 | 0.79, 42% | **0.80, 52%** |
| Real messages with screenshots | 33 | 0.66, 27% | **0.74, 46%** |
| Synthetic screenshots | 131 | 0.66, 28% | 0.66, **36%** |
| Screenshots with a message that says nothing | 34 | 0.41, 12% | **0.53, 32%** |
| Databases (English, Ukrainian) | 581 | 0.70, 23% | **0.84, 56%** |
| Databases, 38 other languages | 397 | 0.63, 19% | **0.74, 40%** |
| Coding agents (English, Ukrainian) | 447 | 0.71, 27% | **0.80, 51%** |
| Coding agents, 38 other languages | 516 | 0.68, 28% | **0.75, 42%** |

Part of the gain is the longer limit: v0.5.0 could not give a title of seven or eight words. The final training settings were picked among a few by these same sets, so expect slightly lower numbers on new messages.

## Limits

- It can only copy words, so it cannot change a word's form or reword a long phrase. In German, a title can lose the verb that a sentence puts last.
- A message that opens with a role and rules can be named after them ("Follow the rules below") instead of the task further down.
- It does not hide secrets: a password or a connection string in the message can end up in the title. Redact the message first.
- Only the first 96 words are read, so a request after a long paste is missed.
- It reads the text in images, not their pixels: a screenshot with no text, or a photo, adds nothing. How well it does depends on the OCR the host uses.
- Japanese kana are split into single characters, so a Japanese title can start or end in the middle of a word ("グイン画面でボタンが反応").
- Thai, Lao, Khmer and Burmese are written without spaces between words, but their characters combine, so they are not split into characters. The model picks whole space-separated phrases there.
- Punctuation is set aside, so a message made of a path or a symbol keeps little of it (`./` becomes `/`, `!ls` becomes `Ls`), and marks between kept words are dropped ("TODO: fix the flaky test" gives "TODO fix the flaky test").
- A long pasted block (a traceback, a log) can win over the typed line before it.
- In images, OCR lines are just consecutive words to the model, so a title can run across two lines or start mid-phrase ("Failed Your card was declined").
- The first letter is raised only when the first word reads as a word: `iPhone`, `gRPC`, `package.json` and URLs stay as written, but `npm` still becomes `Npm`.
- Text is not normalized: a decomposed `é` hashes differently from a composed one. A decomposed kana (`か` + `゙`, as macOS writes file names) is two words, so a title can start on the mark or, under a max length, be the mark alone.
- A max length picks the best run that fits, and the model learned what a whole phrase of three to eight words keeps, not what a short one should say. Under some 30 characters the title is often a fragment or a lone connective ("How the server replays" in 24, "Add" in 12). It works as a cap, not as a way to shorten titles.
- Outside English and Ukrainian it has only seen synthetic messages. Its idea of a good title comes from one developer's habits.
