# Model card

## What it does

Given the first message of a chat with a coding agent, and optionally the text that OCR reads off its images, it returns a short title copied from the message or from one image: up to six words, or up to twelve characters in Chinese and Japanese. It is built for a chat list, not for summaries. It works on text in any script.

## Data

The teacher was Claude Haiku. For each message it wrote a title using only words copied from the message, in their order. Rows whose title could not be matched back to the message's words were dropped (2–3%). The labels are per-word "kept / not kept" marks.

- **Real:** 1,208 messages that one developer sent to Claude Code, in Ukrainian and English. These are private and **not published**: only the trained weights are.
- **Synthetic, English and Ukrainian:** 6,587 messages written by Claude Haiku. Some were written by topic and style; others imitate the real messages in the training split, never those in the test split.
- **Real, with images:** 270 of those messages came with screenshots, read with Apple Vision's OCR. The teacher saw the message and the text of each image, and copied the title from one of them.
- **Synthetic, with images:** 3,136 messages with the OCR-like text of one or two screenshots (errors, terminals, app screens, CI logs, mockups), in 24 languages, written by Claude Haiku in the voice of the real ones.
- **Synthetic, 40 languages:** 4,653 messages written by Claude Haiku in the voice of the real messages, about 115 per language. The languages are English, Ukrainian, Russian, Polish, Czech, German, Dutch, French, Spanish, Portuguese, Italian, Romanian, Hungarian, Swedish, Finnish, Greek, Turkish, Arabic, Hebrew, Persian, Hindi, Bengali, Urdu, Tamil, Simplified and Traditional Chinese, Japanese, Korean, Vietnamese, Thai, Indonesian, Malay, Filipino, Swahili, Georgian, Armenian, Kazakh, Serbian, Bulgarian and Lithuanian.

## Results

All numbers are word-level F1 against the teacher's titles, for the shipped int8 model.

| Test set | First words that fit | This model |
|---|---|---|
| 201 held-out real messages (Ukrainian, English) | 0.52 | **0.69** |
| 762 held-out synthetic messages in 40 languages | 0.63 | **0.72** |
| 67 held-out real messages with screenshots | — | **0.67** |

On the real set, the teacher scored 0.82 against a second labelling run of its own. That is roughly the ceiling for this measure.

With screenshots, the model and the teacher take the title from the same place (the message or an image) in 56 of the 67. When the message is only "[Image #N]", the title comes from the image. When the message has a few words of its own, the model leans to the message more than the teacher does: the teacher took an image in 14 cases, and the model in 4 of them.

Per language, with 16–21 test messages each (so ±0.1 is noise):

| F1 | Languages |
|---|---|
| ≥ 0.75 | Malay, Russian, Indonesian, Vietnamese, Armenian, Ukrainian, Thai, Finnish, Bulgarian, Serbian, Swahili, Korean, Polish, Kazakh, Turkish, Dutch, Lithuanian |
| 0.65–0.75 | English, Hungarian, Georgian, Tamil, French, Spanish, Romanian, Portuguese, Arabic, Persian, Swedish, Italian, Filipino, Hindi, Hebrew, Czech, Traditional Chinese, Greek, Simplified Chinese |
| < 0.65 | Japanese, Urdu, Bengali, German |

## Limits

- It can only copy words, so it cannot change a word's form or reword a long phrase. In German, a title can lose the verb that a sentence puts last.
- A title sometimes ends on a dangling word ("Add a Settings page to").
- It reads the text in images, not their pixels: a screenshot with no text, or a photo, adds nothing. How well it does depends on the OCR the host uses.
- Japanese kana are split into single characters, so a Japanese title can start or end in the middle of a word ("グイン画面でボタンが反応").
- Thai, Lao, Khmer and Burmese are written without spaces between words, but their characters combine, so they are not split into characters. The model picks whole space-separated phrases there.
- Punctuation is set aside, so a message made of a path or a symbol keeps little of it (`./` becomes `/`, `!ls` becomes `Ls`), and marks between kept words are dropped ("TODO: fix the flaky test" gives "TODO fix the flaky test").
- A long pasted block (a traceback, a log) can win over the typed line before it.
- In images, OCR lines are just consecutive words to the model, so a title can run across two lines or start mid-phrase ("Failed Your card was declined").
- The first letter is raised only when the first word reads as a word: `iPhone`, `gRPC`, `package.json` and URLs stay as written, but `npm` still becomes `Npm`.
- Text is not normalized: a decomposed `é` hashes differently from a composed one. A decomposed kana (`か` + `゙`, as macOS writes file names) is two words, so a title can start on the mark or, under a max length, be the mark alone.
- A max length picks the best run that fits, and the model learned what a title of about six words keeps, not what a short one should say. Under some 30 characters the title is often a fragment or a lone connective ("Add a" in 12, "To" in 3). It works as a cap, not as a way to shorten titles.
- Outside English and Ukrainian it has only seen synthetic messages. Its idea of a good title comes from one developer's habits.
