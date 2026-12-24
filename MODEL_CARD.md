# Model card

## What it does

Given the first message of a chat with a coding agent or a database assistant, and optionally the text that OCR reads off its images, it returns a short title copied from the message or from one image: up to eight words, or up to sixteen characters in Chinese and Japanese. It is built for a chat list, not for summaries. It works on text in any script.

## Data

The model was trained from scratch, in one round. The teacher was Claude Sonnet, which copied its titles from the messages. Rows whose title was not in the words the model reads, or that no title may be, were dropped.

- **Real:** 1,078 messages one developer sent to Claude Code, and 222 more with screenshots, in Ukrainian and English. Private and **not published**: only the trained weights are. Messages that hold a key, a token or a password in a URL were left out.
- **Synthetic, databases and coding agents:** 11,161 messages by Claude Haiku in 40 languages: half to an assistant in a database client (questions, pasted SQL and errors, slow queries, migrations), half to coding agents (stack traces, file mentions, issue links, long briefs, one-word requests).
- **Synthetic, with images:** 1,076 messages with OCR-like text, and those titled from an image once more with a message that says nothing ("що це?", "fix this").
- **Short titles:** 15,204 titles the teacher made for a limit, mostly of 30 characters, by leaving words out of messages from the sets above.

The languages are English, Ukrainian, Russian, Polish, Czech, German, Dutch, French, Spanish, Portuguese, Italian, Romanian, Hungarian, Swedish, Finnish, Greek, Turkish, Arabic, Hebrew, Persian, Hindi, Bengali, Urdu, Tamil, Simplified and Traditional Chinese, Japanese, Korean, Vietnamese, Thai, Indonesian, Malay, Filipino, Swahili, Georgian, Armenian, Kazakh, Serbian, Bulgarian and Lithuanian.

## Results

Word-level F1 against the teacher's titles, and the share of titles that match it exactly, for the shipped int8 models. About a sixth of each kind was held out.

| Held-out test set | Rows | v0.6.0: F1, exact | This model: F1, exact |
|---|---|---|---|
| Real messages (Ukrainian, English) | 216 | 0.80, 52% | 0.80, **58%** |
| Real messages with screenshots | 33 | 0.74, 46% | 0.74, **52%** |
| Synthetic screenshots | 131 | 0.66, 36% | 0.65, **40%** |
| Screenshots with a message that says nothing | 34 | 0.53, 32% | **0.64**, 32% |
| Databases (English, Ukrainian) | 532 | 0.84, 56% | **0.88, 65%** |
| Databases, 38 other languages | 369 | 0.74, 40% | 0.74, 41% |
| Coding agents (English, Ukrainian) | 447 | 0.80, 51% | **0.81, 56%** |
| Coding agents, 38 other languages | 516 | 0.75, 42% | 0.75, **45%** |
| Titles of up to 30 characters | 884 | 0.71, 45% | **0.74, 53%** |

In the two rows of databases v0.6.0 was scored on 581 and 397 messages, before SQL was set aside, and in the last on 896. The final training settings were picked among a few by these same sets, so expect slightly lower numbers on new messages.

## Limits

- It can only copy words, so it cannot change a word's form or reword a long phrase. In German, a title can lose the verb that a sentence puts last.
- A message that opens with a role and rules can be named after them ("Follow the rules below") instead of the task further down.
- It hides only what looks like a secret (a URL with a user, a known kind of key, a long random string, what follows `password:`). A password in plain words can end up in the title. Redact the message first.
- SQL is found and named by rules written for PostgreSQL and MySQL. A dialect of its own, or a statement in small letters in the middle of a sentence, is read as prose.
- Only the first 96 words are read, so a request after a long paste is missed.
- It reads the text in images, not their pixels: a screenshot with no text, or a photo, adds nothing. How well it does depends on the OCR the host uses.
- Japanese kana are split into single characters, so a Japanese title can start or end in the middle of a word ("グイン画面でボタンが反応").
- Thai, Lao, Khmer and Burmese are written without spaces between words, but their characters combine, so they are not split into characters. The model picks whole space-separated phrases there.
- Punctuation is set aside, so a message made of a path or a symbol keeps little of it (`./` becomes `/`, `!ls` becomes `Ls`), and marks between kept words are dropped ("TODO: fix the flaky test" gives "TODO fix the flaky test").
- A long pasted block (a traceback, a log) can win over the typed line before it.
- In images, OCR lines are just consecutive words to the model, so a title can run across two lines or start mid-phrase ("Failed Your card was declined").
- The first letter is raised only when the first word reads as a word: `iPhone`, `gRPC`, `package.json` and URLs stay as written, but `npm` still becomes `Npm`.
- Text is not normalized: a decomposed `é` hashes differently from a composed one. A decomposed kana (`か` + `゙`, as macOS writes file names) is two words, so a title can start on the mark or, under a max length, be the mark alone.
- Under a max length the title leaves words out, so it can read like a telegram or lose a word that mattered ("Memory limit for exceeded"). Under some 20 characters it is often a fragment.
- Outside English and Ukrainian it has only seen synthetic messages, and more titles stop early or miss a word ("Dark Mode zu"). Its idea of a good title comes from one developer's habits.
