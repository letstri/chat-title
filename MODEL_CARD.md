# Model card

## What it does

Given the first message of a chat with a coding agent, it returns a short title copied from the message: up to six words, or up to twelve characters in Chinese and Japanese. It is built for a chat list, not for summaries. It works on text in any script.

## Data

The teacher was Claude Haiku. For each message it wrote a title using only words copied from the message, in their order. Rows whose title could not be matched back to the message's words were dropped (2–3%). The labels are per-word "kept / not kept" marks.

- **Real:** 1,208 messages that one developer sent to Claude Code, in Ukrainian and English. These are private and **not published**: only the trained weights are.
- **Synthetic, English and Ukrainian:** 6,587 messages written by Claude Haiku. Some were written by topic and style; others imitate the real messages in the training split, never those in the test split.
- **Synthetic, 40 languages:** 4,653 messages written by Claude Haiku in the voice of the real messages, about 115 per language. The languages are English, Ukrainian, Russian, Polish, Czech, German, Dutch, French, Spanish, Portuguese, Italian, Romanian, Hungarian, Swedish, Finnish, Greek, Turkish, Arabic, Hebrew, Persian, Hindi, Bengali, Urdu, Tamil, Simplified and Traditional Chinese, Japanese, Korean, Vietnamese, Thai, Indonesian, Malay, Filipino, Swahili, Georgian, Armenian, Kazakh, Serbian, Bulgarian and Lithuanian.

## Results

All numbers are word-level F1 against the teacher's titles, for the shipped int8 model.

| Test set | First words that fit | This model |
|---|---|---|
| 201 held-out real messages (Ukrainian, English) | 0.52 | **0.69** |
| 762 held-out synthetic messages in 40 languages | 0.63 | **0.72** |

On the real set, the teacher scored 0.82 against a second labelling run of its own. That is roughly the ceiling for this measure.

Per language, with 16–21 test messages each (so ±0.1 is noise):

| F1 | Languages |
|---|---|
| ≥ 0.75 | Malay, Russian, Serbian, Armenian, Thai, Ukrainian, Kazakh, Swahili, Finnish, Korean, Turkish, Romanian, Polish, Indonesian, Bulgarian, Lithuanian, Vietnamese, English |
| 0.65–0.75 | Tamil, Georgian, Persian, Spanish, Hungarian, Dutch, Hindi, Arabic, French, Portuguese, Filipino, Greek, Swedish, Hebrew |
| < 0.65 | Czech, Simplified Chinese, Traditional Chinese, Urdu, Italian, Bengali, German, Japanese |

## Limits

- It can only copy words, so it cannot change a word's form or reword a long phrase. In German, a title can lose the verb that a sentence puts last.
- A title sometimes ends on a dangling word ("Add a Settings page to").
- Thai, Lao, Khmer and Burmese are written without spaces between words, but their characters combine, so they are not split into characters. The model picks whole space-separated phrases there.
- Text is not normalized: a decomposed `é` hashes differently from a composed one.
- Outside English and Ukrainian it has only seen synthetic messages. Its idea of a good title comes from one developer's habits.
