# Model card

## What it does

Given the first message of a chat with a coding agent, it returns a short title of one to six words copied from the message. It is built for a chat list, not for summaries.

## Data

The teacher was Claude Haiku. For each message it wrote a title using only words copied from the message, in their order. Rows whose title could not be matched back to the message's words were dropped (about 1%). The labels are per-word "kept / not kept" marks.

- 1,208 real messages that one developer sent to Claude Code, in Ukrainian and English. These are private and **not published**: only the trained weights are.
- 6,586 synthetic messages written by Claude Haiku. Some were written by topic and style; others imitate the real messages in the training split, never those in the test split.

## Results

On the 201 held-out real messages, measured as word-level F1 against the teacher's titles:

| | F1 |
|---|---|
| The first six words | 0.52 |
| This model, int8 | 0.70 |
| The teacher against itself (a second labelling run) | 0.82 |

## Limits

- It can only copy words, so it cannot change a word's form or reword a long phrase.
- A title sometimes ends on a dangling word ("Add a Settings page to").
- Its idea of a good title comes from one developer's habits.
- It knows Latin and Cyrillic casing only. Other scripts still get titles, but shape features treat them as caseless.
