# chat-title for Python

A tiny model that names a chat from its first message, in any language. Pure Python, no dependencies, about 27 ms a title.

```sh
pip install git+https://github.com/letstri/chat-title@v0.3.0#subdirectory=python
```

```python
from chat_title import title

title("Add a Settings page to this app: a nav link, a page with a theme choice and a save button.")
# "Add a Settings page to"
title("  ...  ")
# "" (no words: fall back to your own title)
```

How it works, its numbers and its limits: https://github.com/letstri/chat-title
