# chat-title for JavaScript

A tiny model that names a chat from its first message, in any language. No dependencies; Node, Deno, Bun and browsers; about 2 ms a title.

```sh
pnpm add "github:letstri/chat-title#v0.3.0&path:/js"
```

```js
import { title } from "chat-title";

title("Add a Settings page to this app: a nav link, a page with a theme choice and a save button.")
// "Add a Settings page to"
title("  ...  ")
// "" (no words: fall back to your own title)
```

How it works, its numbers and its limits: https://github.com/letstri/chat-title
