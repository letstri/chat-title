# chat-title for JavaScript

A tiny model that names a chat from its first message, in any language, and from the text in its screenshots. No dependencies; Node, Deno, Bun and browsers; about 2 ms a title.

```sh
npm install chat-title
```

```js
import { title } from "chat-title";

title("Add a Settings page to this app: a nav link, a page with a theme choice and a save button.");
// "Add a Settings page"

// With the text OCR reads off a screenshot, one string an image:
title("[Image #1]", ["localhost:3000\nUnhandled Runtime Error\nTypeError: Cannot read properties of undefined (reading 'map')"]);
// "Cannot read properties of undefined reading map"

title("  ...  ");
// "" (no words: fall back to your own title)

// Settings: a cap of 24 characters, never a cut word. After the images, or in their place.
title("чому не відкривається модалка після логіну? глянь LoginForm.tsx", { maxLength: 24 });
// "Модалка після логіну"

// At least 12 characters where the message has them; a lower maxLength wins.
title("fix the build", { minLength: 12 });
// "Fix the build"
```

How it works, its numbers and its limits: https://github.com/letstri/chat-title
