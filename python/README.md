# chat-title for Python

A tiny model that names a chat from its first message, in any language, and from the text in its screenshots. Pure Python, no dependencies, about 75 ms a title.

```sh
pip install git+https://github.com/letstri/chat-title@v0.7.0#subdirectory=python
```

```python
from chat_title import title

title("Add a Settings page to this app: a nav link, a page with a theme choice and a save button.")
# "Add a Settings page"

# With the text OCR reads off a screenshot, one string an image:
title("[Image #1] що це?", ["Settings\nBilling\nPayment failed\nYour card was declined. Update your payment method to keep your plan."])
# "Your card was declined Update your payment"

title("  ...  ")
# "" (no words: fall back to your own title)

# Settings: a cap of 24 characters, never a cut word.
title("чому не відкривається модалка після логіну? глянь LoginForm.tsx", max_length=24)
# "Не відкривається модалка"

# At least 12 characters where the message has them; a lower max_length wins.
title("fix the build", min_length=12)
# "Fix the build"
```

How it works, its numbers and its limits: https://github.com/letstri/chat-title
