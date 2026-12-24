# chat-title for Rust

A tiny model that names a chat from its first message, in any language, and from the text in its screenshots. No dependencies, the model compiled in, about 1 ms a title.

```toml
[dependencies]
chat-title = { git = "https://github.com/letstri/chat-title", tag = "v0.7.0" }
```

```rust
fn main() {
    let name = chat_title::title("로그인 페이지에서 버튼이 작동하지 않아요, 고쳐주세요");
    assert_eq!(name, "로그인 페이지에서 버튼이 작동하지 않아요");

    // With the text OCR reads off a screenshot, one string an image:
    let terminal = "$ npm run build\n> vite build\nerror during build:\nRollupError: Could not resolve \"./utils/date\" from \"src/pages/Report.tsx\"";
    assert_eq!(chat_title::title_with_images("", &[terminal]), "Could not resolve /utils/date");

    assert_eq!(chat_title::title("  ...  "), ""); // no words: fall back to your own title

    // Settings: a cap of 24 characters, never a cut word; min_length is the floor.
    let options = chat_title::Options::new().max_length(24);
    let short = chat_title::title_with_options("чому не відкривається модалка після логіну? глянь LoginForm.tsx", &[], &options);
    assert_eq!(short, "Не відкривається модалка");
}
```

Try it: `cargo run --example title -- "fix the login redirect after signup"`.

How it works, its numbers and its limits: https://github.com/letstri/chat-title
