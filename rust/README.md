# chat-title for Rust

A tiny model that names a chat from its first message, in any language. No dependencies, the model compiled in, about 0.4 ms a title.

```toml
[dependencies]
chat-title = { git = "https://github.com/letstri/chat-title", tag = "v0.3.1" }
```

```rust
fn main() {
    let name = chat_title::title("로그인 페이지에서 버튼이 작동하지 않아요, 고쳐주세요");
    assert_eq!(name, "페이지에서 버튼이 작동하지 않아요");
    assert_eq!(chat_title::title("  ...  "), ""); // no words: fall back to your own title
}
```

Try it: `cargo run --example title -- "fix the login redirect after signup"`.

How it works, its numbers and its limits: https://github.com/letstri/chat-title
