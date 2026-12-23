//! Checks the Rust inference against what the int8 model in PyTorch gives (model/fixtures.json).

#[test]
fn matches_the_int8_model_in_pytorch() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../model/fixtures.json");
    let Ok(raw) = std::fs::read_to_string(path) else { return }; // not in a published crate
    let cases: serde_json::Value = serde_json::from_str(&raw).unwrap();
    for c in cases.as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        assert_eq!(chat_title::title(text), c["title"].as_str().unwrap(), "{text}");
        for (got, want) in chat_title::scores(text).iter().zip(c["scores"].as_array().unwrap()) {
            assert!((got - want.as_f64().unwrap() as f32).abs() < 2e-3, "{text}: {got} vs {want}");
        }
    }
}
