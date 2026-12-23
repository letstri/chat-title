//! Checks the Rust inference against what the int8 model in PyTorch gives (model/fixtures.json).

#[test]
fn matches_the_int8_model_in_pytorch() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../model/fixtures.json");
    let Ok(raw) = std::fs::read_to_string(path) else { return }; // not in a published crate
    let cases: serde_json::Value = serde_json::from_str(&raw).unwrap();
    for c in cases.as_array().unwrap() {
        let text = c["text"].as_str().unwrap();
        let images: Vec<&str> = c["images"].as_array().unwrap().iter().map(|i| i.as_str().unwrap()).collect();
        assert_eq!(chat_title::title_with_images(text, &images), c["title"].as_str().unwrap(), "{text}");
        let scores = chat_title::scores(text, &images);
        assert_eq!(scores.len(), c["scores"].as_array().unwrap().len(), "{text}");
        for (got, want) in scores.iter().zip(c["scores"].as_array().unwrap()) {
            assert!((got - want.as_f64().unwrap() as f32).abs() < 2e-3, "{text}: {got} vs {want}");
        }
    }
}
