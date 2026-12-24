//! Checks the Rust inference against what the int8 model in PyTorch gives (model/fixtures.json).

use chat_title::Options;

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
        let plain = chat_title::title_with_images(text, &images);
        for none in [Options::new(), Options::default(), Options::new().max_length(1000), Options::new().max_length(usize::MAX)] {
            assert_eq!(chat_title::title_with_options(text, &images, &none), plain, "{text}");
        }
        for setting in c["settings"].as_array().unwrap() {
            let length = |name: &str| setting[name].as_u64().map(|n| n as usize);
            let mut options = Options::new();
            options.max_length = length("max_length");
            options.min_length = length("min_length");
            let got = chat_title::title_with_options(text, &images, &options);
            assert_eq!(got, setting["title"].as_str().unwrap(), "{text} with {options:?}");
            assert!(got.chars().count() <= options.max_length.unwrap_or(usize::MAX));
        }
    }
}

#[test]
fn names_sql_and_files_and_hides_secrets() {
    assert_eq!(chat_title::title("SELECT country, SUM(amount) FROM payments GROUP BY country"), "SUM(amount) FROM payments BY country");
    assert_eq!(chat_title::title_with_options("", &[], &Options::new().files(["orders.csv"])), "orders.csv");
    assert!(!chat_title::title("use postgres://admin:hunter2@db.example.com/orders to connect").contains("hunter2"));
}
