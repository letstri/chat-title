//! cargo run --example title -- "fix the login redirect after signup"
fn main() {
    let message = std::env::args().skip(1).collect::<Vec<_>>().join(" ");
    let start = std::time::Instant::now();
    let title = chat_title::title(&message);
    eprintln!("{:?}", start.elapsed());
    println!("{title}");
}
