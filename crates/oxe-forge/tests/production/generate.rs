#[path = "../../src/production.rs"]
mod production;
fn main() {
    let mut c = std::process::Command::new(std::env::var("CXX").unwrap());
    let apple = std::env::args().nth(2).as_deref() == Some("apple");
    c.arg("-march=armv8.2-a+dotprod")
        .arg(std::env::args().nth(3).unwrap());
    production::emit(
        ".".as_ref(),
        std::env::args().nth(1).unwrap().as_ref(),
        c,
        apple,
    );
}
