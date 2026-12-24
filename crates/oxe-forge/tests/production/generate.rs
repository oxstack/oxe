#[path = "../../src/production.rs"]
mod production;
fn main() {
    let mut c = std::process::Command::new(std::env::var("CXX").unwrap());
    let (apple, macho) = match std::env::args().nth(2).as_deref() {
        Some("apple") => (true, false),
        Some("apple-macho") => (true, true),
        Some("oryon") => (false, false),
        _ => panic!("unknown profile"),
    };
    c.arg("-march=armv8.2-a+dotprod")
        .arg(std::env::args().nth(3).unwrap());
    if macho {
        let mut mm=std::process::Command::new(std::env::var("CXX").unwrap());
        mm.args(["-mcpu=apple-m1","-ffp-contract=off"]);
        production::emit_gemm(".".as_ref(),std::env::args().nth(1).unwrap().as_ref(),mm);
    }
    production::emit(
        ".".as_ref(),
        std::env::args().nth(1).unwrap().as_ref(),
        c,
        apple,
        macho,
    );
}
