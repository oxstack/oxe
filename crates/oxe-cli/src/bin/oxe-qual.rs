#[path = "../qual_cmd.rs"]
mod qual_cmd;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    qual_cmd::run(std::env::args().skip(1), true)
}
