use std::process::ExitCode;

use clap::Parser;

use subforge::{Cli, run};

fn main() -> ExitCode {
    let cli = Cli::parse();

    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("subforge: {error:#}");
            ExitCode::FAILURE
        }
    }
}
