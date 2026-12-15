use std::{env, fs, process::ExitCode};

use rillml_intelligence_wasm_probe::execute;

fn run() -> Result<(), String> {
    let mut args = env::args_os();
    let program = args.next().unwrap_or_default();
    let input_path = args
        .next()
        .ok_or_else(|| format!("usage: {} <input.json>", program.to_string_lossy()))?;
    if args.next().is_some() {
        return Err("expected exactly one input path".into());
    }
    let input = fs::read(&input_path)
        .map_err(|error| format!("read {}: {error}", input_path.to_string_lossy()))?;
    let output = execute(&input)?;
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    use std::io::Write;
    lock.write_all(&output)
        .map_err(|error| format!("write stdout: {error}"))?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("native probe error: {error}");
            ExitCode::FAILURE
        }
    }
}
