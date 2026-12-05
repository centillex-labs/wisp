use std::{
    fs::File,
    io::{BufRead, Read, Write},
};
use wisp_python::{Config, Session, MAX_SOURCE_BYTES};

const HELP: &str = "usage: wisp [python|wispy] <script.py> [--policy FILE] [--budget N] [--log FILE]\n       wisp python-kernel [setup.py] [--policy FILE] [--budget N] [--log FILE] [--transcript FILE] [--resume FILE]\n       wisp test <suite.py> [--policy FILE] [--budget N]\n       wisp check <script.py>\n\nPolicy is trusted host JSON. Without grants, filesystem, HF and native compilation are denied.\n";
fn bounded_read(reader: impl Read) -> Result<String, String> {
    let mut source = String::new();
    reader
        .take(MAX_SOURCE_BYTES as u64 + 1)
        .read_to_string(&mut source)
        .map_err(|e| e.to_string())?;
    if source.len() > MAX_SOURCE_BYTES {
        return Err("Python source limit exceeded".into());
    }
    Ok(source)
}
fn read(path: &str) -> Result<String, String> {
    bounded_read(File::open(path).map_err(|e| format!("{path}: {e}"))?)
}
fn append_file(path: Option<&String>) -> Result<Option<File>, String> {
    path.map(|p| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .map_err(|e| format!("{p}: {e}"))
    })
    .transpose()
}

pub(super) fn run(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{HELP}");
        return Ok(());
    }
    let mut mode = args
        .first()
        .map(String::as_str)
        .unwrap_or("python")
        .to_owned();
    let mut script = None;
    let mut policy = None;
    let mut budget = None;
    let mut log = None;
    let mut transcript = None;
    let mut resume = None;
    let mut iter = args.iter().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--policy" | "--budget" | "--log" | "--transcript" | "--resume" => {
                let value = iter
                    .next()
                    .ok_or_else(|| format!("{arg} needs a value"))?
                    .clone();
                let target = match arg.as_str() {
                    "--policy" => &mut policy,
                    "--budget" => &mut budget,
                    "--log" => &mut log,
                    "--transcript" => &mut transcript,
                    _ => &mut resume,
                };
                if target.replace(value).is_some() {
                    return Err(format!("duplicate option {arg}"));
                }
            }
            "--check" => mode = "python-check".into(),
            value if !value.starts_with('-') && script.is_none() => script = Some(arg.clone()),
            _ => return Err(HELP.into()),
        }
    }
    let kernel = matches!(mode.as_str(), "python-kernel" | "wispy-kernel");
    if !kernel && (resume.is_some() || transcript.is_some()) {
        return Err("transcripts are only supported in kernel mode".into());
    }
    if !kernel && script.is_none() {
        return Err(HELP.into());
    }
    if resume.is_some() && script.is_some() {
        return Err("--resume already replays setup; do not also supply a setup script".into());
    }
    let source = script.as_deref().map(read).transpose()?;
    if mode == "python-check" {
        wisp_python::testing::check(source.as_deref().unwrap())?;
        println!("{}: ok", script.unwrap());
        return Ok(());
    }
    let mut config = policy
        .as_deref()
        .map(|path| {
            read(path).and_then(|s| {
                serde_json::from_str::<Config>(&s).map_err(|e| format!("{path}: {e}"))
            })
        })
        .transpose()?
        .unwrap_or_default();
    if let Some(n) = budget {
        let n = n
            .parse::<u64>()
            .map_err(|_| "--budget needs a nonnegative integer")?;
        config.observation_budget = if policy.is_some() {
            config.observation_budget.min(n)
        } else {
            n
        };
    }
    if mode == "python-test" {
        if log.is_some() {
            return Err("--log is not supported for test suites".into());
        }
        let file = script.unwrap();
        let source = source.unwrap();
        let policy = config.clone();
        return wisp_python::with_session_config(config, move |_| {
            let tests = wisp_python::testing::run(&file, &source, &policy)?;
            let (mut failed, mut skipped) = (0, 0);
            for result in &tests {
                print!("{}", result.output);
                if !result.output.is_empty() && !result.output.ends_with('\n') {
                    println!();
                }
                if !result.failures.is_empty() {
                    failed += 1;
                    println!("FAIL {}", result.name);
                    for e in &result.failures {
                        eprintln!("{}: {}", e.code, e.message);
                    }
                } else if let Some(reason) = &result.skipped {
                    skipped += 1;
                    println!("SKIP {}: {reason}", result.name);
                } else {
                    println!("PASS {}", result.name);
                }
            }
            println!(
                "{} passed, {failed} failed, {skipped} skipped, {} total",
                tests.len() - failed - skipped,
                tests.len()
            );
            if failed > 0 {
                Err(format!("{file}: test suite failed"))
            } else {
                Ok(())
            }
        });
    }
    // Read replay before opening append destinations: replay is a finite snapshot,
    // even if the caller deliberately uses one path for both flags.
    let replay = resume
        .as_deref()
        .map(read_records)
        .transpose()?
        .unwrap_or_default();
    let mut log = append_file(log.as_ref())?;
    let mut transcript = append_file(transcript.as_ref())?;
    wisp_python::with_session_config(config, move |session| {
        let mut logged = 0;
        if let Some(source) = source {
            let result = session.execute(&source);
            write_log(session, &mut log, &mut logged)?;
            if kernel {
                let response = response(session, &result);
                println!("{response}");
                record(&mut transcript, &source, &response)?;
            } else {
                print!("{}", session.output());
            }
            result?;
        }
        for source in replay {
            let result = session.execute(&source);
            write_log(session, &mut log, &mut logged)?;
            result?;
        }
        if kernel {
            kernel_loop(session, &mut log, &mut logged, &mut transcript)
        } else {
            Ok(())
        }
    })
}
fn write_log(session: &Session, log: &mut Option<File>, logged: &mut usize) -> Result<(), String> {
    if let Some(file) = log {
        for event in &session.observation_log()[*logged..] {
            writeln!(file, "{event}").map_err(|e| e.to_string())?;
        }
        file.flush().map_err(|e| e.to_string())?;
    }
    *logged = session.observation_log().len();
    Ok(())
}
fn response(
    session: &Session,
    result: &Result<wisp_python::Execution, String>,
) -> serde_json::Value {
    match result {
        Ok(_) => {
            serde_json::json!({"ok":true,"output":session.output(),"observations_used":session.observations_used()})
        }
        Err(e) => {
            serde_json::json!({"ok":false,"error":e,"output":session.output(),"observations_used":session.observations_used()})
        }
    }
}
fn record(
    file: &mut Option<File>,
    source: &str,
    response: &serde_json::Value,
) -> Result<(), String> {
    if let Some(file) = file {
        writeln!(
            file,
            "{}",
            serde_json::json!({"source":source,"response":response})
        )
        .map_err(|e| e.to_string())?;
        file.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}
fn read_records(path: &str) -> Result<Vec<String>, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut reader = std::io::BufReader::new(file);
    let mut records = vec![];
    loop {
        let mut line = vec![];
        let n = (&mut reader)
            .take(1024 * 1024 + 1)
            .read_until(b'\n', &mut line)
            .map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        if n > 1024 * 1024 || records.len() >= 64 {
            return Err("transcript limit exceeded".into());
        }
        let record: serde_json::Value = serde_json::from_slice(&line).map_err(|e| e.to_string())?;
        if record["response"]["ok"] != true {
            return Err("cannot resume a failed transcript".into());
        }
        records.push(
            record["source"]
                .as_str()
                .ok_or("invalid transcript source")?
                .to_owned(),
        );
    }
    Ok(records)
}
fn kernel_loop(
    session: &mut Session,
    log: &mut Option<File>,
    logged: &mut usize,
    transcript: &mut Option<File>,
) -> Result<(), String> {
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    loop {
        let mut line = vec![];
        let n = (&mut input)
            .take((MAX_SOURCE_BYTES * 6 + 3) as u64)
            .read_until(b'\n', &mut line)
            .map_err(|e| e.to_string())?;
        if n == 0 {
            return Ok(());
        }
        if line.len() > MAX_SOURCE_BYTES * 6 + 2 {
            return Err("Python kernel input limit exceeded".into());
        }
        let source: String = serde_json::from_slice(&line)
            .map_err(|e| format!("expected a JSON source string: {e}"))?;
        let result = session.execute(&source);
        write_log(session, log, logged)?;
        let response = response(session, &result);
        println!("{response}");
        std::io::stdout().flush().map_err(|e| e.to_string())?;
        record(transcript, &source, &response)?;
        result?;
    }
}
