//! Wisp-compatible function tests for Wispy: discovery never runs top-level code.
use crate::{Config, Session, MAX_SOURCE_BYTES};
use ruff_python_ast::Stmt;
use std::collections::HashSet;
use wisp_runtime::testing::{finish, new_context, TestResult};
use wisp_syntax::{Diag, Span};

/// Call on a sufficiently sized embedding thread (e.g. inside with_session_config).
/// Each test receives a separate VM and a fresh host-owned observation budget.
pub fn run(file: &str, source: &str, config: &Config) -> Result<Vec<TestResult>, String> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err("Python source limit exceeded".into());
    }
    crate::policy::validate(source)?;
    let parsed = ruff_python_parser::parse_module(source).map_err(|e| e.to_string())?;
    let mut names = HashSet::new();
    let mut tests = vec![];
    let mut definitions = String::new();
    for statement in &parsed.syntax().body {
        if let Stmt::FunctionDef(function) = statement {
            let name = function.name.as_str();
            if !names.insert(name.to_owned()) {
                return Err(format!("duplicate function {name}"));
            }
            if name.starts_with("test_") {
                let p = &function.parameters;
                if p.len() != 1
                    || p.vararg.is_some()
                    || p.kwarg.is_some()
                    || !p.kwonlyargs.is_empty()
                    || p.iter_non_variadic_params().any(|p| p.default.is_some())
                {
                    return Err(format!("test {name} must take one context argument"));
                }
                tests.push(name.to_owned());
            }
            let range = function.range;
            definitions.push_str(&source[usize::from(range.start())..usize::from(range.end())]);
            definitions.push('\n');
        }
    }
    if tests.is_empty() {
        return Err("no test_ functions found".into());
    }
    let mut results = vec![];
    for name in tests {
        let mut session = Session::with_config(config.clone())?;
        session.execute(&definitions)?;
        let (context, state) = new_context(file, &name);
        session.set_value("wispy_test_context", context)?;
        let error = session
            .execute(&format!("{name}(wispy_test_context)"))
            .err()
            .map(|message| {
                let code = if message.contains("E-TEST-SKIP:") {
                    "E-TEST-SKIP"
                } else {
                    "E-TEST-FAIL"
                };
                Diag::new(code, message, Span::new(0, 0))
            });
        results.push(finish(
            &name,
            session.output().to_owned(),
            session.observations_used(),
            &state,
            error,
        ));
    }
    Ok(results)
}

pub fn check(source: &str) -> Result<(), String> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err("Python source limit exceeded".into());
    }
    crate::policy::validate(source)
}
