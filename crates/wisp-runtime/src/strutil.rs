//! String manipulation, glob matching, and plain-text file I/O utilities.

use crate::builtins::{cell_strings, num, string};
use crate::interp::{err, Interp, R};
use crate::tensor::Tensor;
use crate::value::Value;
use std::fs;
use std::io::Write;
use std::path::Path;
use wisp_syntax::Span;

pub const NAMES: &[&str] = &[
    "lower",
    "upper",
    "strtrim",
    "strsplit",
    "strjoin",
    "substr",
    "strlen",
    "strfind",
    "str2double",
    "strrepeat",
    "strmatch_glob",
    "str_between",
    "strcmpi",
    "strncmp",
    "strncmpi",
    "strorder",
    "readtext",
    "writetext",
    "readlines",
    "writelines",
];

/// Wildcard glob matcher supporting `*` (0+ chars) and `?` (single char), Unicode-safe.
fn glob_match(text: &str, pat: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pat.chars().collect();
    let (mut ti, mut pi) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            ti += 1;
            pi += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

pub(crate) fn call(
    it: &mut Interp,
    name: &str,
    a: &[Value],
    span: Span,
    _nargout: usize,
) -> R<Vec<Value>> {
    let one = |v: Value| Ok(vec![v]);
    match name {
        "lower" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "lower(s) needs 1 argument", span));
            }
            let s = string(&a[0], span, "string")?;
            one(Value::str(s.to_lowercase()))
        }
        "upper" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "upper(s) needs 1 argument", span));
            }
            let s = string(&a[0], span, "string")?;
            one(Value::str(s.to_uppercase()))
        }
        "strtrim" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "strtrim(s) needs 1 argument", span));
            }
            let s = string(&a[0], span, "string")?;
            one(Value::str(s.trim()))
        }
        "strlen" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "strlen(s) needs 1 argument", span));
            }
            let s = string(&a[0], span, "string")?;
            one(Value::num(s.chars().count() as f64))
        }
        "strsplit" => {
            if a.is_empty() || a.len() > 2 {
                return Err(err("E-ARGS", "strsplit(s, [delim]) needs 1 or 2 arguments", span));
            }
            let s = string(&a[0], span, "string")?;
            let parts: Vec<Value> = if a.len() == 1 {
                s.split_whitespace().map(Value::str).collect()
            } else {
                let delim = string(&a[1], span, "delimiter")?;
                if delim.is_empty() {
                    s.chars().map(|c| Value::str(c.to_string())).collect()
                } else {
                    s.split(delim.as_str()).map(Value::str).collect()
                }
            };
            one(Value::cell(parts))
        }
        "strjoin" => {
            if a.is_empty() || a.len() > 2 {
                return Err(err("E-ARGS", "strjoin(cell, [delim]) needs 1 or 2 arguments", span));
            }
            let items = cell_strings(&a[0], span, "cell of strings")?;
            let delim = if a.len() == 2 {
                string(&a[1], span, "delimiter")?
            } else {
                " ".to_string()
            };
            one(Value::str(items.join(&delim)))
        }
        "substr" => {
            if a.len() < 2 || a.len() > 3 {
                return Err(err("E-ARGS", "substr(s, start, [len]) needs 2 or 3 arguments", span));
            }
            let s = string(&a[0], span, "string")?;
            let start_f = num(it, &a[1], span, "start")?;
            let chars: Vec<char> = s.chars().collect();
            let start = if start_f < 0.0 {
                (chars.len() as isize + start_f as isize).max(0) as usize
            } else {
                (start_f as usize).min(chars.len())
            };
            let end = if a.len() == 3 {
                let len = num(it, &a[2], span, "len")?.max(0.0) as usize;
                start.saturating_add(len).min(chars.len())
            } else {
                chars.len()
            };
            let slice: String = chars[start..end].iter().collect();
            one(Value::str(slice))
        }
        "strfind" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "strfind(s, sub) needs 2 arguments", span));
            }
            let s = string(&a[0], span, "string")?;
            let sub = string(&a[1], span, "substring")?;
            if sub.is_empty() {
                return one(Value::Arr(Tensor::row(Vec::new())));
            }
            // Return 0-based Unicode character indices of all matches
            let s_chars: Vec<char> = s.chars().collect();
            let sub_chars: Vec<char> = sub.chars().collect();
            let mut idxs = Vec::new();
            if sub_chars.len() <= s_chars.len() {
                for i in 0..=(s_chars.len() - sub_chars.len()) {
                    if s_chars[i..i + sub_chars.len()] == sub_chars[..] {
                        idxs.push(i as f64);
                    }
                }
            }
            one(Value::Arr(Tensor::row(idxs)))
        }
        "str2double" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "str2double(s) needs 1 argument", span));
            }
            let s = string(&a[0], span, "string")?;
            let v = s.trim().parse::<f64>().unwrap_or(f64::NAN);
            one(Value::num(v))
        }
        "strrepeat" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "strrepeat(s, n) needs 2 arguments", span));
            }
            let s = string(&a[0], span, "string")?;
            let n = num(it, &a[1], span, "count")?.max(0.0) as usize;
            one(Value::str(s.repeat(n)))
        }
        "strmatch_glob" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "strmatch_glob(s, pattern) needs 2 arguments", span));
            }
            let s = string(&a[0], span, "string")?;
            let pat = string(&a[1], span, "pattern")?;
            one(Value::boolean(glob_match(&s, &pat)))
        }
        "str_between" => {
            if a.len() != 3 {
                return Err(err(
                    "E-ARGS",
                    "str_between(s, start_marker, end_marker) needs 3 arguments",
                    span,
                ));
            }
            let s = string(&a[0], span, "string")?;
            let start_m = string(&a[1], span, "start_marker")?;
            let end_m = string(&a[2], span, "end_marker")?;
            let out = if let Some(i) = s.find(start_m.as_str()) {
                let rest = &s[i + start_m.len()..];
                if let Some(j) = rest.find(end_m.as_str()) {
                    rest[..j].to_string()
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            one(Value::str(out))
        }
        "strcmpi" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "strcmpi(a, b) needs 2 arguments", span));
            }
            let s1 = string(&a[0], span, "first string")?;
            let s2 = string(&a[1], span, "second string")?;
            one(Value::boolean(s1.to_lowercase() == s2.to_lowercase()))
        }
        "strncmp" => {
            if a.len() != 3 {
                return Err(err("E-ARGS", "strncmp(a, b, n) needs 3 arguments", span));
            }
            let s1 = string(&a[0], span, "first string")?;
            let s2 = string(&a[1], span, "second string")?;
            let n = num(it, &a[2], span, "n")?.max(0.0) as usize;
            let p1: String = s1.chars().take(n).collect();
            let p2: String = s2.chars().take(n).collect();
            one(Value::boolean(p1 == p2))
        }
        "strncmpi" => {
            if a.len() != 3 {
                return Err(err("E-ARGS", "strncmpi(a, b, n) needs 3 arguments", span));
            }
            let s1 = string(&a[0], span, "first string")?;
            let s2 = string(&a[1], span, "second string")?;
            let n = num(it, &a[2], span, "n")?.max(0.0) as usize;
            let p1: String = s1.chars().take(n).collect();
            let p2: String = s2.chars().take(n).collect();
            one(Value::boolean(p1.to_lowercase() == p2.to_lowercase()))
        }
        "strorder" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "strorder(a, b) needs 2 arguments", span));
            }
            let s1 = string(&a[0], span, "first string")?;
            let s2 = string(&a[1], span, "second string")?;
            let ord = match s1.cmp(&s2) {
                std::cmp::Ordering::Less => -1.0,
                std::cmp::Ordering::Equal => 0.0,
                std::cmp::Ordering::Greater => 1.0,
            };
            one(Value::num(ord))
        }
        "readtext" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "readtext(path) needs 1 argument", span));
            }
            let path = string(&a[0], span, "path")?;
            let text = fs::read_to_string(&path)
                .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            one(Value::str(text))
        }
        "writetext" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "writetext(path, s) needs 2 arguments", span));
            }
            let path = string(&a[0], span, "path")?;
            let s = string(&a[1], span, "text")?;
            if let Some(parent) = Path::new(&path).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
                }
            }
            fs::write(&path, s.as_bytes())
                .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            one(Value::num(s.len() as f64))
        }
        "readlines" => {
            if a.len() != 1 {
                return Err(err("E-ARGS", "readlines(path) needs 1 argument", span));
            }
            let path = string(&a[0], span, "path")?;
            let text = fs::read_to_string(&path)
                .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            let lines: Vec<Value> = text.lines().map(Value::str).collect();
            one(Value::cell(lines))
        }
        "writelines" => {
            if a.len() != 2 {
                return Err(err("E-ARGS", "writelines(path, cell_of_strs) needs 2 arguments", span));
            }
            let path = string(&a[0], span, "path")?;
            let lines = cell_strings(&a[1], span, "lines")?;
            if let Some(parent) = Path::new(&path).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
                }
            }
            let mut f = fs::File::create(&path)
                .map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            for l in &lines {
                writeln!(f, "{l}").map_err(|e| err("E-IO", format!("{path}: {e}"), span))?;
            }
            one(Value::num(lines.len() as f64))
        }
        _ => unreachable!(),
    }
}
