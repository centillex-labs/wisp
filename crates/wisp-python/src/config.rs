use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// Trusted host policy, never accepted from Python. Paths grant directory access.
/// The default grants no I/O/network/JIT and no observations.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub read_roots: Vec<PathBuf>,
    pub write_roots: Vec<PathBuf>,
    pub environment: BTreeMap<String, String>,
    /// Grants the existing HF client access to its cache, credentials, and network.
    pub allow_huggingface: bool,
    /// Grants LLVM compiler subprocesses, temporary files, and dynamic loading.
    pub allow_native_compile: bool,
    pub observation_budget: u64,
    pub allowed_observations: Vec<String>,
    pub protected_parts: Vec<String>,
    pub forbidden_datasets: Vec<String>,
    pub max_tensor_elements: usize,
    pub max_retained_elements: usize,
    pub max_handles: usize,
    pub max_call_work: usize,
    pub max_total_work: usize,
    pub max_host_calls: usize,
    pub max_trace_events: usize,
    pub execution_seconds: u64,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            read_roots: vec![],
            write_roots: vec![],
            environment: BTreeMap::new(),
            allow_huggingface: false,
            allow_native_compile: false,
            observation_budget: 0,
            allowed_observations: vec![],
            protected_parts: vec![],
            forbidden_datasets: vec![],
            max_tensor_elements: 65_536,
            max_retained_elements: 262_144,
            max_handles: 4096,
            max_call_work: 1_000_000,
            max_total_work: 10_000_000,
            max_host_calls: 1000,
            max_trace_events: 100_000,
            execution_seconds: 2,
        }
    }
}
impl Config {
    pub(crate) fn validate(mut self) -> Result<Self, String> {
        if self.max_tensor_elements == 0
            || self.max_handles == 0
            || self.max_host_calls == 0
            || self.max_trace_events == 0
            || self.execution_seconds == 0
        {
            return Err("Wispy limits must be positive".into());
        }
        for root in self
            .read_roots
            .iter_mut()
            .chain(self.write_roots.iter_mut())
        {
            *root = root
                .canonicalize()
                .map_err(|e| format!("policy directory {}: {e}", root.display()))?;
            if !root.is_dir() {
                return Err("policy roots must be existing directories".into());
            }
        }
        Ok(self)
    }
    pub(crate) fn path(&self, path: &str, write: bool) -> Result<String, String> {
        let p = Path::new(path);
        // Resolve existing targets (including symlinks); resolve the parent for a new file.
        // Reject dangling symlinks rather than following them when the backend opens it.
        let canonical = if p.symlink_metadata().is_ok() {
            p.canonicalize().map_err(|e| e.to_string())?
        } else {
            let parent = p
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            parent
                .canonicalize()
                .map_err(|e| e.to_string())?
                .join(p.file_name().ok_or("expected a file path")?)
        };
        let roots = if write {
            &self.write_roots
        } else {
            &self.read_roots
        };
        if !roots.iter().any(|root| canonical.starts_with(root)) {
            return Err(format!(
                "host policy denies {} access to {}",
                if write { "write" } else { "read" },
                p.display()
            ));
        }
        canonical
            .to_str()
            .map(str::to_owned)
            .ok_or_else(|| "path must be UTF-8".into())
    }
}
