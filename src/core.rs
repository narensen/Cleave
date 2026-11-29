//! Core plan types and path predicates inlined for standalone compilation.

use serde::{Deserialize, Serialize};

pub type PageId = String;
pub type DictKey = String;

pub fn valid_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 64
        && key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ContractFile {
    pub path: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub phase: usize,
}

impl ContractFile {
    pub fn is_test(&self) -> bool {
        is_test_path(&self.path)
    }
}

/// Exact test-path classifier (`cart.test.ts`, `cart.spec.js`, `test_cart.py`,
/// `cart_test.py`, `cart_test.go`, or files under `tests`/`__tests__`/`test`/`spec`).
pub fn is_test_path(path: &str) -> bool {
    let path = path.trim_start_matches("./");
    let name = path.rsplit('/').next().unwrap_or(path);
    if matches!(name, "conftest.py" | "__init__.py" | "mod.rs") || !name.contains('.') {
        return false;
    }
    name.contains(".test.")
        || name.contains(".spec.")
        || (name.starts_with("test_") && name.ends_with(".py"))
        || name.ends_with("_test.py")
        || name.ends_with("_test.go")
        || path
            .split('/')
            .rev()
            .skip(1)
            .any(|dir| matches!(dir, "tests" | "__tests__" | "test" | "spec"))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectKind {
    #[default]
    Web,
    Library,
    Cli,
    Server,
    Migration,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PhaseSketch {
    pub id: String,
    pub goal: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub delivers: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub interfaces: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub test: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub needs: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkUnit {
    pub id: String,
    pub owned_glob: String,
    pub brief: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub context: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub done: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
}

pub const MAX_UNITS: usize = 16;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PagePlan {
    pub id: PageId,
    #[serde(default)]
    pub route: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ui: Option<bool>,
    #[serde(default)]
    pub owned_glob: String,
    #[serde(default)]
    pub cites: Vec<DictKey>,
    #[serde(default)]
    pub brief: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub context: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub done: String,
    #[serde(default, alias = "parts", alias = "workers", skip_serializing_if = "Vec::is_empty")]
    pub units: Vec<WorkUnit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skills: Vec<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub phase: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub difficulty: Option<String>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl PagePlan {
    pub fn work_units(&self) -> Vec<WorkUnit> {
        if units_disjoint(&self.units) {
            return self.units.clone();
        }
        vec![WorkUnit {
            id: self.id.clone(),
            owned_glob: self.owned_glob.clone(),
            brief: self.brief.clone(),
            context: self.context.clone(),
            done: self.done.clone(),
            depends_on: self.depends_on.clone(),
        }]
    }
}

pub fn units_disjoint(units: &[WorkUnit]) -> bool {
    if units.len() < 2 || units.len() > MAX_UNITS {
        return false;
    }
    let mut ids = std::collections::BTreeSet::new();
    if !units.iter().all(|u| {
        valid_key(&u.id)
            && ids.insert(u.id.as_str())
            && !u.owned_glob.trim().is_empty()
            && !u.brief.trim().is_empty()
    }) {
        return false;
    }
    let alts: Vec<Vec<String>> = units
        .iter()
        .map(|u| glob_alternatives(&u.owned_glob))
        .collect();
    if alts
        .iter()
        .flatten()
        .any(|g| g.starts_with('/') || g.split('/').any(|c| c == ".."))
    {
        return false;
    }
    for (i, a) in alts.iter().enumerate() {
        for b in &alts[i + 1..] {
            if a.iter()
                .any(|x| b.iter().any(|y| globs_may_overlap(x, y)))
            {
                return false;
            }
        }
    }
    true
}

pub fn glob_alternatives(glob: &str) -> Vec<String> {
    let glob = glob.trim();
    if let Some(inner) = glob.strip_prefix('{').and_then(|g| g.strip_suffix('}'))
        && !inner.contains(['{', '}'])
    {
        return inner.split(',').map(|g| g.trim().to_string()).collect();
    }
    vec![glob.to_string()]
}

fn globs_may_overlap(a: &str, b: &str) -> bool {
    let meta = |g: &str| g.find(['*', '?', '[', '{']);
    match (meta(a), meta(b)) {
        (None, None) => a == b,
        (None, Some(_)) => !literal_cannot_match(a, b),
        (Some(_), None) => !literal_cannot_match(b, a),
        (Some(i), Some(j)) => {
            let (pa, pb) = (&a[..i], &b[..j]);
            pa.starts_with(pb) || pb.starts_with(pa)
        }
    }
}

fn literal_cannot_match(path: &str, glob: &str) -> bool {
    let at = glob.find(['*', '?', '[', '{']).unwrap_or(glob.len());
    let prefix = &glob[..at];
    !(path.starts_with(prefix) || prefix.starts_with(path))
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub tokens: u64,
    pub usd: f64,
    #[serde(default)]
    pub cache_read: u64,
    #[serde(default)]
    pub priced: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResearchNote {
    pub decision: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub version: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    #[serde(default)]
    pub kind: ProjectKind,
    #[serde(default, alias = "overview", skip_serializing_if = "String::is_empty")]
    pub summary: String,
    pub contracts: Vec<ContractFile>,
    #[serde(alias = "units", alias = "workers")]
    pub pages: Vec<PagePlan>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub phases: Vec<PhaseSketch>,
    pub estimate: Estimate,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub design: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub research: Vec<ResearchNote>,
}

impl Plan {
    pub fn is_ui(&self, page: &PagePlan) -> bool {
        page.ui.unwrap_or(self.kind == ProjectKind::Web)
    }
}

/// True when `path` refers to `.cleave` itself or any file inside `.cleave/`.
pub fn is_cleave_path(path: &str) -> bool {
    let norm = path.replace('\\', "/");
    let trimmed = norm.trim_start_matches("./").trim_end_matches('/');
    trimmed == ".cleave" || trimmed.starts_with(".cleave/")
}
