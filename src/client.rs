//! High-level, stateful Rust client for repository context management.
//!
//! Keeps `.cleave/index.sqlite` node and edge graphs resident in memory and
//! automatically refreshes whenever the on-disk index changes.
//!
//! ```no_run
//! use cleave::{Cleave, ContextOptions};
//!
//! # fn main() -> anyhow::Result<()> {
//! let mut ctx = Cleave::open(".")?;
//! let files = ctx.locate("authentication middleware", 10)?;
//! let bundle = ctx.context("verify_jwt_token", ContextOptions::default())?;
//! println!("{} ({:.1}% tokens saved)", bundle.text, bundle.result.stats.saved_pct);
//! # Ok(())
//! # }
//! ```

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use anyhow::Context as _;
use serde::{Deserialize, Serialize};

use crate::model::{CLEAVE_DIR, Edge, Node};
use crate::query::{SourceSlice, read_node_source_slice};
use crate::retrieval::{
    DEFAULT_SMART_CONTEXT_BUDGET, FederatedHit, ImpactResult, SmartContextResult, TaintResult,
    blast_radius_with_graph, federated_search_graphs, smart_context_with_graph,
    trace_taint_with_graph,
};
use crate::search::{FileHit, SearchConfig, hybrid_locate_files_in_tree_with_config};
use crate::store::CleaveDb;
use crate::update::{BuildReport, UpdateReport, build, update_files, verify_all};

/// Options controlling budgeted context assembly in [`Cleave::context`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextOptions {
    /// Maximum character budget for the assembled context (default: 4,800 chars ≈ 1,200 tokens).
    pub budget_chars: usize,
    /// Graph BFS depth for dependency signatures around focus symbols (default: 2).
    pub depth: usize,
    /// Include affected test symbols when discovered via graph edges (default: true).
    pub include_tests: bool,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            budget_chars: DEFAULT_SMART_CONTEXT_BUDGET,
            depth: 2,
            include_tests: true,
        }
    }
}

impl ContextOptions {
    pub fn with_budget(mut self, budget_chars: usize) -> Self {
        self.budget_chars = budget_chars;
        self
    }

    pub fn with_depth(mut self, depth: usize) -> Self {
        self.depth = depth;
        self
    }

    pub fn include_tests(mut self, include_tests: bool) -> Self {
        self.include_tests = include_tests;
        self
    }
}

/// Assembled context returned by [`Cleave::context`]: structured slices plus rendered prompt text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextBundle {
    pub result: SmartContextResult,
    pub text: String,
}

struct LoadedWorkspace {
    dir: PathBuf,
    label: String,
    index_mtime: Option<SystemTime>,
    nodes: Vec<Node>,
    edges: Vec<Edge>,
}

impl LoadedWorkspace {
    fn sqlite_mtime(dir: &Path) -> Option<SystemTime> {
        std::fs::metadata(dir.join(CLEAVE_DIR).join("index.sqlite"))
            .and_then(|m| m.modified())
            .ok()
    }

    fn load(dir: PathBuf, auto_build: bool) -> anyhow::Result<Self> {
        if auto_build && !dir.join(CLEAVE_DIR).is_dir() {
            build(&dir)?;
        }
        let db = CleaveDb::open_or_rebuild(&dir)?;
        let nodes = db.all_nodes()?;
        let edges = db.all_edges()?;
        let label = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace")
            .to_string();
        Ok(Self {
            index_mtime: Self::sqlite_mtime(&dir),
            dir,
            label,
            nodes,
            edges,
        })
    }

    fn reload_from_db(&mut self) -> anyhow::Result<()> {
        let db = CleaveDb::open_or_rebuild(&self.dir)?;
        self.nodes = db.all_nodes()?;
        self.edges = db.all_edges()?;
        self.index_mtime = Self::sqlite_mtime(&self.dir);
        Ok(())
    }

    fn refresh_if_changed(&mut self) -> anyhow::Result<()> {
        if Self::sqlite_mtime(&self.dir) != self.index_mtime {
            self.reload_from_db()?;
        }
        Ok(())
    }
}

/// High-level stateful client for zero-GPU code localization and budgeted context management.
pub struct Cleave {
    primary: LoadedWorkspace,
    extra: Vec<LoadedWorkspace>,
}

impl Cleave {
    /// Open a repository, building `.cleave/` automatically if it does not yet exist.
    pub fn open(root: impl AsRef<Path>) -> anyhow::Result<Self> {
        let primary = LoadedWorkspace::load(root.as_ref().to_path_buf(), true)?;
        Ok(Self {
            primary,
            extra: Vec::new(),
        })
    }

    /// Build or incrementally refresh a repository and open it for querying.
    pub fn build_and_open(root: impl AsRef<Path>) -> anyhow::Result<(Self, BuildReport)> {
        let report = build(root.as_ref())?;
        let primary = LoadedWorkspace::load(root.as_ref().to_path_buf(), false)?;
        Ok((
            Self {
                primary,
                extra: Vec::new(),
            },
            report,
        ))
    }

    /// Attach an additional workspace for federated symbol search and cross-repo context.
    pub fn with_workspace(mut self, dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let ws = LoadedWorkspace::load(dir.as_ref().to_path_buf(), true)?;
        self.extra.push(ws);
        Ok(self)
    }

    /// Root directory of the primary repository.
    pub fn root(&self) -> &Path {
        &self.primary.dir
    }

    /// Number of indexed AST/file nodes currently resident in memory for the primary repo.
    pub fn node_count(&self) -> usize {
        self.primary.nodes.len()
    }

    /// Number of indexed cross-file edges currently resident in memory for the primary repo.
    pub fn edge_count(&self) -> usize {
        self.primary.edges.len()
    }

    /// Incrementally rebuild `.cleave/` across the primary repository and reload memory caches.
    pub fn reindex(&mut self) -> anyhow::Result<BuildReport> {
        let report = build(&self.primary.dir)?;
        self.primary.reload_from_db()?;
        Ok(report)
    }

    /// Incrementally update a specific set of edited relative paths and reload memory caches.
    pub fn update_files<S: AsRef<str>>(&mut self, rel_paths: &[S]) -> anyhow::Result<UpdateReport> {
        let owned: Vec<String> = rel_paths.iter().map(|s| s.as_ref().to_string()).collect();
        let report = update_files(&self.primary.dir, &owned)?;
        self.primary.reload_from_db()?;
        Ok(report)
    }

    /// Return relative paths whose on-disk content is stale relative to `.cleave/`.
    pub fn verify(&self) -> anyhow::Result<Vec<String>> {
        verify_all(&self.primary.dir)
    }

    fn sync(&mut self) -> anyhow::Result<()> {
        self.primary.refresh_if_changed()?;
        for ws in &mut self.extra {
            ws.refresh_if_changed()?;
        }
        Ok(())
    }

    /// Rank candidate files for a natural-language or identifier query using auto-selected AST+BM25F.
    pub fn locate(&mut self, query: &str, limit: usize) -> anyhow::Result<Vec<FileHit>> {
        self.sync()?;
        let cfg = SearchConfig::for_auto_language(&self.primary.nodes);
        Ok(hybrid_locate_files_in_tree_with_config(
            &self.primary.dir,
            &self.primary.nodes,
            &self.primary.edges,
            query,
            limit,
            cfg,
        ))
    }

    /// Rank candidate files using an explicit [`SearchConfig`].
    pub fn locate_with_config(
        &mut self,
        query: &str,
        limit: usize,
        config: SearchConfig,
    ) -> anyhow::Result<Vec<FileHit>> {
        self.sync()?;
        Ok(hybrid_locate_files_in_tree_with_config(
            &self.primary.dir,
            &self.primary.nodes,
            &self.primary.edges,
            query,
            limit,
            config,
        ))
    }

    /// Assemble a token-budgeted context slice (focus symbols + 1–2 hop dependency signatures + tests).
    pub fn context(
        &mut self,
        query: &str,
        options: ContextOptions,
    ) -> anyhow::Result<ContextBundle> {
        self.sync()?;
        let extra_refs: Vec<(&str, &[Node], &[Edge])> = self
            .extra
            .iter()
            .map(|w| (w.label.as_str(), w.nodes.as_slice(), w.edges.as_slice()))
            .collect();
        let (result, text) = smart_context_with_graph(
            &self.primary.dir,
            &self.primary.nodes,
            &self.primary.edges,
            query,
            options.budget_chars,
            options.depth,
            options.include_tests,
            &extra_refs,
        )?;
        Ok(ContextBundle { result, text })
    }

    /// Search ranked AST symbols across the primary repository and any attached workspaces.
    pub fn search(&mut self, query: &str, limit: usize) -> anyhow::Result<Vec<FederatedHit>> {
        self.sync()?;
        let mut ws_refs: Vec<(&str, &[Node], &[Edge])> = Vec::with_capacity(1 + self.extra.len());
        ws_refs.push((
            self.primary.label.as_str(),
            self.primary.nodes.as_slice(),
            self.primary.edges.as_slice(),
        ));
        for w in &self.extra {
            ws_refs.push((w.label.as_str(), w.nodes.as_slice(), w.edges.as_slice()));
        }
        let (hits, _) = federated_search_graphs(&ws_refs, query, limit)?;
        Ok(hits)
    }

    /// Compute reverse transitive callers, entrypoints, and affected tests for a target symbol/file.
    pub fn impact(
        &mut self,
        target: &str,
        depth: usize,
        limit: usize,
    ) -> anyhow::Result<ImpactResult> {
        self.sync()?;
        let (res, _) =
            blast_radius_with_graph(&self.primary.nodes, &self.primary.edges, target, depth, limit)?;
        Ok(res)
    }

    /// Run lightweight static source-to-sink taint tracing over the call graph.
    pub fn taint(&mut self, target: Option<&str>, depth: usize) -> anyhow::Result<TaintResult> {
        self.sync()?;
        let (res, _) = trace_taint_with_graph(
            &self.primary.dir,
            &self.primary.nodes,
            &self.primary.edges,
            target,
            depth,
        )?;
        Ok(res)
    }

    /// Read the exact source line span for a symbol node ID.
    pub fn source(&mut self, symbol_id: &str) -> anyhow::Result<SourceSlice> {
        self.sync()?;
        let node = self
            .primary
            .nodes
            .iter()
            .find(|n| n.id == symbol_id)
            .with_context(|| format!("unknown symbol id `{symbol_id}`"))?;
        read_node_source_slice(&self.primary.dir, node)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleave_client_end_to_end_context_management() {
        let root = std::env::temp_dir().join(format!(
            "cleave_client_test_{}",
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/auth.py"),
            "def verify_jwt_token(token: str) -> bool:\n    return token.startswith('Bearer ')\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/routes.py"),
            "from src.auth import verify_jwt_token\n\ndef handle_login(req):\n    return verify_jwt_token(req)\n",
        )
        .unwrap();

        let (mut ctx, report) = Cleave::build_and_open(&root).unwrap();
        assert_eq!(report.total_files, 2);
        assert!(ctx.node_count() >= 4);

        let files = ctx.locate("verify_jwt_token", 5).unwrap();
        assert!(!files.is_empty());
        assert_eq!(files[0].path, "src/auth.py");

        let bundle = ctx
            .context("verify_jwt_token", ContextOptions::default().with_budget(2000))
            .unwrap();
        assert!(!bundle.result.focus.is_empty());
        assert!(bundle.text.contains("verify_jwt_token"));

        let hits = ctx.search("handle_login", 5).unwrap();
        assert!(hits.iter().any(|h| h.hit.node.name == "handle_login"));

        let impact = ctx.impact("verify_jwt_token", 2, 10).unwrap();
        assert!(!impact.target.is_empty());

        std::fs::write(
            root.join("src/billing.py"),
            "def calculate_tax(amount: float) -> float:\n    return amount * 0.08\n",
        )
        .unwrap();
        let upd = ctx.update_files(&["src/billing.py"]).unwrap();
        assert_eq!(upd.updated, vec!["src/billing.py"]);
        let files2 = ctx.locate("calculate_tax", 5).unwrap();
        assert_eq!(files2[0].path, "src/billing.py");

        let _ = std::fs::remove_dir_all(&root);
    }
}
