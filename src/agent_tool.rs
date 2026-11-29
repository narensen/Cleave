//! Unified single-tool MCP extension (`cleave_query`) with schema-overhead modes
//! (`CleaveSchemaMode::Slim` vs. `CleaveSchemaMode::Verbose`), language-aware ablation
//! policy (`CleaveAblationPolicy::Auto`), and `mtime`-checked in-memory graph caching.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::SystemTime;

use serde_json::{Value, json};

use crate::model::{CLEAVE_DIR, Edge, Node};
use crate::search::SearchConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CleaveSchemaMode {
    Slim,
    Verbose,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CleaveAblationPolicy {
    Auto,
    Fixed(String),
}

struct CachedGraph {
    root: PathBuf,
    mtime: Option<SystemTime>,
    nodes: Arc<Vec<Node>>,
    edges: Arc<Vec<Edge>>,
}

/// Self-contained unified MCP tool extension exposing `cleave_query` against `.cleave/`.
pub struct CleaveTools {
    root: RwLock<PathBuf>,
    schema_mode: CleaveSchemaMode,
    ablation: CleaveAblationPolicy,
    cache: Arc<RwLock<Option<CachedGraph>>>,
}

impl CleaveTools {
    pub fn new(project: PathBuf) -> Arc<Self> {
        Self::with_options(project, CleaveSchemaMode::Slim, CleaveAblationPolicy::Auto)
    }

    pub fn with_options(
        project: PathBuf,
        schema_mode: CleaveSchemaMode,
        ablation: CleaveAblationPolicy,
    ) -> Arc<Self> {
        Arc::new(Self {
            root: RwLock::new(project),
            schema_mode,
            ablation,
            cache: Arc::new(RwLock::new(None)),
        })
    }

    /// Update the active repository root used by `cleave_query`.
    pub fn set_root(&self, root: PathBuf) {
        *self.root.write().unwrap() = root;
        *self.cache.write().unwrap() = None;
    }

    /// Serialized schema byte size for tool-overhead accounting.
    pub fn schema_bytes(&self) -> usize {
        serde_json::to_vec(&self.tools())
            .map(|v| v.len())
            .unwrap_or(0)
    }

    fn sqlite_mtime(dir: &Path) -> Option<SystemTime> {
        std::fs::metadata(dir.join(CLEAVE_DIR).join("index.sqlite"))
            .and_then(|m| m.modified())
            .ok()
    }

    #[allow(clippy::type_complexity)]
    fn load_graph_cached(
        cache: &Arc<RwLock<Option<CachedGraph>>>,
        root: &Path,
    ) -> anyhow::Result<(Arc<Vec<Node>>, Arc<Vec<Edge>>)> {
        if !root.join(CLEAVE_DIR).is_dir() {
            let _ = crate::build(root);
        }
        let cur_mtime = Self::sqlite_mtime(root);
        {
            let guard = cache.read().unwrap();
            if let Some(c) = guard.as_ref()
                && c.root == root
                && c.mtime == cur_mtime
            {
                return Ok((c.nodes.clone(), c.edges.clone()));
            }
        }
        let db = crate::CleaveDb::open_or_rebuild(root)?;
        let nodes = Arc::new(db.all_nodes()?);
        let edges = Arc::new(db.all_edges()?);
        let updated_mtime = Self::sqlite_mtime(root);
        *cache.write().unwrap() = Some(CachedGraph {
            root: root.to_path_buf(),
            mtime: updated_mtime,
            nodes: nodes.clone(),
            edges: edges.clone(),
        });
        Ok((nodes, edges))
    }

    pub fn tools(&self) -> Vec<Value> {
        match self.schema_mode {
            CleaveSchemaMode::Slim => vec![json!({
                "name": "cleave_query",
                "description": "Query .cleave code graph (locate|smart_context|search|find|node|neighbors|source|impact|taint|batch).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "op": { "type": "string" },
                        "query": { "type": "string" },
                        "id": { "type": "string" },
                        "ids": { "type": "array", "items": { "type": "string" } },
                        "target": { "type": "string" },
                        "budget": { "type": "integer" },
                        "limit": { "type": "integer" },
                        "queries": { "type": "array", "items": { "type": "object" } }
                    }
                }
            })],
            CleaveSchemaMode::Verbose => vec![json!({
                "name": "cleave_query",
                "description": "Query the deterministic local .cleave AST/call/import/inheritance/test code knowledge graph before opening full files on disk. Recommended workflow: call op='locate' with error keywords, class names, or failing symbols to rank top candidate files, then call op='smart_context' to assemble token-budgeted focus bodies alongside 1-hop callers, callees, class bases, contracts, and linked unit tests, or use op='find'/'node'/'neighbors'/'source'/'impact'/'taint'/'batch' to drill into individual node IDs cleanly without reading unrelated files.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "op": {
                            "type": "string",
                            "enum": ["smart_context", "locate", "search", "find", "node", "neighbors", "source", "impact", "blast_radius", "taint", "batch"],
                            "description": "Operation to run against .cleave: 'locate' ranks repository files via field-weighted AST BM25F + whole-token file BM25; 'smart_context' returns token-budgeted focus source slices + 1-hop dependencies; 'search' returns top hybrid symbol hits; 'find' looks up symbol IDs by exact/prefix match; 'node' inspects one symbol; 'neighbors' traverses k-hop edges; 'source' reads exact span lines for id/ids; 'impact'/'blast_radius' traces reverse transitive callers and affected tests; 'taint' traces static source-to-sink chains; 'batch' executes multiple sub-ops in a single round-trip."
                        },
                        "query": { "type": "string", "description": "Natural-language issue description, stack-trace identifier, symbol name, or path pattern used by smart_context, locate, search, find, impact, or taint." },
                        "target": { "type": "string", "description": "Canonical node ID (e.g. py:pkg/mod.py#Class.method), symbol name, or relative file path targeted by impact, blast_radius, or taint analysis." },
                        "id": { "type": "string", "description": "Exact canonical .cleave node ID used by node, neighbors, source, smart_context, or impact." },
                        "ids": { "type": "array", "items": { "type": "string" }, "description": "List of exact .cleave node IDs to fetch atomically in one source call without full-file reads." },
                        "queries": { "type": "array", "items": { "type": "object" }, "description": "Array of sub-operation objects (each containing op and its parameters) to run sequentially in one batched MCP call." },
                        "budget": { "type": "integer", "description": "Character budget controlling total sliced context size for smart_context (default 4800 chars, roughly 1100 tokens)." },
                        "depth": { "type": "integer", "description": "Maximum graph traversal hop depth for smart_context (1-2), impact (default 3), or taint analysis (default 4)." },
                        "include_tests": { "type": "boolean", "description": "Whether smart_context should include 1-hop linked unit tests alongside production dependencies (default true)." },
                        "workspaces": { "type": "array", "items": { "type": "string" }, "description": "Optional additional workspace paths to search during federated multi-repo queries." },
                        "k": { "type": "integer", "description": "Alias for traversal hop depth k in neighbors, impact, or taint operations." },
                        "kinds": { "type": "array", "items": { "type": "string" }, "description": "Edge kinds to follow in neighbors traversal: owns, imports, calls, inherits, implements, contract_of, tests." },
                        "dir": { "type": "string", "enum": ["both", "out", "in"], "description": "Traversal direction for neighbors edge queries ('out' callees, 'in' callers, 'both' bidirectional)." },
                        "limit": { "type": "integer", "description": "Maximum number of ranked files or symbols to return from locate, search, find, or impact." }
                    }
                }
            })],
        }
    }

    pub fn handle_query(&self, args: &Value) -> Value {
        let raw_op = args["op"].as_str().unwrap_or("").trim();
        let op = if raw_op.is_empty() && args.get("queries").and_then(Value::as_array).is_some() {
            "batch".to_string()
        } else {
            raw_op.to_string()
        };
        if op.is_empty() {
            return mcp_err(
                "cleave_query requires `op`: one of `smart_context`, `locate`, `search`, `find`, `node`, `neighbors`, `source`, `impact`, `taint`, or `batch` (with `queries`).",
            );
        }
        let root = self.root.read().unwrap().clone();
        let outcome: anyhow::Result<crate::QueryOutput> = (|| {
            let (nodes, edges) = Self::load_graph_cached(&self.cache, &root)?;
            match op.as_str() {
                "locate" => {
                    let query = args["query"].as_str().unwrap_or("").trim();
                    if query.is_empty() {
                        anyhow::bail!("locate requires `query`");
                    }
                    let limit = args["limit"]
                        .as_u64()
                        .map(|n| (n as usize).clamp(1, 30))
                        .unwrap_or(10);
                    let policy_spec = args.get("ablation").and_then(|v| v.as_str()).map(str::trim);
                    let cfg = match policy_spec {
                        Some("auto") => SearchConfig::for_auto_language(&nodes),
                        Some(spec) => SearchConfig::from_ablation(spec),
                        None => match &self.ablation {
                            CleaveAblationPolicy::Auto => SearchConfig::for_auto_language(&nodes),
                            CleaveAblationPolicy::Fixed(s) => SearchConfig::from_ablation(s),
                        },
                    };
                    let files = crate::hybrid_locate_files_in_tree_with_config(
                        &root, &nodes, &edges, query, limit, cfg,
                    );
                    let mut text = format!("locate `{query}` ({} files):\n", files.len());
                    for f in &files {
                        let _ = writeln!(
                            text,
                            "- {} (score={:.2}, hits={}, top={})",
                            f.path,
                            f.score,
                            f.hit_count,
                            f.top_symbols.join(", ")
                        );
                    }
                    Ok(crate::QueryOutput {
                        json: serde_json::to_value(&files)?,
                        text,
                    })
                }
                "smart_context" => {
                    let query = args["query"]
                        .as_str()
                        .or_else(|| args["id"].as_str())
                        .unwrap_or("")
                        .trim();
                    if query.is_empty() {
                        anyhow::bail!("smart_context requires `query` or `id`");
                    }
                    let budget = args["budget"]
                        .as_u64()
                        .map(|n| n as usize)
                        .unwrap_or(crate::DEFAULT_SMART_CONTEXT_BUDGET);
                    let depth = args["depth"].as_u64().map(|n| n as usize).unwrap_or(2);
                    let include_tests = args["include_tests"].as_bool().unwrap_or(true);
                    let (res, text) = crate::smart_context_with_graph(
                        &root,
                        &nodes,
                        &edges,
                        query,
                        budget,
                        depth,
                        include_tests,
                        &[],
                    )?;
                    Ok(crate::QueryOutput {
                        json: serde_json::to_value(&res)?,
                        text,
                    })
                }
                "search" => {
                    let query = args["query"].as_str().unwrap_or("");
                    let limit = args["limit"].as_u64().map(|n| n as usize).unwrap_or(20);
                    let name = root
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("workspace");
                    let (res, text) = crate::federated_search_graphs(
                        &[(name, nodes.as_slice(), edges.as_slice())],
                        query,
                        limit,
                    )?;
                    Ok(crate::QueryOutput {
                        json: serde_json::to_value(&res)?,
                        text,
                    })
                }
                "impact" | "blast_radius" => {
                    let target = args["target"]
                        .as_str()
                        .or_else(|| args["id"].as_str())
                        .or_else(|| args["query"].as_str())
                        .unwrap_or("")
                        .trim();
                    if target.is_empty() {
                        anyhow::bail!("impact requires `target` or `id`");
                    }
                    let depth = args["depth"]
                        .as_u64()
                        .or_else(|| args["k"].as_u64())
                        .map(|n| n as usize)
                        .unwrap_or(3);
                    let limit = args["limit"].as_u64().map(|n| n as usize).unwrap_or(40);
                    let (res, text) =
                        crate::blast_radius_with_graph(&nodes, &edges, target, depth, limit)?;
                    Ok(crate::QueryOutput {
                        json: serde_json::to_value(&res)?,
                        text,
                    })
                }
                "taint" => {
                    let target = args["target"]
                        .as_str()
                        .or_else(|| args["id"].as_str())
                        .or_else(|| args["query"].as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    let depth = args["depth"]
                        .as_u64()
                        .or_else(|| args["k"].as_u64())
                        .map(|n| n as usize)
                        .unwrap_or(4);
                    let (res, text) =
                        crate::trace_taint_with_graph(&root, &nodes, &edges, target, depth)?;
                    Ok(crate::QueryOutput {
                        json: serde_json::to_value(&res)?,
                        text,
                    })
                }
                other => crate::execute_op(&root, other, args),
            }
        })();

        match outcome {
            Ok(output) => mcp_ok(&output.text),
            Err(err) => mcp_err(&format!("cleave_query failed: {err:#}")),
        }
    }
}

fn mcp_ok(text: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": false,
    })
}

fn mcp_err(text: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_project(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cleave-agent-tool-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn cleave_query_slim_and_verbose_schemas_and_ops_work() {
        let dir = temp_project("fq");
        std::fs::create_dir_all(dir.join("pkg")).unwrap();
        std::fs::write(
            dir.join("pkg/store.py"),
            "class Store:\n    \"\"\"Persists items.\"\"\"\n    def put(self, key: str) -> None:\n        pass\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("pkg/app.py"),
            "from pkg.store import Store\n\ndef handle(s: Store) -> None:\n    \"\"\"Handle request.\"\"\"\n    s.put('k')\n",
        )
        .unwrap();
        crate::build(&dir).unwrap();

        let slim = CleaveTools::with_options(
            dir.clone(),
            CleaveSchemaMode::Slim,
            CleaveAblationPolicy::Auto,
        );
        let verbose = CleaveTools::with_options(
            dir.clone(),
            CleaveSchemaMode::Verbose,
            CleaveAblationPolicy::Auto,
        );
        assert!(slim.schema_bytes() < verbose.schema_bytes());
        assert_eq!(slim.tools()[0]["name"], "cleave_query");
        assert_eq!(verbose.tools()[0]["name"], "cleave_query");

        let found = slim.handle_query(&json!({ "op": "find", "query": "handle" }));
        assert_eq!(found["isError"], false, "{found}");
        assert!(found["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("py:pkg/app.py#handle"));

        let loc = slim.handle_query(&json!({ "op": "locate", "query": "Store put" }));
        assert_eq!(loc["isError"], false, "{loc}");
        assert!(loc["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("pkg/store.py"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
