use std::path::Path;
use std::process::ExitCode;

use anyhow::{Context, bail};
use serde_json::Value;

fn usage() -> &'static str {
    "Usage:
  cleave build <dir> [--json]
  cleave update <dir> <rel-path>... [--json]
  cleave verify <dir> [--json]
  cleave locate <dir> <query> [--limit <n>] [--ablation <mode>] [--json]
  cleave smart <dir> <query-or-id> [--budget <n>] [--depth <k>] [--ablation <mode>] [--workspace <dir>]... [--json]
  cleave search <dir> <query> [--limit <n>] [--workspace <dir>]... [--json]
  cleave impact <dir> <target> [--depth <k>] [--limit <n>] [--json]
  cleave taint <dir> [<target>] [--depth <k>] [--json]
  cleave mcp <dir> [--workspace <dir>]...
  cleave query <dir> <smart_context|locate|search|find|node|neighbors|source|impact|taint|batch> [json-args] [--json]
  cleave seed <dir> <plan.json>
  cleave unit-map <dir> <unit-id> [--owned <csv>] [--contracts <csv>] [--budget <n>] [--stats]
  cleave bench [--repo <dir>] [--json]
  cleave env <dir>"
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("cleave error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> anyhow::Result<ExitCode> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!("{}", usage());
        return Ok(ExitCode::SUCCESS);
    }

    match args[0].as_str() {
        "build" => {
            let dir = require_arg(&args, 1, "build <dir>")?;
            let as_json = args.iter().skip(2).any(|a| a == "--json");
            let report = cleave::build(Path::new(dir))?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "built .cleave at {}: {} files, {} nodes, {} edges (parsed {}, removed {}, unchanged {})",
                    dir,
                    report.total_files,
                    report.total_nodes,
                    report.total_edges,
                    report.parsed.len(),
                    report.removed.len(),
                    report.unchanged,
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        "seed" => {
            let dir = require_arg(&args, 1, "seed <dir> <plan.json>")?;
            let plan_file = require_arg(&args, 2, "seed <dir> <plan.json>")?;
            let raw = std::fs::read_to_string(plan_file)
                .with_context(|| format!("cannot read plan JSON {plan_file}"))?;
            let plan: cleave::core::Plan = serde_json::from_str(&raw)
                .with_context(|| format!("invalid Plan JSON in {plan_file}"))?;
            let report = cleave::seed_from_plan(Path::new(dir), &plan)?;
            println!(
                "seeded .cleave plan at {}: {} contracts, {} units, {} planned files, {} planned nodes",
                dir, report.contracts, report.units, report.planned_files, report.planned_nodes
            );
            Ok(ExitCode::SUCCESS)
        }
        "update" => {
            let dir = require_arg(&args, 1, "update <dir> <rel-path>...")?;
            let mut as_json = false;
            let mut paths: Vec<String> = Vec::new();
            for arg in &args[2..] {
                if arg == "--json" {
                    as_json = true;
                } else {
                    paths.push(arg.clone());
                }
            }
            if paths.is_empty() {
                bail!("update requires at least one relative file path");
            }
            let report = cleave::update_files(Path::new(dir), &paths)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "updated .cleave at {}: {} updated, {} removed, {} flipped from planned",
                    dir,
                    report.updated.len(),
                    report.removed.len(),
                    report.flipped_from_planned.len(),
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        "verify" => {
            let dir = require_arg(&args, 1, "verify <dir>")?;
            let as_json = args.iter().skip(2).any(|a| a == "--json");
            let stale = cleave::verify_all(Path::new(dir))?;
            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "fresh": stale.is_empty(),
                        "stale": stale,
                    }))?
                );
                return Ok(if stale.is_empty() {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                });
            }
            if stale.is_empty() {
                println!("fresh");
                Ok(ExitCode::SUCCESS)
            } else {
                for p in &stale {
                    println!("stale: {p}");
                }
                Ok(ExitCode::from(1))
            }
        }
        "query" => {
            let dir = require_arg(&args, 1, "query <dir> <op> [json-args]")?;
            let op = require_arg(&args, 2, "query <dir> <op> [json-args]")?;
            let mut as_json = false;
            let mut raw_args: Option<&str> = None;
            for arg in &args[3..] {
                if arg == "--json" {
                    as_json = true;
                } else if raw_args.is_none() {
                    raw_args = Some(arg.as_str());
                } else {
                    bail!("unexpected extra argument `{arg}`");
                }
            }
            let json_args: Value = match raw_args {
                Some(s) => serde_json::from_str(s)
                    .with_context(|| format!("invalid JSON args `{s}`"))?,
                None => serde_json::json!({}),
            };
            let out = cleave::execute_op(Path::new(dir), op, &json_args)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&out.json)?);
            } else {
                print!("{}", out.text);
                if !out.text.ends_with('\n') {
                    println!();
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        "unit-map" => {
            let dir = require_arg(&args, 1, "unit-map <dir> <unit-id>")?;
            let unit_id = require_arg(&args, 2, "unit-map <dir> <unit-id>")?;
            let mut owned: Vec<String> = Vec::new();
            let mut contracts: Vec<String> = Vec::new();
            let mut budget = cleave::DEFAULT_UNIT_MAP_BUDGET;
            let mut show_stats = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--owned" => {
                        let val = require_arg(&args, i + 1, "--owned <csv>")?;
                        owned.extend(
                            val.split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string),
                        );
                        i += 2;
                    }
                    "--contracts" => {
                        let val = require_arg(&args, i + 1, "--contracts <csv>")?;
                        contracts.extend(
                            val.split(',')
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string),
                        );
                        i += 2;
                    }
                    "--budget" => {
                        let val = require_arg(&args, i + 1, "--budget <n>")?;
                        budget = val
                            .parse::<usize>()
                            .with_context(|| format!("invalid --budget `{val}`"))?;
                        i += 2;
                    }
                    "--stats" => {
                        show_stats = true;
                        i += 1;
                    }
                    other => bail!("unknown flag `{other}`"),
                }
            }
            if contracts.is_empty()
                && let Ok(Some(seed)) = cleave::store::read_plan_seed(Path::new(dir))
            {
                contracts = seed.contracts;
            }
            let rendered =
                cleave::unit_map(Path::new(dir), unit_id, &owned, &contracts, budget)?;
            print!("{rendered}");
            if !rendered.ends_with('\n') {
                println!();
            }
            if show_stats {
                let chars = rendered.chars().count();
                let approx_tokens = chars.div_ceil(4);
                println!(
                    "unit_map stats: unit={} chars={} approx_tokens={} budget={}",
                    unit_id, chars, approx_tokens, budget
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        "smart" => {
            let dir = require_arg(&args, 1, "smart <dir> <query-or-id>")?;
            let query = require_arg(&args, 2, "smart <dir> <query-or-id>")?;
            let mut budget = cleave::DEFAULT_SMART_CONTEXT_BUDGET;
            let mut depth = 2usize;
            let mut ablation: Option<String> = None;
            let mut workspaces: Vec<std::path::PathBuf> = Vec::new();
            let mut as_json = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--budget" => {
                        budget = require_arg(&args, i + 1, "--budget <n>")?.parse()?;
                        i += 2;
                    }
                    "--depth" | "-k" => {
                        depth = require_arg(&args, i + 1, "--depth <k>")?.parse()?;
                        i += 2;
                    }
                    "--ablation" => {
                        ablation = Some(require_arg(&args, i + 1, "--ablation <mode>")?.to_string());
                        i += 2;
                    }
                    "--workspace" | "-w" => {
                        workspaces.push(Path::new(require_arg(&args, i + 1, "--workspace <dir>")?).to_path_buf());
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    other => bail!("unknown flag `{other}`"),
                }
            }
            if !Path::new(dir).join(cleave::CLEAVE_DIR).is_dir() {
                let _ = cleave::build(Path::new(dir));
            }
            let config = ablation.as_deref().map(cleave::SearchConfig::from_ablation);
            let (res, text) = cleave::smart_context_with_config(
                Path::new(dir),
                query,
                budget,
                depth,
                true,
                &workspaces,
                config,
            )?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                print!("{text}");
            }
            Ok(ExitCode::SUCCESS)
        }
        "search" => {
            let dir = require_arg(&args, 1, "search <dir> <query>")?;
            let query = require_arg(&args, 2, "search <dir> <query>")?;
            let mut limit = 20usize;
            let mut workspaces: Vec<std::path::PathBuf> = vec![Path::new(dir).to_path_buf()];
            let mut as_json = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--limit" | "-n" => {
                        limit = require_arg(&args, i + 1, "--limit <n>")?.parse()?;
                        i += 2;
                    }
                    "--workspace" | "-w" => {
                        workspaces.push(Path::new(require_arg(&args, i + 1, "--workspace <dir>")?).to_path_buf());
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    other => bail!("unknown flag `{other}`"),
                }
            }
            let (hits, text) = cleave::federated_search(&workspaces, query, limit)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&hits)?);
            } else {
                print!("{text}");
            }
            Ok(ExitCode::SUCCESS)
        }
        "locate" => {
            let dir = require_arg(&args, 1, "locate <dir> <query>")?;
            let query = require_arg(&args, 2, "locate <dir> <query>")?;
            let mut limit = 10usize;
            let mut ablation: Option<String> = None;
            let mut weights: Option<String> = None;
            let mut as_json = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--limit" | "-n" => {
                        limit = require_arg(&args, i + 1, "--limit <n>")?.parse()?;
                        i += 2;
                    }
                    "--ablation" => {
                        ablation = Some(require_arg(&args, i + 1, "--ablation <mode>")?.to_string());
                        i += 2;
                    }
                    "--weights" => {
                        weights = Some(require_arg(&args, i + 1, "--weights <b,a,r[,k]>")?.to_string());
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    other => bail!("unknown flag `{other}`"),
                }
            }
            let out = cleave::execute_op(
                Path::new(dir),
                "locate",
                &serde_json::json!({
                    "query": query,
                    "limit": limit,
                    "ablation": ablation,
                    "weights": weights,
                }),
            )?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&out.json)?);
            } else {
                print!("{}", out.text);
            }
            Ok(ExitCode::SUCCESS)
        }
        "impact" => {
            let dir = require_arg(&args, 1, "impact <dir> <target>")?;
            let target = require_arg(&args, 2, "impact <dir> <target>")?;
            let mut depth = 3usize;
            let mut limit = 40usize;
            let mut as_json = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--depth" | "-k" => {
                        depth = require_arg(&args, i + 1, "--depth <k>")?.parse()?;
                        i += 2;
                    }
                    "--limit" | "-n" => {
                        limit = require_arg(&args, i + 1, "--limit <n>")?.parse()?;
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    other => bail!("unknown flag `{other}`"),
                }
            }
            if !Path::new(dir).join(cleave::CLEAVE_DIR).is_dir() {
                let _ = cleave::build(Path::new(dir));
            }
            let (res, text) = cleave::blast_radius(Path::new(dir), target, depth, limit)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                print!("{text}");
            }
            Ok(ExitCode::SUCCESS)
        }
        "taint" => {
            let dir = require_arg(&args, 1, "taint <dir> [<target>]")?;
            let mut target: Option<String> = None;
            let mut depth = 4usize;
            let mut as_json = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--depth" | "-k" => {
                        depth = require_arg(&args, i + 1, "--depth <k>")?.parse()?;
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    other if other.starts_with('-') => bail!("unknown flag `{other}`"),
                    pos if target.is_none() => {
                        target = Some(pos.to_string());
                        i += 1;
                    }
                    extra => bail!("unexpected argument `{extra}`"),
                }
            }
            if !Path::new(dir).join(cleave::CLEAVE_DIR).is_dir() {
                let _ = cleave::build(Path::new(dir));
            }
            let (res, text) = cleave::trace_taint(Path::new(dir), target.as_deref(), depth)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                print!("{text}");
            }
            Ok(ExitCode::SUCCESS)
        }
        "bench" => {
            let mut real_repo: Option<std::path::PathBuf> = None;
            let mut as_json = false;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--repo" => {
                        real_repo = Some(Path::new(require_arg(&args, i + 1, "--repo <dir>")?).to_path_buf());
                        i += 2;
                    }
                    "--json" => {
                        as_json = true;
                        i += 1;
                    }
                    other => bail!("unknown flag `{other}`"),
                }
            }
            let report = cleave::run_full_benchmark(real_repo.as_deref())?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", cleave::format_bench_markdown(&report));
            }
            Ok(ExitCode::SUCCESS)
        }
        "mcp" => {
            let dir = require_arg(&args, 1, "mcp <dir> [--workspace <dir>]...")?;
            let mut workspaces = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--workspace" | "-w" => {
                        workspaces.push(Path::new(require_arg(&args, i + 1, "--workspace <dir>")?).to_path_buf());
                        i += 2;
                    }
                    other => bail!("unknown flag `{other}`"),
                }
            }
            cleave::mcp::serve_stdio(Path::new(dir), &workspaces)?;
            Ok(ExitCode::SUCCESS)
        }
        "env" => {
            let dir = require_arg(&args, 1, "env <dir>")?;
            match cleave::read_env(Path::new(dir))? {
                Some(facts) => {
                    println!("{}", serde_json::to_string_pretty(&facts)?);
                    println!("{}", facts.shared_prefix_line());
                }
                None => println!("no .cleave/env.json"),
            }
            Ok(ExitCode::SUCCESS)
        }
        other => bail!("unknown subcommand `{other}`\n\n{}", usage()),
    }
}

fn require_arg<'a>(args: &'a [String], idx: usize, hint: &str) -> anyhow::Result<&'a str> {
    args.get(idx)
        .map(String::as_str)
        .ok_or_else(|| anyhow::anyhow!("missing argument for `{hint}`"))
}
