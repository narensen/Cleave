"""Persistent stdio JSON-RPC client for the Rust `cleave` context engine."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence


class CleaveError(RuntimeError):
    """Raised when the underlying `cleave` engine returns an error."""


@dataclass(frozen=True)
class FileHit:
    path: str
    score: float
    hit_count: int
    top_symbols: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FileHit":
        return cls(
            path=str(data.get("path", "")),
            score=float(data.get("score", 0.0)),
            hit_count=int(data.get("hit_count", 0)),
            top_symbols=list(data.get("top_symbols", [])),
            raw=data,
        )


@dataclass(frozen=True)
class TokenSavings:
    delivered_chars: int
    delivered_tokens_est: int
    naive_chars: int
    naive_tokens_est: int
    saved_pct: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TokenSavings":
        return cls(
            delivered_chars=int(data.get("delivered_chars", 0)),
            delivered_tokens_est=int(data.get("delivered_tokens_est", 0)),
            naive_chars=int(data.get("naive_chars", 0)),
            naive_tokens_est=int(data.get("naive_tokens_est", 0)),
            saved_pct=float(data.get("saved_pct", 0.0)),
        )


@dataclass(frozen=True)
class ContextBundle:
    query: str
    budget_chars: int
    text: str
    focus: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    affected_tests: list[dict[str, Any]]
    omitted: int
    stats: TokenSavings
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class BuildReport:
    parsed: list[str]
    removed: list[str]
    unchanged: int
    total_files: int
    total_nodes: int
    total_edges: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BuildReport":
        return cls(
            parsed=list(data.get("parsed", [])),
            removed=list(data.get("removed", [])),
            unchanged=int(data.get("unchanged", 0)),
            total_files=int(data.get("total_files", 0)),
            total_nodes=int(data.get("total_nodes", 0)),
            total_edges=int(data.get("total_edges", 0)),
        )


@dataclass(frozen=True)
class UpdateReport:
    updated: list[str]
    removed: list[str]
    flipped_from_planned: list[str]
    flipped_files: list[str]
    moves: dict[str, str]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UpdateReport":
        return cls(
            updated=list(data.get("updated", [])),
            removed=list(data.get("removed", [])),
            flipped_from_planned=list(data.get("flipped_from_planned", [])),
            flipped_files=list(data.get("flipped_files", [])),
            moves=dict(data.get("moves", {})),
        )


def resolve_binary(explicit: Optional[str | os.PathLike[str]] = None) -> str:
    """Locate the bundled or installed `cleave` binary.

    Search order:
    1. Explicit `binary` argument
    2. `CLEAVE_BIN` environment variable
    3. Bundled wheel scripts directory (works even without activating the virtualenv)
    4. System `PATH`
    5. Repo-local Cargo `target/release` or `target/debug` (source checkouts)
    """
    if explicit is not None:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"cleave binary not found at {p}")

    env_bin = os.environ.get("CLEAVE_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin

    exe = "cleave.exe" if os.name == "nt" else "cleave"

    # Check the active Python environment's scripts dir (where maturin bin wheels install `cleave`)
    candidates: list[Path] = []
    scripts_dir = sysconfig.get_path("scripts")
    if scripts_dir:
        candidates.append(Path(scripts_dir) / exe)
    candidates.append(Path(sys.executable).resolve().parent / exe)
    candidates.append(Path(sys.prefix) / ("Scripts" if os.name == "nt" else "bin") / exe)
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    on_path = shutil.which("cleave")
    if on_path:
        return on_path

    # Check repo-local cargo target directories when developing from source.
    repo_root = Path(__file__).resolve().parents[3]
    for profile in ("release", "debug"):
        cand = repo_root / "target" / profile / exe
        if cand.is_file():
            return str(cand)

    raise FileNotFoundError(
        "Could not locate the `cleave` binary. Install a prebuilt wheel via "
        "`pip install --upgrade cleave-ctx`, install via `cargo install cleave-ctx`, "
        "or set CLEAVE_BIN=/path/to/cleave."
    )


class Cleave:
    """Stateful, zero-GPU repository context manager backed by a persistent Rust `cleave` worker."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        workspaces: Sequence[str | os.PathLike[str]] = (),
        binary: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.workspaces = [Path(w).resolve() for w in workspaces]
        self.binary = resolve_binary(binary)
        self._proc: Optional[subprocess.Popen[str]] = None
        self._req_id = 0

    def __enter__(self) -> "Cleave":
        self._ensure_started()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        cmd = [self.binary, "mcp", str(self.root)]
        for ws in self.workspaces:
            cmd.extend(["--workspace", str(ws)])

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._rpc("initialize", {})
        return self._proc

    def close(self) -> None:
        """Shut down the persistent `cleave` worker subprocess cleanly."""
        if self._proc is None:
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=3.0)
        except Exception:
            self._proc.kill()
            self._proc.wait(timeout=3.0)
        finally:
            if self._proc.stdout:
                self._proc.stdout.close()
            if self._proc.stderr:
                self._proc.stderr.close()
            self._proc = None

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        proc = self._ensure_started()
        assert proc.stdin is not None and proc.stdout is not None
        self._req_id += 1
        req_id = self._req_id
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

        line = proc.stdout.readline()
        if not line:
            stderr = proc.stderr.read() if proc.stderr else ""
            raise CleaveError(f"cleave worker exited unexpectedly: {stderr.strip()}")
        resp = json.loads(line)
        if "error" in resp:
            raise CleaveError(resp["error"].get("message", str(resp["error"])))
        return resp["result"]

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content", [])
        text = content[0].get("text", "") if content else ""
        if result.get("isError"):
            raise CleaveError(text or f"cleave tool `{name}` failed")
        structured = result.get("structuredContent") or {}
        return text, structured

    def locate(
        self,
        query: str,
        *,
        limit: int = 10,
        ablation: str = "auto",
    ) -> list[FileHit]:
        """Rank candidate files for a query using zero-GPU AST+BM25F localization."""
        _, data = self._call_tool(
            "cleave_locate",
            {"query": query, "limit": limit, "ablation": ablation},
        )
        return [FileHit.from_dict(item) for item in data.get("files", [])]

    def context(
        self,
        query: str,
        *,
        budget: int = 4800,
        depth: int = 2,
        include_tests: bool = True,
    ) -> ContextBundle:
        """Assemble a token-budgeted focus slice plus 1-2 hop dependency signatures."""
        text, data = self._call_tool(
            "smart_context",
            {
                "query": query,
                "budget": budget,
                "depth": depth,
                "include_tests": include_tests,
            },
        )
        return ContextBundle(
            query=str(data.get("query", query)),
            budget_chars=int(data.get("budget_chars", budget)),
            text=text,
            focus=list(data.get("focus", [])),
            relations=list(data.get("relations", [])),
            affected_tests=list(data.get("affected_tests", [])),
            omitted=int(data.get("omitted", 0)),
            stats=TokenSavings.from_dict(data.get("stats", {})),
            raw=data,
        )

    def search(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Search ranked AST symbols across the primary repository and attached workspaces."""
        _, data = self._call_tool("cleave_search", {"query": query, "limit": limit})
        return list(data.get("hits", []))

    def impact(self, target: str, *, depth: int = 3, limit: int = 40) -> dict[str, Any]:
        """Compute reverse transitive callers, entrypoints, and affected tests."""
        _, data = self._call_tool(
            "cleave_impact",
            {"target": target, "depth": depth, "limit": limit},
        )
        return data

    def taint(self, target: Optional[str] = None, *, depth: int = 4) -> dict[str, Any]:
        """Run lightweight static source-to-sink taint tracing."""
        args: dict[str, Any] = {"depth": depth}
        if target is not None:
            args["target"] = target
        _, data = self._call_tool("cleave_taint", args)
        return data

    def source(self, symbol_id: str) -> dict[str, Any]:
        """Fetch the exact source line span for a symbol node ID."""
        _, data = self._call_tool("cleave_source", {"id": symbol_id})
        return data

    def reindex(self) -> list[BuildReport]:
        """Incrementally rebuild `.cleave/` across all loaded workspaces."""
        _, data = self._call_tool("cleave_reindex", {})
        return [BuildReport.from_dict(r) for r in data.get("reports", [])]

    def update_files(self, rel_paths: Iterable[str]) -> UpdateReport:
        """Incrementally re-parse and update specific edited relative file paths."""
        _, data = self._call_tool("cleave_update", {"paths": list(rel_paths)})
        return UpdateReport.from_dict(data)
