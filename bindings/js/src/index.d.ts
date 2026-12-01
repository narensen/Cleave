export class CleaveError extends Error {}

export interface CleaveOptions {
  /** Extra workspace roots for federated symbol search and cross-repo context. */
  workspaces?: string[];
  /** Explicit path to the compiled `cleave` binary. */
  binary?: string;
}

export interface FileHit {
  path: string;
  score: number;
  hit_count: number;
  top_symbols: string[];
}

export interface TokenSavings {
  delivered_chars: number;
  delivered_tokens_est: number;
  naive_chars: number;
  naive_tokens_est: number;
  saved_pct: number;
}

export interface ContextOptions {
  /** Maximum character budget for assembled context (default: 4800). */
  budget?: number;
  /** Graph BFS depth for dependency signatures (default: 2). */
  depth?: number;
  /** Include affected test symbols (default: true). */
  includeTests?: boolean;
}

export interface ContextBundle {
  query: string;
  budgetChars: number;
  text: string;
  focus: Record<string, unknown>[];
  relations: Record<string, unknown>[];
  affectedTests: Record<string, unknown>[];
  omitted: number;
  stats: TokenSavings;
  raw: Record<string, unknown>;
}

export interface BuildReport {
  parsed: string[];
  removed: string[];
  unchanged: number;
  total_files: number;
  total_nodes: number;
  total_edges: number;
}

export interface UpdateReport {
  updated: string[];
  removed: string[];
  flipped_from_planned: string[];
  flipped_files: string[];
  moves: Record<string, string>;
}

export function resolveBinary(explicit?: string): string;

export class Cleave {
  readonly root: string;
  readonly workspaces: string[];
  readonly binary: string;

  constructor(root: string, options?: CleaveOptions);

  locate(
    query: string,
    options?: { limit?: number; ablation?: string }
  ): Promise<FileHit[]>;

  context(query: string, options?: ContextOptions): Promise<ContextBundle>;

  search(
    query: string,
    options?: { limit?: number }
  ): Promise<Record<string, unknown>[]>;

  impact(
    target: string,
    options?: { depth?: number; limit?: number }
  ): Promise<Record<string, unknown>>;

  taint(
    target?: string,
    options?: { depth?: number }
  ): Promise<Record<string, unknown>>;

  source(symbolId: string): Promise<Record<string, unknown>>;

  updateFiles(relPaths: Iterable<string>): Promise<UpdateReport>;

  reindex(): Promise<BuildReport[]>;

  close(): Promise<void>;

  [Symbol.asyncDispose](): Promise<void>;
}
