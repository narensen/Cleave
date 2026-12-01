#!/usr/bin/env node
import { spawnSync } from "node:child_process";
import { resolveBinary } from "../src/index.mjs";

const bin = resolveBinary();
const res = spawnSync(bin, process.argv.slice(2), { stdio: "inherit" });
if (res.error) {
  console.error(`cleave: ${res.error.message}`);
  process.exit(1);
}
process.exit(res.status ?? 0);
