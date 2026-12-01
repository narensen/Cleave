#!/usr/bin/env node
/**
 * Stage a platform-specific npm binary package (`cleave-ctx-<os>-<arch>`).
 *
 * Usage:
 *   node scripts/stage-npm-pkg.mjs --os linux --cpu x64 --binary ./cleave --out ./staged/cleave-ctx-linux-x64
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const args = process.argv.slice(2);
function getFlag(name) {
  const idx = args.indexOf(name);
  if (idx === -1 || idx + 1 >= args.length) {
    throw new Error(`Missing required flag ${name}`);
  }
  return args[idx + 1];
}

const osName = getFlag("--os");
const cpuArch = getFlag("--cpu");
const binaryPath = path.resolve(getFlag("--binary"));
const outDir = path.resolve(getFlag("--out"));

const here = path.dirname(fileURLToPath(import.meta.url));
const rootPkg = JSON.parse(
  fs.readFileSync(path.resolve(here, "..", "bindings", "js", "package.json"), "utf8")
);
const version = rootPkg.version;
const pkgName = `cleave-ctx-${osName}-${cpuArch}`;
const exe = osName === "win32" ? "cleave.exe" : "cleave";

if (!fs.existsSync(binaryPath)) {
  throw new Error(`Compiled binary not found at ${binaryPath}`);
}

const binDir = path.join(outDir, "bin");
fs.mkdirSync(binDir, { recursive: true });
const destBin = path.join(binDir, exe);
fs.copyFileSync(binaryPath, destBin);
if (osName !== "win32") {
  fs.chmodSync(destBin, 0o755);
}

const pkgJson = {
  name: pkgName,
  version,
  description: `Prebuilt native Cleave binary for ${osName}-${cpuArch}`,
  license: "MIT",
  os: [osName],
  cpu: [cpuArch],
  files: ["bin/"],
  repository: {
    type: "git",
    url: "git+https://github.com/narensen/Cleave.git",
  },
};

fs.writeFileSync(
  path.join(outDir, "package.json"),
  JSON.stringify(pkgJson, null, 2) + "\n"
);
fs.writeFileSync(
  path.join(outDir, "README.md"),
  `# ${pkgName}\n\nPrebuilt native \`cleave\` binary for \`${osName}-${cpuArch}\`. Installed automatically by [\`cleave-ctx\`](https://www.npmjs.com/package/cleave-ctx).\n`
);

console.log(`Staged ${pkgName}@${version} -> ${outDir}`);
