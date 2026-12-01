import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import { Cleave } from "../src/index.mjs";

test("Cleave JS SDK: locate, context, search, impact, updateFiles, and reindex", async () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "cleave-js-sdk-"));
  try {
    fs.mkdirSync(path.join(root, "src"), { recursive: true });
    fs.writeFileSync(
      path.join(root, "src", "auth.ts"),
      "export function verifySessionCookie(cookie: string): boolean {\n  return cookie.startsWith('sid=');\n}\n"
    );
    fs.writeFileSync(
      path.join(root, "src", "handler.ts"),
      "import { verifySessionCookie } from './auth';\nexport function handleRequest(c: string) {\n  return verifySessionCookie(c);\n}\n"
    );

    const ctx = new Cleave(root);
    try {
      const files = await ctx.locate("verifySessionCookie", { limit: 5 });
      assert.ok(files.length > 0);
      assert.equal(files[0].path, "src/auth.ts");

      const bundle = await ctx.context("verifySessionCookie", {
        budget: 2400,
        depth: 2,
      });
      assert.ok(bundle.text.includes("verifySessionCookie"));
      assert.ok(bundle.focus.length > 0);
      assert.ok(bundle.stats.delivered_chars > 0);

      const hits = await ctx.search("handleRequest", { limit: 5 });
      assert.ok(hits.some((h) => h.hit?.node?.name === "handleRequest"));

      const impact = await ctx.impact("verifySessionCookie", { depth: 2, limit: 10 });
      assert.ok(typeof impact.target === "string" && impact.target.length > 0);

      fs.writeFileSync(
        path.join(root, "src", "billing.ts"),
        "export function calculateSubscriptionFee(seats: number): number {\n  return seats * 29;\n}\n"
      );
      const upd = await ctx.updateFiles(["src/billing.ts"]);
      assert.deepEqual(upd.updated, ["src/billing.ts"]);

      const files2 = await ctx.locate("calculateSubscriptionFee", { limit: 5 });
      assert.equal(files2[0].path, "src/billing.ts");

      const reports = await ctx.reindex();
      assert.equal(reports.length, 1);
      assert.equal(reports[0].total_files, 3);
    } finally {
      await ctx.close();
    }
  } finally {
    fs.rmSync(root, { recursive: true, force: true });
  }
});
