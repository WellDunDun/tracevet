#!/usr/bin/env node
import { runTracevet } from "../index.js";

try {
  const res = runTracevet(process.argv.slice(2), { stdio: "inherit" });
  if (res.error) {
    console.error(`[FAIL] ${res.error.message}`);
    process.exit(1);
  }
  if (res.signal) {
    process.kill(process.pid, res.signal);
  }
  process.exit(res.status ?? 1);
} catch (err) {
  console.error(`[FAIL] ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
}
