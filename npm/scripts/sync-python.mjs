#!/usr/bin/env node
/**
 * Syncs pure-stdlib Python sources, README, and LICENSE into npm/ before packing
 * and verifies version parity across pyproject.toml, __init__.py, and npm/package.json.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const npmDir = path.resolve(here, "..");
const repoRoot = path.resolve(npmDir, "..");

const pkg = JSON.parse(fs.readFileSync(path.join(npmDir, "package.json"), "utf8"));
const pyproject = fs.readFileSync(path.join(repoRoot, "pyproject.toml"), "utf8");
const initPy = fs.readFileSync(path.join(repoRoot, "src", "tracevet", "__init__.py"), "utf8");

const pyProjMatch = pyproject.match(/^version\s*=\s*"([^"]+)"/m);
const initMatch = initPy.match(/^__version__\s*=\s*"([^"]+)"/m);
if (!pyProjMatch || !initMatch) {
  throw new Error("Could not parse version from pyproject.toml or src/tracevet/__init__.py");
}
if (pkg.version !== pyProjMatch[1] || pkg.version !== initMatch[1]) {
  throw new Error(
    `Version mismatch: npm/package.json=${pkg.version}, pyproject.toml=${pyProjMatch[1]}, __init__.py=${initMatch[1]}`
  );
}

const srcTracevet = path.join(repoRoot, "src", "tracevet");
const dstPython = path.join(npmDir, "python");
const dstTracevet = path.join(dstPython, "tracevet");

fs.rmSync(dstPython, { recursive: true, force: true });
fs.mkdirSync(dstTracevet, { recursive: true });

function copyPyDir(src, dst) {
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (entry.name === "__pycache__" || entry.name.endsWith(".pyc") || entry.name.endsWith(".pyo")) {
      continue;
    }
    const s = path.join(src, entry.name);
    const d = path.join(dst, entry.name);
    if (entry.isDirectory()) {
      fs.mkdirSync(d, { recursive: true });
      copyPyDir(s, d);
    } else if (entry.isFile()) {
      fs.copyFileSync(s, d);
    }
  }
}

copyPyDir(srcTracevet, dstTracevet);
fs.copyFileSync(path.join(repoRoot, "README.md"), path.join(npmDir, "README.md"));
if (fs.existsSync(path.join(repoRoot, "LICENSE"))) {
  fs.copyFileSync(path.join(repoRoot, "LICENSE"), path.join(npmDir, "LICENSE"));
}

const files = fs.readdirSync(dstTracevet).sort();
console.log(`[sync] Bundled ${files.length} files into npm/python/tracevet (v${pkg.version})`);
