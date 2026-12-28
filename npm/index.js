import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const pkgDir = path.dirname(fileURLToPath(import.meta.url));

/**
 * Resolve the directory containing the bundled pure-stdlib `tracevet` Python package.
 */
export function resolvePythonPath() {
  const bundled = path.join(pkgDir, "python");
  if (fs.existsSync(path.join(bundled, "tracevet", "__init__.py"))) {
    return bundled;
  }
  const repoSrc = path.resolve(pkgDir, "..", "src");
  if (fs.existsSync(path.join(repoSrc, "tracevet", "__init__.py"))) {
    return repoSrc;
  }
  throw new Error(
    "Bundled tracevet Python sources not found. If running from a git checkout, run `npm run sync` first."
  );
}

/**
 * Locate a Python >= 3.10 interpreter on PATH (or via TRACEVET_PYTHON).
 * Returns { command, prefixArgs } or throws with actionable guidance.
 */
export function findPython() {
  const candidates = [];
  if (process.env.TRACEVET_PYTHON) {
    candidates.push({ command: process.env.TRACEVET_PYTHON, prefixArgs: [] });
  }
  if (process.platform === "win32") {
    candidates.push(
      { command: "py", prefixArgs: ["-3"] },
      { command: "python", prefixArgs: [] },
      { command: "python3", prefixArgs: [] }
    );
  } else {
    candidates.push(
      { command: "python3", prefixArgs: [] },
      { command: "python", prefixArgs: [] }
    );
  }
  candidates.push({ command: "uv", prefixArgs: ["run", "--no-project", "python"] });

  const probe = "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)";
  for (const cand of candidates) {
    const res = spawnSync(cand.command, [...cand.prefixArgs, "-c", probe], {
      stdio: "ignore",
      windowsHide: true,
    });
    if (!res.error && res.status === 0) {
      return cand;
    }
  }
  throw new Error(
    "tracevet requires Python 3.10+ (zero external Python packages needed). " +
      "Install Python 3.10+ or uv, or set TRACEVET_PYTHON=/path/to/python3."
  );
}

function buildEnv(baseEnv = process.env) {
  const pyPath = resolvePythonPath();
  const existing = baseEnv.PYTHONPATH;
  return {
    ...baseEnv,
    PYTHONDONTWRITEBYTECODE: "1",
    PYTHONPATH: existing ? `${pyPath}${path.delimiter}${existing}` : pyPath,
  };
}

/**
 * Execute the bundled `tracevet` CLI synchronously and return spawnSync result.
 */
export function runTracevet(args = [], options = {}) {
  const py = findPython();
  const stdio = options.stdio ?? "pipe";
  return spawnSync(py.command, [...py.prefixArgs, "-m", "tracevet", ...args], {
    cwd: options.cwd ?? process.cwd(),
    env: buildEnv(options.env ?? process.env),
    input: options.input,
    encoding: stdio === "inherit" ? undefined : "utf8",
    stdio,
    windowsHide: true,
  });
}

/**
 * Run `tracevet gate` and return parsed JSON summary.
 */
export function runGate(options = {}) {
  const args = ["gate"];
  if (options.configPath) {
    args.push("--config", String(options.configPath));
  }
  if (options.checkOnly) {
    args.push("--check-only");
  }
  if (options.strict) {
    args.push("--strict");
  }
  const py = findPython();
  const script = [
    "import json, sys",
    "from pathlib import Path",
    "from tracevet.project import find_project_config, run_gate",
    "cfg_arg = sys.argv[1] or None",
    "check_only = sys.argv[2] == '1'",
    "strict_arg = None if sys.argv[3] == '' else (sys.argv[3] == '1')",
    "cfg = find_project_config(config_path=Path(cfg_arg) if cfg_arg else None)",
    "if cfg is None:",
    "    raise SystemExit('No .tracevet.json found. Run `npx tracevet init` first.')",
    "summary = run_gate(cfg, check_only=check_only, strict_override=strict_arg)",
    "print(json.dumps(summary))",
  ].join("\n");
  const res = spawnSync(
    py.command,
    [
      ...py.prefixArgs,
      "-c",
      script,
      options.configPath ? String(options.configPath) : "",
      options.checkOnly ? "1" : "0",
      options.strict === undefined ? "" : options.strict ? "1" : "0",
    ],
    {
      cwd: options.cwd ?? process.cwd(),
      env: buildEnv(options.env ?? process.env),
      encoding: "utf8",
      stdio: "pipe",
      windowsHide: true,
    }
  );
  if (res.error) {
    throw res.error;
  }
  if (res.status !== 0) {
    throw new Error((res.stderr || res.stdout || "tracevet gate failed").trim());
  }
  return JSON.parse(res.stdout);
}

/**
 * Fail-closed project gate guard for JS/TS eval or training launchers.
 * Throws an Error unless all `.tracevet.json` SHA-256 receipts are fresh and passing.
 */
export function requireGate(options = {}) {
  const summary = runGate({ ...options, checkOnly: options.checkOnly ?? true });
  if (!summary.passed) {
    const reasons = Array.isArray(summary.failures) ? summary.failures.join("; ") : "gate failed";
    throw new Error(`TraceVet gate failed: ${reasons}`);
  }
  return summary;
}
