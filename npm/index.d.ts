import type { SpawnSyncReturns } from "node:child_process";

export interface PythonExecutable {
  command: string;
  prefixArgs: string[];
}

export interface RunTracevetOptions {
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  input?: string | Buffer;
  stdio?: "inherit" | "pipe" | "ignore";
}

export interface GateOptions {
  configPath?: string;
  checkOnly?: boolean;
  strict?: boolean;
  cwd?: string;
  env?: NodeJS.ProcessEnv;
}

export interface GateSummary {
  passed: boolean;
  config_path: string;
  failures: string[];
  [key: string]: unknown;
}

export function resolvePythonPath(): string;
export function findPython(): PythonExecutable;
export function runTracevet(
  args?: string[],
  options?: RunTracevetOptions
): SpawnSyncReturns<string>;
export function runGate(options?: GateOptions): GateSummary;
export function requireGate(options?: GateOptions): GateSummary;
