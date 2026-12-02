#!/usr/bin/env node
/**
 * Reproducible source line statistics for ULTRON's tracked source files.
 * Counts full-line comments only; inline comments are included in code lines.
 *
 * Counts come from `git ls-files`, so a source file that was never `git add`ed
 * is silently excluded and the committed snapshot will not match CI's
 * verify-statistics. A stderr warning lists untracked source files whenever
 * they exist so the stats-before-git-add trap surfaces before a push fails.
 */
import { execFileSync } from 'node:child_process';
import { readFile, writeFile } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';

const EXTENSIONS = new Map([
  ['.py', 'Python'],
  ['.js', 'JavaScript'],
  ['.mjs', 'JavaScript'],
  ['.cjs', 'JavaScript'],
  ['.ts', 'TypeScript'],
  ['.tsx', 'TypeScript'],
  ['.jsx', 'JavaScript'],
  ['.html', 'HTML'],
  ['.css', 'CSS'],
  ['.scss', 'SCSS'],
  ['.sh', 'Shell']
]);
const EXCLUDED_DIRS = new Set([
  '.git', 'node_modules', 'vendor', 'dist', 'build', 'coverage',
  '.next', '__pycache__', 'generated', 'artifacts', '.venv',
  'venv', 'target', 'out'
]);

export function languageForPath(path) {
  return EXTENSIONS.get(extname(path).toLowerCase()) ?? null;
}

export function shouldIncludeSource(path) {
  const normalized = String(path).replaceAll('\\', '/').replace(/^\.\//, '');
  if (!languageForPath(normalized)) return false;
  const parts = normalized.split('/');
  if (parts.some(part => EXCLUDED_DIRS.has(part))) return false;
  const base = parts.at(-1).toLowerCase();
  if (normalized === 'math-engine.js' ||
    base.endsWith('.min.js') || base.endsWith('.min.css') ||
    base.endsWith('.generated.py') || base.endsWith('_generated.js') ||
    base.endsWith('_generated.py') || base.endsWith('.bundle.js') ||
    base === 'package-lock.json' || base === 'npm-shrinkwrap.json'
  ) return false;
  return true;
}

function classifyLine(line, language, blockState) {
  if (!line.trim()) return 'blank';

  if (language === 'Python' || language === 'Shell') {
    return /^\s*#/.test(line) ? 'comment' : 'code';
  }

  const block = language === 'HTML'
    ? { start: '<!--', end: '-->' }
    : { start: '/*', end: '*/' };
  const trimmed = line.trimStart();

  if (blockState.inside) {
    const close = line.indexOf(block.end);
    if (close < 0) return 'comment';
    blockState.inside = false;
    return line.slice(close + block.end.length).trim() ? 'code' : 'comment';
  }

  if (language !== 'HTML' && /^\s*\/\//.test(line)) return 'comment';
  if (trimmed.startsWith(block.start)) {
    const close = line.indexOf(block.end, line.indexOf(block.start) + block.start.length);
    if (close < 0) {
      blockState.inside = true;
      return 'comment';
    }
    return line.slice(close + block.end.length).trim() ? 'code' : 'comment';
  }
  return 'code';
}

/**
 * Count logical lines. A final newline terminates the previous line and does
 * not create an extra blank line. Empty files contain zero lines.
 */
export function countSourceText(text, language) {
  if (text.length === 0) return { total_lines: 0, code_lines: 0, comment_lines: 0, blank_lines: 0 };
  const lines = text.split(/\r\n|\n|\r/);
  if (lines.at(-1) === '') lines.pop();
  const result = { total_lines: lines.length, code_lines: 0, comment_lines: 0, blank_lines: 0 };
  const blockState = { inside: false };
  for (const line of lines) {
    const kind = classifyLine(line, language, blockState);
    if (kind === 'blank') result.blank_lines++;
    else if (kind === 'comment') result.comment_lines++;
    else result.code_lines++;
  }
  return result;
}

export function aggregateSourceFiles(files) {
  const total = { total_lines: 0, code_lines: 0, comment_lines: 0, blank_lines: 0 };
  const languages = new Map();
  let file_count = 0;

  for (const file of files) {
    if (!shouldIncludeSource(file.path)) continue;
    const language = languageForPath(file.path);
    const counts = countSourceText(file.content, language);
    file_count++;
    for (const key of Object.keys(total)) total[key] += counts[key];
    if (!languages.has(language)) {
      languages.set(language, { language, files: 0, total_lines: 0, code_lines: 0, comment_lines: 0, blank_lines: 0 });
    }
    const entry = languages.get(language);
    entry.files++;
    for (const key of Object.keys(counts)) entry[key] += counts[key];
  }

  return {
    schema_version: 1,
    file_count,
    ...total,
    languages: [...languages.values()].sort((a, b) => b.total_lines - a.total_lines || a.language.localeCompare(b.language))
  };
}

export async function collectTrackedSourceFiles(root = process.cwd()) {
  const raw = execFileSync('git', ['ls-files', '-z'], { cwd: root, encoding: 'buffer' });
  const paths = raw.toString('utf8').split('\0').filter(Boolean).filter(shouldIncludeSource);
  try {
    const untracked = execFileSync(
      'git',
      ['ls-files', '--others', '--exclude-standard', '-z'],
      { cwd: root, encoding: 'buffer' },
    ).toString('utf8').split('\0').filter(Boolean).filter(shouldIncludeSource);
    if (untracked.length > 0) {
      console.error(
        `WARNING: ${untracked.length} untracked source file(s) are excluded from these ` +
        'stats (counts use git ls-files). Run `git add` before regenerating so the ' +
        'committed snapshot matches CI: ' +
        `${untracked.slice(0, 5).join(', ')}${untracked.length > 5 ? ', ...' : ''}`,
      );
    }
  } catch {
    // Advisory only; never fail stats generation on the warning itself.
  }
  const files = await Promise.all(paths.map(async path => ({
    path,
    content: await readFile(resolve(root, path), 'utf8')
  })));
  return files;
}

async function main(argv) {
  const mode = argv[0];
  const outputPath = argv[1];
  if (!['--output', '--check'].includes(mode) || !outputPath || argv.length !== 2) {
    throw new Error('Usage: node tools/code-stats.mjs --output <file> | --check <file>');
  }
  const stats = aggregateSourceFiles(await collectTrackedSourceFiles());
  const serialized = JSON.stringify(stats, null, 2) + '\n';
  const path = resolve(outputPath);
  if (mode === '--output') {
    await writeFile(path, serialized, 'utf8');
    process.stdout.write(`Wrote ${stats.total_lines.toLocaleString()} source lines across ${stats.file_count} files to ${path}\n`);
    return;
  }
  const existing = await readFile(path, 'utf8');
  if (existing !== serialized) {
    process.stderr.write('Code statistics are stale. Run: npm run code:stats\n');
    process.exitCode = 1;
    return;
  }
  process.stdout.write(`Verified ${stats.total_lines.toLocaleString()} source lines across ${stats.file_count} files.\n`);
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(new URL(import.meta.url).pathname)) {
  main(process.argv.slice(2)).catch(error => {
    process.stderr.write((error?.stack || String(error)) + '\n');
    process.exitCode = 1;
  });
}
