import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';

test('console shell is a single-terminal page with no navigation destinations', async () => {
  const html = await readFile(new URL('../index.html', import.meta.url), 'utf8');
  assert.ok(html.includes('terminal-output'), 'missing terminal output');
  assert.ok(html.includes('console-only'), 'missing console-only class');
  assert.ok(!html.includes('data-page='), 'should not have page navigation');
  assert.ok(!html.includes('<aside'), 'should not have sidebar');
  assert.match(html, /viewport-fit=cover/);
});

test('console keeps model training and remote execution disabled', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  assert.match(app, /REMOTE EXECUTION DISABLED/);
  assert.match(app, /MODEL TRAINING DISABLED/);
  assert.doesNotMatch(app, /optimizer\.step|backward\s*\(|trainModel\s*\(|startTraining\s*\(/);
  assert.doesNotMatch(app, /\beval\s*\(|new Function/);
});

test('console math engine uses deterministic computation', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  assert.match(app, /evaluateExpression/);
  assert.match(app, /solveLinearEquation/);
  assert.match(app, /DIRECT ANSWER/);
  assert.match(app, /NO ANSWER FABRICATED/);
  assert.match(app, /processTerminalCommand/);
  assert.match(app, /summon ultron/);
});

test('console exposes core mathematics commands', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  for (const command of ['/steps', '/solve-steps', '/prove', '/questions', '/research']) {
    assert.ok(app.includes(command), 'missing command: ' + command);
  }
  assert.match(app, /terminal-cmd/);
});

test('console entry keeps startup fallback visible before modules load', async () => {
  const html = await readFile(new URL('../index.html', import.meta.url), 'utf8');
  assert.match(html, /window\.addEventListener\('error'/);
  assert.match(html, /window\.addEventListener\('unhandledrejection'/);
  assert.match(html, /app\.js\?v=/);
});

test('all browser modules pass JavaScript syntax checks', async () => {
  for (const path of ['app.js', 'math-engine.js']) {
    execFileSync(process.execPath, ['--check', new URL('../' + path, import.meta.url).pathname]);
  }
});
