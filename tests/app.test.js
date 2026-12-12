import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

test('console page is a single-terminal shell with no extra navigation pages', async () => {
  const html = await readFile(new URL('../index.html', import.meta.url), 'utf8');
  assert.ok(html.includes('terminal-output'), 'missing terminal output element');
  assert.ok(html.includes('id="terminal-output"'), 'missing terminal output id');
  assert.ok(html.includes('console-only'), 'missing console-only body class');
  // No sidebar navigation pages
  assert.ok(!html.includes('data-page='), 'should not have page navigation buttons');
  assert.ok(!html.includes('<aside'), 'should not have sidebar');
});

test('frontend keeps model training and remote execution disabled', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  assert.ok(!app.includes('optimizer.step('));
  assert.ok(!app.includes('startTraining('));
  assert.ok(!app.includes('new Function'));
  assert.ok(!app.includes('api.openai.com'));
  assert.ok(!app.includes('api.anthropic.com'));
});

test('console math engine uses deterministic computation and honest declines', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  assert.ok(app.includes('evaluateExpression'));
  assert.ok(app.includes('solveLinearEquation'));
  assert.ok(app.includes('DIRECT ANSWER'));
  assert.ok(app.includes('NO ANSWER FABRICATED'));
  assert.ok(app.includes('processTerminalCommand'));
  assert.ok(app.includes('summon ultron'));
});

test('console exposes core mathematics commands', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  for (const command of ['/steps', '/solve-steps', '/prove', '/questions', '/research']) {
    assert.ok(app.includes(command), 'missing command: ' + command);
  }
  assert.ok(app.includes('terminal-cmd'));
});
