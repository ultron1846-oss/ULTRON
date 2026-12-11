import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

test('control-room shell exposes all five primary destinations', async () => {
  const html = await readFile(new URL('../index.html', import.meta.url), 'utf8');
  for (const page of ['overview', 'learning', 'agent', 'servers', 'code-stats', 'settings']) {
    assert.ok(html.includes(`data-page="${page}"`), `missing navigation destination: ${page}`);
  }
  assert.ok(html.includes('viewport-fit=cover'));
  assert.ok(html.includes('mobile-menu'));
});

test('frontend keeps model training and remote execution disabled', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  assert.ok(app.includes('TRAINING DISABLED'));
  assert.ok(app.includes('REMOTE EXECUTION DISABLED'));
  assert.ok(!app.includes('optimizer.step('));
  assert.ok(!app.includes('startTraining('));
  assert.ok(!app.includes('new Function'));
});

test('provider directory handles missing data without inventing availability', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  assert.ok(app.includes("fetch('./servers.json'"));
  assert.ok(app.includes('Provider directory unavailable'));
  assert.ok(app.includes('No provider is assumed available'));
});

test('Terminal math engine uses deterministic computation and honest declines', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  assert.ok(app.includes('evaluateExpression'));
  assert.ok(app.includes('solveLinearEquation'));
  assert.ok(app.includes('DIRECT ANSWER'));
  assert.ok(app.includes('NO ANSWER FABRICATED'));
  assert.ok(!app.includes('Unsupported requests are not guessed'));
  assert.ok(app.includes('processTerminalCommand'));
  assert.ok(app.includes('terminalUltronSummoned'));
  assert.ok(app.includes('summon ultron'));
});


test('Terminal exposes mathematics topic commands', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  for (const command of [
    '/arithmetic', '/algebra', '/geometry', '/trigonometry', '/calculus',
    '/linear-algebra', '/probability', '/statistics', '/number-theory', '/logic-proofs'
  ]) assert.ok(app.includes(`command:'${command}'`), `missing topic command: ${command}`);
  assert.ok(app.includes('/summon') || app.includes('summon ultron'));
  assert.ok(app.includes('topics'));
  assert.ok(app.includes('terminal-cmd'));
});

test('settings exports a versioned runtime config without enabling execution', async () => {
  const [app, runtimeConfig] = await Promise.all([
    readFile(new URL('../app.js', import.meta.url), 'utf8'),
    readFile(new URL('../runtime-config.js', import.meta.url), 'utf8')
  ]);
  assert.ok(app.includes('export-runtime-config'));
  assert.ok(app.includes('ultron-runtime-config.json'));
  assert.ok(app.includes('document.body.append(link)'));
  assert.ok(app.includes('createRuntimeConfig(Number(slider.value))'));
  assert.ok(app.includes('serializeRuntimeConfig(config)'));
  assert.ok(app.includes('runtime-config.js?v=20261127-1'));
  assert.ok(runtimeConfig.includes('remote_execution_enabled: false'));
  assert.ok(app.includes('configuration only. It does not start training'));
});


test('Code Statistics is read-only and loads the same-origin committed snapshot', async () => {
  const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');
  const html = await readFile(new URL('../index.html', import.meta.url), 'utf8');
  assert.ok(app.includes("fetch('./code-stats.json'"));
  assert.ok(app.includes('renderCodeStats'));
  assert.ok(app.includes('loadCodeStats'));
  assert.ok(html.includes('data-page="code-stats"'));
  assert.ok(!app.includes('api.github.com/repos/ultron1846-oss/ULTRON'));
});
