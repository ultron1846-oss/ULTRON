import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';
const read = path => readFile(new URL('../' + path, import.meta.url), 'utf8');

test('static console requires no login or sign-up', async () => {
  const [app, html] = await Promise.all([read('app.js'), read('index.html')]);
  assert.doesNotMatch(html, /Owner sign in|owner-signin-form|data-page="signup"|Sign up/i);
  assert.doesNotMatch(app, /owner-auth\.js|renderOwner|bindOwner|signInOwner|verifyOwner|signOutOwner|owner-signin|owner-password/);
  assert.match(html, /No login or sign-up required/);
});

test('console exposes no job, checkpoint mutation or pairing controls', async () => {
  const app = await read('app.js');
  const html = await read('index.html');
  assert.doesNotMatch(app, /id="training-(?:start|pause|stop|resume|save)"/);
  assert.doesNotMatch(html, /data-page="owner"|data-page="pairing"|id="pairing/);
  assert.match(app, /NO JOB CONTROLS/);
});

test('console responsive contract includes viewport, safe areas, touch targets', async () => {
  const [html, css, app] = await Promise.all([read('index.html'), read('styles.css'), read('app.js')]);
  assert.match(html, /name="viewport"/);
  assert.match(css, /@media\(max-width:900px\)/);
  assert.match(css, /env\(safe-area-inset-bottom\)/);
  assert.match(css, /min-height:44px/);
});

test('console navigation closes on Escape/outside interaction', async () => {
  const [html, app] = await Promise.all([read('index.html'), read('app.js')]);
  assert.match(app, /event\.key === 'Escape'/);
  assert.match(app, /document\.addEventListener\('pointerdown'/);
});

test('contrast preference persists locally and is exposed as a pressed state', async () => {
  const [html, app] = await Promise.all([read('index.html'), read('app.js')]);
  assert.match(html, /id="theme-toggle"[^>]*aria-pressed="false"/);
  assert.match(app, /ultron-soft-contrast/);
});

test('console keeps remote execution and model training disabled', async () => {
  const [app, servers] = await Promise.all([read('app.js'), read('servers.json')]);
  assert.match(app, /REMOTE EXECUTION DISABLED/);
  assert.match(app, /MODEL TRAINING DISABLED/);
  const directory = JSON.parse(servers);
  assert.ok(directory.providers.every(provider => provider.execution_enabled === false));
  assert.doesNotMatch(app, /colab\.googleapis\.com|googleapis\.com\/compute/);
});

test('all browser modules pass syntax validation', async () => {
  for (const path of ['app.js', 'math-engine.js']) {
    execFileSync(process.execPath, ['--check', new URL('../' + path, import.meta.url).pathname]);
  }
});

test('static shell has no access-mode toggle, login, sign-up or owner route', async () => {
  const html = await read('index.html');
  const app = await read('app.js');
  assert.doesNotMatch(html, /public-pill|PUBLIC BROWSER ACCESS|PUBLIC MATHEMATICS WORKSPACE|PUBLIC DASHBOARD/i);
  assert.doesNotMatch(html, /data-page="owner"|data-page="signup"|Owner sign in|Sign up/i);
  assert.doesNotMatch(app, /owner-auth\.js|renderOwner|bindOwner|signInOwner|verifyOwner|signOutOwner/);
});

test('all required Pages runtime assets exist and are non-empty', async () => {
  for (const path of ['index.html', 'styles.css', 'app.js', 'math-engine.js', 'servers.json', 'command-center.html']) {
    const content = await read(path);
    assert.ok(content.trim().length > 0, 'required static asset is empty: ' + path);
  }
});
