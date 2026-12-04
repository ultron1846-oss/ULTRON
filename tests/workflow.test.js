import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

test('redundant custom Pages deployment workflow is removed and root assets remain', async () => {
  await assert.rejects(readFile(new URL('../.github/workflows/pages.yml', import.meta.url), 'utf8'), { code: 'ENOENT' });
  for (const path of ['index.html', 'styles.css', 'app.js', 'math-engine.js', 'supabase-integration.js', 'memory-store.js', 'servers.json']) {
    const content = await readFile(new URL('../' + path, import.meta.url), 'utf8');
    assert.ok(content.trim().length > 0, `missing or empty Pages asset: ${path}`);
  }
});
test('test workflow runs the built-in suite on PRs and main pushes', async () => {
  const workflow = await readFile(new URL('../.github/workflows/test.yml', import.meta.url), 'utf8');
  assert.match(workflow, /pull_request:/);
  assert.match(workflow, /branches: \[main\]/);
  assert.match(workflow, /run: npm test/);
});

test('hugging face publication is manual, confirmed, and never echoes the token', async () => {
  const workflow = await readFile(new URL('../.github/workflows/publish-hugging-face.yml', import.meta.url), 'utf8');
  assert.match(workflow, /workflow_dispatch:/, 'publishing weights is a decision, not a side effect');
  assert.doesNotMatch(workflow, /^\s{2}pull_request:/m, 'must not run on pull requests');
  assert.doesNotMatch(workflow, /^\s{2}push:/m, 'must not run on push');
  assert.match(workflow, /secrets\.HF_TOKEN/, 'the token comes from a repository secret');
  assert.match(workflow, /!= "publish"/, 'an explicit confirmation is required');
  assert.match(workflow, /publish_checkpoint_to_hugging_face/, 'uses the documented publisher');
  assert.match(workflow, /--private/, 'privacy is an explicit choice');
  // The publish step re-runs the exporter over the folder the build step wrote.
  assert.match(workflow, /--force/, 'a rebuild must be allowed to replace its own output');
  const echoed = workflow
    .split('\n')
    .filter((line) => line.includes('echo') && /\$\{?HF_TOKEN\}?/.test(line));
  assert.deepEqual(echoed, [], 'the token must never be echoed');
});
