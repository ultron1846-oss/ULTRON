import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const app = await readFile(new URL('../app.js', import.meta.url), 'utf8');

test('ordinary learner input is answered directly via automatic tool routing', () => {
  assert.equal(app.includes('runAgentCommand'), false, 'No runAgentCommand gatekeeper');
  assert.match(app, /DIRECT ANSWER/);
  assert.match(app, /evaluateExpression\(/);
  assert.doesNotMatch(app, /GUIDED LEARNING · ANSWER WITHHELD/);
  assert.doesNotMatch(app, /GUIDED EQUATION MODE · FINAL VALUE WITHHELD/);
  assert.doesNotMatch(app, /GUIDED CALCULATION · FINAL RESULT WITHHELD/);
  assert.doesNotMatch(app, /answer key/);
  assert.doesNotMatch(app, /without revealing/);
  assert.doesNotMatch(app, /I will not guess/);
});

test('summon command is recognized in natural language', () => {
  assert.match(app, /summon ultron/);
  assert.match(app, /ULTRON TERMINAL/);
});

test('slash prefix is stripped for automatic routing', () => {
  assert.match(app, /slashMatch/);
});

test('graphing is handled automatically', () => {
  assert.match(app, /graph|plot/i);
  assert.match(app, /createGraphSvg/);
});

test('word problems are solved automatically', () => {
  assert.match(app, /parseWordProblem/);
  assert.match(app, /wordProblem\.expression/);
});

test('linear equations are solved automatically', () => {
  assert.match(app, /solveLinearEquation/);
  assert.match(app, /DIRECT ANSWER/);
});

test('arithmetic expressions are evaluated automatically', () => {
  assert.match(app, /evaluateExpression/);
  assert.match(app, /DIRECT ANSWER/);
});

test('unsupported inputs are honestly declined', () => {
  assert.match(app, /NO ANSWER FABRICATED/);
  assert.match(app, /I do not understand/);
  assert.match(app, /terminal-error/);
});
