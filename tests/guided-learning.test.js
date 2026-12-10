import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

const source = await readFile(new URL('../app.js', import.meta.url), 'utf8');
const start = source.indexOf('function answerAgent(){');
const end = source.indexOf('function bindLearning()', start);
assert.notEqual(start, -1, 'answerAgent exists');
assert.notEqual(end, -1, 'answerAgent has a stable boundary');
const answerAgent = source.slice(start, end);

test('ordinary learner input is answered directly via automatic tool routing', () => {
  // No slash command gatekeeper — tools route automatically
  assert.equal(answerAgent.includes('runAgentCommand(raw)'), false, 'No runAgentCommand gatekeeper');
  assert.equal(answerAgent.includes(String.fromCharCode(92, 92, 115)), false, 'regex whitespace escapes must not be doubled');
  assert.equal(answerAgent.includes(String.fromCharCode(92, 92, 110)), false, 'newline escapes must not be doubled');
  // Direct answers are given
  assert.match(answerAgent, /wordProblem\.result/);
  assert.match(answerAgent, /DIRECT ANSWER/);
  // evaluateExpression is used to compute answers
  assert.match(answerAgent, /evaluateExpression\(/);
  // solveLinearEquation produces x = value answers
  assert.match(answerAgent, /x = .*result\.value/);
  // No tutor language
  assert.doesNotMatch(answerAgent, /GUIDED LEARNING · ANSWER WITHHELD/);
  assert.doesNotMatch(answerAgent, /GUIDED EQUATION MODE · FINAL VALUE WITHHELD/);
  assert.doesNotMatch(answerAgent, /GUIDED CALCULATION · FINAL RESULT WITHHELD/);
  assert.doesNotMatch(answerAgent, /answer key/);
  assert.doesNotMatch(answerAgent, /without revealing/);
  assert.doesNotMatch(answerAgent, /I will not guess/);
});

test('slash prefix is stripped for automatic routing', () => {
  assert.match(answerAgent, /slashMatch/);
  assert.match(answerAgent, /query=slashMatch\[2\]/);
});

test('graphing is handled automatically', () => {
  assert.match(answerAgent, /graph|plot/i);
  assert.match(answerAgent, /createGraphSvg/);
});

test('word problems are solved automatically', () => {
  assert.match(answerAgent, /parseWordProblem\(query\)/);
  assert.match(answerAgent, /wordProblem\.expression.*wordProblem\.result/);
});

test('linear equations are solved automatically', () => {
  assert.match(answerAgent, /solveLinearEquation\(equation\[1\]\)/);
  assert.match(answerAgent, /DIRECT ANSWER/);
});

test('arithmetic expressions are evaluated automatically', () => {
  assert.match(answerAgent, /evaluateExpression\(query\)/);
  assert.match(answerAgent, /DIRECT ANSWER/);
});
