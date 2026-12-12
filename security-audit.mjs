import { readFile } from 'node:fs/promises';

const paths = [
  'index.html',
  'app.js',
  'logic-engine.js',
  'english-tokenizer.js',
  'english-understanding.js',
  'math-proofs.js',
  'preferences.js',
  'src/english-parser.js',
  'src/english-understanding.js',
  'src/english-wordlist.js',
  'src/english-pos.js',
  'graph-tool.js',
  'math-engine.js',
  'math-tools.js',
  'memory-store.js',
  'runtime-config.js',
  'runtime-status.js',
  'word-problems.js',
  'provider-directory.js',
  'supabase-integration.js',
  'styles.css'
];
const problems = [];
const sources = new Map();

for (const path of paths) {
  try {
    sources.set(path, await readFile(new URL('./' + path, import.meta.url), 'utf8'));
  } catch (error) {
    problems.push(path + ': could not read required frontend source (' + error.message + ')');
  }
}

const combined = [...sources.entries()]
  .filter(([path]) => path.endsWith('.js') || path.endsWith('.html'))
  .map(([, source]) => source)
  .join('\n');
const secretPatterns = [
  /-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----/i,
  /\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b/,
  /\bgithub_pat_[A-Za-z0-9_]{20,}\b/,
  /\bsb_secret_[A-Za-z0-9_-]{12,}\b/,
  /\bsk-(?:proj|ant)-[A-Za-z0-9_-]{16,}\b/
];
for (const pattern of secretPatterns) {
  if (pattern.test(combined)) problems.push('Frontend source contains a token/private-key pattern matching ' + pattern);
}

for (const [path, source] of sources) {
  if (/\beval\s*\(|\bnew\s+Function\s*\(|\bdocument\.write\s*\(/.test(source)) {
    problems.push(path + ': unsafe dynamic-code or document.write primitive detected');
  }
  if (/\b(?:XMLHttpRequest|WebSocket|EventSource)\b/.test(source)) {
    problems.push(path + ': unreviewed raw network transport detected');
  }
  if (/api\.openai\.com|api\.anthropic\.com|generativelanguage\.googleapis\.com|api\.cohere\.ai|bedrock-runtime\.[a-z0-9-]+\.amazonaws\.com/i.test(source)) {
    problems.push(path + ': external AI API endpoint detected');
  }
}

const html = sources.get('index.html') || '';
const app = sources.get('app.js') || '';
const integration = sources.get('supabase-integration.js') || '';
const css = sources.get('styles.css') || '';
if (/data-page="(?:owner|signup|pairing)"/i.test(html + app)) problems.push('Public frontend contains an owner, signup, or pairing navigation route.');
if (/id="training-(?:start|pause|stop|resume|save)"/i.test(html + app)) problems.push('Public frontend contains a training job mutation control.');
if (/@import\s+url\s*\(\s*['"]?https?:/i.test(css)) problems.push('Stylesheet imports a remote resource; use local/system assets instead.');
if (!/const\s+PUBLISHABLE_KEY\s*=\s*['"]sb_publishable_[^'"]+['"]/.test(integration)) {
  problems.push('Supabase browser integration does not declare a publishable (browser-safe) key.');
}
if (/service_role|sb_secret_/.test(integration)) problems.push('Supabase browser integration contains a server-only key marker.');
const appFetches = app.match(/\bfetch\s*\(/g) || [];
const hasServersFetch = app.includes("fetch('./servers.json'");
const hasCodeStatsFetch = app.includes("fetch('./code-stats.json'");
const hasWikipediaFetch = /en\.wikipedia\.org\/w\/api\.php/.test(app);
if (!hasServersFetch || !hasCodeStatsFetch || !hasWikipediaFetch) {
  problems.push('Expected fetch targets in app.js: same-origin servers.json and code-stats.json reads, plus Wikipedia API research fetch (en.wikipedia.org/w/api.php).');
}
if (appFetches.length > 3) {
  problems.push('Too many direct fetch calls in app.js (' + appFetches.length + '); expected at most 3 (servers.json, code-stats.json, Wikipedia API).');
}
if (!integration.includes('/functions/v1/training-control') || !integration.includes("action: 'public_status'")) {
  problems.push('Supabase browser integration does not match the fixed public_status endpoint contract.');
}
// Bounded rational-parsing contracts (regression guard for the PR #262-#264
// audit): each caller-controlled numeric entry point must keep its bounded
// parser or budget constant wired. If a refactor removes the import/guard,
// this fails before an unbounded Fraction(...) conversion can return.
const boundedParserContracts = [
  ['ultron_core/exact_rational.py', [
    /if len\(text\) > MAX_RATIONAL_TEXT_CHARS/,
    /abs\(int\(match\.group\(1\)\)\) > MAX_DECIMAL_EXPONENT/,
    /result\.numerator\.bit_length\(\) > MAX_RATIONAL_BITS/,
  ]],
  ['ultron_core/evaluation.py', [
    /parse_fraction_text\(/,
    /wilson interval requires 0 <= successes <= trials/,
  ]],
  ['ultron_core/data_generation.py', [/check_rational_text_budgets\(/, /_MAX_VALIDATED_INPUT_CHARS/]],
  ['ultron_core/dataset_math_validation.py', [/parse_fraction_text\(/]],
  ['ultron_core/dataset_quality_extensions.py', [/parse_fraction_text\(/]],
  ['ultron_core/math_solver_tool.py', [/parse_bounded_rational\(/]],
  ['ultron_core/answer_equivalence.py', [
    /bit_length\(\) > MAX_RATIONAL_BITS/,
    /len\(value\) > MAX_SOURCE_CHARS/,
  ]],
  ['ultron_core/stage_c_steps.py', [
    /_MAX_AST_NODES\s*=\s*128/,
    /_MAX_TRACE_STEPS\s*=\s*256/,
    /_MAX_LITERAL_CHARS\s*=\s*128/,
  ]],
  ['tools/level1_math/ultron_level1/verifier.py', [/len\(value\) > _MAX_ANSWER_TEXT_CHARS/, /exponent exceeds 1024/]],
];
for (const [path, required] of boundedParserContracts) {
  try {
    const source = await readFile(new URL('./' + path, import.meta.url), 'utf8');
    for (const pattern of required) {
      if (!pattern.test(source)) {
        problems.push(path + ': bounded rational parser contract lost (' + pattern + ')');
      }
    }
  } catch (error) {
    problems.push(path + ': could not read for parser contract (' + error.message + ')');
  }
}

if (problems.length) {
  process.stderr.write('ULTRON focused security audit failed:\n- ' + problems.join('\n- ') + '\n');
  process.exitCode = 1;
} else {
  process.stdout.write('ULTRON focused static security audit passed. This is a heuristic source scan, not a security certification.\n');
}
