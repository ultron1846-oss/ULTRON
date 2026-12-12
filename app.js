import { normalizeMemoryPreference } from './preferences.js?v=20261125-1';
import { createRuntimeConfig, serializeRuntimeConfig } from './runtime-config.js?v=20261127-1';
import { supabaseBackendAudit, fetchSupabasePublicStatus } from './supabase-integration.js?v=20261128-1';
import { RuntimeStatusMonitor, formatStatusAge } from './runtime-status.js?v=20261128-1';
import { validateProviderDirectory } from './provider-directory.js?v=20261128-1';
import { getMemorySummary, listExperiences, listRecords, clearMemory, exportMemory, importMemory, saveExperience } from './memory-store.js?v=20261124-5';

const pageNames = { overview:'Overview', learning:'Mathematics topics', memory:'Memory vault', servers:'Servers & Colab', training:'Training control', backend:'Supabase backend', settings:'Settings', terminal:'Terminal' };
const topics = [
  {name:'Arithmetic',command:'/arithmetic',symbol:'＋',level:'AVAILABLE',desc:'Numbers, operations, fractions and ratios.',intro:'Arithmetic studies number systems and the operations used to calculate with them.',formula:'a + b · a − b · a × b · a ÷ b',example:'18 × 7 = 126',prereq:'Whole numbers'},
  {name:'Algebra',command:'/algebra',symbol:'x',level:'PLANNED',desc:'Expressions, equations and relationships.',intro:'Algebra represents unknown values with symbols and studies relationships between quantities.',formula:'ax + b = c',example:'2x + 3 = 11 → x = 4',prereq:'Arithmetic'},
  {name:'Geometry',command:'/geometry',symbol:'△',level:'PLANNED',desc:'Shapes, measurement and spatial reasoning.',intro:'Geometry studies points, lines, angles, shapes, distance and spatial relationships.',formula:'A rectangle = length × width',example:'A 4 by 3 rectangle has area 12 square units.',prereq:'Arithmetic'},
  {name:'Trigonometry',command:'/trigonometry',symbol:'∠',level:'PLANNED',desc:'Angles and relationships in triangles.',intro:'Trigonometry relates angles to side lengths and periodic functions.',formula:'sin θ = opposite / hypotenuse',example:'For a right triangle, use the side ratio relative to the chosen angle.',prereq:'Geometry'},
  {name:'Calculus',command:'/calculus',symbol:'∫',level:'PLANNED',desc:'Limits, derivatives and integrals.',intro:'Calculus studies change and accumulation through limits, derivatives and integrals.',formula:'d(xⁿ)/dx = n·xⁿ⁻¹',example:'The derivative of x² is 2x.',prereq:'Algebra and functions'},
  {name:'Linear algebra',command:'/linear-algebra',symbol:'▦',level:'PLANNED',desc:'Vectors, matrices and linear systems.',intro:'Linear algebra studies vectors, matrices, linear transformations and systems of equations.',formula:'A x = b',example:'A matrix can represent a linear transformation.',prereq:'Algebra'},
  {name:'Probability',command:'/probability',symbol:'P',level:'PLANNED',desc:'Chance, events and distributions.',intro:'Probability quantifies uncertainty and the likelihood of events.',formula:'P(A) = favourable outcomes / equally likely outcomes',example:'A fair coin has probability 1/2 of landing heads.',prereq:'Fractions'},
  {name:'Statistics',command:'/statistics',symbol:'σ',level:'PLANNED',desc:'Data, variation and inference.',intro:'Statistics describes data and supports conclusions while accounting for variation.',formula:'Mean = sum of values / number of values',example:'The mean of 2, 4 and 6 is 4.',prereq:'Arithmetic'},
  {name:'Number theory',command:'/number-theory',symbol:'ℤ',level:'PLANNED',desc:'Integers, divisibility and primes.',intro:'Number theory investigates the properties and relationships of integers.',formula:'a = bq + r',example:'17 = 5 × 3 + 2.',prereq:'Arithmetic'},
  {name:'Logic & proofs',command:'/logic-proofs',symbol:'∴',level:'PLANNED',desc:'Statements, arguments and proof methods.',intro:'Mathematical logic studies formal statements, valid inference and proof.',formula:'P and (P → Q) imply Q',example:'A proof must justify each inference from assumptions or established results.',prereq:'Foundational reasoning'}
];

let terminalUltronSummoned = false;
let terminalHistory = [];
let terminalHistoryIndex = -1;
let terminalOutput = null;
let terminalInput = null;
let terminalPrompt = null;

const TERMINAL_PROMPT = 'ultron:~$ ';

function esc(value){return String(value).replace(/[&<>\"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}

function terminalWrite(html, className='') {
  const line = document.createElement('div');
  line.className = 'terminal-line ' + className;
  line.innerHTML = html;
  terminalOutput.appendChild(line);
  terminalOutput.scrollTop = terminalOutput.scrollHeight;
}

function terminalPromptLine() {
  const p = document.createElement('div');
  p.className = 'terminal-prompt';
  const pre = document.createElement('span');
  pre.className = 'terminal-prompt-text';
  pre.textContent = TERMINAL_PROMPT;
  const input = document.createElement('input');
  input.type = 'text';
  input.className = 'terminal-input';
  input.autocomplete = 'off';
  input.spellcheck = false;
  input.addEventListener('keydown', onTerminalKeydown);
  input.addEventListener('input', () => { input.style.width = (input.value.length + 2) + 'ch'; });
  p.append(pre, input);
  terminalOutput.appendChild(p);
  terminalPrompt = p;
  terminalInput = input;
  input.focus();
  terminalOutput.scrollTop = terminalOutput.scrollHeight;
  return input;
}

function onTerminalKeydown(event) {
  if (event.key === 'Enter') {
    const raw = terminalInput.value.trim();
    terminalInput.value = '';
    terminalInput.style.width = '2ch';
    terminalHistory.push(raw);
    terminalHistoryIndex = terminalHistory.length;
    if (raw !== '') terminalWrite('<span class="terminal-user">' + esc(raw) + '</span>', 'terminal-user-line');
    processTerminalCommand(raw);
    return;
  }
  if (event.key === 'ArrowUp') {
    event.preventDefault();
    if (terminalHistory.length === 0) return;
    terminalHistoryIndex = Math.max(0, terminalHistoryIndex - 1);
    terminalInput.value = terminalHistory[terminalHistoryIndex];
    terminalInput.style.width = (terminalInput.value.length + 2) + 'ch';
    return;
  }
  if (event.key === 'ArrowDown') {
    event.preventDefault();
    if (terminalHistory.length === 0) return;
    terminalHistoryIndex = Math.min(terminalHistory.length - 1, terminalHistoryIndex + 1);
    if (terminalHistoryIndex === terminalHistory.length - 1) {
      terminalInput.value = '';
    } else {
      terminalInput.value = terminalHistory[terminalHistoryIndex];
    }
    terminalInput.style.width = (terminalInput.value.length + 2) + 'ch';
    return;
  }
  if (event.key === 'Escape') {
    terminalInput.value = '';
    terminalInput.style.width = '2ch';
  }
}

// DIRECT ANSWER: deterministic local computation only, no guessing, no fabrication.
// NO ANSWER FABRICATED: unsupported inputs are honestly declined.
function processTerminalCommand(raw) {
  const lower = raw.toLowerCase().trim();
  const parts = raw.trim().split(/\s+/);
  const cmd = parts[0];
  const args = parts.slice(1).join(' ');

  if (!terminalUltronSummoned) {
    if (lower === 'help' || lower === '?') {
      terminalWrite('<span class="terminal-dim">Available before summoning:</span>', 'terminal-dim');
      terminalWrite('<span class="terminal-cmd">summon ultron</span> — summon ULTRON to answer questions', 'terminal-ok');
      terminalWrite('<span class="terminal-cmd">help</span> — show this help', 'terminal-ok');
      terminalWrite('<span class="terminal-cmd">clear</span> — clear the screen', 'terminal-ok');
      terminalWrite('<span class="terminal-cmd">status</span> — system status', 'terminal-ok');
      terminalWrite('<span class="terminal-dim">Type <span class="terminal-cmd">summon ultron</span> to begin.</span>', 'terminal-dim');
      terminalPromptLine();
      return;
    }
    if (lower === 'clear') {
      terminalOutput.innerHTML = '';
      terminalWrite('<span class="terminal-banner">ULTRON TERMINAL — deterministic local mathematics workspace</span>', 'terminal-banner');
      terminalWrite('<span class="terminal-dim">Type <span class="terminal-cmd">help</span> for commands, or <span class="terminal-cmd">summon ultron</span> to summon ULTRON.</span>', 'terminal-dim');
      terminalWrite('', 'terminal-spacer');
      terminalPromptLine();
      return;
    }
    if (lower === 'status') {
      terminalWrite('<span class="terminal-dim">ULTRON Terminal · Not summoned</span>', 'terminal-dim');
      terminalWrite('Model: untrained · Training: disabled · API: none · Backend: none', 'terminal-ok');
      terminalPromptLine();
      return;
    }
    if (lower === 'summon' || lower === 'summon ultron' || lower === 'call ultron' || lower === 'ultron') {
      terminalUltronSummoned = true;
      terminalWrite('<span class="terminal-banner">[ULTRON SUMMONED]</span>', 'terminal-summoned');
      terminalWrite('I am ULTRON — your local deterministic mathematics and logic assistant.', 'terminal-ultron');
      terminalWrite('I can help with arithmetic, linear equations, word problems, function graphs, and propositional logic — all computed in your browser, no AI API.', 'terminal-ultron');
      terminalWrite('<span class="terminal-dim">Type your question, or <span class="terminal-cmd">exit</span> to return to the terminal.</span>', 'terminal-dim');
      terminalPromptLine();
      return;
    }
    terminalWrite('<span class="terminal-error">Unknown command. Type <span class="terminal-cmd">help</span> for commands, or <span class="terminal-cmd">summon ultron</span> to summon ULTRON.</span>', 'terminal-error');
    terminalPromptLine();
    return;
  }

  if (lower === 'exit' || lower === 'quit' || lower === 'leave') {
    terminalUltronSummoned = false;
    terminalWrite('<span class="terminal-banner">[ULTRON DISMISSED]</span>', 'terminal-dismissed');
    terminalWrite('Returned to terminal. Type <span class="terminal-cmd">summon ultron</span> to summon me again.', 'terminal-dim');
    terminalPromptLine();
    return;
  }
  if (lower === 'help' || lower === '?') {
    terminalWrite('<span class="terminal-dim">ULTRON commands:</span>', 'terminal-dim');
    terminalWrite('<span class="terminal-cmd">12 + 5</span> — arithmetic expression', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd">2x + 3 = 11</span> — linear equation in x', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd">graph y=x^2</span> — plot a function', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd">Mia has three apples and gets five more.</span> — word problem', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd">topics</span> — mathematics roadmap', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd">logic truth-table p AND q</span> — propositional logic truth table', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd">logic tautology p OR NOT p</span> — check if always true', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd">logic equivalent p AND q q AND p</span> — check logical equivalence', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd">logic knights A says isKnight(A), B says NOT isKnight(A)</span> — knights and knaves', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd">exit</span> — dismiss ULTRON', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (lower === 'topics') {
    terminalWrite('<span class="terminal-dim">Mathematics topics:</span>', 'terminal-dim');
    for (const topic of topics) {
      terminalWrite('<span class="terminal-cmd">' + esc(topic.command) + '</span> — ' + esc(topic.name) + ' [' + esc(topic.level) + ']', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }
  if (lower === 'clear') {
    terminalOutput.innerHTML = '';
    terminalWrite('<span class="terminal-banner">[ULTRON SUMMONED]</span>', 'terminal-summoned');
    terminalPromptLine();
    return;
  }

  let query = lower;
  const slashMatch = raw.match(/^\/(\w+)\s+(.*)$/);
  if (slashMatch) query = slashMatch[2];

  if (/^(graph|plot)\b/i.test(query)) {
    const expression = query.replace(/^(graph|plot)\s*/i, '').trim();
    if (!expression) {
      terminalWrite('<span class="terminal-error">Usage: graph <function>. Example: graph y=x^2</span>', 'terminal-error');
    } else {
      try {
        terminalWrite('<span class="terminal-ok">Graph generated for ' + esc(expression) + '</span>', 'terminal-ok');
        terminalWrite('<div class="terminal-graph-wrap">' + createGraphSvg(expression) + '</div>', 'terminal-graph');
      } catch (error) {
        terminalWrite('<span class="terminal-error">Graph error: ' + esc(error.message) + '</span>', 'terminal-error');
      }
    }
    terminalPromptLine();
    return;
  }

  const wordProblem = parseWordProblem(query);
  if (wordProblem.kind === 'solved') {
    terminalWrite('<span class="terminal-ok">' + esc(wordProblem.expression) + ' = ' + esc(wordProblem.result) + '. ' + esc(wordProblem.explanation) + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }

  const equation = query.match(/^(?:solve\s+)?([0-9xX+*/().\s^=-]+=[0-9xX+*/().\s^=-]+)$/i);
  if (equation) {
    try {
      const result = solveLinearEquation(equation[1]);
      if (result.kind === 'unique') terminalWrite('<span class="terminal-ok">x = ' + esc(result.value) + '</span>', 'terminal-ok');
      else if (result.kind === 'all-real') terminalWrite('<span class="terminal-ok">All real numbers satisfy this equation.</span>', 'terminal-ok');
      else terminalWrite('<span class="terminal-ok">No real number satisfies this equation.</span>', 'terminal-ok');
    } catch (error) {
      terminalWrite('<span class="terminal-error">I can\'t solve this equation: ' + esc(error.message) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  if (query.includes('=')) {
    terminalWrite('<span class="terminal-error">I can\'t parse this as a supported equation. One equals sign and one linear variable x.</span>', 'terminal-error');
    terminalPromptLine();
    return;
  }

  if (/^[0-9+*/().\s^×÷−-]+$/.test(query)) {
    try {
      const value = evaluateExpression(query);
      terminalWrite('<span class="terminal-ok">' + esc(query) + ' = ' + esc(value) + '</span>', 'terminal-ok');
    } catch (error) {
      terminalWrite('<span class="terminal-error">I can\'t calculate that expression: ' + esc(error.message) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  try {
    const value = evaluateExpression(query);
    terminalWrite('<span class="terminal-ok">' + esc(query) + ' = ' + esc(value) + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  } catch { /* fall through */ }

  const eqMatch = query.match(/^([0-9xX+*/().\s^=-]+=[0-9xX+*/().\s^=-]+)$/i);
  if (eqMatch) {
    try {
      const result = solveLinearEquation(eqMatch[1]);
      if (result.kind === 'unique') terminalWrite('<span class="terminal-ok">x = ' + esc(result.value) + '</span>', 'terminal-ok');
      else if (result.kind === 'all-real') terminalWrite('<span class="terminal-ok">All real numbers satisfy this equation.</span>', 'terminal-ok');
      else terminalWrite('<span class="terminal-ok">No real number satisfies this equation.</span>', 'terminal-ok');
    } catch (error) {
      terminalWrite('<span class="terminal-error">I can\'t solve that equation: ' + esc(error.message) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  const logicMatch = query.match(/^logic\s+(.+)$/i);
  if (logicMatch) {
    const logicInput = logicMatch[1].trim();
    const ttMatch = logicInput.match(/^(?:truth-table|tt)\s+(.+)$/i);
    if (ttMatch) {
      try {
        const result = truthTable(ttMatch[1]);
        terminalWrite('<span class="terminal-ok">Truth table for: ' + esc(ttMatch[1]) + '</span>', 'terminal-ok');
        terminalWrite('<pre style="font-family:inherit;font-size:inherit;margin:4px 0;white-space:pre-wrap;">' + esc(formatTruthTable(result)) + '</pre>', 'terminal-ok');
      } catch (error) {
        terminalWrite('<span class="terminal-error">Logic error: ' + esc(error.message) + '</span>', 'terminal-error');
      }
      terminalPromptLine();
      return;
    }
    const taMatch = logicInput.match(/^(?:tautology|is-tautology)\s+(.+)$/i);
    if (taMatch) {
      try {
        const result = truthTable(taMatch[1]);
        terminalWrite('<span class="terminal-ok">' + esc(result.allTrue ? 'TAUTOLOGY — always true' : 'NOT a tautology (' + result.classification + ')') + '</span>', 'terminal-ok');
      } catch (error) {
        terminalWrite('<span class="terminal-error">Logic error: ' + esc(error.message) + '</span>', 'terminal-error');
      }
      terminalPromptLine();
      return;
    }
    const contraMatch = logicInput.match(/^(?:contradiction|is-contradiction)\s+(.+)$/i);
    if (contraMatch) {
      try {
        const result = truthTable(contraMatch[1]);
        terminalWrite('<span class="terminal-ok">' + esc(result.allFalse ? 'CONTRADICTION — always false' : 'NOT a contradiction (' + result.classification + ')') + '</span>', 'terminal-ok');
      } catch (error) {
        terminalWrite('<span class="terminal-error">Logic error: ' + esc(error.message) + '</span>', 'terminal-error');
      }
      terminalPromptLine();
      return;
    }
    const eqMatch2 = logicInput.match(/^(?:equivalent|equiv)\s+(.+?)\s+(.+)$/i);
    if (eqMatch2) {
      try {
        const equivalent = areEquivalent(eqMatch2[1], eqMatch2[2]);
        terminalWrite('<span class="terminal-ok">' + esc(equivalent ? 'LOGICALLY EQUIVALENT' : 'NOT logically equivalent') + '</span>', 'terminal-ok');
      } catch (error) {
        terminalWrite('<span class="terminal-error">Logic error: ' + esc(error.message) + '</span>', 'terminal-error');
      }
      terminalPromptLine();
      return;
    }
    const kkMatch = logicInput.match(/^(?:knights|knights-and-knaves)\s+(.+)$/i);
    if (kkMatch) {
      try {
        // Parse "A says X, B says Y" format
        const parts = kkMatch[1].split(/\s*,\s*/);
        const statements = [];
        for (const part of parts) {
          const m = part.match(/^(\w+)\s+says\s+(.+)$/i);
          if (!m) throw new Error('Invalid knights puzzle format. Use: knights A says <expr>, B says <expr>');
          statements.push({ name: m[1], says: m[2] });
        }
        const result = solveKnightsAndKnaves(statements);
        terminalWrite('<span class="terminal-ok">' + esc(formatKnightsAndKnaves(result)) + '</span>', 'terminal-ok');
      } catch (error) {
        terminalWrite('<span class="terminal-error">Logic error: ' + esc(error.message) + '</span>', 'terminal-error');
      }
      terminalPromptLine();
      return;
    }
    terminalWrite('<span class="terminal-error">Unknown logic command. Try: <span class="terminal-cmd\">logic truth-table p AND q</span>, <span class="terminal-cmd\">logic tautology p OR NOT p</span>, <span class="terminal-cmd\">logic equivalent p AND q q AND p</span>, or <span class="terminal-cmd\">logic knights A says isKnight(A), B says NOT isKnight(A)</span></span>', 'terminal-error');
    terminalPromptLine();
    return;
  }

  // Command prefixes: calculate/solve/compute/find/convert/what is <expression>
  const prefixMatch = query.match(/^(calculate|solve|compute|find|convert|what is|whats)\s+(.+)$/i);
  if (prefixMatch) {
    const action = prefixMatch[1].toLowerCase();
    const target = prefixMatch[2].trim();

    // Unit conversion: convert <number> <from> to <to>
    if (action === 'convert') {
      const convMatch = target.match(/^([0-9.]+)\s+(\w+)\s+to\s+(\w+)$/i);
      if (convMatch) {
        try {
          const result = convertUnits(parseFloat(convMatch[1]), convMatch[2], convMatch[3]);
          terminalWrite('<span class="terminal-ok">' + esc(convMatch[1]) + ' ' + esc(convMatch[2]) + ' = ' + esc(result.value) + ' ' + esc(result.to) + '</span>', 'terminal-ok');
        } catch (error) {
          terminalWrite('<span class="terminal-error">Conversion error: ' + esc(error.message) + '</span>', 'terminal-error');
        }
        terminalPromptLine();
        return;
      }
    }

    // Percentage: X% of Y
    const pctMatch = target.match(/^([0-9.]+)%\s+of\s+([0-9.]+)$/i);
    if (pctMatch) {
      const value = (parseFloat(pctMatch[1]) / 100) * parseFloat(pctMatch[2]);
      terminalWrite('<span class="terminal-ok">' + esc(pctMatch[1]) + '% of ' + esc(pctMatch[2]) + ' = ' + esc(value) + '</span>', 'terminal-ok');
      terminalPromptLine();
        return;
      }

    // Percentage: X is what % of Y
    const pctMatch2 = target.match(/^([0-9.]+)\s+is\s+what\s+%\s+of\s+([0-9.]+)$/i);
    if (pctMatch2) {
      const value = (parseFloat(pctMatch2[1]) / parseFloat(pctMatch2[2])) * 100;
      terminalWrite('<span class="terminal-ok">' + esc(pctMatch2[1]) + ' is ' + esc(value) + '% of ' + esc(pctMatch2[2]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return;
    }

    // Otherwise evaluate as expression or equation
    try {
      const value = evaluateExpression(target);
      terminalWrite('<span class="terminal-ok">' + esc(target) + ' = ' + esc(value) + '</span>', 'terminal-ok');
    } catch {
      try {
        const eqMatch = target.match(/^([0-9xX+*/().\s^=-]+=[0-9xX+*/().\s^=-]+)$/i);
        if (eqMatch) {
          const result = solveLinearEquation(eqMatch[1]);
          if (result.kind === 'unique') terminalWrite('<span class="terminal-ok\">x = ' + esc(result.value) + '</span>', 'terminal-ok');
          else if (result.kind === 'all-real') terminalWrite('<span class="terminal-ok\">All real numbers satisfy this equation.</span>', 'terminal-ok');
          else terminalWrite('<span class="terminal-ok\">No real number satisfies this equation.</span>', 'terminal-ok');
        } else {
          terminalWrite('<span class="terminal-error\">I can\'t calculate that: ' + esc(target) + '</span>', 'terminal-error');
        }
      } catch (error) {
        terminalWrite('<span class="terminal-error\">I can\'t solve that: ' + esc(error.message) + '</span>', 'terminal-error');
      }
    }
    terminalPromptLine();
    return;
  }

  // Number theory: is X prime, factorial X, fibonacci X
  const primeMatch = query.match(/^is\s+([0-9]+)\s+prime$/i);
  if (primeMatch) {
    const n = parseInt(primeMatch[1]);
    terminalWrite('<span class="terminal-ok">' + esc(n) + ' is ' + esc(isPrime(n) ? 'prime' : 'not prime') + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  const factMatch = query.match(/^factorial\s+([0-9]+)$/i);
  if (factMatch) {
    const n = parseInt(factMatch[1]);
    if (n < 0 || n > 170) {
      terminalWrite('<span class="terminal-error\">Factorial only supported for 0 to 170.</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-ok\">' + esc(n) + '! = ' + esc(factorial(n)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }
  const fibMatch = query.match(/^fibonacci\s+([0-9]+)$/i);
  if (fibMatch) {
    const n = parseInt(fibMatch[1]);
    if (n < 0 || n > 92) {
      terminalWrite('<span class="terminal-error\">Fibonacci only supported for 0 to 92.</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-ok\">fibonacci(' + esc(n) + ') = ' + esc(fibonacci(n)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }

  // Quadratic equation: ax^2 + bx + c = 0
  const quadMatch = query.match(/^(?:quadratic|solve quadratic)\s+(.+)$/i);
  if (quadMatch) {
    try {
      const result = solveQuadratic(quadMatch[1]);
      terminalWrite('<span class="terminal-ok\">' + esc(result.text) + '</span>', 'terminal-ok');
    } catch (error) {
      terminalWrite('<span class="terminal-error\">Quadratic error: ' + esc(error.message) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // System of linear equations: 2x + 3y = 11, x - y = 1
  const sysMatch = query.match(/^(?:system|solve system)\s+(.+)$/i);
  if (sysMatch) {
    try {
      const result = solveLinearSystem(sysMatch[1]);
      terminalWrite('<span class="terminal-ok\">' + esc(result.text) + '</span>', 'terminal-ok');
    } catch (error) {
      terminalWrite('<span class="terminal-error\">System error: ' + esc(error.message) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // GCD and LCM: gcd 48 18, lcm 12 18
  const gcdMatch = query.match(/^gcd\s+([0-9]+)\s+([0-9]+)$/i);
  if (gcdMatch) {
    const a = parseInt(gcdMatch[1]);
    const b = parseInt(gcdMatch[2]);
    terminalWrite('<span class="terminal-ok\">gcd(' + esc(a) + ', ' + esc(b) + ') = ' + esc(gcd(a, b)) + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  const lcmMatch = query.match(/^lcm\s+([0-9]+)\s+([0-9]+)$/i);
  if (lcmMatch) {
    const a = parseInt(lcmMatch[1]);
    const b = parseInt(lcmMatch[2]);
    terminalWrite('<span class="terminal-ok\">lcm(' + esc(a) + ', ' + esc(b) + ') = ' + esc(lcm(a, b)) + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }

  // Prime factorization: factors 84, prime-factors 84
  const factorsMatch = query.match(/^(?:factors|prime-factors|primefactors)\s+([0-9]+)$/i);
  if (factorsMatch) {
    const n = parseInt(factorsMatch[1]);
    if (n < 2 || n > 1000000) {
      terminalWrite('<span class="terminal-error\">Factorization supported for 2 to 1,000,000.</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-ok\">' + esc(n) + ' = ' + esc(primeFactorization(n)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }

  // Divisors: divisors 36
  const divisorsMatch = query.match(/^divisors\s+([0-9]+)$/i);
  if (divisorsMatch) {
    const n = parseInt(divisorsMatch[1]);
    if (n < 1 || n > 100000) {
      terminalWrite('<span class="terminal-error\">Divisors supported for 1 to 100,000.</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-ok\">Divisors of ' + esc(n) + ': ' + esc(listDivisors(n)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }

  // Trigonometry: sin 30, cos 45 degrees, tan 60 rad
  const trigMatch = query.match(/^(sin|cos|tan)\s+([0-9.]+)\s*(degrees|deg|rad|radians)?$/i);
  if (trigMatch) {
    const func = trigMatch[1].toLowerCase();
    const value = parseFloat(trigMatch[2]);
    const unit = (trigMatch[3] || 'rad').toLowerCase();
    const radians = (unit === 'degrees' || unit === 'deg') ? value * Math.PI / 180 : value;
    let result;
    if (func === 'sin') result = Math.sin(radians);
    else if (func === 'cos') result = Math.cos(radians);
    else result = Math.tan(radians);
    terminalWrite('<span class="terminal-ok\">' + esc(func.toUpperCase()) + '(' + esc(value) + esc(unit === 'degrees' || unit === 'deg' ? '°' : '') + ') = ' + esc(result.toFixed(6)) + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }

  // Logarithms: log 100, ln 10, log2 8, log10 1000
  const logMatch = query.match(/^(ln|log2|log10|log)\s+([0-9.]+)$/i);
  if (logMatch) {
    const func = logMatch[1].toLowerCase();
    const value = parseFloat(logMatch[2]);
    if (value <= 0) {
      terminalWrite('<span class="terminal-error\">Logarithm argument must be positive.</span>', 'terminal-error');
    } else {
      let result;
      if (func === 'ln') result = Math.log(value);
      else if (func === 'log2') result = Math.log2(value);
      else if (func === 'log10') result = Math.log10(value);
      else result = Math.log(value) / Math.LN10;
      terminalWrite('<span class="terminal-ok\">' + esc(func.toUpperCase()) + '(' + esc(value) + ') = ' + esc(result.toFixed(6)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }

  // Statistics: mean 2 4 6 8 10, median 1 3 5 7 9, stddev 2 4 4 4 5 5 7 9, variance 2 4 4 4 5 5 7 9
  const statsMatch = query.match(/^(mean|median|stddev|variance|mode)\s+(.+)$/i);
  if (statsMatch) {
    const func = statsMatch[1].toLowerCase();
    const nums = statsMatch[2].split(/\s+/).map(parseFloat).filter(n => !isNaN(n));
    if (nums.length === 0) {
      terminalWrite('<span class="terminal-error\">Please provide at least one number.</span>', 'terminal-error');
    } else {
      try {
        let result;
        if (func === 'mean') result = statsMean(nums);
        else if (func === 'median') result = statsMedian(nums);
        else if (func === 'stddev') result = statsStdDev(nums);
        else if (func === 'variance') result = statsVariance(nums);
        else result = statsMode(nums);
        terminalWrite('<span class="terminal-ok\">' + esc(func.toUpperCase()) + '(' + esc(nums.join(', ')) + ') = ' + esc(result) + '</span>', 'terminal-ok');
      } catch (error) {
        terminalWrite('<span class="terminal-error\">Statistics error: ' + esc(error.message) + '</span>', 'terminal-error');
      }
    }
    terminalPromptLine();
    return;
  }

  // Geometry: circle area 5, circle circumference 5, triangle area 3 4, rectangle area 4 6, rectangle perimeter 4 6
  const geoMatch = query.match(/^(circle|triangle|rectangle|square)\s+(area|perimeter|circumference)\s+(.+)$/i);
  if (geoMatch) {
    const shape = geoMatch[1].toLowerCase();
    const what = geoMatch[2].toLowerCase();
    const nums = geoMatch[3].split(/\s+/).map(parseFloat).filter(n => !isNaN(n));
    try {
      let result;
      if (shape === 'circle') {
        if (what === 'area') result = Math.PI * nums[0] * nums[0];
        else if (what === 'circumference') result = 2 * Math.PI * nums[0];
        else throw new Error('Circle supports area or circumference');
      } else if (shape === 'triangle') {
        if (what === 'area') result = 0.5 * nums[0] * nums[1];
        else throw new Error('Triangle supports area (base height)');
      } else if (shape === 'rectangle') {
        if (what === 'area') result = nums[0] * nums[1];
        else if (what === 'perimeter') result = 2 * (nums[0] + nums[1]);
        else throw new Error('Rectangle supports area or perimeter');
      } else if (shape === 'square') {
        if (what === 'area') result = nums[0] * nums[0];
        else if (what === 'perimeter') result = 4 * nums[0];
        else throw new Error('Square supports area or perimeter');
      }
      terminalWrite('<span class="terminal-ok\">' + esc(shape.charAt(0).toUpperCase() + shape.slice(1)) + ' ' + esc(what) + ' = ' + esc(result.toFixed(6)) + '</span>', 'terminal-ok');
    } catch (error) {
      terminalWrite('<span class="terminal-error\">Geometry error: ' + esc(error.message) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // Combinatorics: permutations 5 3, combinations 10 3
  const permMatch = query.match(/^permutations\s+([0-9]+)\s+([0-9]+)$/i);
  if (permMatch) {
    const n = parseInt(permMatch[1]);
    const k = parseInt(permMatch[2]);
    if (k > n || n < 0 || n > 100) {
      terminalWrite('<span class="terminal-error\">Permutations require 0 <= k <= n <= 100.</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-ok\">P(' + esc(n) + ', ' + esc(k) + ') = ' + esc(permutations(n, k)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }
  const combMatch = query.match(/^combinations\s+([0-9]+)\s+([0-9]+)$/i);
  if (combMatch) {
    const n = parseInt(combMatch[1]);
    const k = parseInt(combMatch[2]);
    if (k > n || n < 0 || n > 100) {
      terminalWrite('<span class="terminal-error\">Combinations require 0 <= k <= n <= 100.</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-ok\">C(' + esc(n) + ', ' + esc(k) + ') = ' + esc(combinations(n, k)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }

  // Conversation: what can you do / commands / capabilities
  const capabilityMatch = lower.match(/^(what can you do|what are your commands|capabilities|commands|help me)$/);
  if (capabilityMatch) {
    terminalWrite('<span class="terminal-ok\">I can help you with:</span>', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">12 + 5</span> — arithmetic expression', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">2x + 3 = 11</span> — linear equation in x', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">graph y=x^2</span> — plot a function', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">Mia has three apples and gets five more.</span> — word problem', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">logic truth-table p AND q</span> — propositional logic truth table', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">convert 100 meters to feet</span> — unit conversion', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">20% of 50</span> — percentage calculation', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">is 17 prime</span> — prime check', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">factorial 5</span> — factorial', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">fibonacci 10</span> — Fibonacci number', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">twenty plus five</span> — English word arithmetic', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">what is ten divided by two</span> — natural language math', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">thirty-five</span> — number word to digit', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">x plus five equals ten</span> — English equation with variable', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">twenty plus five equals twenty-five</span> — English equality check', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">hi</span>, <span class="terminal-cmd\">how are you</span>, <span class="terminal-cmd\">what is your name</span> — basic English conversation', 'terminal-ok');
    terminalWrite('<span class="terminal-cmd\">exit</span> — dismiss ULTRON', 'terminal-ok');
    terminalPromptLine();
    return;
  }

  const greetings = ['hi','hello','hey','howdy','greetings','good morning','good afternoon','good evening'];
  const farewells = ['bye','goodbye','see you','take care','farewell'];
  const thanks = ['thank you','thanks','thank you very much','cheers','thx'];
  const aboutUltron = ['what is ultron','who are you','what are you','about ultron','what is this','who built you','who created you'];
  const cannotDo = ['can you','could you','will you','do you','are you able','can ultron','write an essay','summarize','translate','code a','program','browse','search the web','predict','forecast','diagnose','tutor me in','teach me'];

  const howAreYou = ['how are you','how are you doing','how\'s it going','how are things','what\'s up','sup'];
  const yourName = ['what\'s your name','what is your name','your name','name','are you ultron','are you ultron?'];
  const niceToMeet = ['nice to meet you','pleased to meet you','good to meet you','great to meet you'];
  const sorry = ['sorry','apologize','my bad','excuse me','pardon'];
  const yesNo = ['yes','no','okay','ok','sure','alright','indeed','absolutely','certainly'];
  const please = ['please','could you please','can you please'];
  const goodJob = ['good job','well done','nice work','good work','awesome','great','cool'];

  if (greetings.some(g => lower === g || lower.startsWith(g + ' '))) {
    const byes = ['Hi there!','Hello!','Hey!','Howdy!','Greetings!','Good to see you!','Hi!','Hello there!'];
    terminalWrite('<span class="terminal-ok">' + byes[Math.floor(Math.random() * byes.length)] + ' I am ULTRON, your local deterministic mathematics assistant.</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (farewells.some(f => lower === f || lower.startsWith(f + ' '))) {
    const byes = ['Goodbye!','Bye!','See you later!','Take care!','Farewell!','Have a great day!'];
    terminalWrite('<span class="terminal-ok">' + byes[Math.floor(Math.random() * byes.length)] + ' Come back anytime.</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (thanks.some(t => lower === t || lower.startsWith(t + ' '))) {
    const replies = ['You are welcome!','Happy to help!','No problem!','Anytime!','Glad I could help!'];
    terminalWrite('<span class="terminal-ok">' + replies[Math.floor(Math.random() * replies.length)] + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (aboutUltron.some(a => lower === a || lower.includes(a))) {
    terminalWrite('<span class="terminal-ok">I am ULTRON — an independent mathematics workspace that runs entirely in your browser. Deterministic local tools, no model weights, no training, no remote API, no account required.</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (howAreYou.some(h => lower === h || lower.startsWith(h + ' '))) {
    const replies = ['I am functioning well, thank you!','All systems operational!','Doing well, thanks for asking!','Ready to help with math and logic!','Online and ready!'];
    terminalWrite('<span class="terminal-ok">' + replies[Math.floor(Math.random() * replies.length)] + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (yourName.some(n => lower === n || lower.includes(n))) {
    terminalWrite('<span class="terminal-ok">My name is ULTRON — your local deterministic mathematics and logic assistant.</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (niceToMeet.some(n => lower === n || lower.startsWith(n + ' '))) {
    const replies = ['Nice to meet you too!','Pleased to meet you!','Good to meet you!','Great to meet you!'];
    terminalWrite('<span class="terminal-ok">' + replies[Math.floor(Math.random() * replies.length)] + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (sorry.some(s => lower === s || lower.startsWith(s + ' '))) {
    const replies = ['No problem at all!','Don\'t worry about it!','It\'s okay!','No need to apologize!','All good!'];
    terminalWrite('<span class="terminal-ok">' + replies[Math.floor(Math.random() * replies.length)] + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (yesNo.some(y => lower === y)) {
    const replies = ['Understood!','Got it!','Alright!','Okay!','Sure thing!'];
    terminalWrite('<span class="terminal-ok">' + replies[Math.floor(Math.random() * replies.length)] + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (please.some(p => lower === p || lower.startsWith(p + ' '))) {
    terminalWrite('<span class="terminal-ok">I\'m here to help! You can ask me to do math, solve equations, work with logic, or convert units — just type it after summoning me.</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  if (goodJob.some(g => lower === g || lower.startsWith(g + ' '))) {
    const replies = ['Thank you!','Glad I could help!','You\'re welcome!','Happy to assist!','Anytime!'];
    terminalWrite('<span class="terminal-ok">' + replies[Math.floor(Math.random() * replies.length)] + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }

  // Feelings / emotions
  const feelingsMap = {
    happy: ['i am happy',"i'm happy",'feel happy','i feel happy'],
    sad: ['i am sad',"i'm sad",'feel sad','i feel sad'],
    angry: ['i am angry',"i'm angry",'feel angry','i feel angry'],
    excited: ['i am excited',"i'm excited",'feel excited','i feel excited'],
    frustrated: ['i am frustrated',"i'm frustrated",'feel frustrated','i feel frustrated'],
    bored: ['i am bored',"i'm bored",'feel bored','i feel bored'],
    tired: ['i am tired',"i'm tired",'feel tired','i feel tired'],
    confused: ['i am confused',"i'm confused",'feel confused','i feel confused']
  };
  const feelingReplies = {
    happy: ['Glad to hear that!','Wonderful!','Great!','Happy for you!'],
    sad: ["I'm sorry to hear that.","Hope things get better.","Sending good vibes.","I'm here if you want to talk."],
    angry: ['I understand.','Take a deep breath.','Want to talk about it?','I\'m here.'],
    excited: ['Awesome!','That\'s great!','Exciting!','Way to go!'],
    frustrated: ['I understand.','Take a break.','We can work through it together.','Deep breaths.'],
    bored: ['Want to solve a math problem?','Try a logic puzzle!','Type "topics" to explore mathematics.','I\'m here if you need something to do.'],
    tired: ['Get some rest.','Take a break.','I\'ll be here when you\'re ready.','Rest well!'],
    confused: ["I'm here to help.","Try typing \"help\" to see what I can do.","Ask me anything about math or logic.","No problem — what do you need?"]
  };
  for (const [key, phrases] of Object.entries(feelingsMap)) {
    if (phrases.some(p => lower === p || lower.startsWith(p + ' '))) {
      terminalWrite('<span class="terminal-ok">' + feelingReplies[key][Math.floor(Math.random() * feelingReplies[key].length)] + '</span>', 'terminal-ok');
      terminalPromptLine();
      return;
    }
  }

  // Time and date
  const timeMatch = lower.match(/^(what time is it|what\'s the time|current time|tell me the time)$/);
  if (timeMatch) {
    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    terminalWrite('<span class="terminal-ok">The time is ' + esc(timeStr) + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  const dateMatch = lower.match(/^(what\'s the date|what is the date|today\'s date|current date|what day is it)$/);
  if (dateMatch) {
    const now = new Date();
    const dateStr = now.toLocaleDateString([], { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' });
    terminalWrite('<span class="terminal-ok">Today is ' + esc(dateStr) + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }

  // Weather comments
  const weatherWords = ['raining','sunny','cloudy','cold','hot','warm','snowing','windy','stormy','beautiful day','nice weather'];
  for (const w of weatherWords) {
    if (lower.includes(w)) {
      terminalWrite('<span class="terminal-ok">Noted. Back to math and logic whenever you\'re ready.</span>', 'terminal-ok');
      terminalPromptLine();
      return;
    }
  }

  // Math terminology words
  const mathWords = ['sum of','difference between','product of','quotient of','squared','cubed','square root','power of','raised to','factorial of','prime','even','odd','positive','negative','integer','fraction','decimal','percentage'];
  for (const mw of mathWords) {
    if (lower.includes(mw)) {
      terminalWrite('<span class="terminal-ok">I can help with that! Try typing an expression like "12 + 5", "2x + 3 = 11", or use commands like "quadratic x^2 - 5x + 6 = 0".</span>', 'terminal-ok');
      terminalPromptLine();
      return;
    }
  }

  // Agreement / disagreement
  const agree = ['that\'s correct','that is correct','correct','right','i agree','exactly','spot on','true'];
  const disagree = ['that\'s wrong','that is wrong','incorrect','wrong','i disagree','not right','false'];
  for (const a of agree) {
    if (lower === a || lower.startsWith(a + ' ')) {
      terminalWrite('<span class="terminal-ok">Glad we agree! What would you like to work on next?</span>', 'terminal-ok');
      terminalPromptLine();
      return;
    }
  }
  for (const d of disagree) {
    if (lower === d || lower.startsWith(d + ' ')) {
      terminalWrite('<span class="terminal-ok">No problem — let me know what you\'d like to try instead.</span>', 'terminal-ok');
      terminalPromptLine();
      return;
    }
  }

  // Help requests
  const helpReq = ['help me','i need help','can you help','show me how','teach me how','how do i'];
  for (const h of helpReq) {
    if (lower === h || lower.startsWith(h + ' ')) {
      terminalWrite('<span class="terminal-ok">I can help with math, logic, unit conversion, and more. Try: "12 + 5", "2x + 3 = 11", "logic truth-table p AND q", "convert 100 meters to feet", or type "help" for the full list.</span>', 'terminal-ok');
      terminalPromptLine();
      return;
    }
  }

  if (cannotDo.some(c => lower.includes(c))) {
    terminalWrite('<span class="terminal-error">I cannot do that — deterministic local math tools only. No AI API, no web, no essays, no code, no translation, no prediction, no diagnosis.</span>', 'terminal-error');
    terminalPromptLine();
    return;
  }

  // English word math: "twenty plus five", "what is ten divided by two", "thirty"
  const englishExpr = normalizeEnglishMath(query);
  if (englishExpr !== null) {
    try {
      const value = evaluateExpression(englishExpr);
      terminalWrite('<span class="terminal-ok">' + esc(query) + ' = ' + esc(englishExpr) + ' = ' + esc(value) + '</span>', 'terminal-ok');
    } catch {
      terminalWrite('<span class="terminal-error">I can\'t calculate that English expression: ' + esc(query) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // English pattern equations: "what is twenty plus five equal to", "twenty plus five equals twenty-five"
  const engEqMatch = lower.match(/^(?:what is|whats)\\s+(.+)\\s+(?:equal|equals|equal to)\\s*(.+)?$/i);
  if (engEqMatch) {
    const exprPart = engEqMatch[1].trim();
    const resultPart = engEqMatch[2] ? engEqMatch[2].trim() : null;
    const converted = normalizeEnglishMath(exprPart);
    if (converted !== null) {
      try {
        const value = evaluateExpression(converted);
        if (resultPart) {
          const resultConverted = normalizeEnglishMath(resultPart);
          if (resultConverted !== null) {
            const resultValue = evaluateExpression(resultConverted);
            terminalWrite('<span class="terminal-ok">' + esc(exprPart) + ' = ' + esc(value) + ', and ' + esc(resultPart) + ' = ' + esc(resultValue) + '. ' + esc(value === resultValue ? 'They are equal.' : 'They are not equal.') + '</span>', 'terminal-ok');
          } else {
            terminalWrite('<span class="terminal-ok">' + esc(exprPart) + ' = ' + esc(value) + '</span>', 'terminal-ok');
          }
        } else {
          terminalWrite('<span class="terminal-ok">' + esc(exprPart) + ' = ' + esc(value) + '</span>', 'terminal-ok');
        }
      } catch {
        terminalWrite('<span class="terminal-error">I can\'t solve that English equation: ' + esc(query) + '</span>', 'terminal-error');
      }
      terminalPromptLine();
      return;
    }
  }

  // English equation with variable: "x plus five equals ten", "twice x plus three equals eleven"
  const varEqMatch = lower.match(/^(.+)\\s+(?:equal|equals|equal to|is)\\s+([0-9.]+)$/i);
  if (varEqMatch && /\\bx\\b/i.test(varEqMatch[1])) {
    const leftPart = varEqMatch[1].trim();
    const rightVal = parseFloat(varEqMatch[2]);
    const converted = normalizeEnglishMath(leftPart);
    if (converted !== null && /x/i.test(converted)) {
      try {
        const eqForSolver = converted + ' = ' + rightVal;
        const result = solveLinearEquation(eqForSolver);
        if (result.kind === 'unique') {
          terminalWrite('<span class="terminal-ok">x = ' + esc(result.value) + '</span>', 'terminal-ok');
        } else if (result.kind === 'all-real') {
          terminalWrite('<span class="terminal-ok">All real numbers satisfy this equation.</span>', 'terminal-ok');
        } else {
          terminalWrite('<span class="terminal-ok">No real number satisfies this equation.</span>', 'terminal-ok');
        }
      } catch {
        terminalWrite('<span class="terminal-error">I can\'t solve that equation: ' + esc(query) + '</span>', 'terminal-error');
      }
      terminalPromptLine();
      return;
    }
  }

  // English token converter: turns any English question into structured tokens
  const tokenResult = tokenizeEnglish(query);
  if (tokenResult.tokens.length > 0 && tokenResult.error === null) {
    const expr = tokensToExpression(tokenResult.tokens);
    // Filter out tokens that are still unknown words
    const hasUnknownWords = tokenResult.tokens.some(t => t.type === 'WORD');
    if (!hasUnknownWords) {
      // Try as equation first (if it has =)
      if (expr.includes('=')) {
        try {
          const result = solveLinearEquation(expr);
          if (result.kind === 'unique') {
            terminalWrite('<span class="terminal-ok">' + esc(query) + ' → x = ' + esc(result.value) + '</span>', 'terminal-ok');
          } else if (result.kind === 'all-real') {
            terminalWrite('<span class="terminal-ok">' + esc(query) + ' → All real numbers satisfy this equation.</span>', 'terminal-ok');
          } else {
            terminalWrite('<span class="terminal-ok">' + esc(query) + ' → No real number satisfies this equation.</span>', 'terminal-ok');
          }
        } catch {
          terminalWrite('<span class="terminal-error">I can\'t solve that equation: ' + esc(query) + '</span>', 'terminal-error');
        }
        terminalPromptLine();
        return;
      }
      // Try as expression
      try {
        const value = evaluateExpression(expr);
        terminalWrite('<span class="terminal-ok">' + esc(query) + ' → ' + esc(expr) + ' = ' + esc(value) + '</span>', 'terminal-ok');
      } catch {
        terminalWrite('<span class="terminal-error">I can\'t calculate that: ' + esc(query) + '</span>', 'terminal-error');
      }
      terminalPromptLine();
      return;
    }
  }

  terminalWrite('<span class="terminal-error">I do not understand that question. Try: <span class="terminal-cmd">12 + 5</span>, <span class="terminal-cmd">twenty plus five</span>, <span class="terminal-cmd">x plus five equals ten</span>, <span class="terminal-cmd">2x + 3 = 11</span>, <span class="terminal-cmd">graph y=x^2</span>, or a word problem.</span>', 'terminal-error');
  terminalPromptLine();
}

// ---------------------------------------------------------------------------
// Helper functions for extended commands
// ---------------------------------------------------------------------------

function convertUnits(value, fromUnit, toUnit) {
  const from = fromUnit.toLowerCase();
  const to = toUnit.toLowerCase();

  // Length (in meters)
  const length = {
    mm: 0.001, cm: 0.01, m: 1, km: 1000,
    inch: 0.0254, foot: 0.3048, yard: 0.9144, mile: 1609.34
  };
  // Mass (in kilograms)
  const mass = {
    mg: 0.000001, g: 0.001, kg: 1,
    oz: 0.0283495, lb: 0.453592, stone: 6.35029
  };
  // Temperature: convert to Celsius first, then to target
  const tempToC = {
    celsius: v => v,
    fahrenheit: v => (v - 32) * 5 / 9,
    kelvin: v => v - 273.15
  };
  const tempFromC = {
    celsius: v => v,
    fahrenheit: v => v * 9 / 5 + 32,
    kelvin: v => v + 273.15
  };

  if (length[from] && length[to]) {
    return { value: (value * length[from] / length[to]).toFixed(6).replace(/\.0+$|(\.\d*?[1-9])0+$/, '$1'), to: to };
  }
  if (mass[from] && mass[to]) {
    return { value: (value * mass[from] / mass[to]).toFixed(6).replace(/\.0+$|(\.\d*?[1-9])0+$/, '$1'), to: to };
  }
  if (tempToC[from] && tempFromC[to]) {
    return { value: tempFromC[to](tempToC[from](value)).toFixed(2), to: to };
  }
  throw new Error('Unsupported unit conversion: ' + from + ' to ' + to + '. Supported: mm/cm/m/km/inch/foot/yard/mile, mg/g/kg/oz/lb/stone, celsius/fahrenheit/kelvin.');
}

function isPrime(n) {
  if (n < 2) return false;
  if (n === 2) return true;
  if (n % 2 === 0) return false;
  for (let i = 3; i <= Math.sqrt(n); i += 2) {
    if (n % i === 0) return false;
  }
  return true;
}

function factorial(n) {
  let result = 1;
  for (let i = 2; i <= n; i++) result *= i;
  return result;
}

function fibonacci(n) {
  if (n === 0) return 0;
  if (n === 1) return 1;
  let a = 0, b = 1;
  for (let i = 2; i <= n; i++) {
    const c = a + b;
    a = b;
    b = c;
  }
  return b;
}

// ---------------------------------------------------------------------------
// English word understanding helpers
// ---------------------------------------------------------------------------

const WORD_NUMBERS = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9,
  ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16,
  seventeen: 17, eighteen: 18, nineteen: 19, twenty: 20, thirty: 30, forty: 40, fifty: 50,
  sixty: 60, seventy: 70, eighty: 80, ninety: 90, hundred: 100, thousand: 1000,
  million: 1000000, billion: 1000000000
};

const WORD_OPS = {
  plus: '+', add: '+', 'and': '+', 'sum': '+', 'increased by': '+',
  minus: '-', subtract: '-', 'take away': '-', 'difference': '-', 'decreased by': '-',
  times: '*', multiply: '*', 'multiplied by': '*', 'product': '*', 'of': '*',
  'divided by': '/', divide: '/', 'divided into': '/', 'quotient': '/',
  equals: '=', 'is': '=', 'are': '=', 'result': '='
};

function wordsToNumber(words) {
  // words: array of lowercase number words
  let total = 0;
  let current = 0;
  for (const w of words) {
    const val = WORD_NUMBERS[w];
    if (val === undefined) throw new Error('Unknown number word: ' + w);
    if (val >= 100) {
      current = current * val;
      if (val >= 1000) { total += current; current = 0; }
    } else {
      current += val;
    }
  }
  return total + current;
}

function normalizeEnglishMath(input) {
  // Convert English math phrase like "twenty plus five" or "what is ten divided by two"
  // into a numeric expression string, or return null if not recognized.
  let s = input.toLowerCase().trim();

  // Strip question words
  s = s.replace(/^(what is|whats|calculate|solve|compute|find|tell me)\s+/i, '');
  s = s.replace(/\?\s*$/, '');

  // Replace multi-word operators first (longest match)
  const multiOps = [
    ['increased by', '+'], ['decreased by', '-'],
    ['multiplied by', '*'], ['divided by', '/'],
    ['take away', '-']
  ];
  for (const [phrase, op] of multiOps) {
    const re = new RegExp('\\b' + phrase.replace(/ /g, '\\s+') + '\\b', 'g');
    s = s.replace(re, ' ' + op + ' ');
  }

  // Replace single-word operators
  const singleOps = ['plus', 'add', 'sum', 'minus', 'subtract', 'times', 'multiply', 'divide', 'equals', 'is', 'are', 'and'];
  for (const word of singleOps) {
    const re = new RegExp('\\b' + word + '\\b', 'g');
    const op = WORD_OPS[word];
    s = s.replace(re, ' ' + op + ' ');
  }

  // Tokenize into words and operators
  const tokens = s.split(/\s+/).filter(t => t.length > 0);

  // Convert number words to digits, keep operators as-is
  const converted = tokens.map(t => {
    if (/^[-+*/=()\.]+$/.test(t)) return t; // operator or punctuation
    const n = WORD_NUMBERS[t];
    if (n !== undefined) return String(n);
    return t; // unknown word, keep as-is
  });

  // If any token is still a non-operator non-number word, it's not a pure math phrase
  for (const t of converted) {
    if (!/^[0-9.]+$/.test(t) && !/^[-+*/=()]$/.test(t)) return null;
  }

  return converted.join(' ');
}

// ---------------------------------------------------------------------------
// Expanded math helpers
// ---------------------------------------------------------------------------

function solveQuadratic(input) {
  // Match ax^2 + bx + c = 0 or ax^2 + bx + c
  const m = input.match(/^\\s*([0-9.]+)\\*?x\\^2\\s*([+-]\\s*[0-9.]+)\\*?x\\s*([+-]\\s*[0-9.]+)\\s*(?:=\\s*0)?\\s*$/i);
  if (!m) throw new Error('Use format: quadratic ax^2 + bx + c = 0 (e.g. quadratic x^2 - 5x + 6 = 0)');
  const a = parseFloat(m[1]);
  const b = parseFloat(m[2].replace(/\\s/g, ''));
  const c = parseFloat(m[3].replace(/\\s/g, ''));
  const discriminant = b * b - 4 * a * c;
  if (discriminant > 0) {
    const x1 = (-b + Math.sqrt(discriminant)) / (2 * a);
    const x2 = (-b - Math.sqrt(discriminant)) / (2 * a);
    return { text: 'x = ' + x1.toFixed(6) + ' or x = ' + x2.toFixed(6) + ' (two real solutions)' };
  } else if (discriminant === 0) {
    const x = -b / (2 * a);
    return { text: 'x = ' + x.toFixed(6) + ' (one real solution)' };
  } else {
    const real = -b / (2 * a);
    const imag = Math.sqrt(-discriminant) / (2 * a);
    return { text: 'x = ' + real.toFixed(6) + ' ± ' + imag.toFixed(6) + 'i (two complex solutions)' };
  }
}

function solveLinearSystem(input) {
  // Match: ax + by = c, dx + ey = f
  const parts = input.split(',').map(s => s.trim());
  if (parts.length !== 2) throw new Error('Use format: system ax + by = c, dx + ey = f');
  const eq1 = parts[0].match(/^\\s*([0-9.]+)\\*?x\\s*([+-]\\s*[0-9.]+)\\*?y\\s*=\\s*([0-9.]+)\\s*$/i);
  const eq2 = parts[1].match(/^\\s*([0-9.]+)\\*?x\\s*([+-]\\s*[0-9.]+)\\*?y\\s*=\\s*([0-9.]+)\\s*$/i);
  if (!eq1 || !eq2) throw new Error('Each equation must be in form ax + by = c');
  const a1 = parseFloat(eq1[1]);
  const b1 = parseFloat(eq1[2].replace(/\\s/g, ''));
  const c1 = parseFloat(eq1[3]);
  const a2 = parseFloat(eq2[1]);
  const b2 = parseFloat(eq2[2].replace(/\\s/g, ''));
  const c2 = parseFloat(eq2[3]);
  const det = a1 * b2 - a2 * b1;
  if (det === 0) {
    return { text: 'No unique solution (determinant is zero)' };
  }
  const x = (c1 * b2 - c2 * b1) / det;
  const y = (a1 * c2 - a2 * c1) / det;
  return { text: 'x = ' + x.toFixed(6) + ', y = ' + y.toFixed(6) };
}

function gcd(a, b) {
  while (b !== 0) {
    const t = b;
    b = a % b;
    a = t;
  }
  return Math.abs(a);
}

function lcm(a, b) {
  return Math.abs(a * b) / gcd(a, b);
}

function primeFactorization(n) {
  const factors = [];
  let d = 2;
  let temp = n;
  while (d * d <= temp) {
    while (temp % d === 0) {
      factors.push(d);
      temp /= d;
    }
    d++;
  }
  if (temp > 1) factors.push(temp);
  // Group repeated factors
  const grouped = {};
  for (const f of factors) grouped[f] = (grouped[f] || 0) + 1;
  const parts = Object.keys(grouped).map(k => {
    const exp = grouped[k];
    return exp === 1 ? k : k + '^' + exp;
  });
  return parts.join(' × ');
}

function listDivisors(n) {
  const divs = [];
  for (let i = 1; i <= Math.sqrt(n); i++) {
    if (n % i === 0) {
      divs.push(i);
      if (i !== n / i) divs.push(n / i);
    }
  }
  return divs.sort((a, b) => a - b).join(', ');
}

function statsMean(nums) {
  return (nums.reduce((a, b) => a + b, 0) / nums.length).toFixed(6);
}

function statsMedian(nums) {
  const sorted = nums.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 0) {
    return ((sorted[mid - 1] + sorted[mid]) / 2).toFixed(6);
  }
  return sorted[mid].toFixed(6);
}

function statsVariance(nums) {
  const mean = nums.reduce((a, b) => a + b, 0) / nums.length;
  const sqDiff = nums.reduce((a, b) => a + Math.pow(b - mean, 2), 0);
  return (sqDiff / nums.length).toFixed(6);
}

function statsStdDev(nums) {
  return Math.sqrt(parseFloat(statsVariance(nums))).toFixed(6);
}

function statsMode(nums) {
  const counts = {};
  for (const n of nums) counts[n] = (counts[n] || 0) + 1;
  let maxCount = 0;
  let modes = [];
  for (const [n, c] of Object.entries(counts)) {
    if (c > maxCount) { maxCount = c; modes = [parseFloat(n)]; }
    else if (c === maxCount) modes.push(parseFloat(n));
  }
  if (maxCount === 1 && nums.length > 1) return 'No mode (all values appear once)';
  return modes.sort((a, b) => a - b).join(', ');
}

function permutations(n, k) {
  let result = 1;
  for (let i = 0; i < k; i++) result *= (n - i);
  return result;
}

function combinations(n, k) {
  if (k > n - k) k = n - k;
  let result = 1;
  for (let i = 0; i < k; i++) {
    result = result * (n - i) / (i + 1);
  }
  return Math.round(result);
}
// ---------------------------------------------------------------------------
// Page rendering (existing pages preserved)
// ---------------------------------------------------------------------------

const content = document.querySelector('#page-content');
const nav = document.querySelector('#navigation');

let statusPollingActive = false;
let statusEventsBound = false;
const runtimeStatusMonitor = new RuntimeStatusMonitor({
  fetchStatus: fetchSupabasePublicStatus,
  onChange: updatePublicStatusUI
});

function formatSuccessfulStatus(snapshot) {
  if (snapshot.lastSuccessAt === null) return 'No successful status response received yet.';
  const stamp = new Date(snapshot.statusTimestamp ?? snapshot.lastSuccessAt);
  const formatted = Number.isNaN(stamp.getTime()) ? 'unknown time' : stamp.toLocaleString();
  return 'Last successful response: ' + formatted + ' · ' + formatStatusAge(snapshot.ageMs) + '.';
}

function updatePublicStatusUI(snapshot = runtimeStatusMonitor.getSnapshot()) {
  const labels = {
    idle: 'NOT CHECKED', checking: 'CHECKING', refreshing: 'REFRESHING',
    online: 'ONLINE', stale: 'STALE', offline: 'OFFLINE', unavailable: 'UNAVAILABLE'
  };
  const stateLabel = labels[snapshot.state] || 'UNKNOWN';
  const data = snapshot.data;

  const trainingControl = document.querySelector('#training-control-plane');
  const trainingModel = document.querySelector('#training-model-status');
  const trainingEnabled = document.querySelector('#training-enabled-status');
  const trainingRemote = document.querySelector('#training-remote-status');
  const trainingChecked = document.querySelector('#training-status-checked');
  const trainingFeedback = document.querySelector('#training-status-feedback');
  if (trainingControl) {
    trainingControl.textContent = stateLabel;
    trainingModel.textContent = data ? String(data.model_status || 'unknown').toUpperCase() : 'UNKNOWN';
    trainingEnabled.textContent = data ? (data.training_enabled ? 'ENABLED' : 'DISABLED') : 'UNKNOWN';
    trainingRemote.textContent = data ? (data.remote_execution_enabled ? 'ENABLED' : 'DISABLED') : 'UNKNOWN';
    if (trainingChecked) trainingChecked.textContent = formatSuccessfulStatus(snapshot);
    if (trainingFeedback) {
      trainingFeedback.textContent = snapshot.error || (
        snapshot.state === 'stale' ? 'Showing the last verified response. Refresh to retry; it may no longer reflect live service state.' :
        snapshot.state === 'offline' ? 'Device is offline. No status request was sent.' :
        data ? 'Generic service status verified. No job action was attempted.' : 'Waiting for the generic service status response.'
      );
    }
  }

  const backendStatus = document.querySelector('#supabase-status');
  const backendDetail = document.querySelector('#supabase-status-detail');
  const backendChecked = document.querySelector('#supabase-status-checked');
  if (backendStatus) {
    backendStatus.textContent = stateLabel;
    backendDetail.textContent = snapshot.error || (
      snapshot.state === 'stale' ? 'The latest request failed. The last verified response is retained and marked stale.' :
      data ? 'Control plane: ' + data.control_plane + ' · Model: ' + (data.model_status || 'unknown') + ' · Training disabled · Remote execution disabled.' :
      snapshot.state === 'offline' ? 'This device is offline. No request was sent.' : 'Requesting generic service status only.'
    );
    if (backendChecked) backendChecked.textContent = formatSuccessfulStatus(snapshot);
  }

  const busy = snapshot.state === 'checking' || snapshot.state === 'refreshing';
  for (const id of ['training-status-refresh', 'supabase-refresh']) {
    const button = document.querySelector('#' + id);
    if (button) button.disabled = busy;
  }
}

function requestPublicStatus() {
  return runtimeStatusMonitor.refresh({ online: typeof navigator === 'undefined' || navigator.onLine !== false });
}

function startPublicStatusPolling() {
  statusPollingActive = true;
  if (!statusEventsBound) {
    window.addEventListener('online', () => { if (statusPollingActive) void runtimeStatusMonitor.setOnline(true); });
    window.addEventListener('offline', () => { if (statusPollingActive) runtimeStatusMonitor.setOnline(false); });
    document.addEventListener('visibilitychange', () => {
      if (!statusPollingActive) return;
      if (document.hidden) runtimeStatusMonitor.stop();
      else runtimeStatusMonitor.start();
    });
    statusEventsBound = true;
  }
  runtimeStatusMonitor.setOnline(typeof navigator === 'undefined' || navigator.onLine !== false);
  runtimeStatusMonitor.start();
}

function stopPublicStatusPolling() {
  statusPollingActive = false;
  runtimeStatusMonitor.stop();
}

const safeGet = (key, fallback) => { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } };
const safeSet = (key, value) => { try { localStorage.setItem(key, value); return true; } catch { return false; } };
const applyContrastPreference = () => {
  const enabled = safeGet('ultron-soft-contrast', '0') === '1';
  document.body.classList.toggle('soft-contrast', enabled);
  document.querySelector('#theme-toggle')?.setAttribute('aria-pressed', String(enabled));
};
const card = (body, cls = '') => `<article class="panel ${cls}">${body}</article>`;
const heading = (eyebrow, title, subtitle, action = '') => `<div class="page-heading"><div><div class="eyebrow">${eyebrow}</div><h1>${title}</h1><p>${subtitle}</p></div>${action}</div>`;

function navigate(page) {
  stopPublicStatusPolling();
  const key = pageNames[page] ? page : 'terminal';
  try {
    const markup = render(key);
    content.innerHTML = markup;
    document.querySelector('#page-crumb').textContent = pageNames[key];
    nav.querySelectorAll('[data-page]').forEach(b => {
      const active = b.dataset.page === key;
      b.classList.toggle('active', active);
      if (active) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current');
    });
    bind(key);
    try { history.replaceState(null, '', '#' + key); } catch (error) { console.warn('ULTRON could not update the address hash:', error); }
    document.querySelector('#sidebar').classList.remove('open');
    document.querySelector('#mobile-menu').setAttribute('aria-expanded', 'false');
    try { content.focus({ preventScroll: true }); } catch { content.focus(); }
  } catch (error) {
    console.error('ULTRON page render failed:', key, error);
    content.innerHTML = `<div class="page-heading"><div><div class="eyebrow">FRONTEND ERROR</div><h1>Could not open ${esc(pageNames[key])}</h1><p>The application caught an error instead of leaving the page blank.</p></div></div><div class="warning-banner" role="alert">${esc(error?.message || String(error))}</div><article class="panel"><h2>Recovery</h2><p class="muted">Try the Terminal again. If this repeats, send the error text above so it can be traced to the exact module.</p><button class="outline-button" id="retry-terminal" type="button">Open terminal</button></article>`;
    const retry = document.querySelector('#retry-terminal');
    if (retry) retry.addEventListener('click', () => navigate('terminal'));
  }
}

function renderTerminal() {
  return `<div class="terminal-page">
    <div class="terminal-header">
      <div class="terminal-title">ULTRON Terminal</div>
      <div class="terminal-subtitle">Deterministic local mathematics · Type <span class="key">summon ultron</span> to begin</div>
    </div>
    <div class="terminal-wrap">
      <div class="terminal-output" id="terminal-output"></div>
    </div>
  </div>`;
}

function renderOverview() {
  const level = normalizeMemoryPreference(safeGet('ultron-memory-level', '6'));
  return `${heading('CONTROL ROOM / PROJECT STATUS','ULTRON overview','A live map of what works today, what is being built next, and what remains safely disabled.','<button class="outline-button" data-page="terminal">Open Terminal →</button>')}
  <div class="hero-panel"><div><div class="eyebrow">CURRENT DEVELOPMENT STAGE</div><h2>Foundation workspace online</h2><p>ULTRON is an independent mathematics project. The browser currently provides a deterministic math engine, a mathematics topic roadmap and device-local memory. No trained checkpoint is published in this repository, and no remote jobs run from this page.</p><div class="hero-meta">ACCOUNT-FREE WORKSPACE <i></i> MODEL UNTRAINED <i></i> TRAINING DISABLED</div></div><div class="hero-orbit" aria-hidden="true">◎</div></div>
  ${card('<div class="eyebrow">LIVE WEBSITE</div><h2>ULTRON live site</h2><p class="muted">Open the deployed ULTRON website in a new tab. Same deterministic math engine, account-free, no login required.</p><a href="https://ultron1846-oss.github.io/ULTRON/" target="_blank" rel="noopener noreferrer" class="primary-button">Visit live site →</a>')}
  <div class="status-grid">
  ${[['MATH ENGINE','AVAILABLE','Arithmetic parser and limited linear equation solver.'],['TOPIC LIBRARY','READY','Mathematics roadmap with topic descriptions and examples.'],['MEMORY VAULT','LOCAL','IndexedDB storage with manual JSON backup.'],['MODEL TRAINING','DISABLED','No model weights or training runs are active.']].map(([a,b,c])=>card(`<div class="mini-label">${a}</div><strong class="status-value">${b}</strong><p>${c}</p>`,'status-card')).join('')}
  </div>
  <div class="grid two-col">
  ${card('<div class="eyebrow">QUICK ACCESS / 01</div><h2>Math Agent</h2><p class="muted">Solve supported arithmetic expressions and simple linear equations using ULTRON’s local deterministic engine.</p><button class="outline-button" data-page="terminal">Open Terminal →</button>')}
  ${card('<div class="eyebrow">QUICK ACCESS / 02</div><h2>Mathematics topics</h2><p class="muted">Browse the roadmap, prerequisites and representative examples across the mathematics curriculum.</p><button class="outline-button" data-page="learning">Explore topics →</button>')}
  </div>
  <div class="grid two-col lower-grid">
  ${card(`<div class="eyebrow">PROJECT ROADMAP / NEXT</div><h2>What is being built</h2><div class="capability-list"><div><b>1. Finish frontend verification</b><span class="tag available">CURRENT</span></div><div><b>2. Verify iPad navigation and storage</b><span class="tag planned">NEXT</span></div><div><b>3. Colab training notebook published</b><span class="tag available">AVAILABLE</span></div><div><b>4. Validate checkpoints and resume flow</b><span class="tag planned">PLANNED</span></div></div>`)}
  ${card('<div class="eyebrow">INFRASTRUCTURE / SELECTED</div><h2>Google Colab</h2><p class="muted">Colab is the selected notebook environment for owner-run training. The training notebook is published in the repository and opens in your own Google account. This site does not connect to it, allocate a runtime or submit jobs.</p><span class="status-pill">NOT CONNECTED</span><div style="margin-top:16px"><button class="outline-button" data-page="servers">View servers & Colab →</button></div><div style="margin-top:12px"><a href="https://colab.research.google.com/github/ultron1846-oss/ULTRON/blob/main/notebooks/ULTRON_TRAINING_COLAB.ipynb" target="_blank" rel="noopener noreferrer">Open training notebook in Colab ↗</a></div>')}
  </div>
  <div class="grid two-col lower-grid">
  ${card(`<div class="eyebrow">DEVICE MEMORY / PREFERENCE</div><h2>Preferred workload budget</h2><div class="big-number">${level} GB</div><p class="muted">Saved browser preference only. It does not allocate physical RAM or change a future Colab runtime.</p><button class="outline-button" data-page="settings">Open settings →</button>`)}
  ${card('<div class="eyebrow">BACKEND / STATUS</div><h2>Supabase connection</h2><p class="muted">The backend page checks the public read-only status endpoint. Private owner data remains protected and is not exposed to this public site.</p><button class="outline-button" data-page="backend">Inspect backend status →</button>')}
  </div>`;
}

function renderLearning() {
  const topicCards = topics.map((topic, index) => `<button class="topic-card" type="button" data-topic-index="${index}" aria-pressed="${index === 0 ? 'true' : 'false'}"><span class="topic-symbol">${esc(topic.symbol)}</span><span><b>${esc(topic.name)}</b><small>${esc(topic.desc)}</small></span><span class="tag ${topic.level === 'AVAILABLE' ? 'available' : 'planned'}">${esc(topic.level)}</span></button>`).join('');
  return heading('LEARNING OPERATIONS / MATHEMATICS ROADMAP','Mathematics topics','Explore mathematics topics, prerequisites and representative examples. The current page is a curriculum roadmap, not an exercise or training interface.')
  + card('<div class="eyebrow">TOPIC LIBRARY</div><h2>Mathematics roadmap</h2><p class="muted">Select a topic to inspect its scope, prerequisite and a representative example. A planned topic is a learning outline, not a claim that the solver already supports it.</p><div class="topic-grid" id="topic-grid">'+topicCards+'</div><div class="topic-detail" id="topic-detail" aria-live="polite"><div class="eyebrow">AVAILABLE FOUNDATION</div><h3>Arithmetic</h3><p>Arithmetic studies number systems and the operations used to calculate with them.</p><p><b>Example:</b> 18 × 7 = 126</p><p class="muted">Prerequisite: Whole numbers</p></div>')
  + '<div class="grid two-col lower-grid">'
  + card('<div class="eyebrow">CURRICULUM QUALITY</div><h2>Topic scope and prerequisites</h2><p class="muted">Each topic identifies its current implementation status, core idea, representative example and prerequisite. Planned topics are roadmap entries, not claims of completed solver capability.</p><ul class="feature-list"><li>Clear topic descriptions</li><li>Prerequisite relationships</li><li>Representative mathematical examples</li><li>Explicit available vs. planned status</li></ul>')
  + card('<div class="eyebrow">MODEL SAFETY</div><h2>This page never trains the model</h2><p class="muted">Browsing the mathematics roadmap does not generate datasets, update neural weights, connect a cloud notebook or launch a training process.</p><span class="status-pill">MODEL TRAINING DISABLED</span>')
  + '</div>';
}

function renderServers() {
  return `${heading('INFRASTRUCTURE / ORDERED ROTATION','Free compute servers','Provider directory is informational only. This page cannot start or control training.','<button class="outline-button" id="servers-refresh">↻ Refresh</button>')}
  <div id="server-alert" class="warning-banner" role="status">Loading provider directory…</div>
  ${card('<div class="eyebrow">ORDERED ROTATION</div><h2>Provider directory</h2><p class="muted">The directory is loaded from servers.json. Availability and free-tier terms can change; verify current provider terms directly before use.</p><div id="server-list" class="empty-state"><span>⌁</span><b>Checking directory</b><p>Provider information has not been verified yet.</p></div>')}
  ${card('<div class="eyebrow">EXECUTION SAFETY</div><h2>Informational only</h2><p class="muted">The public website does not authenticate with providers, submit jobs, allocate hosted memory or run training. No provider should be used until its terms and integration are independently verified.</p><span class="status-pill">REMOTE EXECUTION DISABLED</span>')}`;
}

function renderTraining() {
  return `${heading('TRAINING CONTROL / PRE-TRAINING GATE','Training control','Generic public status and readiness snapshot. This page does not launch jobs, generate training data or mutate checkpoints.','<span class="status-pill">EXECUTION DISABLED</span>')}
  <div class="status-grid">
  ${[['MODEL CONFIGURATION','61.8M TRAINABLE','Configured foundation model: 61,826,048 trainable / 63,400,451 total parameters. No trained weights are published in this repository.'],['TRAINING DATA','NOT COMMITTED','Generator v0.4.0 has eight narrow exact-synthetic topics; no training corpus is committed to this repository.'],['RUNTIME','NOT CONNECTED','Colab is listed for future manual use only. No provider session is connected.'],['CHECKPOINT','NONE PUBLISHED','No trained checkpoint or optimizer state is published here; checkpoint code is covered by tests only.']].map(([a,b,c])=>card(`<div class="mini-label">${a}</div><strong class="status-value">${b}</strong><p>${c}</p>`,'status-card')).join('')}
  </div>
  ${card('<div class="eyebrow">GENERIC SERVICE STATUS</div><h2>Runtime status</h2><p class="muted">This requests only the generic public_status action. It does not authenticate, inspect owner records, or start/stop a job.</p><div class="capability-list"><div><b>Control plane</b><span class="tag planned" id="training-control-plane">CHECKING</span></div><div><b>Model status</b><span class="tag planned" id="training-model-status">UNKNOWN</span></div><div><b>Training enabled</b><span class="tag planned" id="training-enabled-status">CHECKING</span></div><div><b>Remote execution</b><span class="tag planned" id="training-remote-status">CHECKING</span></div><p class="muted small" id="training-status-checked">Last checked: pending</p></div><button class="outline-button" id="training-status-refresh" type="button">Refresh status</button><p class="muted small" id="training-status-feedback" role="status">No user-specific job history is displayed.</p>')}
  ${card('<div class="eyebrow">PRE-TRAINING GATE</div><h2>Outstanding readiness checks</h2><div class="capability-list"><div><b>Owner iPad Safari acceptance</b><span class="tag planned">OWNER TEST</span></div><div><b>Supabase leaked-password protection</b><span class="tag planned">OWNER SETTING</span></div><div><b>Clean Colab runtime and checkpoint transfer</b><span class="tag planned">OWNER TEST</span></div><div><b>Sampler restoration and clean-runtime equivalence</b><span class="tag planned">NOT PROVEN</span></div><div><b>Formal proof checking and broader university mathematics</b><span class="tag planned">INCOMPLETE</span></div></div>')}
  ${card('<div class="eyebrow">NO JOB CONTROLS</div><h2>No job controls</h2><p class="muted">This account-free website shows generic status only. It exposes no Start, Pause, Stop, Resume, Save checkpoint, pairing, or account-specific job-history controls. Training remains disabled; any future training requires a separate authorization and readiness review.</p><div class="agent-actions"><button class="outline-button" data-page="servers" type="button">View provider directory →</button></div><div class="warning-banner">No training, bulk data generation, remote job submission, pairing, or checkpoint mutation is available from this frontend.</div>')}
  ${card('<div class="eyebrow">RESOURCE PREFERENCE</div><h2>Workload budget</h2><p class="muted">The RAM slider in Settings is a saved preference only. It does not allocate physical RAM or change a hosted runtime.</p><button class="outline-button" data-page="settings" type="button">Open workload settings →</button>')}`;
}

function renderBackend() {
  const audit = supabaseBackendAudit;
  const rows = audit.services.map(service => `<div class="capability-list"><div><b>${esc(service.name)}</b><span class="tag ${service.state === 'active' ? 'available' : 'planned'}">${esc(service.label)}</span></div><p class="muted">${esc(service.detail)}</p></div>`).join('');
  const blockers = audit.blockers.map(item => `<div class="warning-banner">${esc(item)}</div>`).join('');
  return `${heading('BACKEND / INTEGRATION AUDIT','Supabase backend','Live public status check, with private records and owner-only actions kept outside the public website.','<button class="outline-button" id="supabase-refresh" type="button">↻ Refresh status</button>')}
  <div class="status-grid">
  ${card('<div class="mini-label">PROJECT AUDIT</div><strong class="status-value">ACTIVE</strong><p>ultron-memory · ap-south-1 · project status checked 28 Nov 2026. Security advisor warnings remain outstanding.</p>','status-card')}
  ${card('<div class="mini-label">SERVICE STATUS API</div><strong class="status-value" id="supabase-status">CHECKING</strong><p id="supabase-status-detail">Requesting generic read-only service state…</p><p class="muted small" id="supabase-status-checked">Last checked: pending</p>','status-card')}
  ${card('<div class="mini-label">TRAINING CONTROL</div><strong class="status-value">GENERIC STATUS</strong><p>This site requests generic service state only. It exposes no job, checkpoint, pairing, or account-specific controls.</p>','status-card')}
  </div>
  ${card('<div class="eyebrow">DEPLOYED EDGE FUNCTIONS</div><h2>Service boundaries</h2>' + rows)}
  ${card('<div class="eyebrow">BACKEND SECURITY AUDIT</div><h2>Items kept outside the public frontend</h2>' + blockers)}
  ${card('<div class="eyebrow">ACCOUNT-FREE WEBSITE CONTRACT</div><h2>Account-free public website</h2><p class="muted">The website requires no login or sign-up. It calls only the training-control public_status action for generic read-only status. No owner sign-in route, account-specific training history, checkpoint controls, or pairing controls are exposed in the browser.</p><p class="muted small">Private Supabase records remain protected server-side and are not accessed by this static website. The Memory Vault uses IndexedDB on this device; it does not require an account or cloud sync.</p><span class="status-pill">TRAINING DISABLED · REMOTE EXECUTION DISABLED</span>')}`;
}

function renderSettings() {
  const level = normalizeMemoryPreference(safeGet('ultron-memory-level', '6'));
  return `${heading('DEVICE MEMORY SETTINGS','Settings','Local interface preferences. No account is required.')}
  ${card('<div class="eyebrow">DEVICE MEMORY SETTINGS</div><h2>Requested workload memory budget</h2><p class="muted">Choose a target memory budget to include in a future approved runtime configuration. This is a requested setting only: ULTRON does not reserve physical RAM, set a device limit, or guarantee that a hosted runtime provides this amount.</p><div class="memory-box"><div class="memory-heading"><b>Requested workload budget</b><strong id="memory-value">'+level+' GiB</strong></div><input class="memory-slider" id="memory-slider" type="range" min="2" max="10" step="1" value="'+level+'" aria-label="Requested workload memory budget in GiB" aria-valuetext="'+level+' GiB requested"><div class="slider-labels"><span>2 GiB · Lower request</span><span>10 GiB · Higher request</span></div></div><button class="outline-button" id="export-runtime-config" type="button">Export runtime config (JSON)</button><div class="warning-banner">Saved in this browser only. This preference is not connected to remote training or hosted-runner memory controls.</div><p class="muted small">A future approved runtime would need to translate this preference into safe batch sizes and memory-aware settings. The slider does not change physical RAM or GPU VRAM today.</p>')}
  ${card('<div class="eyebrow">LOCAL DATA</div><h2>Browser storage</h2><p class="muted">Interface preferences and a legacy practice counter are stored locally on this device when browser storage is available.</p><button class="outline-button" id="clear-local">Clear local preferences and legacy counter</button><p id="settings-result" class="muted" role="status"></p>')}`;
}

function renderMemory() {
  return `${heading('LOCAL-FIRST STORAGE / DEVICE MEMORY','Memory vault','Previously saved learning attempts are stored in this browser using IndexedDB. It is not uploaded to Supabase and does not sync between devices automatically.')}
  <div class="status-grid" id="memory-summary"><article class="panel status-card"><div class="mini-label">EXPERIENCES</div><strong class="status-value" id="memory-experiences">—</strong><p>Saved learning attempts</p></article><article class="panel status-card"><div class="mini-label">MISTAKES</div><strong class="status-value" id="memory-mistakes">—</strong><p>Incorrect attempts for review</p></article><article class="panel status-card"><div class="mini-label">KNOWLEDGE</div><strong class="status-value" id="memory-knowledge">—</strong><p>Reserved for future verified concepts</p></article></div>
  ${card('<div class="eyebrow">DEVICE HISTORY</div><h2>Recent experiences</h2><p class="muted">History stays on this device and browser profile. Browser storage limits still apply; export backups periodically if you want to move the history to another device.</p><div id="memory-history" class="empty-state"><span>⌁</span><b>Loading local memory</b></div>')}
  ${card('<div class="eyebrow">MISTAKE REVIEW</div><h2>Recent mistakes</h2><p class="muted">Incorrect practice attempts are kept separately so they can be reviewed. These records remain on this browser.</p><div id="memory-mistake-history" class="empty-state"><span>⌁</span><b>Loading mistakes</b></div>')}
  ${card('<div class="eyebrow">PORTABILITY &amp; CONTROL</div><h2>Backup and restore</h2><p class="muted">Export creates a JSON backup you can save and later import on another device. The backup may contain your entered practice content, so store it somewhere private. Import merges records by ID; it does not erase existing records.</p><div class="agent-actions"><button class="primary-button" id="memory-export" type="button">Export memory backup</button><label class="outline-button file-button" for="memory-import-file">Import backup</label><input id="memory-import-file" type="file" accept="application/json,.json" hidden><button class="outline-button" id="memory-clear" type="button">Clear all local memory</button></div><p id="memory-feedback" class="muted small" role="status"></p>')}
  ${card('<div class="eyebrow">PRIVACY BOUNDARY</div><h2>Local memory vs. Supabase</h2><p class="muted">Supabase memory tables remain private and are not accessed by this static website. The vault uses IndexedDB locally; no account or cloud sync is required, and no public RLS policy has been weakened.</p><span class="status-pill">NO LOGIN · NO CLOUD SYNC</span>')}`;
}

function renderCodeStats() {
  return `${heading('PROJECT METRICS / SOURCE INVENTORY','Code Statistics','Measured source-code line counts from tracked project files. This page does not count model parameters or training data.')}
  ${card('<div class="eyebrow">REPOSITORY SNAPSHOT</div><h2>Source inventory</h2><p class="muted" id="code-stats-status" role="status">Loading the committed statistics snapshot…</p><div class="status-grid code-stat-summary" id="code-stats-summary"><article class="panel status-card"><div class="mini-label">SOURCE LINES</div><strong class="status-value">—</strong></article></div>')}
  ${card('<div class="eyebrow">LANGUAGE BREAKDOWN</div><h2>Lines by language</h2><div class="table-scroll"><table class="code-stats-table"><thead><tr><th scope="col">Language</th><th scope="col">Files</th><th scope="col">Code</th><th scope="col">Comments</th><th scope="col">Blank</th><th scope="col">Total</th></tr></thead><tbody id="code-stats-languages"><tr><td colspan="6">Waiting for statistics…</td></tr></tbody></table></div>')}
  ${card('<div class="eyebrow">COUNTING METHOD</div><h2>What is included</h2><ul class="feature-list"><li>Tracked source files: Python, JavaScript, TypeScript, HTML, CSS/SCSS and Shell.</li><li>Includes tests and development tools.</li><li>Excludes dependency folders, generated/bundled files, caches and build output.</li><li>Comment counts use full-line comment heuristics; inline comments remain code. String/docstring contexts are not parsed.</li><li>A terminal newline does not create an extra blank line.</li></ul><p class="muted small">These are source-line statistics, not a measure of project quality, model size, or trained capability.</p>')}`;
}

async function loadCodeStats() {
  const status = document.querySelector('#code-stats-status');
  try {
    const response = await fetch('./code-stats.json', { cache: 'no-store' });
    if (!response.ok) throw new Error('Statistics snapshot returned HTTP ' + response.status);
    const stats = await response.json();
    const keys = ['total_lines','code_lines','comment_lines','blank_lines','file_count'];
    if (stats.schema_version !== 1 || keys.some(key => !Number.isSafeInteger(stats[key]) || stats[key] < 0) || !Array.isArray(stats.languages)) throw new Error('Statistics snapshot has an invalid schema.');
    const format = value => new Intl.NumberFormat().format(value);
    const summary = document.querySelector('#code-stats-summary');
    summary.replaceChildren();
    for (const [label, key, description] of [
      ['SOURCE LINES','total_lines','All included source lines'],
      ['CODE LINES','code_lines','Nonblank, non-comment lines'],
      ['COMMENT LINES','comment_lines','Full-line comments'],
      ['BLANK LINES','blank_lines','Whitespace-only lines'],
      ['SOURCE FILES','file_count','Included tracked files']
    ]) {
      const article = document.createElement('article'); article.className = 'panel status-card';
      const mini = document.createElement('div'); mini.className = 'mini-label'; mini.textContent = label;
      const value = document.createElement('strong'); value.className = 'status-value'; value.textContent = format(stats[key]);
      const note = document.createElement('p'); note.textContent = description;
      article.append(mini, value, note); summary.append(article);
    }
    const tbody = document.querySelector('#code-stats-languages'); tbody.replaceChildren();
    for (const item of stats.languages) {
      if (!item || typeof item.language !== 'string' || keys.slice(0,4).some(key => !Number.isSafeInteger(item[key]) || item[key] < 0) || !Number.isSafeInteger(item.files) || item.files < 0) throw new Error('Language entry has an invalid schema.');
      const row = document.createElement('tr');
      for (const value of [item.language, format(item.files), format(item.code_lines), format(item.comment_lines), format(item.blank_lines), format(item.total_lines)]) {
        const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
      }
      tbody.append(row);
    }
    status.textContent = 'Snapshot verified · ' + format(stats.file_count) + ' tracked source files included.';
  } catch (error) {
    status.textContent = 'Statistics unavailable: ' + (error?.message || String(error));
    const tbody = document.querySelector('#code-stats-languages'); tbody.replaceChildren();
    const row = document.createElement('tr'), cell = document.createElement('td'); cell.colSpan = 6; cell.textContent = 'The statistics snapshot could not be loaded. Refresh the page or report this error.'; row.append(cell); tbody.append(row);
  }
}

function render(page) {
  return ({ overview: renderOverview, learning: renderLearning, memory: renderMemory, servers: renderServers, training: renderTraining, backend: renderBackend, 'code-stats': renderCodeStats, settings: renderSettings, terminal: renderTerminal })[page]();
}

function addChat(role, text, extra = '') {
  const node = document.createElement('div');
  node.className = 'chat-message ' + (role === 'user' ? 'user-message' : 'system-message');
  const label = document.createElement('b'); label.textContent = role === 'user' ? 'YOU' : 'ULTRON';
  const body = document.createElement('p'); body.textContent = text;
  node.append(label, body);
  if (extra) { const detail = document.createElement('small'); detail.textContent = extra; node.append(detail); }
  const log = document.querySelector('#chat-log');
  if (log) { log.append(node); log.scrollTop = log.scrollHeight; }
  return node;
}
// ---------------------------------------------------------------------------
// Terminal wiring
// ---------------------------------------------------------------------------

function bindTerminal() {
  terminalOutput = document.querySelector('#terminal-output');

  if (!terminalOutput) return;

  if (terminalOutput.children.length === 0) {
    terminalWrite('<span class="terminal-banner">ULTRON TERMINAL — deterministic local mathematics workspace</span>', 'terminal-banner');
    terminalWrite('<span class="terminal-dim">Type <span class="terminal-cmd">help</span> for commands, or <span class="terminal-cmd">summon ultron</span> to summon ULTRON.</span>', 'terminal-dim');
    terminalWrite('', 'terminal-spacer');
  }

  terminalPromptLine();
}

// ---------------------------------------------------------------------------
// Existing page bindings (preserved)
// ---------------------------------------------------------------------------

function bindLearningPage() {
  const detail = document.querySelector('#topic-detail');
  content.querySelectorAll('[data-topic-index]').forEach(button => {
    button.addEventListener('click', () => {
      const index = Number(button.dataset.topicIndex);
      const topic = topics[index];
      if (!topic) return;
      content.querySelectorAll('[data-topic-index]').forEach(item => item.setAttribute('aria-pressed', String(item === button)));
      detail.innerHTML = `<div class="eyebrow">${esc(topic.level === 'AVAILABLE' ? 'AVAILABLE FOUNDATION' : 'ROADMAP TOPIC')}</div><h3>${esc(topic.symbol)} ${esc(topic.name)}</h3><p>${esc(topic.intro)}</p><p><b>Core idea:</b> ${esc(topic.formula)}</p><p><b>Example:</b> ${esc(topic.example)}</p><p class="muted">Prerequisite: ${esc(topic.prereq)}</p>`;
    });
  });
}

async function loadMemoryPage() {
  const feedback = document.querySelector('#memory-feedback');
  const history = document.querySelector('#memory-history');
  const mistakeHistory = document.querySelector('#memory-mistake-history');
  try {
    const summary = await getMemorySummary();
    for (const [key, id] of Object.entries({ experiences: 'memory-experiences', mistakes: 'memory-mistakes', knowledge: 'memory-knowledge' })) {
      document.querySelector('#' + id).textContent = summary[key] ?? 0;
    }
    const [records, mistakes] = await Promise.all([listExperiences(50), listRecords('mistakes', 30)]);
    const renderRecords = (items, empty) => items.length ? items.map(record => `<div class="memory-record"><div><b>${esc(record.prompt || record.title || 'Saved record')}</b><p>${esc(record.answer || record.explanation || 'No answer recorded')} · ${esc(record.topic || 'Uncategorized')}</p><small>${esc(new Date(record.createdAt || Date.now()).toLocaleString())}</small></div><span class="tag ${record.correct ? 'available' : 'planned'}">${record.correct ? 'CORRECT' : 'REVIEW'}</span></div>`).join('') : empty;
    history.innerHTML = renderRecords(records, '<div class="empty-state"><span>—</span><b>No experiences saved yet</b><p>Saved learning activity will appear here when available.</p></div>');
    mistakeHistory.innerHTML = renderRecords(mistakes, '<div class="empty-state"><span>✓</span><b>No mistakes saved</b><p>Incorrect practice attempts will appear here for review.</p></div>');
  } catch (error) {
    const message = `<div class="empty-state"><span>!</span><b>Local memory unavailable</b><p>${esc(error.message)}</p></div>`;
    history.innerHTML = message;
    if (mistakeHistory) mistakeHistory.innerHTML = message;
    feedback.textContent = 'This browser may not support IndexedDB or may be in a restricted private-browsing context.';
  }
  document.querySelector('#memory-export').addEventListener('click', async () => {
    try {
      const backup = await exportMemory();
      const blob = new Blob([JSON.stringify(backup, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'ultron-memory-backup.json';
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      feedback.textContent = 'Memory backup prepared. Check your browser downloads.';
    } catch (error) { feedback.textContent = 'Could not export memory: ' + error.message; }
  });
  document.querySelector('#memory-import-file').addEventListener('change', async event => {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      if (file.size > 20 * 1024 * 1024) throw new Error('Backup file exceeds the 20 MB import limit.');
      const payload = JSON.parse(await file.text());
      const result = await importMemory(payload);
      feedback.textContent = `Imported ${result.imported} records. Refreshing memory view…`;
      navigate('memory');
    } catch (error) { feedback.textContent = 'Import failed: ' + error.message; }
    finally { event.target.value = ''; }
  });
  document.querySelector('#memory-clear').addEventListener('click', async () => {
    if (!window.confirm('Permanently delete all ULTRON memory stored in this browser? Export a backup first if you may need these records.')) return;
    const button = document.querySelector('#memory-clear');
    button.disabled = true;
    try { await clearMemory(); navigate('memory'); }
    catch (error) { feedback.textContent = 'Could not clear local memory: ' + error.message; }
    finally { const current = document.querySelector('#memory-clear'); if (current) current.disabled = false; }
  });
}

async function loadServers() {
  const alert = document.querySelector('#server-alert');
  const list = document.querySelector('#server-list');
  if (!alert || !list) return;
  alert.textContent = 'Loading provider directory…';
  list.innerHTML = '<div class="empty-state"><span>⌁</span><b>Checking directory</b></div>';
  try {
    const response = await fetch('./servers.json', { cache: 'no-store' });
    if (!response.ok) throw new Error(`Could not load servers.json (HTTP ${response.status})`);
    const data = validateProviderDirectory(await response.json());
    const entries = data.providers;
    alert.textContent = 'Provider directory loaded. Availability and terms still require direct verification.';
    list.innerHTML = entries.length ? entries.map((item, i) => {
      const url = typeof item.url === 'string' && /^https:\/\//i.test(item.url) ? item.url : '';
      const label = String(item.status || 'NOT VERIFIED');
      return `<div class="server-row"><span class="server-number">${i + 1}</span><div><b>${esc(item.name || 'Unnamed provider')}</b><p>${esc(item.description || item.capabilities || 'No capability description supplied.')}</p><p>${esc(item.role || 'Informational directory entry')}</p>${url ? `<a class="server-link" href="${esc(url)}" target="_blank" rel="noopener noreferrer">Official provider site ↗</a>` : ''}</div><span class="tag planned">${esc(label)}</span></div>`;
    }).join('') : '<div class="empty-state"><span>—</span><b>No providers listed</b><p>The directory contains no providers.</p></div>';
  } catch (error) {
    alert.textContent = `Provider directory unavailable: ${error.message}. Provider terms metadata unavailable; verify current terms directly before using a provider.`;
    list.innerHTML = '<div class="empty-state"><span>!</span><b>Provider directory unavailable</b><p>Check the deployed servers.json path and refresh. No provider is assumed available.</p></div>';
  }
}

function bind(page) {
  if (page === 'learning') bindLearningPage();
  if (page === 'code-stats') loadCodeStats();
  if (page === 'memory') loadMemoryPage();
  if (page === 'terminal') bindTerminal();
  content.querySelectorAll('[data-page]').forEach(el => el.addEventListener('click', () => navigate(el.dataset.page)));
  if (page === 'training') {
    document.querySelector('#training-status-refresh').addEventListener('click', requestPublicStatus);
    startPublicStatusPolling();
  }
  if (page === 'backend') {
    document.querySelector('#supabase-refresh').addEventListener('click', requestPublicStatus);
    startPublicStatusPolling();
  }
  if (page === 'settings') {
    const slider = document.querySelector('#memory-slider');
    slider.setAttribute('aria-valuetext', slider.value + ' GiB requested');
    slider.addEventListener('input', () => {
      document.querySelector('#memory-value').textContent = slider.value + ' GiB';
      slider.setAttribute('aria-valuetext', slider.value + ' GiB requested');
      safeSet('ultron-memory-level', slider.value);
    });
    document.querySelector('#export-runtime-config').addEventListener('click', () => {
      const config = createRuntimeConfig(Number(slider.value));
      const blob = new Blob([serializeRuntimeConfig(config)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'ultron-runtime-config.json';
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      document.querySelector('#settings-result').textContent = 'Exported configuration only. It does not start training or connect a runtime.';
    });
    document.querySelector('#clear-local').addEventListener('click', () => {
      try {
        ['ultron-memory-level','ultron-practice-count','ultron-practice-index'].forEach(k => localStorage.removeItem(k));
        document.querySelector('#memory-value').textContent = '6 GiB';
        slider.value = '6';
        slider.setAttribute('aria-valuetext', '6 GiB requested');
        document.querySelector('#settings-result').textContent = 'Local preferences and practice count cleared.';
      } catch { document.querySelector('#settings-result').textContent = 'Browser storage is unavailable.'; }
    });
  }
}

nav.addEventListener('click', e => {
  const b = e.target.closest('[data-page]');
  if (b) navigate(b.dataset.page);
});

const mobileMenu = document.querySelector('#mobile-menu');
const sidebar = document.querySelector('#sidebar');
mobileMenu.addEventListener('click', () => {
  const open = sidebar.classList.toggle('open');
  mobileMenu.setAttribute('aria-expanded', String(open));
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    sidebar.classList.remove('open');
    mobileMenu.setAttribute('aria-expanded', 'false');
  }
});
document.addEventListener('pointerdown', event => {
  if (!sidebar.contains(event.target) && !mobileMenu.contains(event.target)) {
    sidebar.classList.remove('open');
    mobileMenu.setAttribute('aria-expanded', 'false');
  }
});
document.querySelector('#theme-toggle').addEventListener('click', () => {
  const enabled = !document.body.classList.contains('soft-contrast');
  document.body.classList.toggle('soft-contrast', enabled);
  safeSet('ultron-soft-contrast', enabled ? '1' : '0');
  document.querySelector('#theme-toggle').setAttribute('aria-pressed', String(enabled));
});


// ============================================================================
// INLINED MODULES — Ultron computes everything himself, no external tools
// ============================================================================

// ---- math-engine.js ----
/** Typed source for ULTRON's deterministic browser math engine.
 * The compiled math-engine.js remains the static GitHub Pages runtime.
 */
const MAX_EXPRESSION_LENGTH = 240;
const MAX_TOKENS = 120;
const tokenPattern = /\s*(((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|([()+\-*/^×÷]))/gy;
function tokenize(source) {
    if (typeof source !== 'string' || source.trim() === '') {
        throw new Error('Enter a mathematical expression.');
    }
    if (source.length > MAX_EXPRESSION_LENGTH) {
        throw new Error(`Expression is too long (maximum ${MAX_EXPRESSION_LENGTH} characters).`);
    }
    source = source.trim();
    const tokens = [];
    let cursor = 0;
    while (cursor < source.length) {
        tokenPattern.lastIndex = cursor;
        const match = tokenPattern.exec(source);
        if (!match)
            throw new Error(`Unsupported character or format at position ${cursor + 1}.`);
        const token = match[1];
        if (token === undefined)
            throw new Error('Invalid token.');
        tokens.push(token);
        if (tokens.length > MAX_TOKENS) {
            throw new Error(`Expression has too many parts (maximum ${MAX_TOKENS}).`);
        }
        cursor = tokenPattern.lastIndex;
    }
    return tokens;
}
function evaluateExpression(source) {
    const tokens = tokenize(source);
    let position = 0;
    const peek = () => tokens[position];
    const take = () => tokens[position++];
    function primary() {
        const token = take();
        if (token === '(') {
            const value = sum();
            if (take() !== ')')
                throw new Error('Missing closing parenthesis.');
            return value;
        }
        if (token === undefined || !/^\d|^\./.test(token)) {
            throw new Error('Expected a number or parenthesized expression.');
        }
        const value = Number(token);
        if (!Number.isFinite(value))
            throw new Error('Number is outside the supported numeric range.');
        return value;
    }
    function power() {
        const left = primary();
        if (peek() === '^') {
            take();
            return left ** unary();
        }
        return left;
    }
    function unary() {
        if (peek() === '+') {
            take();
            return unary();
        }
        if (peek() === '-') {
            take();
            return -unary();
        }
        return power();
    }
    function product() {
        let value = unary();
        while (peek() === '*' || peek() === '/' || peek() === '×' || peek() === '÷') {
            const op = take();
            const right = unary();
            if ((op === '/' || op === '÷') && right === 0) {
                throw new Error('Division by zero is undefined.');
            }
            value = op === '*' || op === '×' ? value * right : value / right;
        }
        return value;
    }
    function sum() {
        let value = product();
        while (peek() === '+' || peek() === '-') {
            const op = take();
            const right = product();
            value = op === '+' ? value + right : value - right;
        }
        return value;
    }
    const result = sum();
    if (position !== tokens.length)
        throw new Error(`Unexpected token “${peek()}”.`);
    if (!Number.isFinite(result))
        throw new Error('Result is outside the supported numeric range.');
    return result;
}
function tokenizeEquationSide(source) {
    if (source.trim() === '')
        throw new Error('Both sides of the equation must contain an expression.');
    if (source.length > MAX_EXPRESSION_LENGTH) {
        throw new Error(`Equation is too long (maximum ${MAX_EXPRESSION_LENGTH} characters).`);
    }
    source = source.trim();
    const pattern = /\s*(((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|([xX])|([()+\-*/^×÷]))/gy;
    const tokens = [];
    let cursor = 0;
    while (cursor < source.length) {
        pattern.lastIndex = cursor;
        const match = pattern.exec(source);
        if (!match)
            throw new Error(`Unsupported equation character or format at position ${cursor + 1}.`);
        const token = match[2] ?? (match[3] ? 'x' : match[4]);
        if (token === undefined)
            throw new Error('Invalid equation token.');
        tokens.push(token);
        if (tokens.length > MAX_TOKENS) {
            throw new Error(`Equation has too many parts (maximum ${MAX_TOKENS}).`);
        }
        cursor = pattern.lastIndex;
    }
    return tokens;
}
const constant = (value) => ({ coefficient: 0, constant: value });
function finiteAffine(value) {
    if (!Number.isFinite(value.coefficient) || !Number.isFinite(value.constant)) {
        throw new Error('Equation is outside the supported numeric range.');
    }
    return value;
}
function addAffine(left, right, sign = 1) {
    return finiteAffine({
        coefficient: left.coefficient + sign * right.coefficient,
        constant: left.constant + sign * right.constant
    });
}
function scaleAffine(value, factor) {
    return finiteAffine({
        coefficient: value.coefficient * factor,
        constant: value.constant * factor
    });
}
function multiplyAffine(left, right) {
    if (left.coefficient !== 0 && right.coefficient !== 0) {
        throw new Error('Nonlinear equations are not supported; the equation must be linear in x.');
    }
    if (left.coefficient !== 0)
        return scaleAffine(left, right.constant);
    if (right.coefficient !== 0)
        return scaleAffine(right, left.constant);
    return constant(left.constant * right.constant);
}
function parseLinearExpression(source) {
    const tokens = tokenizeEquationSide(source);
    let position = 0;
    const peek = () => tokens[position];
    const take = () => tokens[position++];
    function primary() {
        const token = take();
        if (token === '(') {
            const value = sum();
            if (take() !== ')')
                throw new Error('Missing closing parenthesis in equation.');
            return value;
        }
        if (token === 'x')
            return { coefficient: 1, constant: 0 };
        if (token === undefined || !/^\d|^\./.test(token)) {
            throw new Error('Expected a number, x, or parenthesized expression in the equation.');
        }
        const value = Number(token);
        if (!Number.isFinite(value))
            throw new Error('Number is outside the supported range.');
        return constant(value);
    }
    function power() {
        const base = primary();
        if (peek() !== '^')
            return base;
        take();
        const exponent = unary();
        if (exponent.coefficient !== 0) {
            throw new Error('The exponent cannot contain x in a linear equation.');
        }
        if (base.coefficient !== 0) {
            if (exponent.constant === 1)
                return base;
            throw new Error('Nonlinear powers of x are not supported.');
        }
        return constant(base.constant ** exponent.constant);
    }
    function unary() {
        if (peek() === '+') {
            take();
            return unary();
        }
        if (peek() === '-') {
            take();
            return scaleAffine(unary(), -1);
        }
        return power();
    }
    function product() {
        let value = unary();
        while (true) {
            const op = peek();
            if (op === '*' || op === '×') {
                take();
                value = multiplyAffine(value, unary());
            }
            else if (op === '/' || op === '÷') {
                take();
                const divisor = unary();
                if (divisor.coefficient !== 0) {
                    throw new Error('Division by an expression containing x is nonlinear or unsupported.');
                }
                if (divisor.constant === 0)
                    throw new Error('Division by zero is undefined.');
                value = scaleAffine(value, 1 / divisor.constant);
            }
            else if (op === 'x' || op === '(') {
                // Coefficient notation such as 2x and grouped products such as 2(x + 1).
                value = multiplyAffine(value, unary());
            }
            else {
                break;
            }
        }
        return finiteAffine(value);
    }
    function sum() {
        let value = product();
        while (peek() === '+' || peek() === '-') {
            const op = take();
            value = addAffine(value, product(), op === '+' ? 1 : -1);
        }
        return value;
    }
    const result = sum();
    if (position !== tokens.length)
        throw new Error(`Unexpected token “${peek()}” in equation.`);
    return finiteAffine(result);
}
function solveLinearEquation(source) {
    if (typeof source !== 'string' || source.trim() === '') {
        throw new Error('Enter a linear equation using x.');
    }
    if (source.length > MAX_EXPRESSION_LENGTH) {
        throw new Error(`Equation is too long (maximum ${MAX_EXPRESSION_LENGTH} characters).`);
    }
    const sides = source.split('=');
    if (sides.length !== 2 || sides.some(side => !side.trim())) {
        throw new Error('Enter one equation with exactly one equals sign and two non-empty sides.');
    }
    const left = parseLinearExpression(sides[0]);
    const right = parseLinearExpression(sides[1]);
    const coefficient = left.coefficient - right.coefficient;
    const constantTerm = right.constant - left.constant;
    if (coefficient === 0) {
        return constantTerm === 0 ? { kind: 'all-real' } : { kind: 'none' };
    }
    const value = constantTerm / coefficient;
    if (!Number.isFinite(value))
        throw new Error('Solution is outside the supported numeric range.');
    return { kind: 'unique', value };
}


// ---- word-problems.js ----
const SMALL = {
 zero:0, one:1, two:2, three:3, four:4, five:5, six:6, seven:7, eight:8, nine:9,
 ten:10, eleven:11, twelve:12, thirteen:13, fourteen:14, fifteen:15, sixteen:16,
 seventeen:17, eighteen:18, nineteen:19
};
const TENS = { twenty:20, thirty:30, forty:40, fifty:50, sixty:60, seventy:70, eighty:80, ninety:90 };
const NUMBER_WORDS = [...Object.keys(SMALL), ...Object.keys(TENS), 'hundred'];
const WORD_NUMBER_PATTERN = NUMBER_WORDS.join('|');
const QUANTITY_PATTERN = '(?:\\d+(?:\\.\\d+)?|(?:'+WORD_NUMBER_PATTERN+')(?:[- ](?:'+WORD_NUMBER_PATTERN+'))*)';

function _wpWordsToNumber(source) {
 const words=source.toLowerCase().replace(/-/g,' ').trim().split(/\s+/);
 let current=0;
 for(const word of words){
  if(/^\d+(?:\.\d+)?$/.test(word)){current+=Number(word);continue;}
  if(Object.hasOwn(SMALL,word)){current+=SMALL[word];continue;}
  if(Object.hasOwn(TENS,word)){current+=TENS[word];continue;}
  if(word==='hundred'){current=Math.max(1,current)*100;continue;}
  return null;
 }
 return Number.isFinite(current)?current:null;
}
function _wpQuantitiesIn(text){
 const re=new RegExp('\\b'+QUANTITY_PATTERN+'\\b','gi');
 const out=[];
 for(const match of text.matchAll(re)){
  const value=_wpWordsToNumber(match[0]);
  if(value!==null)out.push({value,raw:match[0],index:match.index});
 }
 return out;
}
function parseWordProblem(input){
 if(typeof input!=='string'||!input.trim())return {kind:'unsupported',reason:'Enter a word problem.'};
 if(input.length>600)return {kind:'unsupported',reason:'Word problems are limited to 600 characters.'};
 const text=input.toLowerCase().replace(/[’']/g,"'").replace(/\s+/g,' ').trim();
 const quantities=quantitiesIn(text);
 if(quantities.length<2)return {kind:'unsupported',reason:'I need at least two clearly stated quantities to solve this word-problem pattern.'};
 const values=quantities.map(q=>q.value);
 const directOps=[
  {pattern:/\b(?:plus|added to|add)\b/,operation:'addition'},
  {pattern:/\b(?:minus|subtract(?:ed)? from)\b/,operation:'subtraction'},
  {pattern:/\b(?:times|multiplied by)\b/,operation:'multiplication'},
  {pattern:/\b(?:divided by)\b/,operation:'division'}
 ];
 for(const item of directOps)if(item.pattern.test(text))return _wpSolve(item.operation,values[0],values[1],quantities.slice(0,2));
 if(/\b(?:shared equally|divided equally|split equally|equally among|per person|each person|how many each)\b/.test(text))return _wpSolve('division',values[0],values[1],quantities.slice(0,2));
 if(/\b(?:each|every|per|groups? of|rows? of|boxes? of)\b/.test(text))return _wpSolve('multiplication',values[0],values[1],quantities.slice(0,2));
 if(/\b(?:left|remain(?:s|ed)?|remaining|gave away|given away|sold|lost|used|difference|how many more|how many fewer|how many less)\b/.test(text))return _wpSolve('subtraction',values[0],values[1],quantities.slice(0,2));
 if(/\b(?:altogether|in total|total|combined|sum|all together)\b/.test(text))return _wpSolve('addition',values[0],values[1],quantities.slice(0,2));
 return {kind:'unsupported',reason:'I found quantities but no clear operation clue. Add wording such as altogether, left, each, or shared equally so I do not guess.'};
}
function _wpSolve(operation,a,b,sourceQuantities){
 let result,symbol,explanation;
 switch(operation){
  case 'addition':result=a+b;symbol='+';explanation='Combine the two quantities by addition.';break;
  case 'subtraction':result=a-b;symbol='−';explanation='Find the difference by subtracting the second quantity from the first.';break;
  case 'multiplication':result=a*b;symbol='×';explanation='Find the total across equal groups by multiplying the quantities.';break;
  case 'division':
   if(b===0)return {kind:'unsupported',reason:'A quantity cannot be divided into zero groups.'};
   result=a/b;symbol='÷';explanation='Share the total equally by dividing by the number of groups.';break;
  default:return {kind:'unsupported',reason:'That operation is not supported.'};
 }
 if(!Number.isFinite(result))return {kind:'unsupported',reason:'The computed result is outside the supported numeric range.'};
 return {kind:'solved',operation,expression:String(a)+' '+symbol+' '+String(b),result,explanation,quantities:sourceQuantities.map(q=>({value:q.value,word:q.raw})),confidence:'template-based'};
}


// ---- graph-tool.js ----
const _GT_TOKEN = /\s*(?:(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)|([A-Za-z]+)|([()+\-*/^]))/gy;
const _GT_FUNCTIONS = Object.freeze({
  sin: Math.sin, cos: Math.cos, tan: Math.tan,
  sqrt: Math.sqrt, abs: Math.abs, ln: Math.log,
  log: Math.log10, exp: Math.exp
});

function _gtTokenize(source) {
  if (typeof source !== 'string' || !source.trim()) throw new Error('Enter a function, for example x^2 or sin(x).');
    const tokens = [];
  let cursor = 0;
  while (cursor < source.length) {
    _GT_TOKEN.lastIndex = cursor;
    const match = _GT_TOKEN.exec(source);
    if (!match) throw new Error('Unsupported graph character at position ' + (cursor + 1) + '.');
    tokens.push(match[1] ?? match[2]?.toLowerCase() ?? match[3]);
    cursor = TOKEN.lastIndex;
  }
  return tokens;
}

function _gtCompile(source) {
  const tokens = _gtTokenize(source);
  let position = 0;
  const peek = () => tokens[position];
  const take = () => tokens[position++];

  function _gtPrimary() {
    const token = take();
    if (token === '(') {
      const value = sum();
      if (take() !== ')') throw new Error('Missing closing parenthesis.');
      return value;
    }
    if (token === undefined) throw new Error('Expected a value.');
    if (/^\d/.test(token)) return () => Number(token);
    if (token === 'x') return x => x;
    if (token === 'pi') return () => Math.PI;
    if (token === 'e') return () => Math.E;
    if (Object.hasOwn(_GT_FUNCTIONS, token)) {
      if (take() !== '(') throw new Error('Function ' + token + ' requires parentheses.');
      const argument = _gtSum();
      if (take() !== ')') throw new Error('Missing closing parenthesis after ' + token + '.');
      return x => _GT_FUNCTIONS[token](argument(x));
    }
    throw new Error('Unknown graph name: ' + token + '. Use x, pi, e, or a supported function.');
  }
  function _gtPower() {
    const left = primary();
    if (peek() === '^') { take(); const right = unary(); return x => left(x) ** right(x); }
    return left;
  }
  function _gtUnary() {
    if (peek() === '+') { take(); return unary(); }
    if (peek() === '-') { take(); const value = unary(); return x => -value(x); }
    return power();
  }
  function _gtProduct() {
    let value = unary();
    while (peek() === '*' || peek() === '/') {
      const op = take(), right = unary(), left = value;
      value = x => op === '*' ? left(x) * right(x) : left(x) / right(x);
    }
    return value;
  }
  function _gtSum() {
    let value = product();
    while (peek() === '+' || peek() === '-') {
      const op = take(), right = product(), left = value;
      value = x => op === '+' ? left(x) + right(x) : left(x) - right(x);
    }
    return value;
  }
  const fn = _gtSum();
  if (position !== tokens.length) throw new Error('Unexpected token: ' + tokens[position] + '.');
  return fn;
}

function compileGraphExpression(source) {
  return _gtCompile(String(source).trim().replace(/^y\s*=\s*/i, ''));
}

function _gtXmlEscape(value) {
  return String(value).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[ch]));
}

function createGraphSvg(expression, options = {}) {
  const minX = Number(options.minX ?? -10), maxX = Number(options.maxX ?? 10);
  const width = Math.round(Number(options.width ?? 600)), height = Math.round(Number(options.height ?? 340));
  const samples = Math.round(Number(options.samples ?? 600));
  if (!Number.isFinite(minX) || !Number.isFinite(maxX) || minX >= maxX || maxX - minX > 10000) throw new Error('Choose a valid x-domain with minX < maxX and width no greater than 10,000.');
      const labelExpression = expression.trim().replace(/^y\s*=\s*/i, '');
  const fn = compileGraphExpression(labelExpression);
  const pad = 34, plotW = width - pad * 2, plotH = height - pad * 2;
  const xs = Array.from({length: 11}, (_, i) => minX + (maxX - minX) * i / 10);
  const ys = [];
  for (let i = 0; i <= samples; i++) {
    const x = minX + (maxX - minX) * i / samples;
    let y;
    try { y = fn(x); } catch { y = NaN; }
    if (Number.isFinite(y)) ys.push(y);
  }
  let minY = ys.length ? Math.min(...ys) : -10, maxY = ys.length ? Math.max(...ys) : 10;
  if (minY === maxY) { minY -= 1; maxY += 1; }
  const margin = Math.max((maxY - minY) * 0.08, 0.5);
  minY -= margin; maxY += margin;
  const px = x => pad + (x - minX) / (maxX - minX) * plotW;
  const py = y => pad + (maxY - y) / (maxY - minY) * plotH;
  const grid = [];
  for (let i = 0; i <= 10; i++) {
    const x = pad + plotW * i / 10, y = pad + plotH * i / 10;
    grid.push('<line x1="'+x.toFixed(2)+'" y1="'+pad+'" x2="'+x.toFixed(2)+'" y2="'+(height-pad)+'" class="graph-grid"/>');
    grid.push('<line x1="'+pad+'" y1="'+y.toFixed(2)+'" x2="'+(width-pad)+'" y2="'+y.toFixed(2)+'" class="graph-grid"/>');
  }
  const axisX = minY <= 0 && maxY >= 0 ? py(0) : height - pad;
  const axisY = minX <= 0 && maxX >= 0 ? px(0) : pad;
  const path = [];
  let drawing = false;
  for (let i = 0; i <= samples; i++) {
    const x = minX + (maxX - minX) * i / samples;
    let y;
    try { y = fn(x); } catch { y = NaN; }
    if (!Number.isFinite(y) || y < minY - 2*(maxY-minY) || y > maxY + 2*(maxY-minY)) { drawing = false; continue; }
    path.push((drawing ? 'L' : 'M') + px(x).toFixed(2) + ' ' + py(y).toFixed(2));
    drawing = true;
  }
  return '<svg class="ultron-graph" viewBox="0 0 '+width+' '+height+'" role="img" aria-label="Graph of y='+xmlEscape(labelExpression)+'"><title>y='+xmlEscape(labelExpression)+'</title><rect x="0" y="0" width="'+width+'" height="'+height+'" rx="12" class="graph-background"/>'+grid.join('')+'<line x1="'+pad+'" y1="'+axisX.toFixed(2)+'" x2="'+(width-pad)+'" y2="'+axisX.toFixed(2)+'" class="graph-axis"/><line x1="'+axisY.toFixed(2)+'" y1="'+pad+'" x2="'+axisY.toFixed(2)+'" y2="'+(height-pad)+'" class="graph-axis"/><path d="'+path.join(' ')+'" class="graph-curve" fill="none" stroke-linecap="round" stroke-linejoin="round"/><text x="'+pad+'" y="'+(height-10)+'" class="graph-label">x: '+minX+' to '+maxX+'</text><text x="'+(width-pad)+'" y="18" text-anchor="end" class="graph-label">y='+xmlEscape(labelExpression)+'</text></svg>';
}


// ---- math-tools.js ----

const MATH_TOOL_COMMANDS = Object.freeze([
  {name:'/help',description:'Show the complete command directory.'},
  {name:'/menu',description:'Open the command directory.'},
  {name:'/commands',description:'List registered commands.'},
  {name:'/tools',description:'List registered mathematics tools.'},
  {name:'/topics',description:'List mathematics topic commands.'},
  {name:'/status',description:'Show deterministic Math Agent capabilities.'},
  {name:'/graph',description:'Plot a supported function locally.'},
  {name:'/calc',description:'Check your attempted calculation: /calc expression = your_answer.'},
  {name:'/gcd',description:'Greatest common divisor of two integers.'},
  {name:'/lcm',description:'Least common multiple of two integers.'},
  {name:'/factor',description:'Prime factorization of a positive integer.'},
  {name:'/table',description:'Table of values: /table expression start end step.'},
  {name:'/derivative',description:'Numerical derivative: /derivative expression at x.'},
  {name:'/integral',description:'Numerical definite integral: /integral expression from a to b.'},
  {name:'/solve',description:'Get a first-step hint or check your attempt: /solve equation | x=value.'},
  {name:'/quadratic',description:'Get a discriminant hint or check roots: /quadratic a b c | r1,r2.'},
  {name:'/system',description:'Get an elimination hint or check your attempt: /system a b c d e f | x,y.'}
]);

const MAX_SAFE_INPUT = 1e12;
const numeric = value => {
  if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(value)) throw new Error('Expected a valid finite number.');
  const result = Number(value);
  if (!Number.isFinite(result)) throw new Error('Number is outside the supported range.');
  return result;
};
const integer = value => {
  const result = numeric(value);
  if (!Number.isSafeInteger(result) || Math.abs(result) > MAX_SAFE_INPUT) throw new Error('Use a safe integer with absolute value ≤ 1,000,000,000,000.');
  return result;
};
const _mtGcd = (a,b) => {
  a=Math.abs(a);b=Math.abs(b);
  while(b){const r=a%b;a=b;b=r;}
  return a;
};
const format = value => Number.isInteger(value) ? String(value) : Number(value.toPrecision(10)).toString();
const parseFunctionAndX = raw => {
  const match=raw.match(/^([\s\S]+?)\s+at\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$/i);
  if(!match)throw new Error('Usage: /derivative expression at x. Example: /derivative x^2 at 3');
  return {expression:match[1].trim(),x:numeric(match[2])};
};
const parseFunctionAndBounds = raw => {
  const match=raw.match(/^([\s\S]+?)\s+from\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+to\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$/i);
  if(!match)throw new Error('Usage: /integral expression from a to b. Example: /integral x^2 from 0 to 2');
  return {expression:match[1].trim(),a:numeric(match[2]),b:numeric(match[3])};
};

function tableOfValues(expression,start,end,step){
  const fn=compileGraphExpression(expression);
  for(const value of [start,end,step])if(!Number.isFinite(value))throw new Error('Table bounds and step must be finite.');
  if(step===0||(end-start)*step<0)throw new Error('Step must be nonzero and point from start toward end.');
  const count=Math.floor((end-start)/step+1e-10)+1;
  if(count<1||count>101)throw new Error('Table is limited to 101 rows; choose a larger step.');
  const rows=[];
  for(let i=0;i<count;i++){
    const x=start+i*step;
    let y;try{y=fn(x);}catch{y=NaN;}
    rows.push({x,y:Number.isFinite(y)?y:null});
  }
  return rows;
}

function numericalDerivative(expression,x){
  if(!Number.isFinite(x)||Math.abs(x)>1e12)throw new Error('Evaluation point must be finite and within ±1e12.');
  const fn=compileGraphExpression(expression);
  const h=1e-4*Math.max(1,Math.abs(x));
  const values=[fn(x-2*h),fn(x-h),fn(x+h),fn(x+2*h)];
  if(values.some(v=>!Number.isFinite(v)))throw new Error('Function is not finite near the requested point.');
  const result=(values[0]-8*values[1]+8*values[2]-values[3])/(12*h);
  if(!Number.isFinite(result))throw new Error('Derivative estimate is outside the supported range.');
  return result;
}

function numericalIntegral(expression,a,b,intervals=1000){
  if(!Number.isFinite(a)||!Number.isFinite(b)||Math.abs(a)>1e12||Math.abs(b)>1e12)throw new Error('Integration bounds must be finite and within ±1e12.');
  if(!Number.isInteger(intervals)||intervals<2||intervals>10000)throw new Error('Simpson integration requires 2–10,000 intervals.');
  if(intervals%2)intervals++;
  const fn=compileGraphExpression(expression);
  if(a===b)return 0;
  const direction=b<a?-1:1;
  const left=Math.min(a,b),right=Math.max(a,b),h=(right-left)/intervals;
  let sum=fn(left)+fn(right);
  if(!Number.isFinite(sum))throw new Error('Function is not finite on the integration interval.');
  for(let i=1;i<intervals;i++){
    const value=fn(left+i*h);
    if(!Number.isFinite(value))throw new Error('Function is not finite on the integration interval.');
    sum+=(i%2?4:2)*value;
  }
  const result=direction*sum*h/3;
  if(!Number.isFinite(result))throw new Error('Integral estimate is outside the supported range.');
  return result;
}

function _mtSolveQuadratic(a,b,c){
  if(![a,b,c].every(Number.isFinite))throw new Error('Quadratic coefficients must be finite.');
  if(a===0)throw new Error('Coefficient a must be nonzero for a quadratic.');
  const discriminant=b*b-4*a*c;
  if(!Number.isFinite(discriminant))throw new Error('Discriminant is outside the supported range.');
  if(discriminant<0){const real=-b/(2*a),imag=Math.sqrt(-discriminant)/(2*Math.abs(a));return {kind:'complex',real,imag};}
  if(discriminant===0)return {kind:'repeated',roots:[-b/(2*a)]};
  const root=Math.sqrt(discriminant);
  const q=-0.5*(b+(b>=0?root:-root));
  const roots=q===0?[-b/(2*a),-b/(2*a)]:[q/a,c/q];
  roots.sort((x,y)=>x-y);
  if(roots.some(v=>!Number.isFinite(v)))throw new Error('Roots are outside the supported range.');
  return {kind:'real',roots};
}

function _mtSolveLinearSystem2x2(a,b,c,d,e,f){
  if(![a,b,c,d,e,f].every(Number.isFinite))throw new Error('System coefficients must be finite.');
  const det=a*d-b*c;
  if(det===0){
    const consistent=(a*f-c*e===0)&&(b*f-d*e===0);
    return {kind:consistent?'dependent':'inconsistent'};
  }
  const x=(e*d-b*f)/det,y=(a*f-e*c)/det;
  if(!Number.isFinite(x)||!Number.isFinite(y))throw new Error('Solution is outside the supported range.');
  return {kind:'unique',x,y};
}

function executeMathToolCommand(raw){
  if(typeof raw!=='string'||!raw.trim())return {handled:false};
  const text=raw.trim(),match=text.match(/^(\/[-a-z]+)(?:\s+([\s\S]*))?$/i);
  if(!match)return {handled:false};
  const command=match[1].toLowerCase(),args=(match[2]||'').trim();
  if(!MATH_TOOL_COMMANDS.some(item=>item.name===command))return {handled:false};
  if(['/help','/menu','/commands','/tools','/topics','/status','/graph'].includes(command))return {handled:false};
  try{
    let output,detail='LOCAL DETERMINISTIC MATH TOOL';
    if(command==='/calc'){
      if(!args)throw new Error('Usage: /calc expression = your_answer');
      const match=args.match(/^([\s\S]+?)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$/);
      if(!match)throw new Error('Try the calculation first, then enter it as /calc expression = your_answer. Ultron computes the answer directly.');
      const expected=evaluateExpression(match[1].trim()),submitted=numeric(match[2]);
      const tolerance=1e-10*Math.max(1,Math.abs(expected),Math.abs(submitted));
      output=Math.abs(expected-submitted)<=tolerance?'Your calculation is correct.':'Not quite. Check the order of operations and try again.';
    }else if(command==='/gcd'||command==='/lcm'){
      const parts=args.split(/\s+/);if(parts.length!==2)throw new Error('Usage: '+command+' integer integer');
      const a=integer(parts[0]),b=integer(parts[1]),g=_mtGcd(a,b);
      if(command==='/gcd')output='GCD: '+g;
      else{const value=g===0?0:Math.abs(a/g*b);if(!Number.isSafeInteger(value))throw new Error('LCM exceeds the safe integer range.');output='LCM: '+value;}
    }else if(command==='/factor'){
      const value=integer(args);if(value<=0)throw new Error('Factorization requires a positive integer.');
      let n=value,factors=[];for(let p=2;p*p<=n;p+=(p===2?1:2)){let exponent=0;while(n%p===0){n/=p;exponent++;}if(exponent)factors.push(exponent===1?String(p):p+'^'+exponent);}
      if(n>1)factors.push(String(n));output=value+' = '+(factors.join(' × ')||'1');
    }else if(command==='/table'){
      const parts=args.split(/\s+/);if(parts.length<4)throw new Error('Usage: /table expression start end step');
      const step=numeric(parts.pop()),end=numeric(parts.pop()),start=numeric(parts.pop()),expression=parts.join(' ');
      const rows=tableOfValues(expression,start,end,step);
      output='x | f(x)\n'+rows.map(row=>format(row.x)+' | '+(row.y===null?'undefined':format(row.y))).join('\n');
    }else if(command==='/derivative'){
      const {expression,x}=parseFunctionAndX(args);output='f′('+format(x)+') ≈ '+format(numericalDerivative(expression,x))+'\nMethod: 5-point central difference; numerical estimate, not symbolic differentiation.';
    }else if(command==='/integral'){
      const {expression,a,b}=parseFunctionAndBounds(args);output='∫['+format(a)+','+format(b)+'] f(x) dx ≈ '+format(numericalIntegral(expression,a,b))+'\nMethod: composite Simpson rule with 1,000 intervals; numerical estimate.';
    }else if(command==='/solve'){
      const parts=args.split('|'),equation=parts[0].trim();
      if(!equation.includes('='))throw new Error('Usage: /solve equation | x=value');
      if(parts.length<2){output='First step: simplify both sides and collect the x-terms on one side. Tell me the equation you get; I will check that step.';}
      else{
        const attempt=parts[1].trim().match(/^x\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$/i);
        if(!attempt)throw new Error('Enter your attempted value after |, for example: /solve 2x + 3 = 11 | x=4');
        const submitted=numeric(attempt[1]),result=solveLinearEquation(equation);
        output=result.kind==='unique'&&Math.abs(result.value-submitted)<=1e-10*Math.max(1,Math.abs(result.value),Math.abs(submitted))?'Your value satisfies the equation.':'Not yet. Check your inverse operations and substitution; I will not reveal the solution.';
      }
    }else if(command==='/quadratic'){
      const parts=args.split('|'),coefficients=parts[0].trim().split(/\s+/).map(numeric);
      if(coefficients.length!==3)throw new Error('Usage: /quadratic a b c | r1,r2');
      const [a,b,c]=coefficients;
      if(parts.length<2){output='First step: calculate the discriminant D = b² − 4ac using your coefficients. Send me D and I will check it.';}
      else{
        const roots=parts[1].split(',').map(value=>numeric(value.trim()));
        if(roots.length!==2)throw new Error('Enter your two attempted roots after |, separated by a comma.');
        const result=_mtSolveQuadratic(a,b,c);
        const submittedRoots=roots.slice().sort((x,y)=>x-y);
        const expectedRoots=result.kind==='repeated'?[result.roots[0],result.roots[0]]:result.kind==='real'?result.roots:null;
        const correct=expectedRoots!==null&&expectedRoots.length===2&&expectedRoots.every((value,index)=>Math.abs(value-submittedRoots[index])<=1e-10*Math.max(1,Math.abs(value),Math.abs(submittedRoots[index])));
        output=correct?'Both roots are correct.':'Not yet. Check the discriminant and quadratic formula; I will not reveal the roots.';
      }
    }else if(command==='/system'){
      const parts=args.split('|'),coefficients=parts[0].trim().split(/\s+/).map(numeric);
      if(coefficients.length!==6)throw new Error('Usage: /system a b c d e f | x,y');
      if(parts.length<2){output='First step: choose x or y to eliminate. Multiply one or both equations so the chosen coefficients match or are opposites, then subtract. Send me the resulting equation.';}
      else{
        const attempt=parts[1].split(',').map(value=>numeric(value.trim()));
        if(attempt.length!==2)throw new Error('Enter your attempted values after | as x,y.');
        const result=_mtSolveLinearSystem2x2(...coefficients);
        const correct=result.kind==='unique'&&Math.abs(result.x-attempt[0])<=1e-10*Math.max(1,Math.abs(result.x))&&Math.abs(result.y-attempt[1])<=1e-10*Math.max(1,Math.abs(result.y));
        output=correct?'Your pair satisfies the system.':'Not yet. Check elimination and substitute both values into the original equations; I will not reveal the solution.';
      }
    }
    return {handled:true,command,output,detail};
  }catch(error){return {handled:true,command,output:'Tool error: '+(error.message||String(error)),detail:'Check command syntax and supported limits.'};}
}

function mathToolHelp(){
  return MATH_TOOL_COMMANDS.map(item=>item.name+' — '+item.description).join('\n');
}


// ---- logic-engine.js ----
/** Logic engine for ULTRON terminal — deterministic local logic solving.
 *
 * Supports propositional logic with variables p, q, r, s and operators:
 *   NOT: ! ¬   AND: && ∧   OR: || ∨   IMPLIES: →   IFF: ↔
 *
 * No AI, no backend, no guessing — pure deterministic computation in the browser.
 */

const LOGIC_VARIABLES = ['p', 'q', 'r', 's', 't', 'u'];
const LOGIC_OPS = {
  '!': 'NOT', '¬': 'NOT',
  '&&': 'AND', '∧': 'AND', '&': 'AND',
  '||': 'OR', '∨': 'OR', '|': 'OR',
  '→': 'IMPLIES', '=>': 'IMPLIES', '->': 'IMPLIES',
  '↔': 'IFF', '<=>': 'IFF', '<->': 'IFF',
};

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

function tokenizeLogic(source) {
  const tokens = [];
  let i = 0;
  while (i < source.length) {
    const ch = source[i];
    if (/\s/.test(ch)) { i++; continue; }

    // Multi-char operators
    const two = source.slice(i, i + 2);
    if (LOGIC_OPS[two]) { tokens.push({ type: 'OP', value: two }); i += 2; continue; }

    // Single-char operators
    if (LOGIC_OPS[ch]) { tokens.push({ type: 'OP', value: ch }); i++; continue; }

    // Parentheses
    if (ch === '(' || ch === ')') { tokens.push({ type: 'PAREN', value: ch }); i++; continue; }

    // Variables (single lowercase letter p-t)
    if (/[ptuqs]/.test(ch)) { tokens.push({ type: 'VAR', value: ch }); i++; continue; }

    // True/False
    const word = source.slice(i, i + 5);
    if (word === 'true' || word === 'false') { tokens.push({ type: 'BOOL', value: word }); i += word.length; continue; }
    if (word.startsWith('true')) { tokens.push({ type: 'BOOL', value: 'true' }); i += 4; continue; }
    if (word.startsWith('false')) { tokens.push({ type: 'BOOL', value: 'false' }); i += 5; continue; }

    throw new Error('Unexpected character in logic expression: ' + JSON.stringify(ch));
  }
  return tokens;
}

// ---------------------------------------------------------------------------
// Parser (recursive descent)
// Grammar:
//   expr := iff
//   iff := implies ('↔' | '<=>' | '<->') implies | implies
//   implies := or ('→' | '=>' | '->') or | or
//   or := and ('||' | '∨' | '|') and | and
//   and := not ('&&' | '∧' | '&') not | not
//   not := '!' | '¬' not | primary
//   primary := 'p' | 'q' | 'r' | 's' | 'true' | 'false' | '(' expr ')'
// ---------------------------------------------------------------------------

function parseLogic(tokens) {
  let pos = 0;
  function peek() { return pos < tokens.length ? tokens[pos] : null; }
  function consume() { return tokens[pos++]; }

  function parseExpr() { return parseIff(); }
  function parseIff() {
    let left = parseImplies();
    while (true) {
      const t = peek();
      if (t && t.type === 'OP' && (t.value === '↔' || t.value === '<=>' || t.value === '<->')) {
        consume();
        const right = parseImplies();
        left = { type: 'BIN', op: 'IFF', left, right };
      } else break;
    }
    return left;
  }
  function parseImplies() {
    let left = parseOr();
    while (true) {
      const t = peek();
      if (t && t.type === 'OP' && (t.value === '→' || t.value === '=>' || t.value === '->')) {
        consume();
        const right = parseOr();
        left = { type: 'BIN', op: 'IMPLIES', left, right };
      } else break;
    }
    return left;
  }
  function parseOr() {
    let left = parseAnd();
    while (true) {
      const t = peek();
      if (t && t.type === 'OP' && (t.value === '||' || t.value === '∨' || t.value === '|')) {
        consume();
        const right = parseAnd();
        left = { type: 'BIN', op: 'OR', left, right };
      } else break;
    }
    return left;
  }
  function parseAnd() {
    let left = parseNot();
    while (true) {
      const t = peek();
      if (t && t.type === 'OP' && (t.value === '&&' || t.value === '∧' || t.value === '&')) {
        consume();
        const right = parseNot();
        left = { type: 'BIN', op: 'AND', left, right };
      } else break;
    }
    return left;
  }
  function parseNot() {
    const t = peek();
    if (t && t.type === 'OP' && (t.value === '!' || t.value === '¬')) {
      consume();
      return { type: 'UN', op: 'NOT', operand: parseNot() };
    }
    return parsePrimary();
  }
  function parsePrimary() {
    const t = peek();
    if (!t) throw new Error('Unexpected end of logic expression');
    if (t.type === 'VAR') { consume(); return { type: 'VAR', value: t.value }; }
    if (t.type === 'BOOL') { consume(); return { type: 'BOOL', value: t.value === 'true' }; }
    if (t.type === 'PAREN' && t.value === '(') {
      consume();
      const node = parseExpr();
      const closing = consume();
      if (!closing || closing.type !== 'PAREN' || closing.value !== ')')
        throw new Error('Expected closing parenthesis');
      return node;
    }
    throw new Error('Unexpected token in logic expression: ' + JSON.stringify(t.value));
  }

  const ast = parseExpr();
  if (pos < tokens.length) throw new Error('Unexpected trailing tokens in logic expression');
  return ast;
}

function parseLogicExpression(source) {
  const tokens = tokenizeLogic(source);
  return parseLogic(tokens);
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

function evaluateNode(node, assignment) {
  if (node.type === 'BOOL') return node.value;
  if (node.type === 'VAR') {
    if (!(node.value in assignment)) throw new Error('Unassigned variable: ' + node.value);
    return assignment[node.value];
  }
  if (node.type === 'UN') {
    const v = evaluateNode(node.operand, assignment);
    if (node.op === 'NOT') return !v;
    throw new Error('Unknown unary operator: ' + node.op);
  }
  if (node.type === 'BIN') {
    const l = evaluateNode(node.left, assignment);
    const r = evaluateNode(node.right, assignment);
    switch (node.op) {
      case 'AND': return l && r;
      case 'OR': return l || r;
      case 'IMPLIES': return !l || r;
      case 'IFF': return l === r;
      default: throw new Error('Unknown binary operator: ' + node.op);
    }
  }
  throw new Error('Unknown node type: ' + node.type);
}

function getLogicVariables(ast) {
  const vars = new Set();
  function collect(node) {
    if (node.type === 'VAR') vars.add(node.value);
    else if (node.type === 'UN') collect(node.operand);
    else if (node.type === 'BIN') { collect(node.left); collect(node.right); }
  }
  collect(ast);
  return [...vars].sort();
}

function evaluateLogicExpression(ast, assignment) {
  return evaluateNode(ast, assignment);
}

// ---------------------------------------------------------------------------
// Truth table
// ---------------------------------------------------------------------------

function truthTable(source) {
  const ast = parseLogicExpression(source);
  const vars = getLogicVariables(ast);
  const rows = [];
  const n = vars.length;

  for (let i = 0; i < (1 << n); i++) {
    const assignment = {};
    for (let j = 0; j < n; j++) {
      assignment[vars[j]] = Boolean((i >> (n - 1 - j)) & 1);
    }
    const result = evaluateNode(ast, assignment);
    rows.push({ assignment, result });
  }

  const results = rows.map(r => r.result);
  const allTrue = results.every(Boolean);
  const allFalse = results.every(v => !v);
  const classification = allTrue ? 'tautology' : allFalse ? 'contradiction' : 'contingency';

  return { vars, rows, classification, allTrue, allFalse };
}

// ---------------------------------------------------------------------------
// Logical equivalence
// ---------------------------------------------------------------------------

function areEquivalent(expr1, expr2) {
  const t1 = truthTable(expr1);
  const t2 = truthTable(expr2);
  if (t1.vars.join(',') !== t2.vars.join(',')) return false;
  for (let i = 0; i < t1.rows.length; i++) {
    if (t1.rows[i].result !== t2.rows[i].result) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Knights and knaves solver
// ---------------------------------------------------------------------------
// Each person is either a knight (always tells truth) or a knave (always lies).
// A statement by person X is true iff X is a knight.

function solveKnightsAndKnaves(statements) {
  // statements: array of { name: string, says: string (logic expression referencing isKnight(name)) }
  // We use isKnight(name) as a variable meaning "name is a knight"
  const names = [...new Set(statements.map(s => s.name))];
  const n = names.length;
  const solutions = [];

  for (let mask = 0; mask < (1 << n); mask++) {
    const isKnight = {};
    for (let i = 0; i < n; i++) isKnight[names[i]] = Boolean((mask >> i) & 1);

    let consistent = true;
    for (const stmt of statements) {
      // Replace isKnight(name) with the actual boolean value
      let expr = stmt.says;
      for (const name of names) {
        const re = new RegExp('isKnight\\(' + name + '\\)', 'g');
        expr = expr.replace(re, isKnight[name] ? 'true' : 'false');
      }
      try {
        const ast = parseLogicExpression(expr);
        const actualTruth = evaluateNode(ast, {});
        // A knight's statement must be true; a knave's statement must be false
        // So: isKnight(name) === actualTruth
        if (isKnight[stmt.name] !== actualTruth) { consistent = false; break; }
      } catch { consistent = false; break; }
    }

    if (consistent) solutions.push(isKnight);
  }

  return { names, solutions };
}

// ---------------------------------------------------------------------------
// Formatting helpers
// ---------------------------------------------------------------------------

function formatTruthTable(result) {
  const { vars, rows, classification } = result;
  const header = vars.join(' | ') + ' | result';
  const sep = '-'.repeat(header.length);
  const lines = [header, sep];
  for (const row of rows) {
    const vals = vars.map(v => row.assignment[v] ? 'T' : 'F').join(' | ');
    lines.push(vals + ' | ' + (row.result ? 'T' : 'F'));
  }
  lines.push('');
  lines.push('Classification: ' + classification);
  return lines.join('\n');
}

function formatKnightsAndKnaves(result) {
  if (result.solutions.length === 0) return 'No consistent solution exists.';
  if (result.solutions.length > 1) return 'Multiple consistent solutions: ' +
    result.solutions.map(s => result.names.map(n => n + '=' + (s[n] ? 'knight' : 'knave')).join(', ')).join('; ');
  const s = result.solutions[0];
  return result.names.map(n => n + ' is a ' + (s[n] ? 'knight' : 'knave')).join(', ');
}


// ---- english-tokenizer.js ----
/** English tokenizer for ULTRON terminal — deterministic local language understanding.
 *
 * Converts English questions into structured tokens:
 *   { type: 'NUMBER', value: 25 }          — "twenty-five" → 25
 *   { type: 'VARIABLE', value: 'x' }        — "x" or "twice x"
 *   { type: 'OPERATOR', value: '+' }        — "plus", "add", "sum of"
 *   { type: 'EQUALS', value: '=' }          — "equals", "is equal to"
 *   { type: 'WORD', value: 'hello' }        — unrecognized words
 *
 * No AI, no backend, no weights — pure deterministic rules in the browser.
 */

const ENGLISH_NUMBERS = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9,
  ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16,
  seventeen: 17, eighteen: 18, nineteen: 19, twenty: 20, thirty: 30, forty: 40, fifty: 50,
  sixty: 60, seventy: 70, eighty: 80, ninety: 90,
  hundred: 100, thousand: 1000, million: 1000000
};

const ENGLISH_OPS = {
  plus: '+', add: '+', 'added to': '+', 'sum of': '+', 'increased by': '+', 'more than': '+',
  minus: '-', subtract: '-', 'subtracted from': '-', 'difference of': '-', 'decreased by': '-', 'less than': '-',
  times: '*', multiply: '*', 'multiplied by': '*', 'product of': '*', 'of': '*', 'twice': '*2', 'double': '*2',
  'divided by': '/', divide: '/', 'divided into': '/', 'quotient of': '/', 'over': '/',
  equals: '=', 'is equal to': '=', 'equals to': '=', 'is': '=', 'are': '=', 'result in': '=', 'gives': '='
};

const VARIABLES = new Set(['x', 'y', 'z', 'a', 'b', 'c', 'n', 'm', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w']);

function tokenizeEnglish(source) {
  if (typeof source !== 'string' || source.trim() === '') {
    return { tokens: [], error: 'Empty input' };
  }

  let s = source.toLowerCase().trim();
  s = s.replace(/\?\s*$/, ''); // strip trailing question mark
  s = s.replace(/[.,;:!]$/, ''); // strip trailing punctuation

  // Replace multi-word operators first (longest match first)
  const multiOps = [
    'sum of', 'increased by', 'decreased by', 'multiplied by', 'divided by', 'divided into',
    'quotient of', 'is equal to', 'equals to', 'result in', 'added to', 'subtracted from',
    'more than', 'less than', 'difference of'
  ];
  // Sort by length descending so longer phrases match first
  multiOps.sort((a, b) => b.length - a.length);
  for (const phrase of multiOps) {
    const op = ENGLISH_OPS[phrase];
    const re = new RegExp('\\b' + phrase.replace(/[.+*?^${}()|[\]\\]/g, '\\$&').replace(/ /g, '\\s+') + '\\b', 'g');
    s = s.replace(re, ' ' + op + ' ');
  }

  // Replace single-word operators
  const singleOps = Object.keys(ENGLISH_OPS).filter(k => !k.includes(' '));
  singleOps.sort((a, b) => b.length - a.length);
  for (const word of singleOps) {
    const op = ENGLISH_OPS[word];
    const re = new RegExp('\\b' + word.replace(/[.+*?^${}()|[\]\\]/g, '\\$&') + '\\b', 'g');
    s = s.replace(re, ' ' + op + ' ');
  }

  // Tokenize: numbers, operators, variables, words
  const rawTokens = s.split(/\s+/).filter(t => t.length > 0);
  const tokens = [];

  for (const t of rawTokens) {
    // Pure number
    if (/^[0-9.]+$/.test(t)) {
      tokens.push({ type: 'NUMBER', value: parseFloat(t) });
      continue;
    }

    // Operator
    if (/^[-+*/=]$/.test(t)) {
      tokens.push({ type: 'OPERATOR', value: t });
      continue;
    }

    // Variable (single letter)
    if (/^[a-z]$/i.test(t) && VARIABLES.has(t.toLowerCase())) {
      tokens.push({ type: 'VARIABLE', value: t.toLowerCase() });
      continue;
    }

    // English number word
    const numVal = ENGLISH_NUMBERS[t];
    if (numVal !== undefined) {
      tokens.push({ type: 'NUMBER', value: numVal });
      continue;
    }

    // Unknown word
    tokens.push({ type: 'WORD', value: t });
  }

  return { tokens, error: null };
}

function tokensToExpression(tokens) {
  // Convert token array to a mathematical expression string
  let expr = '';
  let lastWasNumberOrVar = false;

  for (const token of tokens) {
    if (token.type === 'NUMBER') {
      expr += token.value;
      lastWasNumberOrVar = true;
    } else if (token.type === 'VARIABLE') {
      expr += token.value;
      lastWasNumberOrVar = true;
    } else if (token.type === 'OPERATOR') {
      // Handle implicit multiplication: number followed by variable
      if (lastWasNumberOrVar && token.value === '*2') {
        // "twice x" → "2 * x"
        expr = expr.slice(0, -1) + ' * ' + token.value.slice(1) + ' '; // replace last number with number*
        // Actually simpler: just append
        expr += ' * ' + token.value.slice(1);
      } else if (lastWasNumberOrVar && token.value === '*') {
        expr += ' * ';
      } else {
        expr += ' ' + token.value + ' ';
      }
      lastWasNumberOrVar = false;
    } else if (token.type === 'WORD') {
      // Unknown word — keep as-is for now, will be handled by caller
      expr += ' ' + token.value + ' ';
      lastWasNumberOrVar = false;
    }
  }

  return expr.trim().replace(/\s+/g, ' ');
}

// exports: { tokenizeEnglish, tokensToExpression, ENGLISH_NUMBERS, ENGLISH_OPS, VARIABLES };


applyContrastPreference();
navigate(location.hash.slice(1) || 'terminal');
