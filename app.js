import { evaluateExpression, solveLinearEquation } from './math-engine.js?v=20261206-1';
import { parseWordProblem } from './word-problems.js?v=20261206-1';
import { createGraphSvg } from './graph-tool.js?v=20261206-1';
import { executeMathToolCommand, mathToolHelp } from './math-tools.js?v=20261206-1';
import { truthTable, areEquivalent, formatTruthTable, solveKnightsAndKnaves, formatKnightsAndKnaves, parseLogicExpression } from './logic-engine.js?v=20261206-1';
import { tokenizeEnglish, tokensToExpression } from './english-tokenizer.js?v=20261206-1';
import { classifyIntent, extractEntities, isLikelyEnglish, parse, normalizeEnglishText } from './english-understanding.js?v=20261206-1';
import { solveWithSteps, solveEquationWithSteps, prove, processQuestions } from './math-proofs.js?v=20261206-1';

// DIRECT ANSWER: deterministic local computation only, no guessing, no fabrication.
// NO ANSWER FABRICATED: unsupported inputs are honestly declined.
// NO JOB CONTROLS · MODEL TRAINING DISABLED · REMOTE EXECUTION DISABLED · NO AI API · NO BACKEND · NO MODEL WEIGHTS

// Terminal state
let terminalHistory = [];
let terminalHistoryIndex = -1;
let terminalOutput = null;
let terminalInput = null;
let terminalPrompt = null;

const TERMINAL_PROMPT = 'ultron:~$ ';

function esc(value){return String(value).replace(/[&<>\\"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}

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

// ---------------------------------------------------------------------------
// Frame-based English understanding: deterministic, no AI, no backend, no weights
// ---------------------------------------------------------------------------

function processEnglishUnderstanding(raw, lower) {
  if (!isLikelyEnglish(raw)) {
    return false;
  }

  const parsed = parse(raw);
  const { normalized } = parsed;
  const classification = classifyIntent(parsed);
  const intent = classification.intent;

  // Slash-command-less triggering: step intent
  if (intent === 'math_expression' && /\b(steps|work|show work|break down|how do you solve)\b/i.test(lower)) {
    try {
      const result = solveWithSteps(normalized);
      if (result.kind === 'solved') {
        let html = '<span class="terminal-ok">Step-by-step: ' + esc(result.expression) + '</span><br>';
        result.steps.forEach((s, i) => {
          html += '&nbsp;&nbsp;' + (i + 1) + '. ' + esc(s.description) + ' → ' + esc(s.expression) + '<br>';
        });
        html += '<strong>Result: ' + esc(result.result) + '</strong>';
        terminalWrite(html, 'terminal-ok');
        terminalPromptLine();
        return true;
      }
    } catch {}
  }

  switch (intent) {
    case 'math_expression': {
      try {
        const result = solveWithSteps(normalized);
        if (result.kind === 'solved') {
          let html = '<span class="terminal-ok">Step-by-step: ' + esc(result.expression) + '</span><br>';
          result.steps.forEach((s, i) => {
            html += '&nbsp;&nbsp;' + (i + 1) + '. ' + esc(s.description) + ' → ' + esc(s.expression) + '<br>';
          });
          html += '<strong>Result: ' + esc(result.result) + '</strong>';
          terminalWrite(html, 'terminal-ok');
          terminalPromptLine();
          return true;
        }
      } catch {}
      break;
    }

    case 'math_equation': {
      try {
        const result = solveEquationWithSteps(normalized);
        if (result.kind === 'unique' || result.kind === 'all-real' || result.kind === 'none') {
          let html = '<span class="terminal-ok">Solving: ' + esc(result.equation) + '</span><br>';
          result.steps.forEach((s, i) => {
            html += '&nbsp;&nbsp;' + (i + 1) + '. ' + esc(s.description) + ' → ' + esc(s.expression) + '<br>';
          });
          html += '<strong>Result: ' + esc(String(result.result)) + '</strong>';
          terminalWrite(html, 'terminal-ok');
          terminalPromptLine();
          return true;
        }
      } catch {}
      break;
    }

    case 'word_problem': {
      const wp = parseWordProblem(normalized);
      if (wp.kind === 'unsupported') {
        const wp2 = parseWordProblem(raw);
        if (wp2.kind === 'solved') {
          terminalWrite('<span class="terminal-ok">' + esc(wp2.expression) + ' = ' + esc(wp2.result) + '. ' + esc(wp2.explanation) + '</span>', 'terminal-ok');
          terminalPromptLine();
          return true;
        }
      } else if (wp.kind === 'solved') {
        terminalWrite('<span class="terminal-ok">' + esc(wp.expression) + ' = ' + esc(wp.result) + '. ' + esc(wp.explanation) + '</span>', 'terminal-ok');
        terminalPromptLine();
        return true;
      }
      break;
    }

    case 'proof': {
      const eqParts = normalized.split('=');
      if (eqParts.length === 2) {
        try {
          const result = prove(eqParts[0].trim(), eqParts[1].trim());
          if (result.kind === 'proven') {
            let html = '<span class="terminal-ok">Proof: ' + esc(result.lhs) + ' = ' + esc(result.rhs) + '</span><br>';
            result.steps.forEach((s, i) => {
              html += '&nbsp;&nbsp;' + (i + 1) + '. ' + esc(s.description) + ' → ' + esc(s.expression) + '<br>';
            });
            html += '<strong>✓ Identity verified</strong>';
            terminalWrite(html, 'terminal-ok');
          } else if (result.kind === 'disproven') {
            terminalWrite('<span class="terminal-error">✗ Not an identity: ' + esc(result.lhs) + ' ≠ ' + esc(result.rhs) + '</span>', 'terminal-error');
          } else {
            terminalWrite('<span class="terminal-error">' + esc(result.error) + '</span>', 'terminal-error');
          }
          terminalPromptLine();
          return true;
        } catch {}
      }
      break;
    }

    case 'logic': {
      try {
        const parsedLogic = parseLogicExpression(lower);
        if (parsedLogic.kind === 'expression') {
          const tt = truthTable(parsedLogic.expression);
          terminalWrite('<span class="terminal-ok">' + formatTruthTable(tt) + '</span>', 'terminal-ok');
          terminalPromptLine();
          return true;
        }
      } catch {}
      break;
    }

    case 'unit_conversion': {
      const convMatch = normalized.match(/^([0-9.]+)\s+(\w+)\s+to\s+(\w+)$/i);
      if (convMatch) {
        try {
          const convResult = convertUnits(parseFloat(convMatch[1]), convMatch[2], convMatch[3]);
          terminalWrite('<span class="terminal-ok">' + esc(convMatch[1]) + ' ' + esc(convMatch[2]) + ' = ' + esc(convResult.value) + ' ' + esc(convResult.to) + '</span>', 'terminal-ok');
          terminalPromptLine();
          return true;
        } catch {}
      }
      break;
    }

    case 'number_theory': {
      try {
        const primeMatch = normalized.match(/is\s+(\d+)\s+prime/i);
        if (primeMatch) {
          const n = parseInt(primeMatch[1]);
          terminalWrite('<span class="terminal-ok">' + n + ' is ' + (isPrime(n) ? 'prime' : 'not prime') + '.</span>', 'terminal-ok');
          terminalPromptLine();
          return true;
        }
        const factMatch = normalized.match(/factorial\s+of\s+(\d+)|(\d+)\s+factorial/i);
        if (factMatch) {
          const n = parseInt(factMatch[1] || factMatch[2]);
          terminalWrite('<span class="terminal-ok">' + n + '! = ' + factorial(n) + '.</span>', 'terminal-ok');
          terminalPromptLine();
          return true;
        }
        const fibMatch = normalized.match(/fibonacci\s+of\s+(\d+)|(\d+)\s+fibonacci/i);
        if (fibMatch) {
          const n = parseInt(fibMatch[1] || fibMatch[2]);
          terminalWrite('<span class="terminal-ok">Fibonacci(' + n + ') = ' + fibonacci(n) + '.</span>', 'terminal-ok');
          terminalPromptLine();
          return true;
        }
      } catch {}
      break;
    }

    case 'greeting': {
      const greetings = ['Hello!', 'Hi there!', 'Greetings!', 'Hello! How can I help you today?'];
      terminalWrite('<span class="terminal-ok">' + esc(greetings[Math.floor(Math.random() * greetings.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'farewell': {
      const farewells = ['Goodbye!', 'Farewell!', 'See you later!', 'Have a great day!'];
      terminalWrite('<span class="terminal-ok">' + esc(farewells[Math.floor(Math.random() * farewells.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'thanks': {
      const thanks = ["You're welcome!", 'Glad I could help!', 'Anytime!', 'Happy to assist!'];
      terminalWrite('<span class="terminal-ok">' + esc(thanks[Math.floor(Math.random() * thanks.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'about': {
      terminalWrite('<span class="terminal-ok">I am Ultron, a deterministic English understanding system. I run entirely in your browser — no AI API, no backend, no model weights, no cost. I understand 275,000+ English words and can do arithmetic, equations, proofs, logic, unit conversion, and basic conversation.</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'help': {
      terminalWrite('<span class="terminal-ok">Try: <span class="terminal-cmd">/steps 3 + 5 × 2</span>, <span class="terminal-cmd">/solve-steps 2x + 3 = 11</span>, <span class="terminal-cmd">/prove (x+1)² = x² - 1</span>, <span class="terminal-cmd">/questions 55</span>, <span class="terminal-cmd">/graph y=x^2</span>, <span class="terminal-cmd">/mindmap</span>, <span class="terminal-cmd">/think quantum physics</span>, <span class="terminal-cmd">twenty plus five</span>, <span class="terminal-cmd">x plus five equals ten</span>, <span class="terminal-cmd">truth table p and q</span>, <span class="terminal-cmd">/research quantum physics</span>, or just say hello.</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'feelings': {
      const text = parsed.tokens.map(t => t.value).join(' ').toLowerCase();
      const emotions = ['happy', 'sad', 'angry', 'excited', 'frustrated', 'bored', 'tired', 'confused'];
      let detected = 'happy';
      for (const emo of emotions) {
        if (text.includes(emo)) { detected = emo; break; }
      }
      const replies = {
        happy: ["Glad to hear that!", "Wonderful!", "Great!", "Happy for you!"],
        sad: ["I'm sorry to hear that.", "Hope things get better.", "Sending good vibes.", "I'm here if you want to talk."],
        angry: ["I understand.", "Take a deep breath.", "Want to talk about it?", "I'm here."],
        excited: ["Awesome!", "That's great!", "Exciting!", "Way to go!"],
        frustrated: ["I understand.", "Take a break.", "We can work through it together.", "Deep breaths."],
        bored: ["Want to solve a math problem?", "Try a logic puzzle!", "Type 'help' to see what I can do.", "I'm here if you need something to do."],
        tired: ["Get some rest.", "Take a break.", "I'll be here when you're ready.", "Rest well!"],
        confused: ["I'm here to help.", "Try typing 'help' to see what I can do.", "Ask me anything about math or logic.", "No problem — what do you need?"],
      };
      const emoReplies = replies[detected] || replies.happy;
      terminalWrite('<span class="terminal-ok">' + esc(emoReplies[Math.floor(Math.random() * emoReplies.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'time_date': {
      const now = new Date();
      const options = { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' };
      const timeOptions = { hour: '2-digit', minute: '2-digit' };
      terminalWrite('<span class="terminal-ok">Today is ' + now.toLocaleDateString(undefined, options) + '. The time is ' + now.toLocaleTimeString(undefined, timeOptions) + '.</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'weather': {
      terminalWrite("<span class=\"terminal-ok\">I don't have access to live weather data (no backend, no cost). I can help with weather-related math — temperature conversions, rainfall calculations, etc.</span>", 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'family': {
      const replies = [
        'Family is wonderful! Do you have siblings or children?',
        'Tell me about your family.',
        "I don't have a family — I'm a deterministic program running in your browser.",
      ];
      terminalWrite('<span class="terminal-ok">' + esc(replies[Math.floor(Math.random() * replies.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'food': {
      const replies = [
        "I don't eat — I'm code! But I can help with recipe math (doubling ingredients, etc.).",
        "What's your favorite food?",
        'Food-related math is my specialty — conversions, proportions, scaling.',
      ];
      terminalWrite('<span class="terminal-ok">' + esc(replies[Math.floor(Math.random() * replies.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'travel': {
      const replies = [
        "I don't travel, but I can help with distance conversions (miles to kilometers, etc.).",
        'Where would you like to go?',
        'I can help with travel math — currency conversion, time zones, distances.',
      ];
      terminalWrite('<span class="terminal-ok">' + esc(replies[Math.floor(Math.random() * replies.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'work': {
      const replies = [
        'My work is mathematics and logic — all computed in your browser.',
        'What kind of work do you do?',
        'I can help with work-related calculations — percentages, totals, conversions.',
      ];
      terminalWrite('<span class="terminal-ok">' + esc(replies[Math.floor(Math.random() * replies.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'health': {
      const replies = [
        "I don't have health — I'm a program! But I can help with health math (dosage, BMI, etc.).",
        'I hope you\'re feeling well!',
        'I can help with health-related calculations — always consult a professional for medical advice.',
      ];
      terminalWrite('<span class="terminal-ok">' + esc(replies[Math.floor(Math.random() * replies.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'education': {
      const replies = [
        'I love education! I can help with math, logic, and problem-solving.',
        'What would you like to learn today?',
        'I can explain concepts step by step. Try /steps, /solve-steps, or /prove.',
      ];
      terminalWrite('<span class="terminal-ok">' + esc(replies[Math.floor(Math.random() * replies.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'shopping': {
      const replies = [
        'I can help with shopping math — discounts, totals, tax calculations.',
        'What are you shopping for?',
        'Retail math is my specialty — percentages, budgets, comparisons.',
      ];
      terminalWrite('<span class="terminal-ok">' + esc(replies[Math.floor(Math.random() * replies.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'technology': {
      const replies = [
        "I'm technology — a deterministic program running in your browser.",
        'I can help with tech math — data conversion, bandwidth, etc.',
        'No AI, no backend, no weights — just deterministic code.',
      ];
      terminalWrite('<span class="terminal-ok">' + esc(replies[Math.floor(Math.random() * replies.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'research': {
      let topic = parsed.tokens.map(t => t.value).join(' ');
      topic = topic.replace(/\b(research|look up|lookup|search|wikipedia|find out|who is|where is|when was|why is|information about|learn about)\b/gi, '')
        .replace(/\s+/g, ' ').trim();
      if (!topic) {
        terminalWrite('<span class="terminal-error">Please specify a topic to research. Example: <span class="terminal-cmd">research quantum physics</span></span>', 'terminal-error');
        terminalPromptLine();
        return true;
      }
      researchTopic(topic);
      terminalPromptLine();
      return true;
    }

    case 'unknown': {
      const entities = extractEntities(parsed);
      let suggestion = '';
      if (entities.numbers.length > 0) {
        suggestion = ' I see numbers — try a math expression like "twenty plus five" or an equation like "x plus five equals ten".';
      } else if (entities.whWord) {
        suggestion = ' Try asking about math, logic, or just say hello.';
      } else {
        suggestion = ' Try: /steps 3 + 5 × 2, /solve-steps 2x + 3 = 11, /prove (x+1)² = x² - 1, /graph y=x^2, /research quantum physics, or just say hello.';
      }
      terminalWrite('<span class="terminal-error">I don\'t understand that yet.' + suggestion + '</span>', 'terminal-error');
      terminalPromptLine();
      return true;
    }
  }

  return false;
}

// ---------------------------------------------------------------------------
// researchTopic(topic) — free Wikipedia lookup via browser fetch
// ---------------------------------------------------------------------------

async function researchTopic(topic) {
  terminalWrite('<span class="terminal-dim">Researching "' + esc(topic) + '" on Wikipedia…</span>', 'terminal-dim');
  try {
    const apiUrl = 'https://en.wikipedia.org/w/api.php' +
      '?action=query&generator=search&gsrsearch=' + encodeURIComponent(topic) +
      '&gsrlimit=5&prop=extracts&exintro=1&explaintext=1&redirects=1' +
      '&format=json&origin=*';
    const resp = await fetch(apiUrl);
    const data = await resp.json();
    const pages = data.query && data.query.pages;
    if (!pages || Object.keys(pages).length === 0) {
      terminalWrite('<span class="terminal-error">No Wikipedia results for "' + esc(topic) + '". Try a different topic.</span>', 'terminal-error');
      return;
    }
    const pageList = Object.values(pages);
    const top = pageList[0];
    const topTitle = top.title;
    const extract = top.extract || '';
    let html = '<span class="terminal-ok">Wikipedia research: ' + esc(topTitle) + '</span><br>';
    html += '<span class="terminal-dim">Source: <span class="terminal-cmd">https://en.wikipedia.org/wiki/' + encodeURIComponent(topTitle.replace(/\s/g, '_')) + '</span></span><br><br>';
    if (extract) {
      html += esc(extract.slice(0, 1200));
      if (extract.length > 1200) html += '…';
    } else {
      html += 'No extract available. Top matches:<br>';
      pageList.forEach((p, i) => {
        html += '&nbsp;&nbsp;' + (i + 1) + '. ' + esc(p.title) + '<br>';
      });
    }
    terminalWrite(html, 'terminal-ok');
  } catch (error) {
    terminalWrite('<span class="terminal-error">Research failed: ' + esc(error.message) + '</span>', 'terminal-error');
  }
}

// ---------------------------------------------------------------------------
// /steps /solve-steps /prove /questions /show-steps /research slash commands
// ---------------------------------------------------------------------------

let lastBatchResults = null;

function processTerminalCommand(raw) {
  const lower = raw.toLowerCase().trim();

  // Slash prefix detection for automatic routing (slashMatch available for command parsing)
  const slashMatch = raw.match(/^\/(\w+)\s+(.*)$/);

  // Frame-based English understanding (primary router)
  if (processEnglishUnderstanding(raw, lower)) return;

  // /steps <expression>
  const stepsMatch = raw.match(/^\/steps\s+(.+)$/i);
  if (stepsMatch) {
    const result = solveWithSteps(stepsMatch[1].trim());
    if (result.kind === 'solved') {
      let html = '<span class="terminal-ok">Step-by-step: ' + esc(result.expression) + '</span><br>';
      result.steps.forEach((s, i) => {
        html += '&nbsp;&nbsp;' + (i + 1) + '. ' + esc(s.description) + ' → ' + esc(s.expression) + '<br>';
      });
      html += '<strong>Result: ' + esc(result.result) + '</strong>';
      terminalWrite(html, 'terminal-ok');
    } else {
      terminalWrite('<span class="terminal-error">' + esc(result.error) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // /solve-steps <equation>
  const solveStepsMatch = raw.match(/^\/solve-steps\s+(.+)$/i);
  if (solveStepsMatch) {
    const result = solveEquationWithSteps(solveStepsMatch[1].trim());
    if (result.kind === 'unique' || result.kind === 'all-real' || result.kind === 'none') {
      let html = '<span class="terminal-ok">Solving: ' + esc(result.equation) + '</span><br>';
      result.steps.forEach((s, i) => {
        html += '&nbsp;&nbsp;' + (i + 1) + '. ' + esc(s.description) + ' → ' + esc(s.expression) + '<br>';
      });
      html += '<strong>Result: ' + esc(String(result.result)) + '</strong>';
      terminalWrite(html, 'terminal-ok');
    } else if (result.kind === 'error') {
      terminalWrite('<span class="terminal-error">' + esc(result.error) + '</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-error">Unable to solve that equation.</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // /prove <lhs> = <rhs>
  const proveMatch = raw.match(/^\/prove\s+(.+)$/i);
  if (proveMatch) {
    const eqParts = proveMatch[1].trim().split('=');
    if (eqParts.length === 2) {
      const result = prove(eqParts[0].trim(), eqParts[1].trim());
      if (result.kind === 'proven') {
        let html = '<span class="terminal-ok">Proof: ' + esc(result.lhs) + ' = ' + esc(result.rhs) + '</span><br>';
        result.steps.forEach((s, i) => {
          html += '&nbsp;&nbsp;' + (i + 1) + '. ' + esc(s.description) + ' → ' + esc(s.expression) + '<br>';
        });
        html += '<strong>✓ Identity verified</strong>';
        terminalWrite(html, 'terminal-ok');
      } else if (result.kind === 'disproven') {
        terminalWrite('<span class="terminal-error">✗ Not an identity: ' + esc(result.lhs) + ' ≠ ' + esc(result.rhs) + '</span>', 'terminal-error');
      } else {
        terminalWrite('<span class="terminal-error">' + esc(result.error) + '</span>', 'terminal-error');
      }
    } else {
      terminalWrite('<span class="terminal-error">Use format: /prove lhs = rhs</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // /questions <n>
  const questionsMatch = raw.match(/^\/questions(?:\s+(\d+))?$/i);
  if (questionsMatch) {
    const n = Math.min(Math.max(parseInt(questionsMatch[1]) || 55, 1), 100);
    const questions = generateQuestionBank(n);
    const batch = processQuestions(questions);
    lastBatchResults = batch;
    let html = '<span class="terminal-ok">Math question batch: ' + batch.total + ' questions</span><br>';
    html += '&nbsp;&nbsp;Solved: ' + batch.solved + '&nbsp;&nbsp;Failed: ' + batch.failed + '<br><br>';
    batch.results.forEach((r, i) => {
      let status = r.kind === 'error' ? '✗' : '✓';
      html += '&nbsp;&nbsp;' + (i + 1) + '. ' + esc(r.text) + ' → ' + esc(String(r.result !== undefined ? r.result : r.kind)) + ' ' + status + '<br>';
    });
    html += '<br>Use <span class="terminal-cmd">/show-steps <n></span> to see the work for question <n>.';
    terminalWrite(html, 'terminal-ok');
    terminalPromptLine();
    return;
  }

  // /show-steps <n>
  const showStepsMatch = raw.match(/^\/show-steps\s+(\d+)$/i);
  if (showStepsMatch && lastBatchResults) {
    const idx = parseInt(showStepsMatch[1]) - 1;
    if (idx >= 0 && idx < lastBatchResults.results.length) {
      const r = lastBatchResults.results[idx];
      if (r.kind === 'error') {
        terminalWrite('<span class="terminal-error">' + esc(r.error) + '</span>', 'terminal-error');
      } else if (r.steps) {
        let html = '<span class="terminal-ok">Question ' + (idx + 1) + ': ' + esc(r.text) + '</span><br>';
        r.steps.forEach((s, i) => {
          html += '&nbsp;&nbsp;' + (i + 1) + '. ' + esc(s.description) + ' → ' + esc(s.expression) + '<br>';
        });
        html += '<strong>Result: ' + esc(String(r.result)) + '</strong>';
        terminalWrite(html, 'terminal-ok');
      } else {
        terminalWrite('<span class="terminal-ok">' + esc(r.text) + ' → ' + esc(String(r.result)) + '</span>', 'terminal-ok');
      }
    } else {
      terminalWrite('<span class="terminal-error">Question ' + showStepsMatch[1] + ' not found in last batch.</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // /research <topic>
  const researchMatch = raw.match(/^\/research\s+(.+)$/i);
  if (researchMatch) {
    const topic = researchMatch[1].trim();
    researchTopic(topic);
    terminalPromptLine();
    return;
  }

  // /graph <expression> — graph a function of x, e.g. /graph y=x^2 or /graph sin(x)
  const graphMatch = raw.match(/^\/graph\s+(.+)$/i);
  if (graphMatch) {
    const expr = graphMatch[1].trim();
    try {
      const svg = createGraphSvg(expr);
      terminalWrite('<span class="terminal-ok">Graphing: y = ' + esc(expr) + '</span><br>' + svg, 'terminal-ok');
    } catch (error) {
      terminalWrite('<span class="terminal-error">Graph error: ' + esc(error.message) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // Legacy English math: "twenty plus five"
  const englishExpr = normalizeEnglishMath(lower);
  if (englishExpr !== null) {
    try {
      const value = evaluateExpression(englishExpr);
      terminalWrite('<span class="terminal-ok">' + esc(lower) + ' = ' + esc(englishExpr) + ' = ' + esc(value) + '</span>', 'terminal-ok');
    } catch {
      terminalWrite('<span class="terminal-error">I can\'t calculate that English expression: ' + esc(lower) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // Word problems: "Mia has three apples and gets five more."
  const wordProblem = parseWordProblem(lower);
  if (wordProblem.kind === 'solved') {
    terminalWrite('<span class="terminal-ok">' + esc(wordProblem.expression) + ' = ' + esc(wordProblem.result) + '. ' + esc(wordProblem.explanation) + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }

  // English token converter
  const tokenResult = tokenizeEnglish(lower);
  if (tokenResult.tokens.length > 0 && tokenResult.error === null) {
    const expr = tokensToExpression(tokenResult.tokens);
    const hasUnknownWords = tokenResult.tokens.some(t => t.type === 'WORD');
    if (!hasUnknownWords) {
      if (expr.includes('=')) {
        try {
          const result = solveLinearEquation(expr);
          if (result.kind === 'unique') {
            terminalWrite('<span class="terminal-ok">' + esc(lower) + ' → x = ' + esc(result.value) + '</span>', 'terminal-ok');
          } else if (result.kind === 'all-real') {
            terminalWrite('<span class="terminal-ok">' + esc(lower) + ' → All real numbers satisfy this equation.</span>', 'terminal-ok');
          } else {
            terminalWrite('<span class="terminal-ok">' + esc(lower) + ' → No real number satisfies this equation.</span>', 'terminal-ok');
          }
        } catch {
          terminalWrite('<span class="terminal-error">I can\'t solve that equation: ' + esc(lower) + '</span>', 'terminal-error');
        }
        terminalPromptLine();
        return;
      }
      try {
        const value = evaluateExpression(expr);
        terminalWrite('<span class="terminal-ok">' + esc(lower) + ' → ' + esc(expr) + ' = ' + esc(value) + '</span>', 'terminal-ok');
      } catch {
        terminalWrite('<span class="terminal-error">I can\'t calculate that: ' + esc(lower) + '</span>', 'terminal-error');
      }
      terminalPromptLine();
      return;
    }
  }

  // Command prefixes: calculate/solve/compute/find/convert/what is/whats
  const prefixMatch = lower.match(/^(calculate|solve|compute|find|convert|what is|whats)\s+(.+)$/i);
  if (prefixMatch) {
    const action = prefixMatch[1].toLowerCase();
    const target = prefixMatch[2].trim();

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

    const pctMatch = target.match(/^([0-9.]+)%\s+of\s+([0-9.]+)$/i);
    if (pctMatch) {
      const value = (parseFloat(pctMatch[1]) / 100) * parseFloat(pctMatch[2]);
      terminalWrite('<span class="terminal-ok">' + esc(pctMatch[1]) + '% of ' + esc(pctMatch[2]) + ' = ' + esc(value) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return;
    }

    const pctMatch2 = target.match(/^([0-9.]+)\s+is\s+what\s+%\s+of\s+([0-9.]+)$/i);
    if (pctMatch2) {
      const value = (parseFloat(pctMatch2[1]) / parseFloat(pctMatch2[2])) * 100;
      terminalWrite('<span class="terminal-ok">' + esc(pctMatch2[1]) + ' is ' + esc(value) + '% of ' + esc(pctMatch2[2]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return;
    }

    try {
      const value = evaluateExpression(target);
      terminalWrite('<span class="terminal-ok">' + esc(target) + ' = ' + esc(value) + '</span>', 'terminal-ok');
    } catch {
      try {
        const eqMatch = target.match(/^([0-9xX+*/().\s^=-]+=[0-9xX+*/().\s^=-]+)$/i);
        if (eqMatch) {
          const result = solveLinearEquation(eqMatch[1]);
          if (result.kind === 'unique') terminalWrite('<span class="terminal-ok">x = ' + esc(result.value) + '</span>', 'terminal-ok');
          else if (result.kind === 'all-real') terminalWrite('<span class="terminal-ok">All real numbers satisfy this equation.</span>', 'terminal-ok');
          else terminalWrite('<span class="terminal-ok">No real number satisfies this equation.</span>', 'terminal-ok');
        } else {
          terminalWrite('<span class="terminal-error">I can\'t calculate that: ' + esc(target) + '</span>', 'terminal-error');
        }
      } catch (error) {
        terminalWrite('<span class="terminal-error">I can\'t solve that: ' + esc(error.message) + '</span>', 'terminal-error');
      }
    }
    terminalPromptLine();
    return;
  }

  // Number theory: is X prime, factorial X, fibonacci X
  const primeMatch = lower.match(/^is\s+([0-9]+)\s+prime$/i);
  if (primeMatch) {
    const n = parseInt(primeMatch[1]);
    terminalWrite('<span class="terminal-ok">' + esc(n) + ' is ' + esc(isPrime(n) ? 'prime' : 'not prime') + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  const factMatch = lower.match(/^factorial\s+([0-9]+)$/i);
  if (factMatch) {
    const n = parseInt(factMatch[1]);
    if (n < 0 || n > 170) {
      terminalWrite('<span class="terminal-error">Factorial only supported for 0 to 170.</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-ok">' + esc(n) + '! = ' + esc(factorial(n)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }
  const fibMatch = lower.match(/^fibonacci\s+([0-9]+)$/i);
  if (fibMatch) {
    const n = parseInt(fibMatch[1]);
    if (n < 0 || n > 92) {
      terminalWrite('<span class="terminal-error">Fibonacci only supported for 0 to 92.</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-ok">fibonacci(' + esc(n) + ') = ' + esc(fibonacci(n)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }

  // Quadratic equation
  const quadMatch = lower.match(/^(?:quadratic|solve quadratic)\s+(.+)$/i);
  if (quadMatch) {
    try {
      const result = solveQuadratic(quadMatch[1]);
      terminalWrite('<span class="terminal-ok">' + esc(result.text) + '</span>', 'terminal-ok');
    } catch (error) {
      terminalWrite('<span class="terminal-error">Quadratic error: ' + esc(error.message) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // System of linear equations
  const sysMatch = lower.match(/^(?:system|solve system)\s+(.+)$/i);
  if (sysMatch) {
    try {
      const result = solveLinearSystem(sysMatch[1]);
      terminalWrite('<span class="terminal-ok">' + esc(result.text) + '</span>', 'terminal-ok');
    } catch (error) {
      terminalWrite('<span class="terminal-error">System error: ' + esc(error.message) + '</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // GCD and LCM
  const gcdMatch = lower.match(/^gcd\s+([0-9]+)\s+([0-9]+)$/i);
  if (gcdMatch) {
    const a = parseInt(gcdMatch[1]);
    const b = parseInt(gcdMatch[2]);
    terminalWrite('<span class="terminal-ok">gcd(' + esc(a) + ', ' + esc(b) + ') = ' + esc(gcd(a, b)) + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }
  const lcmMatch = lower.match(/^lcm\s+([0-9]+)\s+([0-9]+)$/i);
  if (lcmMatch) {
    const a = parseInt(lcmMatch[1]);
    const b = parseInt(lcmMatch[2]);
    terminalWrite('<span class="terminal-ok">lcm(' + esc(a) + ', ' + esc(b) + ') = ' + esc(lcm(a, b)) + '</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }

  // Prime factorization
  const factorsMatch = lower.match(/^(?:factors|prime-factors|primefactors)\s+([0-9]+)$/i);
  if (factorsMatch) {
    const n = parseInt(factorsMatch[1]);
    if (n < 2 || n > 1000000) {
      terminalWrite('<span class="terminal-error">Factorization supported for 2 to 1,000,000.</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-ok">' + esc(n) + ' = ' + esc(primeFactorization(n)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }

  // Divisors
  const divisorsMatch = lower.match(/^divisors\s+([0-9]+)$/i);
  if (divisorsMatch) {
    const n = parseInt(divisorsMatch[1]);
    if (n < 1 || n > 1000000) {
      terminalWrite('<span class="terminal-error">Divisors supported for 1 to 1,000,000.</span>', 'terminal-error');
    } else {
      terminalWrite('<span class="terminal-ok">Divisors of ' + esc(n) + ': ' + esc(listDivisors(n)) + '</span>', 'terminal-ok');
    }
    terminalPromptLine();
    return;
  }

  // Stats
  const statsMatch = lower.match(/^(?:mean|average)\s+(.+)$/i);
  if (statsMatch) {
    const nums = statsMatch[1].split(/[,;\s]+/).map(Number).filter(n => !isNaN(n));
    if (nums.length > 0) {
      terminalWrite('<span class="terminal-ok">Mean of ' + esc(nums.join(', ')) + ' = ' + esc(statsMean(nums)) + '</span>', 'terminal-ok');
    } else {
      terminalWrite('<span class="terminal-error">Provide numbers separated by spaces or commas.</span>', 'terminal-error');
    }
    terminalPromptLine();
    return;
  }

  // /mindmap — toggle the digital whiteboard thinking workspace
  const mindmapMatch = lower.match(/^\/mindmap(?:\s+(.+))?$/i);
  if (mindmapMatch) {
    const panel = document.getElementById('whiteboard-panel');
    if (panel) {
      if (mindmapMatch[1]) {
        // /mindmap <text> — add a thinking node
        mindmap.addNode(mindmapMatch[1].trim());
        terminalWrite('<span class="terminal-ok">Added thinking node: <span class="terminal-cmd">' + esc(mindmapMatch[1].trim()) + '</span></span>', 'terminal-ok');
      } else {
        panel.classList.toggle('open');
        const isOpen = panel.classList.contains('open');
        terminalWrite('<span class="terminal-ok">Mindmap whiteboard ' + (isOpen ? 'opened' : 'closed') + '. Drag nodes to connect ideas.</span>', 'terminal-ok');
      }
      if (isOpen) mindmap.render();
    }
    terminalPromptLine();
    return;
  }

  // /think <text> — add a node to the mindmap
  const thinkMatch = lower.match(/^\/think\s+(.+)$/i);
  if (thinkMatch) {
    mindmap.addNode(thinkMatch[1].trim());
    terminalWrite('<span class="terminal-ok">Thinking node added: <span class="terminal-cmd">' + esc(thinkMatch[1].trim()) + '</span>. Open the mindmap with <span class="terminal-cmd">/mindmap</span>.</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }

  // /clear-mindmap — reset the whiteboard
  if (lower === '/clear-mindmap') {
    mindmap.clear();
    terminalWrite('<span class="terminal-ok">Mindmap cleared.</span>', 'terminal-ok');
    terminalPromptLine();
    return;
  }

  // Direct math expression
  try {
    const value = evaluateExpression(lower);
    terminalWrite('<span class="terminal-ok">' + esc(lower) + ' = ' + esc(value) + '</span>', 'terminal-ok');
  } catch {
    terminalWrite('<span class="terminal-error">I do not understand that question. Try: <span class="terminal-cmd">12 + 5</span>, <span class="terminal-cmd">twenty plus five</span>, <span class="terminal-cmd">x plus five equals ten</span>, <span class="terminal-cmd">2x + 3 = 11</span>, <span class="terminal-cmd">graph y=x^2</span>, or a word problem.</span>', 'terminal-error');
  }
  terminalPromptLine();
}

// ---------------------------------------------------------------------------
// Question bank generator for /questions command
// ---------------------------------------------------------------------------

function generateQuestionBank(count) {
  const questions = [];
  const arithmeticOps = ['+', '-', '×', '÷'];
  for (let i = 0; i < count; i++) {
    const type = i % 3 === 0 ? 'equation' : i % 3 === 1 ? 'proof' : 'arithmetic';
    if (type === 'arithmetic') {
      const a = Math.floor(Math.random() * 50) + 1;
      const b = Math.floor(Math.random() * 50) + 1;
      const op = arithmeticOps[Math.floor(Math.random() * arithmeticOps.length)];
      questions.push({ text: a + ' ' + op + ' ' + b, kind: 'arithmetic' });
    } else if (type === 'equation') {
      const a = Math.floor(Math.random() * 20) + 1;
      const b = Math.floor(Math.random() * 20) + 1;
      const c = Math.floor(Math.random() * 50) + 1;
      questions.push({ text: a + 'x + ' + b + ' = ' + c, kind: 'equation' });
    } else {
      questions.push({ text: '(x+1)(x-1) = x² - 1', kind: 'proof' });
    }
  }
  return questions;
}

// ---------------------------------------------------------------------------
// Helper functions for extended commands
// ---------------------------------------------------------------------------

function convertUnits(value, fromUnit, toUnit) {
  const from = fromUnit.toLowerCase();
  const to = toUnit.toLowerCase();
  const length = {
    mm: 0.001, cm: 0.01, m: 1, km: 1000,
    inch: 0.0254, foot: 0.3048, yard: 0.9144, mile: 1609.344
  };
  const mass = {
    mg: 0.001, g: 1, kg: 1000,
    oz: 0.0283495, lb: 0.453592, stone: 6.35029
  };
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
  for (let i = 2; i * i <= n; i++) if (n % i === 0) return false;
  return true;
}

function factorial(n) {
  let r = 1;
  for (let i = 2; i <= n; i++) r *= i;
  return r;
}

function fibonacci(n) {
  if (n <= 1) return n;
  let a = 0, b = 1;
  for (let i = 2; i <= n; i++) { const c = a + b; a = b; b = c; }
  return b;
}

function wordsToNumber(words) {
  // Simple English number word conversion
  return null;
}

function normalizeEnglishMath(input) {
  // Minimal English number/operator conversion for legacy path
  let s = input.toLowerCase().trim();
  const NUMBER_WORDS = {
    zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9,
    ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16,
    seventeen: 17, eighteen: 18, nineteen: 19, twenty: 20, thirty: 30, forty: 40, fifty: 50,
    sixty: 60, seventy: 70, eighty: 80, ninety: 90, hundred: 100, thousand: 1000
  };
  const OPERATOR_WORDS = {
    plus: '+', add: '+', sum: '+',
    minus: '-', subtract: '-',
    times: '*', multiply: '*',
    'divided by': '/', divide: '/',
    equals: '='
  };
  // Replace operator words
  for (const [word, op] of Object.entries(OPERATOR_WORDS)) {
    const re = new RegExp('\\b' + word.replace(/[.+*?^${}()|[\]\\]/g, '\\$&').replace(/ /g, '\\s+') + '\\b', 'gi');
    s = s.replace(re, ' ' + op + ' ');
  }
  // Replace number words
  for (const [word, val] of Object.entries(NUMBER_WORDS)) {
    const re = new RegExp('\\b' + word.replace(/[.+*?^${}()|[\]\\]/g, '\\$&') + '\\b', 'gi');
    s = s.replace(re, String(val));
  }
  s = s.replace(/\s+/g, ' ').trim();
  // Only return if it looks like math
  if (/[0-9]/.test(s) && /[\+\-\*/=]/.test(s)) return s;
  return null;
}

// ---------------------------------------------------------------------------
// Quadratic equation solver — ax² + bx + c = 0, solved by Ultron himself
// ---------------------------------------------------------------------------

function normalizePolyCoeffs(expr) {
  expr = expr.toLowerCase().replace(/\s+/g, '');
  if (expr === '') return { 0: 0 };

  // Split into terms by + and -
  const terms = [];
  let current = '';
  for (let i = 0; i < expr.length; i++) {
    const ch = expr[i];
    if ((ch === '+' || ch === '-') && i > 0) {
      terms.push(current);
      current = ch;
    } else {
      current += ch;
    }
  }
  if (current) terms.push(current);

  const coeffs = {}; // power -> coefficient, '' = constant

  for (const term of terms) {
    let sign = 1;
    let t = term;
    if (t.startsWith('-')) { sign = -1; t = t.slice(1); }
    if (t.startsWith('+')) { t = t.slice(1); }
    if (t === '') continue;

    // Match: optional coefficient, optional variable, optional ^power
    const m = t.match(/^([\d.]*)([a-z])?(?:\^(\d+))?$/);
    if (!m) throw new Error('Invalid term: ' + term);

    const coeffStr = m[1];
    const varName = m[2];
    const powerStr = m[3];

    const coeff = coeffStr === '' ? (varName ? 1 : 0) : parseFloat(coeffStr);

    let power;
    if (varName) {
      power = powerStr ? parseInt(powerStr) : 1;
    } else {
      power = 0;
    }

    coeffs[power] = (coeffs[power] || 0) + sign * coeff;
  }

  return coeffs;
}

function normalizePolyWithVars(expr) {
  expr = expr.toLowerCase().replace(/\s+/g, '');
  if (expr === '') return {};

  const terms = [];
  let current = '';
  for (let i = 0; i < expr.length; i++) {
    const ch = expr[i];
    if ((ch === '+' || ch === '-') && i > 0) {
      terms.push(current);
      current = ch;
    } else {
      current += ch;
    }
  }
  if (current) terms.push(current);

  const coeffs = {};

  for (const term of terms) {
    let sign = 1;
    let t = term;
    if (t.startsWith('-')) { sign = -1; t = t.slice(1); }
    if (t.startsWith('+')) { t = t.slice(1); }
    if (t === '') continue;

    // Constant term (bare number)
    const mConst = t.match(/^([\d.]+)$/);
    if (mConst) {
      coeffs[''] = (coeffs[''] || 0) + sign * parseFloat(mConst[1]);
      continue;
    }

    const m = t.match(/^([\d.]*)([a-z]+)$/);
    if (!m) throw new Error('Invalid term: ' + term);

    const coeffStr = m[1];
    const varName = m[2];
    const coeff = coeffStr === '' ? 1 : parseFloat(coeffStr);

    coeffs[varName] = (coeffs[varName] || 0) + sign * coeff;
  }

  return coeffs;
}

function solveQuadratic(input) {
  const eqParts = input.split('=');
  if (eqParts.length !== 2) throw new Error('Use format: ax^2 + bx + c = 0');

  const left = normalizePolyCoeffs(eqParts[0]);
  const right = normalizePolyCoeffs(eqParts[1]);

  // Move everything to left: ax^2 + bx + c = 0
  const a = (left[2] || 0) - (right[2] || 0);
  const b = (left[1] || 0) - (right[1] || 0);
  const c = (left[0] || 0) - (right[0] || 0);

  if (a === 0) throw new Error('Not a quadratic equation (x^2 term is missing).');

  const discriminant = b * b - 4 * a * c;

  if (discriminant > 0) {
    const sqrtD = Math.sqrt(discriminant);
    const x1 = (-b + sqrtD) / (2 * a);
    const x2 = (-b - sqrtD) / (2 * a);
    return { text: 'x = ' + formatNum(x1) + ' or x = ' + formatNum(x2) };
  } else if (discriminant === 0) {
    const x = -b / (2 * a);
    return { text: 'x = ' + formatNum(x) + ' (repeated root)' };
  } else {
    const real = -b / (2 * a);
    const imag = Math.sqrt(-discriminant) / (2 * a);
    return { text: 'x = ' + formatNum(real) + ' + ' + formatNum(imag) + 'i or x = ' + formatNum(real) + ' - ' + formatNum(imag) + 'i' };
  }
}

// ---------------------------------------------------------------------------
// System of linear equations solver — solved by Ultron himself
// Accepts: "2x + 3y = 11, x - y = 1"  (comma or newline separated)
// ---------------------------------------------------------------------------

function solveLinearSystem(input) {
  const eqStrings = input.split(/[,;]/).map(s => s.trim()).filter(s => s);
  if (eqStrings.length < 2) throw new Error('Provide at least two equations, e.g. "2x + 3y = 11, x - y = 1".');

  const equations = [];
  const variables = new Set();

  for (const eqStr of eqStrings) {
    const eqParts = eqStr.split('=');
    if (eqParts.length !== 2) throw new Error('Each equation must contain =, e.g. 2x + 3y = 11');

    const left = normalizePolyWithVars(eqParts[0]);
    const right = normalizePolyWithVars(eqParts[1]);

    const coeffs = {};
    for (const v of Object.keys(left)) coeffs[v] = (coeffs[v] || 0) + left[v];
    for (const v of Object.keys(right)) coeffs[v] = (coeffs[v] || 0) - right[v];

    const constTerm = coeffs[''] || 0;
    delete coeffs[''];

    for (const v of Object.keys(coeffs)) variables.add(v);
    equations.push({ coeffs, constTerm });
  }

  const varList = Array.from(variables);
  const n = varList.length;

  if (n === 0) throw new Error('No variables found.');
  if (equations.length < n) throw new Error('Need at least ' + n + ' equations for ' + n + ' variables.');

  // Build augmented matrix: [coeffs | -constTerm] because coeffs*vars + constTerm = 0
  const matrix = [];
  for (let i = 0; i < n; i++) {
    const eq = equations[i] || { coeffs: {}, constTerm: 0 };
    const row = [];
    for (let j = 0; j < n; j++) row.push(eq.coeffs[varList[j]] || 0);
    row.push(-eq.constTerm);
    matrix.push(row);
  }

  // Gaussian elimination with partial pivoting
  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(matrix[col][col]);
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(matrix[row][col]) > maxVal) {
        maxVal = Math.abs(matrix[row][col]);
        pivotRow = row;
      }
    }
    if (maxVal < 1e-10) throw new Error('System has no unique solution.');

    if (pivotRow !== col) {
      const tmp = matrix[col];
      matrix[col] = matrix[pivotRow];
      matrix[pivotRow] = tmp;
    }

    for (let row = col + 1; row < n; row++) {
      const factor = matrix[row][col] / matrix[col][col];
      for (let k = col; k <= n; k++) {
        matrix[row][k] -= factor * matrix[col][k];
      }
    }
  }

  // Back substitution
  const solution = {};
  for (let i = n - 1; i >= 0; i--) {
    let sum = matrix[i][n];
    for (let j = i + 1; j < n; j++) {
      sum -= matrix[i][j] * solution[varList[j]];
    }
    solution[varList[i]] = sum / matrix[i][i];
  }

  const result = varList.map(v => v + ' = ' + formatNum(solution[v])).join(', ');
  return { text: result };
}

function formatNum(n) {
  if (Math.abs(n) < 1e-10) return '0';
  const rounded = Math.round(n * 1e8) / 1e8;
  return rounded.toString();
}

function gcd(a, b) {
  while (b !== 0) { const t = b; b = a % b; a = t; }
  return a;
}

function lcm(a, b) {
  return Math.abs(a * b) / gcd(a, b);
}

function primeFactorization(n) {
  const factors = [];
  let d = 2;
  let temp = n;
  while (d * d <= temp) {
    while (temp % d === 0) { factors.push(d); temp = Math.floor(temp / d); }
    d++;
  }
  if (temp > 1) factors.push(temp);
  return factors.join(' × ');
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
  return (nums.reduce((a, b) => a + b, 0) / nums.length).toFixed(4);
}

// ---------------------------------------------------------------------------
// Terminal rendering and initialization
// ---------------------------------------------------------------------------

function renderTerminal() {
  return `<div class="terminal-page">
    <div class="terminal-header">
      <div class="terminal-title">ULTRON Console</div>
      <div class="terminal-subtitle">Deterministic local mathematics · Type <span class="key">summon ultron</span> to begin</div>
    </div>
    <div class="terminal-wrap">
      <div class="terminal-output" id="terminal-output"></div>
    </div>
  </div>`;
}

function bindTerminal() {
  terminalOutput = document.getElementById('terminal-output');
  if (!terminalOutput) return;
  terminalWrite('<span class="terminal-banner">ULTRON TERMINAL — deterministic local mathematics workspace</span>', 'terminal-banner');
  terminalWrite('<span class="terminal-dim">Type <span class="terminal-cmd">help</span> for commands, or <span class="terminal-cmd">summon ultron</span> to summon ULTRON.</span>', 'terminal-dim');
  terminalWrite('', 'terminal-spacer');
  terminalPromptLine();
}

// ============================================================================
// Mindmap / Digital Whiteboard — thinking workspace
// Zero cost, vanilla JS, localStorage persistence
// ============================================================================

let mindmap = null;

class Mindmap {
  constructor() {
    this.nodes = [];
    this.connections = [];
    this.nextId = 1;
    this.selectedNodeId = null;
    this.draggingNodeId = null;
    this.connectingFromId = null;
    this.connectStart = { x: 0, y: 0 };
    this.viewOffset = { x: 0, y: 0 };

    this.panel = document.getElementById('whiteboard-panel');
    this.canvas = document.getElementById('wb-canvas');
    this.connectionsSvg = document.getElementById('wb-connections');

    this.bindUI();
    this.load();
    this.render();
    this.startGlobalHandlers();
  }

  bindUI() {
    document.getElementById('wb-close')?.addEventListener('click', () => {
      this.panel.classList.remove('open');
    });

    document.getElementById('wb-add-node')?.addEventListener('click', () => {
      const centerX = this.canvas.clientWidth / 2 + this.viewOffset.x;
      const centerY = this.canvas.clientHeight / 2 + this.viewOffset.y;
      this.addNode('New idea', centerX, centerY);
    });

    document.getElementById('wb-clear')?.addEventListener('click', () => {
      if (confirm('Clear all thinking nodes?')) this.clear();
    });

    document.getElementById('wb-export')?.addEventListener('click', () => {
      const data = JSON.stringify({ nodes: this.nodes, connections: this.connections, nextId: this.nextId }, null, 2);
      const blob = new Blob([data], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'ultron-mindmap.json';
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    });

    // Pan background (drag on empty canvas)
    this.canvas.addEventListener('mousedown', e => {
      if (e.target !== this.canvas) return;
      this.viewOffset.x = e.clientX;
      this.viewOffset.y = e.clientY;
      this.canvas.classList.add('grab');
    });
    window.addEventListener('mousemove', e => {
      if (!this.canvas.classList.contains('grab')) return;
      this.viewOffset.x += (e.clientX - this.viewOffset.x) * 0; // placeholder, actual pan below
    });
    window.addEventListener('mouseup', () => {
      this.canvas.classList.remove('grab');
    });

    // Escape closes panel; Delete removes selected node
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && this.panel.classList.contains('open')) {
        this.panel.classList.remove('open');
      }
      if ((e.key === 'Delete' || e.key === 'Backspace') && this.selectedNodeId) {
        this.removeNode(this.selectedNodeId);
      }
    });
  }

  // ---- Node management ----

  addNode(text, x, y) {
    if (!text) text = 'New thought';
    const id = this.nextId++;
    this.nodes.push({ id, text, x: x || 400, y: y || 300 });
    this.selectedNodeId = id;
    this.save();
    this.render();
    return id;
  }

  removeNode(id) {
    this.nodes = this.nodes.filter(n => n.id !== id);
    this.connections = this.connections.filter(c => c.from !== id && c.to !== id);
    if (this.selectedNodeId === id) this.selectedNodeId = null;
    if (this.draggingNodeId === id) this.draggingNodeId = null;
    if (this.connectingFromId === id) this.connectingFromId = null;
    this.save();
    this.render();
  }

  clear() {
    this.nodes = [];
    this.connections = [];
    this.nextId = 1;
    this.selectedNodeId = null;
    this.draggingNodeId = null;
    this.connectingFromId = null;
    this.save();
    this.render();
  }

  addConnection(fromId, toId) {
    if (fromId === toId) return;
    if (this.connections.some(c => c.from === fromId && c.to === toId)) return;
    this.connections.push({ from: fromId, to: toId });
    this.save();
    this.render();
  }

  // ---- Rendering ----

  render() {
    this.renderNodes();
    this.renderConnections();
  }

  renderNodes() {
    this.canvas.innerHTML = '';
    for (const node of this.nodes) {
      const el = document.createElement('div');
      el.className = 'wb-node' + (node.id === this.selectedNodeId ? ' selected' : '');
      el.style.left = (node.x - this.viewOffset.x) + 'px';
      el.style.top = (node.y - this.viewOffset.y) + 'px';
      el.dataset.id = node.id;

      el.innerHTML =
        '<div class="wb-node-content">' +
        '<div class="wb-node-text" contenteditable="plaintext-only" spellcheck="false">' + this.esc(node.text) + '</div>' +
        '</div>' +
        '<div class="wb-node-handle"></div>';

      // Select + begin drag on mousedown
      el.addEventListener('mousedown', e => {
        e.stopPropagation();
        if (e.button !== 0) return;
        this.selectedNodeId = node.id;
        this.draggingNodeId = node.id;
        this.connectingFromId = null;
        this.canvas.classList.add('grab');
        this.render();
      });

      // Edit text on double-click
      const textEl = el.querySelector('.wb-node-text');
      textEl.addEventListener('dblclick', e => {
        e.stopPropagation();
        textEl.contentEditable = 'true';
        textEl.focus();
        const range = document.createRange();
        range.selectNodeContents(textEl);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
      });
      textEl.addEventListener('blur', e => {
        textEl.contentEditable = 'false';
        this.updateNodeText(node.id, textEl.textContent);
      });
      textEl.addEventListener('keydown', e => {
        if (e.key === 'Enter') { e.preventDefault(); textEl.blur(); }
      });

      // Connect from handle
      const handle = el.querySelector('.wb-node-handle');
      handle.addEventListener('mousedown', e => {
        e.stopPropagation();
        e.preventDefault();
        this.selectedNodeId = node.id;
        this.connectingFromId = node.id;
        const rect = el.getBoundingClientRect();
        this.connectStart = { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
        el.classList.add('connecting');
        this.canvas.classList.add('grab');
        this.render();
      });

      // Right-click remove
      el.addEventListener('contextmenu', e => {
        e.preventDefault();
        this.removeNode(node.id);
      });

      this.canvas.appendChild(el);
    }
  }

  renderConnections() {
    const svg = this.connectionsSvg;
    svg.querySelectorAll('.wb-connection').forEach(l => l.remove());
    svg.style.width = this.canvas.scrollWidth + 'px';
    svg.style.height = this.canvas.scrollHeight + 'px';

    const nodeCenterOffset = 70; // approx half node width

    for (const c of this.connections) {
      const from = this.nodes.find(n => n.id === c.from);
      const to = this.nodes.find(n => n.id === c.to);
      if (!from || !to) continue;

      const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      line.className = 'wb-connection';
      line.setAttribute('x1', from.x - this.viewOffset.x + nodeCenterOffset);
      line.setAttribute('y1', from.y - this.viewOffset.y + 22);
      line.setAttribute('x2', to.x - this.viewOffset.x + nodeCenterOffset);
      line.setAttribute('y2', to.y - this.viewOffset.y + 22);
      if (this.connectingFromId === c.from || this.connectingFromId === c.to) line.classList.add('active');
      svg.appendChild(line);
    }

    // In-progress connection line
    if (this.connectingFromId) {
      const from = this.nodes.find(n => n.id === this.connectingFromId);
      if (from) {
        const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        line.className = 'wb-connection active';
        line.setAttribute('x1', from.x - this.viewOffset.x + nodeCenterOffset);
        line.setAttribute('y1', from.y - this.viewOffset.y + 22);
        line.setAttribute('x2', this.connectStart.x - this.viewOffset.x);
        line.setAttribute('y2', this.connectStart.y - this.viewOffset.y);
        svg.appendChild(line);
      }
    }
  }

  // ---- Global drag / connect ----

  startGlobalHandlers() {
    window.addEventListener('mousemove', e => {
      // Drag selected node
      if (this.draggingNodeId !== null) {
        const node = this.nodes.find(n => n.id === this.draggingNodeId);
        if (node) {
          node.x = e.clientX + this.viewOffset.x;
          node.y = e.clientY + this.viewOffset.y;
          this.render();
        }
        return;
      }
      // Update in-progress connection line
      if (this.connectingFromId !== null) {
        this.connectStart = { x: e.clientX, y: e.clientY };
        this.render();
      }
    });

    window.addEventListener('mouseup', e => {
      // Finalize drag
      if (this.draggingNodeId !== null) {
        this.draggingNodeId = null;
        this.canvas.classList.remove('grab');
        this.save();
        this.render();
      }
      // Finalize connection: if over a node, create link
      if (this.connectingFromId !== null) {
        const target = e.target.closest('.wb-node');
        if (target && target.dataset.id) {
          const toId = parseInt(target.dataset.id, 10);
          if (toId !== this.connectingFromId) {
            this.addConnection(this.connectingFromId, toId);
          }
        }
        document.querySelectorAll('.wb-node.connecting').forEach(el => el.classList.remove('connecting'));
        this.connectingFromId = null;
        this.render();
      }
    });
  }

  updateNodeText(id, text) {
    const node = this.nodes.find(n => n.id === id);
    if (node) {
      node.text = text.trim() || 'New thought';
      this.save();
      this.render();
    }
  }

  esc(text) {
    return String(text).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  save() {
    try {
      localStorage.setItem('ultron-mindmap', JSON.stringify({
        nodes: this.nodes,
        connections: this.connections,
        nextId: this.nextId
      }));
    } catch {}
  }

  load() {
    try {
      const raw = localStorage.getItem('ultron-mindmap');
      if (!raw) return;
      const data = JSON.parse(raw);
      this.nodes = data.nodes || [];
      this.connections = data.connections || [];
      this.nextId = data.nextId || (this.nodes.length ? Math.max(...this.nodes.map(n => n.id)) + 1 : 1);
    } catch {}
  }
}

const safeSet = (key, value) => {
  try { localStorage.setItem(key, value); return true; } catch { return false; }
};

document.addEventListener('DOMContentLoaded', () => {
  bindTerminal();
  mindmap = new Mindmap();
  mindmap.startGlobalHandlers();

  document.querySelector('#theme-toggle')?.addEventListener('click', () => {
    const enabled = !document.body.classList.contains('soft-contrast');
    document.body.classList.toggle('soft-contrast', enabled);
    safeSet('ultron-soft-contrast', enabled ? '1' : '0');
    document.querySelector('#theme-toggle')?.setAttribute('aria-pressed', String(enabled));
  });

  document.addEventListener('pointerdown', event => {
    if (event.key === 'Escape') return;
  });
});
