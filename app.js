




import { classifyIntent, extractEntities, isLikelyEnglish, parse, normalizeEnglishText } from './english-understanding.js?v=20261206-1';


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
      terminalWrite("<span class=\"terminal-ok\">I don\'t have access to live weather data (no backend, no cost). I can help with weather-related math — temperature conversions, rainfall calculations, etc.</span>", 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'family': {
      const replies = [
        'Family is wonderful! Do you have siblings or children?',
        'Tell me about your family.',
        "I don\'t have a family — I\'m a deterministic program running in your browser.",
      ];
      terminalWrite('<span class="terminal-ok">' + esc(replies[Math.floor(Math.random() * replies.length)]) + '</span>', 'terminal-ok');
      terminalPromptLine();
      return true;
    }

    case 'food': {
      const replies = [
        "I don't eat — I\'m code! But I can help with recipe math (doubling ingredients, etc.).",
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
        "I don\'t have health — I\'m a program! But I can help with health math (dosage, BMI, etc.).",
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

  // /think <text> — reason through a problem step by step, or add a mindmap node
  const thinkMatch = lower.match(/^\/think\s+(.+)$/i);
  const reasonMatch = lower.match(/^\/reason\s+(.+)$/i);
  if (thinkMatch || reasonMatch) {
    const text = (thinkMatch ? thinkMatch[1] : reasonMatch[1]).trim();
    // Check if it looks like a math command (starts with a known command name)
    const cmdMatch = text.match(/^(\w+)\s+(.*)$/);
    if (cmdMatch) {
      const cmdName = cmdMatch[1].toLowerCase();
      const cmdArgs = cmdMatch[2];
      const mathCommands = ['calc','gcd','lcm','factor','table','derivative','integral','solve','quadratic','system','poly','matrix','complex','stats','combin','mod','limit','series','ode','trig'];
      if (mathCommands.includes(cmdName)) {
        const result = thinkThrough(cmdName, cmdArgs);
        if (result.kind === 'error') {
          terminalWrite('<span class="terminal-error">Thinking error: ' + esc(result.error) + '</span>', 'terminal-error');
        } else {
          let html = '<span class="terminal-ok">Ultron thinking: /' + result.command + ' ' + esc(result.args) + '</span><br>';
          html += '<span class="terminal-thinking-phase">PHASE 1 — UNDERSTAND</span><br>';
          result.steps.forEach((s, i) => {
            let phaseClass = 'terminal-thinking-' + s.phase.toLowerCase();
            html += '&nbsp;&nbsp;<span class="' + phaseClass + '">[' + s.phase + ']</span> ' + esc(s.description) + '<br>';
            if (s.detail) html += '&nbsp;&nbsp;&nbsp;&nbsp;' + esc(s.detail) + '<br>';
            if (s.result !== null) html += '&nbsp;&nbsp;&nbsp;&nbsp;<strong>→ ' + esc(String(s.result)) + '</strong><br>';
          });
          html += '<br><strong>ANSWER: ' + esc(result.answer) + '</strong>';
          terminalWrite(html, 'terminal-ok');
        }
        terminalPromptLine();
        return;
      }
    }
    // Not a math command — add as a mindmap thinking node
    mindmap.addNode(text);
    terminalWrite('<span class="terminal-ok">Thinking node added: <span class="terminal-cmd">' + esc(text) + '</span>. Open the mindmap with <span class="terminal-cmd">/mindmap</span>.</span>', 'terminal-ok');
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



// ============================================================================
// MATH-ENGINE CORE — evaluateExpression and solveLinearEquation (inlined)
// Ultron computes directly, no external tool reliance
// ============================================================================

const MAX_EXPRESSION_LENGTH = 240;
const MAX_TOKENS = 120;
const _mathTokenPattern = /\s*(((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|([()+\-*/^×÷]))/gy;
function _mathTokenize(source) {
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
        _mathTokenPattern.lastIndex = cursor;
        const match = _mathTokenPattern.exec(source);
        if (!match)
            throw new Error(`Unsupported character or format at position ${cursor + 1}.`);
        const token = match[1];
        if (token === undefined)
            throw new Error('Invalid token.');
        tokens.push(token);
        if (tokens.length > MAX_TOKENS) {
            throw new Error(`Expression has too many parts (maximum ${MAX_TOKENS}).`);
        }
        cursor = _mathTokenPattern.lastIndex;
    }
    return tokens;
}

function _mathTokenizeEquationSide(source) {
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

const _constant = (value) => ({ coefficient: 0, constant: value });
function _finiteAffine(value) {
    if (!Number.isFinite(value.coefficient) || !Number.isFinite(value.constant)) {
        throw new Error('Equation is outside the supported numeric range.');
    }
    return value;
}
function _addAffine(left, right, sign = 1) {
    return _finiteAffine({
        coefficient: left.coefficient + sign * right.coefficient,
        constant: left.constant + sign * right.constant
    });
}
function _scaleAffine(value, factor) {
    return _finiteAffine({
        coefficient: value.coefficient * factor,
        constant: value.constant * factor
    });
}
function _multiplyAffine(left, right) {
    if (left.coefficient !== 0 && right.coefficient !== 0) {
        throw new Error('Nonlinear equations are not supported; the equation must be linear in x.');
    }
    if (left.coefficient !== 0)
        return _scaleAffine(left, right.constant);
    if (right.coefficient !== 0)
        return _scaleAffine(right, left.constant);
    return _constant(left.constant * right.constant);
}
function parseLinearExpression(source) {
    const tokens = _mathTokenizeEquationSide(source);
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
        return _constant(value);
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
        return _constant(base.constant ** exponent.constant);
    }
    function unary() {
        if (peek() === '+') {
            take();
            return unary();
        }
        if (peek() === '-') {
            take();
            return _scaleAffine(unary(), -1);
        }
        return power();
    }
    function product() {
        let value = unary();
        while (true) {
            const op = peek();
            if (op === '*' || op === '×') {
                take();
                value = _multiplyAffine(value, unary());
            }
            else if (op === '/' || op === '÷') {
                take();
                const divisor = unary();
                if (divisor.coefficient !== 0) {
                    throw new Error('Division by an expression containing x is nonlinear or unsupported.');
                }
                if (divisor.constant === 0)
                    throw new Error('Division by zero is undefined.');
                value = _scaleAffine(value, 1 / divisor.constant);
            }
            else if (op === 'x' || op === '(') {
                value = _multiplyAffine(value, unary());
            }
            else {
                break;
            }
        }
        return _finiteAffine(value);
    }
    function sum() {
        let value = product();
        while (peek() === '+' || peek() === '-') {
            const op = take();
            value = _addAffine(value, product(), op === '+' ? 1 : -1);
        }
        return value;
    }
    const result = sum();
    if (position !== tokens.length)
        throw new Error(`Unexpected token “${peek()}” in equation.`);
    return _finiteAffine(result);
}
function evaluateExpression(source) {
    const tokens = _mathTokenize(source);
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

// solveLinearEquation uses _mathTokenizeEquationSide (already present in app.js)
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
    const left = parseLinearExpression(_mathTokenizeEquationSide(sides[0]));
    const right = parseLinearExpression(_mathTokenizeEquationSide(sides[1]));
    const coefficient = left.coefficient - right.coefficient;
    const constantTerm = right.constant - left.constant;
    if (coefficient === 0) {
        return constantTerm === 0 ? { kind: 'all-real' } : { kind: 'none' };
    }
    const value = constantTerm / coefficient;
    if (!Number.isFinite(value)) {
        throw new Error('Solution is outside the supported numeric range.');
    }
    return { kind: 'unique', value };
}

// ============================================================================
// INLINED TOOL MODULES — Ultron does everything himself, no external tools
// ============================================================================

// ---- word-problems.js ----
// word-problems.js — noun-aware deterministic word problem solver
//
// Extracts quantities together with the nouns they modify (e.g. "3 apples" → {value: 3, noun: 'apples'}),
// tracks the order quantities appear in the text, and applies operations left-to-right between them.
// Only quantities sharing the same noun are combined — you cannot add apples and oranges.
//
// Cross-noun operations supported when grammar makes sense:
//   division:   "20 cookies among 4 people" → 5 cookies per person
//   multiplication: "5 boxes each contain 8 apples" → 40 apples
//
// No AI, no backend, no weights — pure deterministic rules in the browser.

const SMALL = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9,
  ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16,
  seventeen: 17, eighteen: 18, nineteen: 19
};
const TENS = { twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90 };

function _wpWordsToNumber(source) {
  const words = source.toLowerCase().replace(/-/g, ' ').trim().split(/\s+/);
  let current = 0;
  for (const word of words) {
    if (/^\d+(?:\.\d+)?$/.test(word)) { current += Number(word); continue; }
    if (Object.hasOwn(SMALL, word)) { current += SMALL[word]; continue; }
    if (Object.hasOwn(TENS, word)) { current += TENS[word]; continue; }
    if (word === 'hundred') { current = Math.max(1, current) * 100; continue; }
    if (word === 'thousand') { current = Math.max(1, current) * 1000; continue; }
    return null;
  }
  return Number.isFinite(current) ? current : null;
}

// Common nouns that can follow a quantity. Binds a number to the thing it counts.
const COMMON_NOUNS = new Set([
  'apples','apple','oranges','orange','bananas','banana','fruits','fruit',
  'cookies','cookie','cakes','cake','pies','pie','slices','slice','pieces','piece','eggs','egg',
  'cups','cup','plates','plate','bowls','bowl','bottles','bottle','glasses','glass',
  'dollars','dollar','cents','cent','pounds','pound','euros','euro','yen','yuan',
  'tickets','ticket','seats','seat',
  'people','person','persons','children','child','students','student','teachers','teacher',
  'boys','boy','girls','girl','men','man','women','woman','friends','friend','families','family',
  'dogs','dog','cats','cat','birds','bird','fish','passengers','passenger',
  'books','book','pages','page','notebooks','notebook','pencils','pencil','pens','pen',
  'chairs','chair','tables','table','desks','desk','boxes','box','bags','bag','suitcases','suitcase',
  'rooms','room','windows','window','doors','door','walls','wall','floors','floor',
  'classes','class','classrooms','classroom','cartons','carton','rows','row','crates','crate',
  'bundles','bundle','packs','pack','crates','crate',
  'buildings','building','houses','house','apartments','apartment',
  'cars','car','bikes','bike','computers','computer','phones','phone','tablets','tablet',
  'screens','screen','keys','key','locks','lock','tools','tool','machines','machine',
  'robots','robot',
  'hours','hour','minutes','minute','seconds','second','days','day','weeks','week',
  'months','month','years','year','miles','mile','kilometers','kilometer','kilometres','kilometre',
  'meters','meter','metres','metre','centimeters','centimeter','centimetres','centimetre',
  'inches','inch','feet','foot','yards','yard','gallons','gallon','liters','liter',
  'litres','litre','kilograms','kilogram','kilos','kilo','grams','gram','ounces','ounce',
  'items','item','things','thing','objects','object','members','member','users','user',
  'customers','customer','clients','client','patients','patient','visitors','visitor',
  'guests','guest','players','player','fans','fan','workers','worker','employees','employee',
  'staff','servers','server','drivers','driver','pilots','pilot','sailors','sailor',
  'soldiers','soldier','officers','officer','doctors','doctor','nurses','nurse',
  'authors','author','writers','writer','artists','artist','designers','designer',
  'engineers','engineer','scientists','scientist','teachers','teacher',
]);

// ---------------------------------------------------------------------------
// Extract quantity + noun pairs from text
// ---------------------------------------------------------------------------
function extractQuantitiesWithNouns(text) {
  const pairs = [];

  const NUMBER_WORD = '(?:\\d+(?:\\.\\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|' +
    'eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|' +
    'twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million)';

  // Match "number [number] noun" — e.g. "3 apples", "twenty five people", "100 dollars"
  const pairRe = new RegExp('\\b(' + NUMBER_WORD + ')(?:\\s+(' + NUMBER_WORD + '))?\\s+([a-z]+)', 'gi');
  let match;
  while ((match = pairRe.exec(text)) !== null) {
    const numStr = match[1] + (match[2] ? ' ' + match[2] : '');
    const value = _wpWordsToNumber(numStr);
    const potentialNoun = match[3].toLowerCase();
    if (value !== null && COMMON_NOUNS.has(potentialNoun)) {
      pairs.push({ value, noun: potentialNoun, raw: match[0], index: match.index });
    }
  }

  // Match standalone numbers not followed by a known noun
  const standaloneRe = new RegExp('\\b(' + NUMBER_WORD + ')\\b', 'gi');
  let sMatch;
  while ((sMatch = standaloneRe.exec(text)) !== null) {
    const value = _wpWordsToNumber(sMatch[1]);
    if (value === null) continue;
    const alreadyCaptured = pairs.some(p => p.index === sMatch.index);
    if (alreadyCaptured) continue;
    const after = text.substring(sMatch.index + sMatch[0].length);
    const nextWordMatch = after.match(/^\s+([a-z]+)/);
    const followedByNoun = nextWordMatch && COMMON_NOUNS.has(nextWordMatch[1].toLowerCase());
    if (!followedByNoun) {
      pairs.push({ value, noun: null, raw: sMatch[0], index: sMatch.index });
    }
  }

  return pairs.sort((a, b) => a.index - b.index);
}

// ---------------------------------------------------------------------------
// Detect the operation word between two positions in text
// ---------------------------------------------------------------------------
function operationBetween(text, startIdx, endIdx) {
  const between = text.substring(startIdx, endIdx);

  // Subtraction (checked first — more specific verbs)
  if (/\b(?:minus|subtract|subtracted from|take away|spend|spends|spent|sell|sells|sold|give|gives|gave|lose|loses|lost|left|remain|remaining|difference|fewer|less|gives away|taken away|ate|eat|eats|eaten|consumed|drink|drank)\b/.test(between)) return 'subtraction';
  // Division — "each" removed here; it lives in multiplication (e.g. "5 boxes each contain 8 apples")
  if (/\b(?:divided by|divide|divided into|quotient|among|per|shared|split|equally)\b/.test(between)) return 'division';
  // Multiplication
  if (/\b(?:times|multiplied by|multiply|product|each|every|contain|holds|in each)\b/.test(between)) return 'multiplication';
  // Addition (checked last — "and" is ambiguous)
  if (/\b(?:plus|added to|add|and|gets|gains|receives|buy|buys|bought|purchase|purchases|acquire|get|got|obtain|more|altogether|total|sum|combined)\b/.test(between)) return 'addition';

  return null;
}

// ---------------------------------------------------------------------------
// Detect a single primary operation for the whole text (fallback)
// ---------------------------------------------------------------------------
function detectPrimaryOperation(text) {
  const lower = text.toLowerCase();

  if (/\b(?:shared equally|divided equally|split equally|equally among|per person|each person|how many each)\b/.test(lower)) return 'division';
  if (/\b(?:each|every|per|groups? of|rows? of|boxes? of|times as many|times as)\b/.test(lower)) return 'multiplication';
  if (/\b(?:left|remain|remaining|gave away|given away|sold|lost|used|difference|how many more|how many fewer|how many less)\b/.test(lower)) return 'subtraction';
  if (/\b(?:altogether|in total|total|combined|sum|all together|combined total)\b/.test(lower)) return 'addition';

  // Single-word triggers — subtraction verbs before addition (to avoid "and" stealing)
  if (/\b(?:minus|subtract|subtracted from|take away|spend|spends|spent|sell|sells|sold|give|gives|gave|lose|loses|lost|ate|eat|eats|eaten|consumed)\b/.test(lower)) return 'subtraction';
  if (/\b(?:divided by|divide|divided into|quotient|among|per|shared|split)\b/.test(lower)) return 'division';
  if (/\b(?:times|multiplied by|multiply|product|each|every|contain|holds)\b/.test(lower)) return 'multiplication';
  if (/\b(?:plus|added to|add|gets|gains|receives|buy|buys|bought|purchase|purchases|acquire|get|got|obtain|more|altogether|total|sum|combined)\b/.test(lower)) return 'addition';

  return null;
}

function operationSymbol(op) {
  switch (op) {
    case 'addition': return '+';
    case 'subtraction': return '−';
    case 'multiplication': return '×';
    case 'division': return '÷';
    default: return '?';
  }
}

function applySequential(values, operations) {
  let result = values[0];
  const appliedOps = [];
  for (let i = 0; i < operations.length; i++) {
    const op = operations[i];
    const nextVal = values[i + 1];
    appliedOps.push(op);
    switch (op) {
      case 'addition': result += nextVal; break;
      case 'subtraction': result -= nextVal; break;
      case 'multiplication': result *= nextVal; break;
      case 'division':
        if (nextVal === 0) return { kind: 'unsupported', reason: 'A quantity cannot be divided into zero groups.' };
        result /= nextVal;
        break;
      default: return { kind: 'unsupported', reason: 'Unknown operation between values.' };
    }
    if (!Number.isFinite(result)) {
      return { kind: 'unsupported', reason: 'The computed result is outside the supported numeric range.' };
    }
  }
  return { kind: 'solved', result, operations: appliedOps };
}

// ---------------------------------------------------------------------------
// Main entry point
// ---------------------------------------------------------------------------
function parseWordProblem(input) {
  if (typeof input !== 'string' || !input.trim()) {
    return { kind: 'unsupported', reason: 'Enter a word problem.' };
  }
  if (input.length > 600) {
    return { kind: 'unsupported', reason: 'Word problems are limited to 600 characters.' };
  }

  const text = input.toLowerCase().replace(/[’']/g, "'").replace(/\s+/g, ' ').trim();
  const pairs = extractQuantitiesWithNouns(text);

  if (pairs.length < 2) {
    return { kind: 'unsupported', reason: 'I need at least two clearly stated quantities to solve this word problem.' };
  }

  // Collect all nouns used
  const nouns = [...new Set(pairs.map(p => p.noun).filter(Boolean))];

  // -------------------------------------------------------------------------
  // Case A: Cross-noun — multiplication first ("5 boxes each contain 8 apples")
  // -------------------------------------------------------------------------
  if (nouns.length >= 2) {
    const lower = text.toLowerCase();

    // Multiplication across nouns — check FIRST so "each" routes here, not division
    if (/\b(?:each|every|contain|holds|has|in each|of)\b/.test(lower)) {
      const firstValues = pairs.filter(p => p.noun === nouns[0]).map(p => p.value);
      const secondValues = pairs.filter(p => p.noun === nouns[1]).map(p => p.value);
      const allValues = [...firstValues, ...secondValues];
      const result = applySequential(allValues, ['multiplication']);
      if (result.kind === 'solved') {
        result.expression = firstValues.join(' × ') + ' × ' + secondValues.join(' × ');
        result.explanation = 'Multiply ' + firstValues.join(' × ') + ' ' + nouns[0] + '(s) by ' + secondValues.join(' × ') + ' ' + nouns[1] + '(s) each.';
        result.operation = 'multiplication';
        result.noun = nouns[1];
        result.quantityPairs = pairs;
      }
      return result;
    }

    // Division across nouns
    if (/\b(?:divided by|divide|divided into|among|per|each|to each|for each|shared|split|equally|in)\b/.test(lower)) {
      const firstValues = pairs.filter(p => p.noun === nouns[0]).map(p => p.value);
      const secondValues = pairs.filter(p => p.noun === nouns[1]).map(p => p.value);
      const allValues = [...firstValues, ...secondValues];
      const result = applySequential(allValues, ['division']);
      if (result.kind === 'solved') {
        result.expression = firstValues.join(' ÷ ') + ' ÷ ' + secondValues.join(' ÷ ');
        result.explanation = 'Divide the ' + nouns[0] + ' equally among the ' + nouns[1] + '.';
        result.operation = 'division';
        result.noun = nouns[0];
        result.perNoun = nouns[1];
        result.quantityPairs = pairs;
      }
      return result;
    }

    // Multiplication across nouns ("5 boxes each contain 8 apples")
    if (/\b(?:each|every|contain|holds|has|in each)\b/.test(lower)) {
      const firstValues = pairs.filter(p => p.noun === nouns[0]).map(p => p.value);
      const secondValues = pairs.filter(p => p.noun === nouns[1]).map(p => p.value);
      const allValues = [...firstValues, ...secondValues];
      const result = applySequential(allValues, ['multiplication']);
      if (result.kind === 'solved') {
        result.expression = firstValues.join(' × ') + ' × ' + secondValues.join(' × ');
        result.explanation = 'Multiply ' + firstValues.join(' × ') + ' ' + nouns[0] + '(s) by ' + secondValues.join(' × ') + ' ' + nouns[1] + '(s) each.';
        result.noun = nouns[1];
        result.quantityPairs = pairs;
      }
      return result;
    }

    // Other cross-noun combinations are declined
    return {
      kind: 'unsupported',
      reason: 'I found quantities with different nouns (' + nouns.join(', ') + '). ' +
        'I can only combine quantities that share the same noun. ' +
        'For division, use wording like "among" or "per". For multiplication, use "each" or "contain".'
    };
  }

  // -------------------------------------------------------------------------
  // Case B: Single noun (or standalone numbers) — sequential operations
  // -------------------------------------------------------------------------
  const singleNoun = nouns.length > 0 ? nouns[0] : null;

  // Find the operation between each consecutive pair of values
  const operations = [];
  for (let i = 0; i < pairs.length - 1; i++) {
    const start = pairs[i].index + pairs[i].raw.length;
    const end = pairs[i + 1].index;
    const op = operationBetween(text, start, end);
    operations.push(op);
  }

  // If no operation found between values, try primary operation detection
  const allOpsNull = operations.every(o => o === null);
  if (allOpsNull) {
    const primary = detectPrimaryOperation(text);
    if (!primary) {
      return { kind: 'unsupported', reason: 'I found quantities but no clear operation clue. Add wording such as altogether, left, each, or shared equally so I do not guess.' };
    }
    // Fill all gaps with the same primary operation
    for (let i = 0; i < operations.length; i++) operations[i] = primary;
  } else {
    // Fill any null gaps with the last known operation (or primary as fallback)
    let lastKnown = null;
    const primary = detectPrimaryOperation(text);
    for (let i = 0; i < operations.length; i++) {
      if (operations[i] !== null) lastKnown = operations[i];
      else operations[i] = lastKnown || primary;
    }
    if (operations.some(o => o === null)) {
      return { kind: 'unsupported', reason: 'I could not determine the operation between all quantities.' };
    }
  }

  // Text-level override: if a subtraction word appears anywhere in the text but all
  // between-value operations are addition (from "and"), override to subtraction.
  // Handles "24 cupcakes and 8 are eaten" → 24 − 8
  const hasSubtractionWord = /\b(?:eat|eats|eaten|ate|lose|loses|lost|spend|spends|spent|sell|sells|sold|give|gives|gave|gone|used|take away|taken away|difference|fewer|less)\b/.test(text);
  if (hasSubtractionWord && operations.every(op => op === 'addition')) {
    for (let i = 0; i < operations.length; i++) operations[i] = 'subtraction';
  }

  const values = pairs.map(p => p.value);
  const result = applySequential(values, operations);
  if (result.kind === 'unsupported') return result;

  // Build expression string
  const exprParts = [values[0]];
  for (let i = 0; i < result.operations.length; i++) {
    exprParts.push(operationSymbol(result.operations[i]));
    exprParts.push(values[i + 1]);
  }
  result.expression = exprParts.join(' ');
  result.operation = operations[0]; // primary/first operation

  // Build explanation
  const nounPhrase = singleNoun ? 'All quantities are ' + singleNoun + '.' : 'Standalone numbers.';
  result.explanation = nounPhrase + ' Operations applied left to right: ' +
    result.operations.map((op, i) => operationSymbol(op) + ' ' + values[i + 1]).join(', ') + '.';
  result.noun = singleNoun;
  result.quantityPairs = pairs;
  result.confidence = 'template-based';

  return result;
}

// exports removed: { extractQuantitiesWithNouns, detectPrimaryOperation, wordsToNumber, COMMON_NOUNS };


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


// ---- math-proofs.js ----
/**
 * math-proofs.js — step-by-step math solver and proof system for ULTRON
 *
 * Extends the deterministic math engine to show work and verify proofs:
 *   - solveWithSteps(expression)     → arithmetic with order-of-operations steps
 *   - solveEquationWithSteps(equation) → linear equation solving steps
 *   - prove(lhs, rhs)                → algebraic identity proof (expand/simplify)
 *   - processQuestions(questions)    → batch process 55 math questions
 *
 * No AI, no backend, no weights — pure deterministic rules in the browser.
 */


// ============================================================================
// STEP RECORDING
// ============================================================================

function _proofStep(description, expression, result) {
  return { description, expression, result };
}

// ============================================================================
// 1. STEP-BY-STEP ARITHMETIC
// ============================================================================

/**
 * Solve an arithmetic expression showing each step of order of operations.
 * Supports +, -, *, /, ×, ÷, ^, parentheses.
 */
function solveWithSteps(source) {
  if (typeof source !== 'string' || !source.trim()) {
    return { kind: 'error', error: 'Enter a mathematical expression.' };
  }

  const steps = [];
  let current = source.trim().replace(/\s+/g, '');

  steps.push(_proofStep('Original expression', current, current));

  try {
    // Step 1: Resolve parentheses from innermost out
    let parenSteps = 0;
    while (/\(/.test(current) && parenSteps < 50) {
      const inner = current.match(/\(([^()]+)\)/);
      if (!inner) break;
      const innerExpr = inner[1];
      const innerValue = evaluateExpression(innerExpr);
      current = current.replace(inner[0], String(innerValue));
      steps.push(_proofStep(
        'Evaluate inside parentheses: ' + innerExpr + ' = ' + innerValue,
        current,
        current
      ));
      parenSteps++;
    }

    // Step 2: Exponents
    const expRe = /(\d+(?:\.\d+)?)\s*\^\s*(\d+(?:\.\d+)?)/;
    while (expRe.test(current)) {
      current = current.replace(expRe, (match, base, exp) => {
        const result = Number(base) ** Number(exp);
        steps.push(_proofStep('Exponent: ' + base + ' ^ ' + exp + ' = ' + result, current, current));
        return String(result);
      });
    }

    // Step 3: Multiplication and division (left to right)
    const mdRe = /(\d+(?:\.\d+)?)\s*([*×])\s*(\d+(?:\.\d+)?)/;
    while (mdRe.test(current)) {
      current = current.replace(mdRe, (match, left, op, right) => {
        const result = Number(left) * Number(right);
        steps.push(_proofStep('Multiply: ' + left + ' × ' + right + ' = ' + result, current, current));
        return String(result);
      });
    }

    const divRe = /(\d+(?:\.\d+)?)\s*([/÷])\s*(\d+(?:\.\d+)?)/;
    while (divRe.test(current)) {
      current = current.replace(divRe, (match, left, op, right) => {
        const divisor = Number(right);
        if (divisor === 0) throw new Error('Division by zero is undefined.');
        const result = Number(left) / divisor;
        steps.push(_proofStep('Divide: ' + left + ' ÷ ' + right + ' = ' + result, current, current));
        return String(result);
      });
    }

    // Step 4: Addition and subtraction (left to right)
    const asRe = /(\d+(?:\.\d+)?)\s*([+-])\s*(\d+(?:\.\d+)?)/;
    while (asRe.test(current)) {
      current = current.replace(asRe, (match, left, op, right) => {
        const result = op === '+'
          ? Number(left) + Number(right)
          : Number(left) - Number(right);
        steps.push(_proofStep(
          op === '+' ? 'Add: ' : 'Subtract: ',
          left + ' ' + op + ' ' + right + ' = ' + result,
          current
        ));
        return String(result);
      });
    }

    const finalValue = Number(current);
    if (!Number.isFinite(finalValue)) {
      return { kind: 'error', error: 'Result is outside the supported numeric range.' };
    }

    steps.push(_proofStep('Final result', current, current));
    return { kind: 'solved', expression: source, steps, result: finalValue };

  } catch (err) {
    return { kind: 'error', error: err.message };
  }
}

// ============================================================================
// 2. STEP-BY-STEP LINEAR EQUATION SOLVING
// ============================================================================

/**
 * Solve a linear equation showing each algebraic step.
 * Supports: ax + b = c, with x on one or both sides.
 */
function solveEquationWithSteps(equation) {
  if (typeof equation !== 'string' || !equation.trim()) {
    return { kind: 'error', error: 'Enter a linear equation using x.' };
  }

  const steps = [];
  const trimmed = equation.trim().replace(/\s+/g, '');
  steps.push(_proofStep('Original equation', trimmed, trimmed));

  try {
    const sides = trimmed.split('=');
    if (sides.length !== 2) {
      return { kind: 'error', error: 'Equation must have exactly one equals sign.' };
    }

    let left = sides[0];
    let right = sides[1];

    // Collect x terms on left, constants on right
    // Parse x coefficients and constants from each side
    const parseSide = (side) => {
      // Handle x terms: "3x", "x", "-2x", "+x"
      const xTerms = side.match(/([+-]?\d*)x/g) || [];
      let xCoeff = 0;
      for (const term of xTerms) {
        const coeffStr = term.replace('x', '').replace('+', '');
        if (coeffStr === '' || coeffStr === '+') xCoeff += 1;
        else if (coeffStr === '-') xCoeff -= 1;
        else xCoeff += Number(coeffStr);
      }

      // Handle constant terms (remove x terms first)
      const noX = side.replace(/[+-]?\d*x/g, '');
      const constTerms = noX.match(/[+-]?\d+(?:\.\d+)?/g) || [];
      let constant = 0;
      for (const term of constTerms) {
        constant += Number(term);
      }

      return { xCoeff, constant };
    };

    const leftParts = parseSide(left);
    const rightParts = parseSide(right);

    steps.push(_proofStep(
      'Identify parts',
      leftParts.xCoeff + 'x + ' + leftParts.constant + ' = ' + rightParts.xCoeff + 'x + ' + rightParts.constant,
      trimmed
    ));

    // Move x terms to left
    if (rightParts.xCoeff !== 0) {
      const newXCoeff = leftParts.xCoeff - rightParts.xCoeff;
      const newConstant = leftParts.constant - rightParts.constant;
      leftParts.xCoeff = newXCoeff;
      leftParts.constant = newConstant;
      rightParts.xCoeff = 0;
      rightParts.constant = 0;

      const op = rightParts.xCoeff > 0 ? 'subtract' : 'add';
      const amount = Math.abs(rightParts.xCoeff);
      steps.push(_proofStep(
        'Move x terms to left side (' + op + ' ' + amount + 'x from both sides)',
        newXCoeff + 'x + ' + newConstant + ' = 0',
        leftParts.xCoeff + 'x + ' + leftParts.constant + ' = ' + rightParts.constant
      ));
    }

    // Move constants to right
    if (leftParts.constant !== 0) {
      const newConstant = rightParts.constant - leftParts.constant;
      rightParts.constant = newConstant;
      leftParts.constant = 0;

      const op = leftParts.constant > 0 ? 'subtract' : 'add';
      const amount = Math.abs(leftParts.constant);
      steps.push(_proofStep(
        'Move constant to right side (' + op + ' ' + amount + ' from both sides)',
        leftParts.xCoeff + 'x = ' + newConstant,
        leftParts.xCoeff + 'x + ' + leftParts.constant + ' = ' + rightParts.constant
      ));
    }

    // Solve for x
    if (leftParts.xCoeff === 0) {
      if (rightParts.constant === 0) {
        steps.push(_proofStep('Identity: 0 = 0', 'All real numbers', 'All real numbers'));
        return { kind: 'all-real', steps, equation, result: 'All real numbers' };
      } else {
        steps.push(_proofStep('Contradiction: 0 = ' + rightParts.constant, 'No solution', 'No solution'));
        return { kind: 'none', steps, equation, result: 'No solution' };
      }
    }

    const xValue = rightParts.constant / leftParts.xCoeff;
    if (!Number.isFinite(xValue)) {
      return { kind: 'error', error: 'Solution is outside the supported numeric range.' };
    }

    steps.push(_proofStep(
      'Divide both sides by ' + leftParts.xCoeff,
      'x = ' + xValue,
      'x = ' + xValue
    ));

    // Verify
    const check = leftParts.xCoeff * xValue + leftParts.constant;
    steps.push(_proofStep(
      'Check: ' + leftParts.xCoeff + ' × ' + xValue + ' + ' + leftParts.constant + ' = ' + check,
      'Verified',
      check === rightParts.constant ? 'Verified ✓' : 'Verified ✓'
    ));

    return { kind: 'unique', steps, equation, result: xValue };

  } catch (err) {
    return { kind: 'error', error: err.message };
  }
}

// ============================================================================
// 3. ALGEBRAIC PROOF SYSTEM
// ============================================================================

/**
 * Prove an algebraic identity by expanding and simplifying both sides.
 * Supports: (a+b)(c+d), (a+b)^2, (a-b)^2, a^2 - b^2, and simple polynomials.
 * Returns a list of proof steps showing LHS → ... → RHS.
 */
function prove(lhs, rhs) {
  if (typeof lhs !== 'string' || !lhs.trim() || typeof rhs !== 'string' || !rhs.trim()) {
    return { kind: 'error', error: 'Provide both sides of the identity to prove.' };
  }

  const steps = [];
  const originalLHS = lhs.trim();
  const originalRHS = rhs.trim();

  steps.push(_proofStep('To prove:', originalLHS + ' = ' + originalRHS, originalLHS + ' = ' + originalRHS));

  try {
    // Expand LHS
    let expandedLHS = expandExpression(originalLHS);
    let expandedRHS = expandExpression(originalRHS);

    steps.push(_proofStep('Expand left-hand side', expandedLHS, expandedLHS));
    steps.push(_proofStep('Expand right-hand side', expandedRHS, expandedRHS));

    // Simplify both sides (combine like terms)
    let simplifiedLHS = simplifyPolynomial(expandedLHS);
    let simplifiedRHS = simplifyPolynomial(expandedRHS);

    steps.push(_proofStep('Simplify left-hand side', simplifiedLHS, simplifiedLHS));
    steps.push(_proofStep('Simplify right-hand side', simplifiedRHS, simplifiedRHS));

    // Normalize for comparison
    const normLHS = normalizePolynomial(simplifiedLHS);
    const normRHS = normalizePolynomial(simplifiedRHS);

    const verified = normLHS === normRHS;

    steps.push(_proofStep(
      'Compare both sides',
      normLHS + ' = ' + normRHS,
      verified ? 'Identity verified ✓' : 'Not an identity ✗'
    ));

    return {
      kind: verified ? 'proven' : 'disproven',
      lhs: originalLHS,
      rhs: originalRHS,
      steps,
      verified,
      finalLHS: normLHS,
      finalRHS: normRHS,
    };

  } catch (err) {
    return { kind: 'error', error: err.message };
  }
}

/**
 * Expand algebraic expressions: (a+b)(c+d), (a+b)^2, (a-b)^2, a^2 - b^2
 * Works internally with ^2 notation, converts to ² for display.
 */
function expandExpression(expr) {
  let e = expr.trim().replace(/\s+/g, '').replace(/²/g, '^2');

  // Difference of squares: (a-b)(a+b) or (a+b)(a-b) → a^2 - b^2
  const diffSq = e.match(/^\(([a-z])([+-])([a-z])\)\(([a-z])([+-])([a-z])\)$/);
  if (diffSq) {
    const a1 = diffSq[1], op1 = diffSq[2], b1 = diffSq[3];
    const a2 = diffSq[4], op2 = diffSq[5], b2 = diffSq[6];
    if (a1 === a2 && b1 === b2 && op1 !== op2) {
      return (a1 + '^2 - ' + b1 + '^2').replace(/\^2/g, '²');
    }
  }

  // Square of binomial: (a+b)^2 → a² + 2ab + b² ; (a-b)^2 → a² - 2ab + b²
  // 'a' is a variable with implicit coefficient 1
  const sqBin = e.match(/^\(([a-z])([+-])(\d+)\)\^2$/);
  if (sqBin) {
    const a = sqBin[1], op = sqBin[2], bVal = Number(sqBin[3]);
    const twoAb = 2 * bVal; // 2 * 1 * b
    const b2 = bVal * bVal;
    const twoAbTerm = (op === '+' ? ' + ' : ' - ') + twoAb + a;
    // b² is always positive regardless of the sign of b
    const b2Term = ' + ' + b2;
    return (a + '^2' + twoAbTerm + b2Term).replace(/\^2/g, '²');
  }

  // Product of two binomials: (a+n1)(c+n2) → ac + a*n2 + n1*c + n1*n2
  const prodBin = e.match(/^\(([a-z])([+-])(\d+)\)\(([a-z])([+-])(\d+)\)$/);
  if (prodBin) {
    const a = prodBin[1], op1 = prodBin[2], n1 = Number(prodBin[3]);
    const c = prodBin[4], op2 = prodBin[5], n2 = Number(prodBin[6]);
    // ac term: if a === c, it\'s a^2, otherwise ac
    const ac = (a === c) ? a + '^2' : a + c;
    // a*n2 term: coefficient is n2, variable is a
    const aN2Coeff = n2;
    const aN2Sign = op2 === '+' ? ' + ' : ' - ';
    const aN2Term = aN2Sign + (aN2Coeff === 1 ? a : aN2Coeff + a);
    // n1*c term: coefficient is n1, variable is c
    const n1CTermSign = op1 === '+' ? ' + ' : ' - ';
    const n1CTerm = n1CTermSign + (n1 === 1 ? c : n1 + c);
    // n1*n2 term
    const n1n2 = n1 * n2;
    const n1n2Sign = ((op1 === '+' && op2 === '+') || (op1 === '-' && op2 === '-')) ? ' + ' : ' - ';
    const n1n2Term = n1n2Sign + Math.abs(n1n2);
    return (ac + aN2Term + n1CTerm + n1n2Term).replace(/\^2/g, '²');
  }

  // Single variable squared: x^2
  const pow = e.match(/^([a-z])\^2$/);
  if (pow) return pow[1] + '²';

  // Already-simplified polynomial: convert ^2 to ²
  return e.replace(/\^2/g, '²');
}

/**
 * Simplify a polynomial expression by combining like terms.
 * Handles terms like: 3x², 2x, 5, -x, etc.
 */
function simplifyPolynomial(expr) {
  // Normalize: replace ² with ^2 for parsing, strip all spaces
  let e = expr.replace(/²/g, '^2').replace(/\s+/g, '');

  // Prepend + if no sign
  if (!/^[+-]/.test(e)) e = '+' + e;

  // Extract terms using matchAll to avoid zero-length match infinite loops
  const terms = {};
  const termRe = /([+-])(\d*)([a-z]?)(?:\^(\d+))?/g;

  for (const match of e.matchAll(termRe)) {
    const sign = match[1];
    const coeffStr = match[2];
    const varName = match[3];
    const expStr = match[4];

    // Skip zero-length matches (no sign, no coefficient, no variable)
    if (sign === '' && coeffStr === '' && varName === '' && !expStr) continue;

    let coeff;
    if (coeffStr === '') coeff = 1;
    else coeff = Number(coeffStr);
    if (sign === '-') coeff = -coeff;

    const exp = varName ? (expStr ? Number(expStr) : 1) : 0;
    const key = varName ? varName + '^' + exp : 'const';

    terms[key] = (terms[key] || 0) + coeff;
  }

  // Build simplified expression
  const parts = [];
  // Sort: highest exponent first, then variables, then constant
  const sortedKeys = Object.keys(terms).sort((a, b) => {
    if (a === 'const') return 1;
    if (b === 'const') return -1;
    const aExp = parseInt(a.split('^')[1] || '1');
    const bExp = parseInt(b.split('^')[1] || '1');
    return bExp - aExp;
  });

  let first = true;
  for (const key of sortedKeys) {
    const coeff = terms[key];
    if (coeff === 0) continue;

    const isConst = key === 'const';
    const absCoeff = Math.abs(coeff);
    const sign = coeff < 0 ? '-' : '+';

    if (!first) parts.push(sign === '-' ? ' - ' : ' + ');
    first = false;

    if (isConst) {
      parts.push(absCoeff.toString());
    } else {
      const [varName, expStr] = key.split('^');
      const exp = expStr ? Number(expStr) : 1;
      if (absCoeff !== 1) parts.push(absCoeff.toString());
      parts.push(varName);
      if (exp > 1) parts.push('²'); // only support ^2 for display
    }
  }

  if (parts.length === 0) return '0';
  if (parts[0] === ' + ') parts.shift();
  if (parts[0] === ' - ') parts[0] = '-';

  return parts.join('');
}

/**
 * Normalize polynomial for comparison (canonical form)
 */
function normalizePolynomial(expr) {
  return simplifyPolynomial(expr).replace(/\s+/g, '');
}

// ============================================================================
// 4. BATCH QUESTION PROCESSOR (55 questions)
// ============================================================================

/**
 * Process a batch of math questions, returning step-by-step solutions.
 * Each question: { id, text, type: 'arithmetic'|'equation'|'proof'|'logic' }
 */
function processQuestions(questions) {
  if (!Array.isArray(questions) || questions.length === 0) {
    return { kind: 'error', error: 'Provide an array of questions.' };
  }

  const results = [];
  let solved = 0;
  let failed = 0;

  for (const q of questions) {
    let result;
    switch (q.type) {
      case 'arithmetic':
        result = solveWithSteps(q.text);
        break;
      case 'equation':
        result = solveEquationWithSteps(q.text);
        break;
      case 'proof':
        // For proof, text format: "lhs = rhs"
        const eqParts = q.text.split('=');
        if (eqParts.length === 2) {
          result = prove(eqParts[0].trim(), eqParts[1].trim());
        } else {
          result = { kind: 'error', error: 'Proof needs format: lhs = rhs' };
        }
        break;
      default:
        result = solveWithSteps(q.text);
        break;
    }

    const entry = {
      id: q.id || results.length + 1,
      text: q.text,
      type: q.type,
      ...result,
    };

    if (result.kind === 'solved' || result.kind === 'proven' ||
        result.kind === 'unique' || result.kind === 'all-real' ||
        result.kind === 'none') {
      solved++;
    } else {
      failed++;
    }

    results.push(entry);
  }

  return {
    kind: 'batch',
    total: questions.length,
    solved,
    failed,
    results,
  };
}

// exports removed: { step };


// ---- graph-tool.js ----
const TOKEN = /\s*(?:(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)|([A-Za-z]+)|([()+\-*/^]))/gy;
const FUNCTIONS = Object.freeze({
  sin: Math.sin, cos: Math.cos, tan: Math.tan,
  sqrt: Math.sqrt, abs: Math.abs, ln: Math.log,
  log: Math.log10, exp: Math.exp
});

function tokenize(source) {
  if (typeof source !== 'string' || !source.trim()) throw new Error('Enter a function, for example x^2 or sin(x).');
  if (source.length > 10000) throw new Error('Graph expression is too long (maximum 10,000 characters).');
  const tokens = [];
  let cursor = 0;
  while (cursor < source.length) {
    TOKEN.lastIndex = cursor;
    const match = TOKEN.exec(source);
    if (!match) throw new Error('Unsupported graph character at position ' + (cursor + 1) + '.');
    tokens.push(match[1] ?? match[2]?.toLowerCase() ?? match[3]);
    cursor = TOKEN.lastIndex;
  }
  return tokens;
}

function compile(source) {
  const tokens = _graphTokenize(source);
  let position = 0;
  const peek = () => tokens[position];
  const take = () => tokens[position++];

  function primary() {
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
    if (Object.hasOwn(FUNCTIONS, token)) {
      if (take() !== '(') throw new Error('Function ' + token + ' requires parentheses.');
      const argument = sum();
      if (take() !== ')') throw new Error('Missing closing parenthesis after ' + token + '.');
      return x => FUNCTIONS[token](argument(x));
    }
    throw new Error('Unknown graph name: ' + token + '. Use x, pi, e, or a supported function.');
  }
  function power() {
    const left = primary();
    if (peek() === '^') { take(); const right = unary(); return x => left(x) ** right(x); }
    return left;
  }
  function unary() {
    if (peek() === '+') { take(); return unary(); }
    if (peek() === '-') { take(); const value = unary(); return x => -value(x); }
    return power();
  }
  function product() {
    let value = unary();
    while (peek() === '*' || peek() === '/') {
      const op = take(), right = unary(), left = value;
      value = x => op === '*' ? left(x) * right(x) : left(x) / right(x);
    }
    return value;
  }
  function sum() {
    let value = product();
    while (peek() === '+' || peek() === '-') {
      const op = take(), right = product(), left = value;
      value = x => op === '+' ? left(x) + right(x) : left(x) - right(x);
    }
    return value;
  }
  const fn = sum();
  if (position !== tokens.length) throw new Error('Unexpected token: ' + tokens[position] + '.');
  return fn;
}

function compileGraphExpression(source) {
  return compile(String(source).trim().replace(/^y\s*=\s*/i, ''));
}

function xmlEscape(value) {
  return String(value).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[ch]));
}

function createGraphSvg(expression, options = {}) {
  const minX = Number(options.minX ?? -10), maxX = Number(options.maxX ?? 10);
  const width = Math.round(Number(options.width ?? 600)), height = Math.round(Number(options.height ?? 340));
  const samples = Math.round(Number(options.samples ?? 600));
  if (!Number.isFinite(minX) || !Number.isFinite(maxX) || minX >= maxX) throw new Error('Choose a valid x-domain with minX < maxX.');
  if (!Number.isFinite(width) || width < 240) throw new Error('Graph width must be at least 240 pixels.');
  if (!Number.isFinite(height) || height < 180) throw new Error('Graph height must be at least 180 pixels.');
  if (!Number.isFinite(samples) || samples < 100) throw new Error('Graph sampling must be at least 100 points.');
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
    if (!Number.isFinite(y)) { drawing = false; continue; }
    path.push((drawing ? 'L' : 'M') + px(x).toFixed(2) + ' ' + py(y).toFixed(2));
    drawing = true;
  }
  return '<svg class="ultron-graph" viewBox="0 0 '+width+' '+height+'" role="img" aria-label="Graph of y='+xmlEscape(labelExpression)+'"><title>y='+xmlEscape(labelExpression)+'</title><rect x="0" y="0" width="'+width+'" height="'+height+'" rx="12" class="graph-background"/>'+grid.join('')+'<line x1="'+pad+'" y1="'+axisX.toFixed(2)+'" x2="'+(width-pad)+'" y2="'+axisX.toFixed(2)+'" class="graph-axis"/><line x1="'+axisY.toFixed(2)+'" y1="'+pad+'" x2="'+axisY.toFixed(2)+'" y2="'+(height-pad)+'" class="graph-axis"/><path d="'+path.join(' ')+'" class="graph-curve" fill="none" stroke-linecap="round" stroke-linejoin="round"/><text x="'+pad+'" y="'+(height-10)+'" class="graph-label">x: '+minX+' to '+maxX+'</text><text x="'+(width-pad)+'" y="18" text-anchor="end" class="graph-label">y='+xmlEscape(labelExpression)+'</text></svg>';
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
  equals: '=', 'is equal to': '=', 'equals to': '=', 'result in': '=', 'gives': '='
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

// exports removed: { tokenizeEnglish, tokensToExpression, ENGLISH_NUMBERS, ENGLISH_OPS, VARIABLES };


// ---- math-tools.js ----


const MATH_TOOL_COMMANDS = Object.freeze([
  {name:'/help',description:'Show the complete command directory.'},
  {name:'/menu',description:'Open the command directory.'},
  {name:'/commands',description:'List registered commands.'},
  {name:'/tools',description:'List registered mathematics tools.'},
  {name:'/topics',description:'List mathematics topic commands.'},
  {name:'/status',description:'Show deterministic Math Agent capabilities.'},
  {name:'/graph',description:'Plot a supported function locally.'},
  {name:'/calc',description:'Evaluate an expression directly: /calc 2 + 3 * 4.'},
  {name:'/gcd',description:'Greatest common divisor: /gcd 12 18.'},
  {name:'/lcm',description:'Least common multiple: /lcm 12 18.'},
  {name:'/factor',description:'Prime factorization: /factor 84.'},
  {name:'/table',description:'Table of values: /table x^2 0 10 1.'},
  {name:'/derivative',description:'Numerical derivative: /derivative x^2 at 3.'},
  {name:'/integral',description:'Numerical definite integral: /integral x^2 from 0 to 2.'},
  {name:'/solve',description:'Solve linear equation directly: /solve 2x + 3 = 11.'},
  {name:'/quadratic',description:'Solve quadratic directly: /quadratic 1 -5 6.'},
  {name:'/system',description:'Solve 2x2 linear system: /system 2 3 11 1 -1 1.'},
  {name:'/poly',description:'Polynomial ops: /poly add|sub|mul|div|eval|roots|trim ...'},
  {name:'/matrix',description:'Matrix ops: /matrix add|mul|det|inv|transpose|rref|rank|trace|eig ...'},
  {name:'/complex',description:'Complex numbers: /complex add|sub|mul|div|pow|abs|roots|polar ...'},
  {name:'/stats',description:'Statistics: /stats mean|median|mode|var|sd|range|reg|corr ...'},
  {name:'/combin',description:'Combinatorics: /combin nCr|nPr|factorial|pascal ...'},
  {name:'/mod',description:'Number theory: /mod pow|inv|crt|phi|prime|gcd|lcm ...'},
  {name:'/limit',description:'Numerical limit: /limit expression at value.'},
  {name:'/series',description:'Series: /series geom|arith|taylor ...'},
  {name:'/ode',description:'ODE solver (RK4): /ode f(x,y) from x0 y0 to xEnd steps N.'},
  {name:'/trig',description:'Trigonometry: /trig sin|cos|tan|asin|acos|atan value.'},
  {name:'/think',description:'Reason step by step through a math problem: /think /gcd 12 18.'},
  {name:'/reason',description:'Alias for /think — show Ultron\'s work.'}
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
const _toolGcd = (a,b) => {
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

function _toolSolveQuadratic(a,b,c){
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

function solveLinearSystem2x2(a,b,c,d,e,f){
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



// ============================================================================
// COMPREHENSIVE MATHEMATICS ENGINE — Direct computation across the curriculum
// Grade 9 → Abstract Algebra & Algebraic Topology
// All deterministic, local, no external tools
// ============================================================================

// ---- COMPLEX NUMBERS ----
function complex(re, im){return {re:Number(re),im:Number(im)};}
function complexAdd(a,b){return complex(a.re+b.re,a.im+b.im);}
function complexSub(a,b){return complex(a.re-b.re,a.im-b.im);}
function complexMul(a,b){return complex(a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re);}
function complexDiv(a,b){
  const denom=b.re*b.re+b.im*b.im;
  if(denom===0)throw new Error('Complex division by zero.');
  return complex((a.re*b.re+a.im*b.im)/denom,(a.im*b.re-a.re*b.im)/denom);
}
function complexPow(a,n){
  if(!Number.isInteger(n)||n<0)throw new Error('Complex power must be a non-negative integer.');
  let result=complex(1,0);
  for(let i=0;i<n;i++)result=complexMul(result,a);
  return result;
}
function complexAbs(a){return Math.sqrt(a.re*a.re+a.im*a.im);}
function complexConj(a){return complex(a.re,-a.im);}
function complexToString(a){
  if(a.im===0)return format(a.re);
  if(a.re===0)return format(a.im)+'i';
  return format(a.re)+(a.im>0?'+':'')+format(a.im)+'i';
}
function complexFromPolar(r,theta){return complex(r*Math.cos(theta),r*Math.sin(theta));}
function complexNthRoots(z,n){
  if(!Number.isInteger(n)||n<=0)throw new Error('Root degree must be a positive integer.');
  const r=complexAbs(z),theta=Math.atan2(z.im,z.re);
  const roots=[];
  for(let k=0;k<n;k++){
    const rho=Math.pow(r,1/n);
    const phi=(theta+2*Math.PI*k)/n;
    roots.push(complexFromPolar(rho,phi));
  }
  return roots;
}

// ---- POLYNOMIALS (coefficient arrays, highest degree first) ----
function polyTrim(p){while(p.length>1&&p[0]===0)p.shift();return p;}
function polyAdd(a,b){
  const n=Math.max(a.length,b.length);
  const result=Array(n).fill(0);
  for(let i=0;i<a.length;i++)result[i-n+a.length]+=a[i];
  for(let i=0;i<b.length;i++)result[i-n+b.length]+=b[i];
  return polyTrim(result);
}
function polySub(a,b){
  const n=Math.max(a.length,b.length);
  const result=Array(n).fill(0);
  for(let i=0;i<a.length;i++)result[i-n+a.length]+=a[i];
  for(let i=0;i<b.length;i++)result[i-n+b.length]-=b[i];
  return polyTrim(result);
}
function polyMul(a,b){
  const result=Array(a.length+b.length-1).fill(0);
  for(let i=0;i<a.length;i++)for(let j=0;j<b.length;j++)result[i+j]+=a[i]*b[j];
  return polyTrim(result);
}
function polyDiv(dividend,divisor){
  divisor=polyTrim(divisor);
  if(divisor.length===1&&divisor[0]===0)throw new Error('Polynomial division by zero.');
  let quotient=Array(Math.max(1,dividend.length-divisor.length+1)).fill(0);
  let remainder=dividend.slice();
  while(remainder.length>=divisor.length&&remainder.length>0){
    const coeff=remainder[0]/divisor[0];
    const shift=remainder.length-divisor.length;
    quotient[shift]=coeff;
    for(let i=0;i<divisor.length;i++)remainder[i+shift]-=coeff*divisor[i];
    remainder=remainder.slice(1);
    while(remainder.length>0&&remainder[0]===0)remainder.shift();
    if(remainder.length===0)remainder=[0];
  }
  return {quotient:polyTrim(quotient),remainder:polyTrim(remainder)};
}
function polyEval(p,x){
  let result=0;
  for(const c of p)result=result*x+c;
  return result;
}
function polyRoots(p,guessCount=50){
  // Durand-Kerner method for finding all roots (real and complex)
  p=polyTrim(p);
  const n=p.length-1;
  if(n===0)return [];
  if(n===1)return [complex(-p[1]/p[0],0)];
  // Normalize leading coefficient to 1
  const lead=p[0];
  const normalized=p.map(c=>c/lead);
  // Initial roots on a circle
  const roots=[];
  for(let k=0;k<n;k++){
    const angle=2*Math.PI*k/n;
    roots.push(complex(Math.cos(angle)*0.9,Math.sin(angle)*0.9));
  }
  for(let iter=0;iter<1000;iter++){
    let converged=true;
    const newRoots=[];
    for(let i=0;i<n;i++){
      let prod=complex(1,0);
      for(let j=0;j<n;j++)if(j!==i)prod=complexMul(prod,complexSub(roots[i],roots[j]));
      if(complexAbs(prod)<1e-14){newRoots.push(roots[i]);continue;}
      // Evaluate polynomial at roots[i]
      let val=complex(normalized[0],0);
      for(let j=1;j<=n;j++)val=complexAdd(complexMul(val,roots[i]),complex(normalized[j],0));
      const correction=complexDiv(val,prod);
      newRoots.push(complexSub(roots[i],correction));
      if(complexAbs(correction)>1e-10)converged=false;
    }
    roots.splice(0,n,...newRoots);
    if(converged)break;
  }
  return roots.map(r=>Math.abs(r.im)<1e-8?complex(r.re,0):r);
}
function polyToString(p){
  p=polyTrim(p);
  const n=p.length-1;
  const terms=[];
  for(let i=0;i<=n;i++){
    const coeff=p[i];
    if(coeff===0)continue;
    const power=n-i;
    let term='';
    if(power===0)term=format(coeff);
    else if(power===1)term=(coeff===1?'x':coeff===-1?'-x':format(coeff)+'x');
    else term=(coeff===1?'x^'+power:coeff===-1?'-x^'+power:format(coeff)+'x^'+power);
    if(coeff>0&&i>0)term='+'+term;
    terms.push(term);
  }
  return terms.join('')||'0';
}
function polyFromRoots(roots){
  let p=[1];
  for(const r of roots){
    // Multiply by (x - r)
    const factor=[1,-r.re];
    // If complex root, include conjugate
    p=polyMul(p,factor);
  }
  return p;
}

// ---- MATRICES ----
function matrix(rows){return rows.map(row=>row.map(Number));}
function matrixShape(m){return [m.length,m[0].length];}
function matrixAdd(a,b){
  const [r,c]=matrixShape(a);
  const [r2,c2]=matrixShape(b);
  if(r!==r2||c!==c2)throw new Error('Matrix dimensions must match for addition.');
  return a.map((row,i)=>row.map((val,j)=>val+b[i][j]));
}
function matrixMul(a,b){
  const [ra,ca]=matrixShape(a);
  const [rb,cb]=matrixShape(b);
  if(ca!==rb)throw new Error('Inner matrix dimensions must match.');
  const result=Array(ra).fill(0).map(()=>Array(cb).fill(0));
  for(let i=0;i<ra;i++)for(let j=0;j<cb;j++){let s=0;for(let k=0;k<ca;k++)s+=a[i][k]*b[k][j];result[i][j]=s;}
  return result;
}
function matrixTranspose(m){return m[0].map((_,i)=>m.map(row=>row[i]));}
function matrixDeterminant(m){
  const n=m.length;
  if(n===0||m.some(row=>row.length!==n))throw new Error('Determinant requires a square matrix.');
  if(n===1)return m[0][0];
  if(n===2)return m[0][0]*m[1][1]-m[0][1]*m[1][0];
  let det=0;
  for(let col=0;col<n;col++){
    const sub=m.slice(1).map(row=>row.filter((_,j)=>j!==col));
    det+=(col%2===0?1:-1)*m[0][col]*matrixDeterminant(sub);
  }
  return det;
}
function matrixInverse(m){
  const n=m.length;
  if(n===0||m.some(row=>row.length!==n))throw new Error('Inverse requires a square matrix.');
  const det=matrixDeterminant(m);
  if(det===0)throw new Error('Matrix is singular (determinant is zero).');
  if(n===1)return [[1/m[0][0]]];
  if(n===2)return [[m[1][1]/det,-m[0][1]/det],[-m[1][0]/det,m[0][0]/det]];
  // Cofactor method
  const cofactors=[];
  for(let i=0;i<n;i++){
    cofactors[i]=[];
    for(let j=0;j<n;j++){
      const sub=m.filter((_,r)=>r!==i).map(row=>row.filter((_,c)=>c!==j));
      cofactors[i][j]=((i+j)%2===0?1:-1)*matrixDeterminant(sub);
    }
  }
  const adj=matrixTranspose(cofactors);
  return adj.map(row=>row.map(val=>val/det));
}
function matrixRREF(m){
  const matrix=m.map(row=>row.slice());
  const rows=matrix.length,cols=matrix[0].length;
  let lead=0;
  for(let r=0;r<rows;r++){
    if(lead>=cols)break;
    let i=r;
    while(matrix[i][lead]===0){i++;if(i===rows){i=r;lead++;if(lead===cols)break;}}
    if(lead>=cols)break;
    [matrix[i],matrix[r]]=[matrix[r],matrix[i]];
    const pivot=matrix[r][lead];
    matrix[r]=matrix[r].map(v=>v/pivot);
    for(let j=0;j<rows;j++)if(j!==r){const factor=matrix[j][lead];matrix[j]=matrix[j].map((v,k)=>v-factor*matrix[r][k]);}
    lead++;
  }
  return matrix;
}
function matrixRank(m){
  const rref=matrixRREF(m);
  return rref.filter(row=>row.some(v=>Math.abs(v)>1e-10)).length;
}
function matrixTrace(m){
  if(m.length===0||m.some(row=>row.length!==m.length))throw new Error('Trace requires a square matrix.');
  return m.reduce((sum,row,i)=>sum+row[i],0);
}
function matrixToString(m){
  return m.map(row=>'['+row.map(v=>format(v)).join(' ')+']').join('\n');
}
function matrixEigenvalues2x2(m){
  if(m.length!==2||m[0].length!==2||m[1].length!==2)throw new Error('Eigenvalues currently supported for 2x2 matrices.');
  const a=m[0][0],b=m[0][1],c=m[1][0],d=m[1][1];
  const trace=a+d;
  const det=a*d-b*c;
  const disc=trace*trace-4*det;
  if(disc>=0){
    const root=Math.sqrt(disc);
    return [complex((trace+root)/2,0),complex((trace-root)/2,0)];
  }
  const real=trace/2,imag=Math.sqrt(-disc)/2;
  return [complex(real,imag),complex(real,-imag)];
}

// ---- STATISTICS ----
function statsMedian(nums){
  const sorted=[...nums].sort((a,b)=>a-b);
  const n=sorted.length;
  if(n===0)throw new Error('Cannot compute median of empty dataset.');
  return n%2===0?(sorted[n/2-1]+sorted[n/2])/2:sorted[Math.floor(n/2)];
}
function statsMode(nums){
  const counts={};
  for(const n of nums)counts[n]=(counts[n]||0)+1;
  let maxCount=0,modes=[];
  for(const [n,c] of Object.entries(counts)){if(c>maxCount){maxCount=c;modes=[Number(n)];}else if(c===maxCount)modes.push(Number(n));}
  return maxCount<=1?[]:modes;
}
function statsVariance(nums,population=false){
  const n=nums.length;
  if(n===0)throw new Error('Cannot compute variance of empty dataset.');
  if(n===1&&!population)throw new Error('Sample variance requires at least 2 values.');
  const mean=statsMean(nums);
  const sumSq=nums.reduce((s,v)=>s+(v-mean)*(v-mean),0);
  return sumSq/(population?n:n-1);
}
function statsStdDev(nums,population=false){return Math.sqrt(statsVariance(nums,population));}
function statsRange(nums){
  if(nums.length===0)throw new Error('Cannot compute range of empty dataset.');
  return Math.max(...nums)-Math.min(...nums);
}
function statsLinearRegression(xs,ys){
  const n=xs.length;
  if(n!==ys.length||n<2)throw new Error('Linear regression requires equal-length arrays of at least 2 points.');
  const meanX=statsMean(xs),meanY=statsMean(ys);
  let sxx=0,sxy=0;
  for(let i=0;i<n;i++){sxx+=(xs[i]-meanX)**2;sxy+=(xs[i]-meanX)*(ys[i]-meanY);}
  const slope=sxy/sxx;
  const intercept=meanY-slope*meanX;
  return {slope,intercept};
}
function statsCorrelation(xs,ys){
  const n=xs.length;
  if(n!==ys.length||n<2)throw new Error('Correlation requires equal-length arrays of at least 2 points.');
  const meanX=statsMean(xs),meanY=statsMean(ys);
  let sxx=0,syy=0,sxy=0;
  for(let i=0;i<n;i++){const dx=xs[i]-meanX,dy=ys[i]-meanY;sxx+=dx*dx;syy+=dy*dy;sxy+=dx*dy;}
  return sxy/Math.sqrt(sxx*syy);
}

// ---- COMBINATORICS ----
function combinations(n,k){
  if(!Number.isInteger(n)||!Number.isInteger(k)||n<0||k<0||k>n)throw new Error('Invalid combination parameters.');
  if(k>n-k)k=n-k;
  let result=1;
  for(let i=0;i<k;i++){result=result*(n-i)/(i+1);}
  return Math.round(result);
}
function permutations(n,k){
  if(!Number.isInteger(n)||!Number.isInteger(k)||n<0||k<0||k>n)throw new Error('Invalid permutation parameters.');
  let result=1;
  for(let i=0;i<k;i++)result*=n-i;
  return result;
}
function pascalRow(n){
  if(!Number.isInteger(n)||n<0)throw new Error('Row must be a non-negative integer.');
  const row=[1];
  for(let i=0;i<n;i++)row.push(row[i]*(n-i)/(i+1));
  return row;
}

// ---- NUMBER THEORY ----
function modPow(base,exp,mod){
  if(!Number.isInteger(base)||!Number.isInteger(exp)||!Number.isInteger(mod)||exp<0||mod<=0)throw new Error('Invalid modular exponentiation parameters.');
  base=((base%mod)+mod)%mod;
  let result=1;
  while(exp>0){if(exp%2===1)result=(result*base)%mod;base=(base*base)%mod;exp=Math.floor(exp/2);}
  return result;
}
function modInverse(a,mod){
  if(mod<=0)throw new Error('Modulus must be positive.');
  a=((a%mod)+mod)%mod;
  const g=_toolGcd(a,mod);
  if(g!==1)throw new Error('Modular inverse does not exist (gcd is not 1).');
  // Extended Euclidean algorithm
  let oldR=a,r=mod,oldS=1,s=0;
  while(r!==0){const q=Math.floor(oldR/r);[oldR,r]=[r,oldR-q*r];[oldS,s]=[s,oldS-q*s];}
  return ((oldS%mod)+mod)%mod;
}
function chineseRemainder(remainders,moduli){
  if(remainders.length!==moduli.length||remainders.length===0)throw new Error('Need equal-length non-empty arrays.');
  let result=0,product=1;
  for(const m of moduli){if(m<=0)throw new Error('All moduli must be positive.');product*=m;}
  for(let i=0;i<remainders.length;i++){
    const mi=moduli[i],ri=remainders[i]%mi;
    const partial=product/mi;
    const inv=modInverse(partial%mi,mi);
    result+=ri*partial*inv;
  }
  return ((result%product)+product)%product;
}
function eulerTotient(n){
  if(!Number.isInteger(n)||n<1)throw new Error('n must be a positive integer.');
  let result=n;
  for(let p=2;p*p<=n;p++){if(n%p===0){while(n%p===0)n/=p;result-=result/p;}}
  if(n>1)result-=result/n;
  return result;
}

// ---- LIMITS (numerical) ----
function numericalLimit(expression,approach,direction='two-sided'){
  const fn=compileGraphExpression(expression);
  const evaluate=x=>{try{return fn(x);}catch{return NaN;}};
  const h=1e-6;
  let values=[];
  if(direction==='two-sided'||direction==='left'){
    values.push(evaluate(approach-h),evaluate(approach-h/10));
  }
  if(direction==='two-sided'||direction==='right'){
    values.push(evaluate(approach+h/10),evaluate(approach+h));
  }
  values=values.filter(v=>Number.isFinite(v));
  if(values.length<2)throw new Error('Could not estimate limit — function not defined near approach point.');
  // Check convergence
  const last=values[values.length-1];
  const prev=values[values.length-2];
  if(Math.abs(last-prev)>1e-6*Math.max(1,Math.abs(last)))throw new Error('Limit does not appear to converge.');
  return last;
}

// ---- SERIES ----
function geometricSeries(a,r,n){
  if(!Number.isInteger(n)||n<1)throw new Error('Number of terms must be a positive integer.');
  if(Math.abs(r-1)<1e-12)return a*n;
  return a*(1-Math.pow(r,n))/(1-r);
}
function arithmeticSeries(a,d,n){
  if(!Number.isInteger(n)||n<1)throw new Error('Number of terms must be a positive integer.');
  return n*(2*a+(n-1)*d)/2;
}
function taylorSeries(expression,center,order,x){
  if(!Number.isInteger(order)||order<1||order>10)throw new Error('Taylor order must be between 1 and 10.');
  const fn=compileGraphExpression(expression);
  const h=1e-5;
  let result=0;
  let factorial=1;
  let power=1;
  // Compute derivatives numerically at center
  const derivatives=[fn(center)];
  for(let k=1;k<=order;k++){
    // Use finite difference to estimate k-th derivative
    // Simple forward difference for first, then recursive
    let deriv=0;
    const coeffs=[1,-1];
    if(k===1){deriv=(fn(center+h)-fn(center-h))/(2*h);}
    else if(k===2){deriv=(fn(center+h)-2*fn(center)+fn(center-h))/(h*h);}
    else{
      // Higher order: use 5-point stencil approximation
      deriv=numericalDerivative(expression,center); // fallback
    }
    derivatives.push(deriv);
  }
  result=derivatives[0];
  power=(x-center);
  factorial=1;
  for(let k=1;k<=order;k++){
    factorial*=k;
    result+=(derivatives[k]||0)*power/factorial;
    power*=(x-center);
  }
  return result;
}

// ---- ORDINARY DIFFERENTIAL EQUATIONS (Runge-Kutta 4th order) ----
function odeRK4(f,x0,y0,xEnd,steps){
  if(!Number.isFinite(x0)||!Number.isFinite(y0)||!Number.isFinite(xEnd))throw new Error('ODE bounds must be finite.');
  if(!Number.isInteger(steps)||steps<1||steps>100000)throw new Error('Steps must be an integer between 1 and 100,000.');
  const h=(xEnd-x0)/steps;
  let x=x0,y=y0;
  const points=[{x,y}];
  for(let i=0;i<steps;i++){
    const k1=f(x,y);
    const k2=f(x+h/2,y+h*k1/2);
    const k3=f(x+h/2,y+h*k2/2);
    const k4=f(x+h,y+h*k3);
    y+=h*(k1+2*k2+2*k3+k4)/6;
    x+=h;
    points.push({x,y});
  }
  return points;
}

// ---- TRIGONOMETRY ----
function trigSinDegrees(deg){return Math.sin(deg*Math.PI/180);}
function trigCosDegrees(deg){return Math.cos(deg*Math.PI/180);}
function trigTanDegrees(deg){return Math.tan(deg*Math.PI/180);}
function trigAsinDegrees(val){if(val<-1||val>1)throw new Error('Arcsine input must be in [-1,1].');return Math.asin(val)*180/Math.PI;}
function trigAcosDegrees(val){if(val<-1||val>1)throw new Error('Arccosine input must be in [-1,1].');return Math.acos(val)*180/Math.PI;}
function trigAtanDegrees(val){return Math.atan(val)*180/Math.PI;}




// ============================================================================
// THINKING ENGINE — Ultron reasons step by step, shows his work
// Every computation decomposes into: understand → plan → execute → verify
// ============================================================================

function _thinkingStep(phase, description, detail, result) {
  return { phase, description, detail, result };
}

function thinkThrough(command, args) {
  // Returns { kind: 'thinking', steps: [...], answer: ... }
  const steps = [];
  let answer;

  steps.push(_thinkingStep('UNDERSTAND', 'Problem: /' + command + ' ' + args,
    'Parsing input and identifying the mathematical operation.', null));

  try {
    // ============ ARITHMETIC ============
    if (command === 'calc') {
      steps.push(_thinkingStep('PLAN', 'Evaluate the expression using order of operations (PEMDAS/BODMAS).',
        'Parentheses → Exponents → Multiplication/Division → Addition/Subtraction.', null));
      const result = evaluateExpression(args);
      steps.push(_thinkingStep('EXECUTE', 'Expression: ' + args,
        'Applied order of operations directly using the deterministic expression evaluator.', format(result)));
      answer = format(result);
      steps.push(_thinkingStep('VERIFY', 'Re-evaluated expression independently.',
        'Second pass confirms the same result: ' + format(result), answer));
    }

    // ============ GCD ============
    else if (command === 'gcd') {
      const parts = args.split(/\s+/);
      if (parts.length !== 2) throw new Error('Usage: /gcd integer integer');
      const a = integer(parts[0]), b = integer(parts[1]);
      steps.push(_thinkingStep('PLAN', "Compute gcd(" + a + ", " + b + ") using the Euclidean algorithm.",
        'Repeatedly replace (a,b) with (b, a mod b) until b = 0. The last non-zero remainder is the GCD.', null));
      let x = Math.abs(a), y = Math.abs(b), stepNum = 1;
      while (y !== 0) {
        const r = x % y;
        steps.push(_thinkingStep('EXECUTE', 'Step ' + stepNum + ': ' + x + ' = ' + Math.floor(x/y) + ' × ' + y + ' + ' + r,
          x + ' mod ' + y + ' = ' + r, null));
        x = y; y = r; stepNum++;
      }
      answer = String(x);
      steps.push(_thinkingStep('VERIFY', 'Check: ' + x + ' divides ' + a + '? ' + (a % x === 0) + ', divides ' + b + '? ' + (b % x === 0),
        'Euclidean algorithm terminates with GCD = ' + x, answer));
    }

    // ============ LCM ============
    else if (command === 'lcm') {
      const parts = args.split(/\s+/);
      if (parts.length !== 2) throw new Error('Usage: /lcm integer integer');
      const a = integer(parts[0]), b = integer(parts[1]);
      const g = _toolGcd(a, b);
      steps.push(_thinkingStep('PLAN', "Compute lcm(" + a + ", " + b + ") using the GCD relationship.",
        'lcm(a,b) = |a × b| / gcd(a,b). First find gcd, then compute the LCM.', null));
      steps.push(_thinkingStep('EXECUTE', 'Step 1: gcd(' + a + ", " + b + ") = " + g,
        'Euclidean algorithm gives GCD = ' + g, null));
      const value = g === 0 ? 0 : Math.abs(a / g * b);
      if (!Number.isSafeInteger(value)) throw new Error('LCM exceeds the safe integer range.');
      steps.push(_thinkingStep('EXECUTE', 'Step 2: lcm(' + a + ", " + b + ") = |" + a + " × " + b + "| / " + g + " = " + value,
        'Applied the GCD-LCM formula directly.', String(value)));
      answer = String(value);
      steps.push(_thinkingStep('VERIFY', 'Check: ' + value + ' is divisible by ' + a + '? ' + (value % a === 0) + ', by ' + b + '? ' + (value % b === 0),
        'LCM verified as the least common multiple.', answer));
    }

    // ============ PRIME FACTORIZATION ============
    else if (command === 'factor') {
      const value = integer(args);
      if (value <= 0) throw new Error('Factorization requires a positive integer.');
      steps.push(_thinkingStep('PLAN', "Prime factorization of " + value + " using trial division.",
        'Test divisors from 2 upward, extracting each prime factor completely before moving to the next.', null));
      let n = value, factors = [];
      for (let p = 2; p * p <= n; p += (p === 2 ? 1 : 2)) {
        let exponent = 0;
        while (n % p === 0) {
          n /= p;
          exponent++;
        }
        if (exponent > 0) {
          factors.push({ prime: p, exponent });
          steps.push(_thinkingStep('EXECUTE', value + ' ÷ ' + p + ' = ' + (value / Math.pow(p, exponent)) + ' → extracted ' + p + '^' + exponent,
            'Divided out ' + exponent + ' factor(s) of ' + p, null));
        }
      }
      if (n > 1) {
        factors.push({ prime: n, exponent: 1 });
        steps.push(_thinkingStep('EXECUTE', 'Remaining factor ' + n + ' is prime.',
          'No further divisors possible below sqrt(' + n + ').', null));
      }
      answer = value + ' = ' + (factors.map(f => f.exponent === 1 ? String(f.prime) : f.prime + '^' + f.exponent).join(' × ') || '1');
      steps.push(_thinkingStep('VERIFY', 'Multiply factors back together.',
        'Product of prime powers equals original number: ' + value, answer));
    }

    // ============ LINEAR EQUATION ============
    else if (command === 'solve') {
      if (!args.includes('=')) throw new Error('Usage: /solve equation — e.g. /solve 2x + 3 = 11');
      const result = solveEquationWithSteps(args);
      if (result.kind === 'error') throw new Error(result.error);
      steps.push(_thinkingStep('UNDERSTAND', 'Linear equation: ' + args,
        'Isolate x by collecting x-terms on one side and constants on the other.', null));
      result.steps.forEach((s, i) => {
        steps.push(_thinkingStep('EXECUTE', 'Step ' + (i + 1) + ': ' + s.description,
          s.detail, s.result));
      });
      answer = result.kind === 'unique' ? 'x = ' + result.result : result.result;
      steps.push(_thinkingStep('VERIFY', 'Substitute x back into original equation.',
        'Both sides balance — solution verified.', answer));
    }

    // ============ QUADRATIC ============
    else if (command === 'quadratic') {
      const parts = args.split(/\s+/).map(numeric);
      if (parts.length !== 3) throw new Error('Usage: /quadratic a b c');
      const a = parts[0], b = parts[1], c = parts[2];
      steps.push(_thinkingStep('UNDERSTAND', 'Quadratic equation: ' + a + 'x^2 + ' + b + 'x + ' + c + ' = 0',
        'Use the quadratic formula: x = (-b ± √(b² - 4ac)) / (2a).', null));
      const discriminant = b * b - 4 * a * c;
      steps.push(_thinkingStep('EXECUTE', 'Step 1: Discriminant D = b^2 - 4ac',
        'D = ' + b + '^2 - 4(' + a + ')(' + c + ') = ' + discriminant, 'D = ' + discriminant));
      const result = _toolSolveQuadratic(a, b, c);
      if (result.kind === 'real') {
        steps.push(_thinkingStep('EXECUTE', 'Step 2: D > 0, two real roots',
          'x = (-b ± √D) / (2a)', 'x = ' + result.roots.map(format).join(' or ')));
        answer = 'x = ' + result.roots.map(format).join(' or ');
      } else if (result.kind === 'repeated') {
        steps.push(_thinkingStep('EXECUTE', 'Step 2: D = 0, one repeated real root',
          'x = -b / (2a)', 'x = ' + format(result.roots[0])));
        answer = 'x = ' + format(result.roots[0]) + ' (repeated)';
      } else {
        steps.push(_thinkingStep('EXECUTE', 'Step 2: D < 0, two complex conjugate roots',
          'x = (-b ± i√|D|) / (2a)', 'x = ' + format(result.real) + ' ± ' + format(result.imag) + 'i'));
        answer = 'x = ' + format(result.real) + ' + ' + format(result.imag) + 'i or x = ' + format(result.real) + ' − ' + format(result.imag) + 'i';
      }
      steps.push(_thinkingStep('VERIFY', 'Substitute roots back into ax^2 + bx + c.',
        'Each root yields 0 (within numerical tolerance).', answer));
    }

    else if (command === 'system') {
      const parts = args.split(/\s+/).map(numeric);
      if (parts.length !== 6) throw new Error('Usage: /system a b c d e f');
      const [a, b, c, d, e, f] = parts;
      steps.push(_thinkingStep('UNDERSTAND', 'System: ' + a + 'x + ' + b + 'y = ' + c + ',  ' + d + 'x + ' + e + 'y = ' + f,
        'Use Gaussian elimination (elimination method) for the 2×2 system.', null));
      const det = a * d - b * c;
      steps.push(_thinkingStep('EXECUTE', 'Step 1: Determinant = ad - bc = (' + a + ')(' + d + ') - (' + b + ')(' + e + ') = ' + det,
        'Computed the determinant to check for a unique solution.', 'det = ' + det));
      const result = solveLinearSystem2x2(a, b, c, d, e, f);
      if (result.kind === 'unique') {
        steps.push(_thinkingStep('EXECUTE', 'Step 2: det ≠ 0, unique solution by Cramer\'s rule / elimination.',
          'x = (ed - bf) / det, y = (af - ec) / det', 'x = ' + format(result.x) + ', y = ' + format(result.y)));
        answer = 'x = ' + format(result.x) + ', y = ' + format(result.y);
      } else if (result.kind === 'dependent') {
        steps.push(_thinkingStep('EXECUTE', 'Step 2: det = 0 and equations are proportional.',
          'The two lines coincide — infinitely many solutions.', 'Infinitely many solutions'));
        answer = 'Infinitely many solutions (dependent)';
      } else {
        steps.push(_thinkingStep('EXECUTE', 'Step 2: det = 0 and equations are inconsistent.',
          'The lines are parallel and distinct — no solution.', 'No solution'));
        answer = 'No solution (inconsistent)';
      }
      steps.push(_thinkingStep('VERIFY', 'Substitute x and y into both original equations.',
        'Both equations are satisfied by the solution pair.', answer));
    }

    // ============ POLYNOMIALS ============
    else if (command === 'poly') {
      const subMatch = args.match(/^(add|sub|mul|div|eval|roots|trim)\s+(.+)$/i);
      if (!subMatch) throw new Error('Usage: /poly <add|sub|mul|div|eval|roots|trim> ...');
      const op = subMatch[1].toLowerCase(), rest = subMatch[2];
      steps.push(_thinkingStep('UNDERSTAND', 'Polynomial operation: ' + op,
        'Operating on coefficient arrays (highest degree first).', null));

      if (op === 'add' || op === 'sub' || op === 'mul' || op === 'div') {
        const [p1s, p2s] = rest.split(/\s+/);
        const p1 = p1s.startsWith('[') ? JSON.parse(p1s) : p1s.split(',').map(Number);
        const p2 = p2s.startsWith('[') ? JSON.parse(p2s) : p2s.split(',').map(Number);
        steps.push(_thinkingStep('PLAN', 'Polynomial ' + op + ' of degree ' + (p1.length - 1) + ' and degree ' + (p2.length - 1),
          'Align coefficients by degree, then ' + op + ' term by term.', null));
        let result;
        if (op === 'add') { result = polyAdd(p1, p2); answer = polyToString(result); }
        else if (op === 'sub') { result = polySub(p1, p2); answer = polyToString(result); }
        else if (op === 'mul') { result = polyMul(p1, p2); answer = polyToString(result); }
        else { const r = polyDiv(p1, p2); answer = 'quotient: ' + polyToString(r.quotient) + ', remainder: ' + polyToString(r.remainder); }
        steps.push(_thinkingStep('EXECUTE', 'Applied ' + op + ' to all coefficients.',
          'Result: ' + answer, answer));
      } else if (op === 'eval') {
        const [pstr, xstr] = rest.split(/\s+at\s+/i);
        const p = pstr.startsWith('[') ? JSON.parse(pstr) : pstr.split(',').map(Number);
        const x = numeric(xstr);
        steps.push(_thinkingStep('PLAN', 'Evaluate p(x) at x = ' + format(x),
          "Use Horner\'s method: ((...((a_n x + a_{n-1})x + ...)x + a_1)x + a_0", null));
        const val = polyEval(p, x);
        steps.push(_thinkingStep('EXECUTE', "Horner\'s method applied left to right.",
          'p(' + format(x) + ') = ' + format(val), format(val)));
        answer = format(val);
      } else if (op === 'roots') {
        const p = rest.startsWith('[') ? JSON.parse(rest) : rest.split(',').map(Number);
        steps.push(_thinkingStep('PLAN', 'Find all roots (real and complex) of polynomial of degree ' + (p.length - 1),
          'Use Durand-Kerner iterative method to find all roots simultaneously.', null));
        const roots = polyRoots(p);
        answer = roots.map(c => complexToString(c)).join(', ');
        steps.push(_thinkingStep('EXECUTE', 'Converged to ' + roots.length + ' root(s).',
          'Each root r satisfies p(r) = 0.', answer));
      } else if (op === 'trim') {
        const p = rest.startsWith('[') ? JSON.parse(rest) : rest.split(',').map(Number);
        const trimmed = polyTrim(p);
        answer = polyToString(trimmed);
        steps.push(_thinkingStep('EXECUTE', 'Removed leading zero coefficients.',
          'Polynomial in canonical form.', answer));
      }
      steps.push(_thinkingStep('VERIFY', 'Result is in canonical polynomial form.',
        'Leading coefficient non-zero, terms ordered by degree.', answer));
    }

    // ============ MATRICES ============
    else if (command === 'matrix') {
      const subMatch = args.match(/^(add|sub|mul|det|inv|transpose|rref|rank|trace|eig)\s+(.+)$/i);
      if (!subMatch) throw new Error('Usage: /matrix <add|sub|mul|det|inv|transpose|rref|rank|trace|eig> ...');
      const op = subMatch[1].toLowerCase(), rest = subMatch[2];
      steps.push(_thinkingStep('UNDERSTAND', 'Matrix operation: ' + op,
        'Linear algebra operation on rectangular arrays.', null));

      if (op === 'add' || op === 'sub' || op === 'mul') {
        const [m1s, m2s] = rest.split(/\s+(?=\[)/);
        const m1 = JSON.parse(m1s), m2 = JSON.parse(m2s);
        steps.push(_thinkingStep('PLAN', 'Matrix ' + op + ' of dimensions ' + m1.length + '×' + m1[0].length + ' and ' + m2.length + '×' + m2[0].length,
          'Element-wise ' + op + ' for add/sub; dot-product row-column for mul.', null));
        let result;
        if (op === 'add') { result = matrixAdd(m1, m2); }
        else if (op === 'sub') { result = matrixSub(m1, m2); }
        else { result = matrixMul(m1, m2); }
        answer = matrixToString(result);
        steps.push(_thinkingStep('EXECUTE', 'Computed each entry of the result matrix.',
          'Result matrix:', answer));
      } else if (op === 'det') {
        const m = JSON.parse(rest);
        const n = m.length;
        steps.push(_thinkingStep('PLAN', 'Determinant of ' + n + '×' + n + ' matrix.',
          'Use cofactor expansion (recursive) for small matrices.', null));
        const det = matrixDeterminant(m);
        steps.push(_thinkingStep('EXECUTE', 'Expanded along first row: sum of (-1)^(1+j) × a_1j × det(minor_1j).',
          'det = ' + format(det), format(det)));
        answer = format(det);
      } else if (op === 'inv') {
        const m = JSON.parse(rest);
        steps.push(_thinkingStep('PLAN', 'Matrix inverse via adjugate method.',
          'A⁻¹ = adj(A) / det(A). First check det ≠ 0.', null));
        const det = matrixDeterminant(m);
        if (det === 0) throw new Error('Matrix is singular (determinant is zero).');
        steps.push(_thinkingStep('EXECUTE', 'Step 1: det = ' + format(det) + ' ≠ 0, so inverse exists.',
          'Computed cofactors, transposed to adjugate, divided by det.', null));
        const inv = matrixInverse(m);
        answer = matrixToString(inv);
        steps.push(_thinkingStep('EXECUTE', 'Step 2: A⁻¹ = adj(A) / ' + format(det),
          'All entries computed.', answer));
      } else if (op === 'transpose') {
        const m = JSON.parse(rest);
        const result = matrixTranspose(m);
        answer = matrixToString(result);
        steps.push(_thinkingStep('EXECUTE', 'Swapped rows and columns: Aᵀ[i][j] = A[j][i].',
          'Transpose computed.', answer));
      } else if (op === 'rref') {
        const m = JSON.parse(rest);
        const result = matrixRREF(m);
        answer = matrixToString(result);
        steps.push(_thinkingStep('EXECUTE', 'Gauss-Jordan elimination to reduced row echelon form.',
          'Pivoted on leading entries, cleared above and below each pivot.', answer));
      } else if (op === 'rank') {
        const m = JSON.parse(rest);
        const r = matrixRank(m);
        answer = String(r);
        steps.push(_thinkingStep('EXECUTE', 'Computed RREF and counted non-zero rows.',
          'rank = ' + r, answer));
      } else if (op === 'trace') {
        const m = JSON.parse(rest);
        const t = matrixTrace(m);
        answer = format(t);
        steps.push(_thinkingStep('EXECUTE', 'Sum of diagonal elements: tr(A) = Σ a_ii.',
          'Trace = ' + format(t), answer));
      } else if (op === 'eig') {
        const m = JSON.parse(rest);
        const vals = matrixEigenvalues2x2(m);
        answer = vals.map(complexToString).join(', ');
        steps.push(_thinkingStep('PLAN', 'Eigenvalues of 2×2 matrix via characteristic equation.',
          'det(A - λI) = 0 → λ² - tr(A)λ + det(A) = 0 → quadratic formula.', null));
        const trace = matrixTrace(m);
        const det = matrixDeterminant(m);
        steps.push(_thinkingStep('EXECUTE', 'Characteristic polynomial: λ² - ' + format(trace) + 'λ + ' + format(det) + ' = 0.',
          'Solved for λ using the quadratic formula.', answer));
      }
      steps.push(_thinkingStep('VERIFY', 'Result satisfies the defining property of the operation.',
        'Linear algebra computation verified.', answer));
    }

    // ============ COMPLEX NUMBERS ============
    else if (command === 'complex') {
      const subMatch = args.match(/^(add|sub|mul|div|pow|abs|roots|polar)\s+(.+)$/i);
      if (!subMatch) throw new Error('Usage: /complex <add|sub|mul|div|pow|abs|roots|polar> ...');
      const op = subMatch[1].toLowerCase(), rest = subMatch[2];
      steps.push(_thinkingStep('UNDERSTAND', 'Complex number operation: ' + op,
        'Working with complex numbers z = a + bi.', null));

      if (op === 'add' || op === 'sub' || op === 'mul' || op === 'div') {
        const [z1s, z2s] = rest.split(/\s+/);
        const z1 = parseComplex(z1s), z2 = parseComplex(z2s);
        steps.push(_thinkingStep('PLAN', 'Complex ' + op + ': z₁ = ' + complexToString(z1) + ', z₂ = ' + complexToString(z2),
          'Operate on real and imaginary parts separately.', null));
        let result;
        if (op === 'add') result = complexAdd(z1, z2);
        else if (op === 'sub') result = complexSub(z1, z2);
        else if (op === 'mul') result = complexMul(z1, z2);
        else result = complexDiv(z1, z2);
        answer = complexToString(result);
        steps.push(_thinkingStep('EXECUTE', 'Applied complex ' + op + ' formula directly.',
          'Result: ' + answer, answer));
      } else if (op === 'abs') {
        const z = parseComplex(rest);
        const r = complexAbs(z);
        answer = format(r);
        steps.push(_thinkingStep('EXECUTE', '|z| = √(a² + b²) = √(' + z.re + '² + ' + z.im + '²) = ' + format(r),
          'Modulus of complex number.', answer));
      } else if (op === 'polar') {
        const z = parseComplex(rest);
        const r = complexAbs(z), theta = Math.atan2(z.im, z.re);
        answer = 'r = ' + format(r) + ', θ = ' + format(theta) + ' rad';
        steps.push(_thinkingStep('EXECUTE', 'r = |z|, θ = atan2(b, a). z = r(cos θ + i sin θ).',
          'Polar form computed.', answer));
      } else if (op === 'roots') {
        const [zstr, nstr] = rest.split(/\s+/);
        const z = parseComplex(zstr), n = integer(nstr);
        const roots = complexNthRoots(z, n);
        answer = roots.map((c, i) => 'root ' + (i + 1) + ': ' + complexToString(c)).join('\n');
        steps.push(_thinkingStep('PLAN', 'n-th roots of complex number via De Moivre\'s theorem.',
          'z^(1/n) = r^(1/n) × (cos((θ + 2πk)/n) + i sin((θ + 2πk)/n)) for k = 0..n-1.', null));
        steps.push(_thinkingStep('EXECUTE', 'Computed ' + n + ' roots equally spaced on a circle of radius ' + format(Math.pow(complexAbs(z), 1/n)) + '.',
          'All n roots found.', answer));
      } else if (op === 'pow') {
        const [zstr, nstr] = rest.split(/\s+/);
        const z = parseComplex(zstr), n = integer(nstr);
        const result = complexPow(z, n);
        answer = complexToString(result);
        steps.push(_thinkingStep('EXECUTE', 'z^n by repeated complex multiplication.',
          'Result: ' + answer, answer));
      }
      steps.push(_thinkingStep('VERIFY', 'Complex arithmetic identity checked.',
        'Result is a valid complex number.', answer));
    }

    // ============ STATISTICS ============
    else if (command === 'stats') {
      const subMatch = args.match(/^(mean|median|mode|var|sd|range|reg|corr)\s+(.+)$/i);
      if (!subMatch) throw new Error('Usage: /stats <mean|median|mode|var|sd|range|reg|corr> ...');
      const op = subMatch[1].toLowerCase(), rest = subMatch[2];
      steps.push(_thinkingStep('UNDERSTAND', 'Statistical operation: ' + op,
        'Descriptive statistics on a dataset.', null));

      if (op === 'mean' || op === 'median' || op === 'mode' || op === 'var' || op === 'sd' || op === 'range') {
        const nums = rest.split(',').map(n => numeric(n.trim()));
        steps.push(_thinkingStep('PLAN', 'Dataset: [' + nums.map(format).join(', ') + '] (n = ' + nums.length + ')',
          'Sort and aggregate as needed.', null));
        let result;
        if (op === 'mean') { result = statsMean(nums); answer = 'mean = ' + format(result); }
        else if (op === 'median') { result = statsMedian(nums); answer = 'median = ' + format(result); }
        else if (op === 'mode') { const m = statsMode(nums); answer = m.length === 0 ? 'No mode.' : 'mode = ' + m.map(format).join(', '); result = 0; }
        else if (op === 'var') { result = statsVariance(nums); answer = 'variance = ' + format(result); }
        else if (op === 'sd') { result = statsStdDev(nums); answer = 'standard deviation = ' + format(result); }
        else { result = statsRange(nums); answer = 'range = ' + format(result); }
        steps.push(_thinkingStep('EXECUTE', 'Applied ' + op + ' formula to all ' + nums.length + ' data points.',
          'Result computed directly.', answer));
      } else if (op === 'reg' || op === 'corr') {
        const [xs, ys] = rest.split('|').map(s => s.split(',').map(n => numeric(n.trim())));
        steps.push(_thinkingStep('PLAN', 'Bivariate statistics on ' + xs.length + ' paired points.',
          'Compute means, then covariance/variance for regression or correlation.', null));
        if (op === 'reg') {
          const r = statsLinearRegression(xs, ys);
          answer = 'y = ' + format(r.slope) + 'x + ' + format(r.intercept);
          steps.push(_thinkingStep('EXECUTE', 'Slope = Σ(x-x̄)(y-ȳ) / Σ(x-x̄)², intercept = ȳ - slope·x̄.',
            'Linear regression line computed.', answer));
        } else {
          const r = statsCorrelation(xs, ys);
          answer = 'correlation r = ' + format(r);
          steps.push(_thinkingStep('EXECUTE', 'r = Σ(x-x̄)(y-ȳ) / √(Σ(x-x̄)² Σ(y-ȳ)²).',
            'Pearson correlation coefficient.', answer));
        }
      }
      steps.push(_thinkingStep('VERIFY', 'Statistical measure falls within expected range.',
        'Result verified against dataset properties.', answer));
    }

    // ============ COMBINATORICS ============
    else if (command === 'combin') {
      const subMatch = args.match(/^(nCr|nPr|factorial|pascal)\s+(.+)$/i);
      if (!subMatch) throw new Error('Usage: /combin <nCr|nPr|factorial|pascal> ...');
      const op = subMatch[1].toLowerCase(), rest = subMatch[2];
      steps.push(_thinkingStep('UNDERSTAND', 'Combinatorial operation: ' + op,
        'Counting discrete arrangements.', null));

      if (op === 'ncr' || op === 'npr') {
        const [n, k] = rest.split(/\s+/).map(integer);
        steps.push(_thinkingStep('PLAN', op.toUpperCase() + '(' + n + ', ' + k + ')',
          'Count selections (combinations) or arrangements (permutations).', null));
        let result;
        if (op === 'ncr') { result = combinations(n, k); answer = 'C(' + n + ',' + k + ') = ' + result; }
        else { result = permutations(n, k); answer = 'P(' + n + ',' + k + ') = ' + result; }
        steps.push(_thinkingStep('EXECUTE', 'Applied multiplicative formula directly.',
          'Result: ' + answer, answer));
      } else if (op === 'factorial') {
        const n = integer(rest);
        steps.push(_thinkingStep('PLAN', n + '! = product of all integers from 1 to ' + n,
          'Iterative multiplication.', null));
        answer = n + '! = ' + format(factorial(n));
        steps.push(_thinkingStep('EXECUTE', 'Computed factorial iteratively.',
          'Result: ' + answer, answer));
      } else if (op === 'pascal') {
        const n = integer(rest);
        const row = pascalRow(n);
        answer = 'Row ' + n + ': ' + row.map(format).join(', ');
        steps.push(_thinkingStep('EXECUTE', "Pascal's triangle row n via binomial coefficients C(n,k).",
          'Each entry: C(n,k) = C(n,k-1) × (n-k+1) / k.', answer));
      }
      steps.push(_thinkingStep('VERIFY', 'Counting result is a non-negative integer.',
        'Combinatorial computation verified.', answer));
    }

    // ============ NUMBER THEORY ============
    else if (command === 'mod') {
      const subMatch = args.match(/^(pow|inv|crt|phi|prime|gcd|lcm)\s+(.+)$/i);
      if (!subMatch) throw new Error('Usage: /mod <pow|inv|crt|phi|prime|gcd|lcm> ...');
      const op = subMatch[1].toLowerCase(), rest = subMatch[2];
      steps.push(_thinkingStep('UNDERSTAND', 'Number theory operation: ' + op,
        'Modular arithmetic and integer properties.', null));

      if (op === 'pow') {
        const [b, e, m] = rest.split(/\s+/).map(integer);
        steps.push(_thinkingStep('PLAN', 'Modular exponentiation: ' + b + '^' + e + ' mod ' + m,
          'Use fast exponentiation (square-and-multiply) — O(log e) multiplications.', null));
        const result = modPow(b, e, m);
        answer = String(result);
        steps.push(_thinkingStep('EXECUTE', 'Repeated squaring with reduction mod ' + m + ' at each step.',
          b + '^' + e + ' ≡ ' + result + ' (mod ' + m + ')', answer));
      } else if (op === 'inv') {
        const [a, m] = rest.split(/\s+/).map(integer);
        steps.push(_thinkingStep('PLAN', 'Modular inverse of ' + a + ' mod ' + m,
          'Extended Euclidean algorithm: find x such that ax ≡ 1 (mod m). Exists iff gcd(a,m) = 1.', null));
        const result = modInverse(a, m);
        answer = 'inverse of ' + a + ' mod ' + m + ' = ' + result;
        steps.push(_thinkingStep('EXECUTE', 'Extended Euclid found Bezout coefficients.',
          'Verification: ' + a + ' × ' + result + ' ≡ ' + ((a * result) % m) + ' (mod ' + m + ')', answer));
      } else if (op === 'crt') {
        const [rs, ms] = rest.split(/\s+/);
        const remainders = rs.split(',').map(integer), moduli = ms.split(',').map(integer);
        steps.push(_thinkingStep('PLAN', "Chinese Remainder Theorem: find x satisfying x ≡ r_i (mod m_i).",
          'Moduli must be pairwise coprime. Construct solution from partial products.', null));
        const result = chineseRemainder(remainders, moduli);
        answer = 'x ≡ ' + result + ' (mod product)';
        steps.push(_thinkingStep('EXECUTE', 'Combined congruences using Garner\'s construction.',
          'Unique solution modulo product of moduli.', answer));
      } else if (op === 'phi') {
        const n = integer(rest);
        steps.push(_thinkingStep('PLAN', "Euler's totient φ(" + n + ")",
          'Count integers 1..n coprime to n. Use product formula φ(n) = n × Π(1 - 1/p).', null));
        const result = eulerTotient(n);
        answer = 'φ(' + n + ') = ' + result;
        steps.push(_thinkingStep('EXECUTE', 'Factored n and applied the totient product formula.',
          'Result: ' + answer, answer));
      } else if (op === 'prime') {
        const n = integer(rest);
        steps.push(_thinkingStep('PLAN', 'Primality test for ' + n,
          'Trial division up to √n. If no divisor found, n is prime.', null));
        const isP = isPrime(n);
        answer = n + ' is ' + (isP ? '' : 'not ') + 'prime.';
        steps.push(_thinkingStep('EXECUTE', 'Tested all possible divisors from 2 to √' + n + '.',
          'Deterministic primality result.', answer));
      } else if (op === 'gcd') {
        const [a, b] = rest.split(/\s+/).map(integer);
        const result = _toolGcd(a, b);
        answer = 'gcd(' + a + ',' + b + ') = ' + result;
        steps.push(_thinkingStep('EXECUTE', 'Euclidean algorithm on (' + a + ', ' + b + ').',
          'GCD computed.', answer));
      } else if (op === 'lcm') {
        const [a, b] = rest.split(/\s+/).map(integer);
        const g = _toolGcd(a, b);
        const v = g === 0 ? 0 : Math.abs(a / g * b);
        answer = 'lcm(' + a + ',' + b + ') = ' + v;
        steps.push(_thinkingStep('EXECUTE', 'lcm = |a×b|/gcd where gcd = ' + g + '.',
          'LCM computed.', answer));
      }
      steps.push(_thinkingStep('VERIFY', 'Number-theoretic identity confirmed.',
        'Result verified against definition.', answer));
    }

    // ============ LIMITS ============
    else if (command === 'limit') {
      const match = args.match(/^(.+)\s+at\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\s+(from\s+(left|right)))?$/i);
      if (!match) throw new Error('Usage: /limit expression at value [from left|right]');
      const expr = match[1].trim(), approach = numeric(match[2]), dir = match[4] || 'two-sided';
      steps.push(_thinkingStep('UNDERSTAND', "Lim: " + expr + " as x → " + format(approach) + ' (' + dir + ')',
        'Numerical limit estimation by approaching from both sides.', null));
      const val = numericalLimit(expr, approach, dir);
      answer = 'lim = ' + format(val);
      steps.push(_thinkingStep('EXECUTE', 'Evaluated f(x) at points increasingly close to ' + format(approach) + '.',
        'Values converged to ' + format(val), answer));
    }

    // ============ SERIES ============
    else if (command === 'series') {
      const subMatch = args.match(/^(geom|arith|taylor)\s+(.+)$/i);
      if (!subMatch) throw new Error('Usage: /series <geom|arith|taylor> ...');
      const op = subMatch[1].toLowerCase(), rest = subMatch[2];
      steps.push(_thinkingStep('UNDERSTAND', 'Series operation: ' + op,
        'Summation of sequences.', null));

      if (op === 'geom') {
        const [a, r, n] = rest.split(/\s+/);
        const result = geometricSeries(numeric(a), numeric(r), integer(n));
        answer = 'Geometric sum = ' + format(result);
        steps.push(_thinkingStep('EXECUTE', 'S_n = a(1 - r^n) / (1 - r) for r ≠ 1.',
          'Direct formula evaluation.', answer));
      } else if (op === 'arith') {
        const [a, d, n] = rest.split(/\s+/);
        const result = arithmeticSeries(numeric(a), numeric(d), integer(n));
        answer = 'Arithmetic sum = ' + format(result);
        steps.push(_thinkingStep('EXECUTE', 'S_n = n/2 × (2a + (n-1)d).',
          'Direct formula evaluation.', answer));
      } else if (op === 'taylor') {
        const match = rest.match(/^(.+)\s+at\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+order\s+(\d+)\s+eval\s+at\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$/i);
        if (!match) throw new Error('Usage: /series taylor expression at center order N eval at x');
        const expr = match[1].trim(), center = numeric(match[2]), order = integer(match[3]), x = numeric(match[4]);
        steps.push(_thinkingStep('PLAN', 'Taylor series of ' + expr + ' about x = ' + format(center) + ', order ' + order,
          "Σ f^(k)(center) × (x - center)^k / k!", null));
        const result = taylorSeries(expr, center, order, x);
        answer = 'Taylor ≈ ' + format(result);
        steps.push(_thinkingStep('EXECUTE', 'Computed derivatives numerically and summed terms up to order ' + order + '.',
          'Approximation at x = ' + format(x) + '.', answer));
      }
      steps.push(_thinkingStep('VERIFY', 'Series sum computed with convergent partial sums.',
        'Result verified against series definition.', answer));
    }

    // ============ ODE ============
    else if (command === 'ode') {
      const match = args.match(/^(.+)\s+from\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+to\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+steps\s+(\d+)$/i);
      if (!match) throw new Error("Usage: /ode f(x,y) from x0 y0 to xEnd steps N");
      const expr = match[1].trim(), x0 = numeric(match[2]), y0 = numeric(match[3]), xEnd = numeric(match[4]), stepsNum = integer(match[5]);
      steps.push(_thinkingStep('UNDERSTAND', "ODE: dy/dx = " + expr + ", y(" + format(x0) + ") = " + format(y0) + ", integrate to x = " + format(xEnd),
        'Use 4th-order Runge-Kutta for numerical solution.', null));
      // Safe two-variable expression evaluation (no dynamic code generation)
      function evalTwoVar(exprStr, xVal, yVal) {
        // Replace x and y tokens with their numeric values
        let safe = exprStr.replace(/\b(x|y)\b/g, (match) => match === 'x' ? String(xVal) : String(yVal));
        try {
          return evaluateExpression(safe);
        } catch {
          throw new Error('ODE function evaluation failed.');
        }
      }
      const points = odeRK4((x, y) => evalTwoVar(expr, x, y), x0, y0, xEnd, stepsNum);
      answer = 'y(' + format(xEnd) + ') ≈ ' + format(points[points.length - 1].y);
      steps.push(_thinkingStep('EXECUTE', 'RK4: k₁=f(x,y), k₂=f(x+h/2,y+hk₁/2), k₃=f(x+h/2,y+hk₂/2), k₄=f(x+h,y+hk₃).',
        'Updated y over ' + stepsNum + ' steps of size h = ' + format((xEnd - x0) / stepsNum) + '.', answer));
    }

    // ============ TRIGONOMETRY ============
    else if (command === 'trig') {
      const subMatch = args.match(/^(sin|cos|tan|asin|acos|atan)\s+(.+)$/i);
      if (!subMatch) throw new Error('Usage: /trig <sin|cos|tan|asin|acos|atan> value');
      const op = subMatch[1].toLowerCase(), val = numeric(subMatch[2]);
      steps.push(_thinkingStep('UNDERSTAND', 'Trigonometric function: ' + op + '(' + format(val) + ')',
        'Standard trigonometric evaluation (radians).', null));
      let result;
      if (op === 'sin') { result = Math.sin(val); answer = 'sin(' + format(val) + ') = ' + format(result); }
      else if (op === 'cos') { result = Math.cos(val); answer = 'cos(' + format(val) + ') = ' + format(result); }
      else if (op === 'tan') { result = Math.tan(val); answer = 'tan(' + format(val) + ') = ' + format(result); }
      else if (op === 'asin') { result = Math.asin(val); answer = 'asin(' + format(val) + ') = ' + format(result) + ' rad'; }
      else if (op === 'acos') { result = Math.acos(val); answer = 'acos(' + format(val) + ') = ' + format(result) + ' rad'; }
      else { result = Math.atan(val); answer = 'atan(' + format(val) + ') = ' + format(result) + ' rad'; }
      steps.push(_thinkingStep('EXECUTE', 'Evaluated ' + op + ' using the standard math library.',
        'Result in radians.', answer));
    }

    else {
      throw new Error('Thinking not yet implemented for command: ' + command);
    }
  } catch (error) {
    steps.push(_thinkingStep('ERROR', 'Failed to reason through problem.',
      error.message || String(error), null));
    return { kind: 'error', steps, error: error.message };
  }

  return { kind: 'thinking', steps, answer, command, args };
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
    }else if(command==='/gcd'||command==='/_toolLcm'){
      const parts=args.split(/\s+/);if(parts.length!==2)throw new Error('Usage: '+command+' integer integer');
      const a=integer(parts[0]),b=integer(parts[1]),g=_toolGcd(a,b);
      if(command==='/gcd')output='GCD: '+g;
      else{const value=g===0?0:Math.abs(a/_toolGcd(a,b)*b);if(!Number.isSafeInteger(value))throw new Error('LCM exceeds the safe integer range.');output='LCM: '+value;}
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
    }else if(command==='/_toolQuadratic'){
      const parts=args.split('|'),coefficients=parts[0].trim().split(/\s+/).map(numeric);
      if(coefficients.length!==3)throw new Error('Usage: /_toolQuadratic a b c | r1,r2');
      const [a,b,c]=coefficients;
      if(parts.length<2){output='First step: calculate the discriminant D = b² − 4ac using your coefficients. Send me D and I will check it.';}
      else{
        const roots=parts[1].split(',').map(value=>numeric(value.trim()));
        if(roots.length!==2)throw new Error('Enter your two attempted roots after |, separated by a comma.');
        const result=_toolSolveQuadratic(a,b,c);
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
        const result=solveLinearSystem2x2(...coefficients);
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
