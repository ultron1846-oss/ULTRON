import { normalizeMemoryPreference } from './preferences.js?v=20261125-1';
import { createRuntimeConfig, serializeRuntimeConfig } from './runtime-config.js?v=20261127-1';
import { evaluateExpression, solveLinearEquation } from './math-engine.js?v=20261126-1';
import { parseWordProblem } from './word-problems.js?v=20261125-1';
import { createGraphSvg } from './graph-tool.js?v=20261125-2';
import { executeMathToolCommand, mathToolHelp } from './math-tools.js?v=20261125-1';
import { supabaseBackendAudit, fetchSupabasePublicStatus } from './supabase-integration.js?v=20261128-1';
import { RuntimeStatusMonitor, formatStatusAge } from './runtime-status.js?v=20261128-1';
import { validateProviderDirectory } from './provider-directory.js?v=20261128-1';
import { getMemorySummary, listExperiences, listRecords, clearMemory, exportMemory, importMemory, saveExperience } from './memory-store.js?v=20261124-5';

const pageNames = { overview:'Overview', learning:'Mathematics topics', agent:'Math Agent', memory:'Memory vault', servers:'Servers & Colab', training:'Training control', backend:'Supabase backend', settings:'Settings' };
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
const content=document.querySelector('#page-content');
const nav=document.querySelector('#navigation');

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
    idle: 'NOT CHECKED',
    checking: 'CHECKING',
    refreshing: 'REFRESHING',
    online: 'ONLINE',
    stale: 'STALE',
    offline: 'OFFLINE',
    unavailable: 'UNAVAILABLE'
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
        snapshot.state === 'stale'
          ? 'Showing the last verified response. Refresh to retry; it may no longer reflect live service state.'
          : snapshot.state === 'offline'
            ? 'Device is offline. No status request was sent.'
            : data
              ? 'Generic service status verified. No job action was attempted.'
              : 'Waiting for the generic service status response.'
      );
    }
  }

  const backendStatus = document.querySelector('#supabase-status');
  const backendDetail = document.querySelector('#supabase-status-detail');
  const backendChecked = document.querySelector('#supabase-status-checked');
  if (backendStatus) {
    backendStatus.textContent = stateLabel;
    backendDetail.textContent = snapshot.error || (
      snapshot.state === 'stale'
        ? 'The latest request failed. The last verified response is retained and marked stale.'
        : data
          ? 'Control plane: ' + data.control_plane + ' · Model: ' + (data.model_status || 'unknown') + ' · Training disabled · Remote execution disabled.'
          : snapshot.state === 'offline'
            ? 'This device is offline. No request was sent.'
            : 'Requesting generic service status only.'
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
  return runtimeStatusMonitor.refresh({
    online: typeof navigator === 'undefined' || navigator.onLine !== false
  });
}

function startPublicStatusPolling() {
  statusPollingActive = true;
  if (!statusEventsBound) {
    window.addEventListener('online', () => {
      if (statusPollingActive) void runtimeStatusMonitor.setOnline(true);
    });
    window.addEventListener('offline', () => {
      if (statusPollingActive) runtimeStatusMonitor.setOnline(false);
    });
    document.addEventListener('visibilitychange', () => {
      if (!statusPollingActive) return;
      if (document.hidden) runtimeStatusMonitor.stop();
      else runtimeStatusMonitor.start();
    });
    statusEventsBound = true;
  }
  runtimeStatusMonitor.setOnline(typeof navigator==='undefined'||navigator.onLine!==false);
  runtimeStatusMonitor.start();
}

function stopPublicStatusPolling() {
  statusPollingActive = false;
  runtimeStatusMonitor.stop();
}

const safeGet=(key,fallback)=>{try{return localStorage.getItem(key)??fallback;}catch{return fallback;}};
const safeSet=(key,value)=>{try{localStorage.setItem(key,value);return true;}catch{return false;}};
const applyContrastPreference=()=>{const enabled=safeGet('ultron-soft-contrast','0')==='1';document.body.classList.toggle('soft-contrast',enabled);document.querySelector('#theme-toggle')?.setAttribute('aria-pressed',String(enabled));};
const esc=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const card=(body,cls='')=>`<article class="panel ${cls}">${body}</article>`;
const heading=(eyebrow,title,subtitle,action='')=>`<div class="page-heading"><div><div class="eyebrow">${eyebrow}</div><h1>${title}</h1><p>${subtitle}</p></div>${action}</div>`;
function navigate(page){
 stopPublicStatusPolling();
 const key=pageNames[page]?page:'overview';
 try{
  const markup=render(key);
  content.innerHTML=markup;
  document.querySelector('#page-crumb').textContent=pageNames[key];
  nav.querySelectorAll('[data-page]').forEach(b=>{const active=b.dataset.page===key;b.classList.toggle('active',active);if(active)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');});
  bind(key);
  try{history.replaceState(null,'',`#${key}`);}catch(error){console.warn('ULTRON could not update the address hash:',error);}
  document.querySelector('#sidebar').classList.remove('open');
  document.querySelector('#mobile-menu').setAttribute('aria-expanded','false');
  try{content.focus({preventScroll:true});}catch{content.focus();}
 }catch(error){
  console.error('ULTRON page render failed:',key,error);
  content.innerHTML=`<div class="page-heading"><div><div class="eyebrow">FRONTEND ERROR</div><h1>Could not open ${esc(pageNames[key])}</h1><p>The application caught an error instead of leaving the page blank.</p></div></div><div class="warning-banner" role="alert">${esc(error?.message||String(error))}</div><article class="panel"><h2>Recovery</h2><p class="muted">Try the Overview again. If this repeats, send the error text above so it can be traced to the exact module.</p><button class="outline-button" id="retry-overview" type="button">Reload overview</button></article>`;
  const retry=document.querySelector('#retry-overview');
  if(retry)retry.addEventListener('click',()=>navigate('overview'));
 }
}
function renderOverview(){
 const level=normalizeMemoryPreference(safeGet('ultron-memory-level','6'));
 return `${heading('CONTROL ROOM / PROJECT STATUS','ULTRON overview','A live map of what works today, what is being built next, and what remains safely disabled.','<button class="outline-button" data-page="agent">Open Math Agent →</button>')}
 <div class="hero-panel"><div><div class="eyebrow">CURRENT DEVELOPMENT STAGE</div><h2>Foundation workspace online</h2><p>ULTRON is an independent mathematics project. The browser currently provides a deterministic math engine, a mathematics topic roadmap and device-local memory. No trained checkpoint is published in this repository, and no remote jobs run from this page.</p><div class="hero-meta">ACCOUNT-FREE WORKSPACE <i></i> MODEL UNTRAINED <i></i> TRAINING DISABLED</div></div><div class="hero-orbit" aria-hidden="true">◎</div></div>
<<<<<<< HEAD
=======
 ${card('<div class="eyebrow">LIVE WEBSITE</div><h2>ULTRON live site</h2><p class="muted">Open the deployed ULTRON website in a new tab. Same deterministic math engine, account-free, no login required.</p><a href="https://ultron1846-oss.github.io/ULTRON/" target="_blank" rel="noopener noreferrer" class="primary-button">Visit live site →</a>')}

>>>>>>> arena/97bfe80c-ultron
 <div class="status-grid">
 ${[['MATH ENGINE','AVAILABLE','Arithmetic parser and limited linear equation solver.'],['TOPIC LIBRARY','READY','Mathematics roadmap with topic descriptions and examples.'],['MEMORY VAULT','LOCAL','IndexedDB storage with manual JSON backup.'],['MODEL TRAINING','DISABLED','No model weights or training runs are active.']].map(([a,b,c])=>card(`<div class="mini-label">${a}</div><strong class="status-value">${b}</strong><p>${c}</p>`,'status-card')).join('')}
 </div>
 <div class="grid two-col">
 ${card('<div class="eyebrow">QUICK ACCESS / 01</div><h2>Math Agent</h2><p class="muted">Solve supported arithmetic expressions and simple linear equations using ULTRON’s local deterministic engine.</p><button class="outline-button" data-page="agent">Open Math Agent →</button>')}
 ${card('<div class="eyebrow">QUICK ACCESS / 02</div><h2>Mathematics topics</h2><p class="muted">Browse the roadmap, prerequisites and representative examples across the mathematics curriculum.</p><button class="outline-button" data-page="learning">Explore topics →</button>')}
 </div>
 <div class="grid two-col lower-grid">
 ${card('<div class="eyebrow">PROJECT ROADMAP / NEXT</div><h2>What is being built</h2><div class="capability-list"><div><b>1. Finish frontend verification</b><span class="tag available">CURRENT</span></div><div><b>2. Verify iPad navigation and storage</b><span class="tag planned">NEXT</span></div><div><b>3. Colab training notebook published</b><span class="tag available">AVAILABLE</span></div><div><b>4. Validate checkpoints and resume flow</b><span class="tag planned">PLANNED</span></div></div>')}
 ${card('<div class="eyebrow">INFRASTRUCTURE / SELECTED</div><h2>Google Colab</h2><p class="muted">Colab is the selected notebook environment for owner-run training. The training notebook is published in the repository and opens in your own Google account. This site does not connect to it, allocate a runtime or submit jobs.</p><span class="status-pill">NOT CONNECTED</span><div style="margin-top:16px"><button class="outline-button" data-page="servers">View servers &amp; Colab →</button></div><div style="margin-top:12px"><a href="https://colab.research.google.com/github/ultron1846-oss/ULTRON/blob/main/notebooks/ULTRON_TRAINING_COLAB.ipynb" target="_blank" rel="noopener noreferrer">Open training notebook in Colab ↗</a></div>')}
 </div>
 <div class="grid two-col lower-grid">
 ${card(`<div class="eyebrow">DEVICE MEMORY / PREFERENCE</div><h2>Preferred workload budget</h2><div class="big-number">${level} GB</div><p class="muted">Saved browser preference only. It does not allocate physical RAM or change a future Colab runtime.</p><button class="outline-button" data-page="settings">Open settings →</button>`)}
 ${card('<div class="eyebrow">BACKEND / STATUS</div><h2>Supabase connection</h2><p class="muted">The backend page checks the public read-only status endpoint. Private owner data remains protected and is not exposed to this public site.</p><button class="outline-button" data-page="backend">Inspect backend status →</button>')}
 </div>`;
}
function renderLearning(){
 const topicCards=topics.map((topic,index)=>`<button class="topic-card" type="button" data-topic-index="${index}" aria-pressed="${index===0?'true':'false'}"><span class="topic-symbol">${esc(topic.symbol)}</span><span><b>${esc(topic.name)}</b><small>${esc(topic.desc)}</small></span><span class="tag ${topic.level==='AVAILABLE'?'available':'planned'}">${esc(topic.level)}</span></button>`).join('');
 return heading('LEARNING OPERATIONS / MATHEMATICS ROADMAP','Mathematics topics','Explore mathematics topics, prerequisites and representative examples. The current page is a curriculum roadmap, not an exercise or training interface.')
  +card('<div class="eyebrow">TOPIC LIBRARY</div><h2>Mathematics roadmap</h2><p class="muted">Select a topic to inspect its scope, prerequisite and a representative example. A planned topic is a learning outline, not a claim that the solver already supports it.</p><div class="topic-grid" id="topic-grid">'+topicCards+'</div><div class="topic-detail" id="topic-detail" aria-live="polite"><div class="eyebrow">AVAILABLE FOUNDATION</div><h3>Arithmetic</h3><p>Arithmetic studies number systems and the operations used to calculate with them.</p><p><b>Example:</b> 18 × 7 = 126</p><p class="muted">Prerequisite: Whole numbers</p></div>')
  +'<div class="grid two-col lower-grid">'
  +card('<div class="eyebrow">CURRICULUM QUALITY</div><h2>Topic scope and prerequisites</h2><p class="muted">Each topic identifies its current implementation status, core idea, representative example and prerequisite. Planned topics are roadmap entries, not claims of completed solver capability.</p><ul class="feature-list"><li>Clear topic descriptions</li><li>Prerequisite relationships</li><li>Representative mathematical examples</li><li>Explicit available vs. planned status</li></ul>')
  +card('<div class="eyebrow">MODEL SAFETY</div><h2>This page never trains the model</h2><p class="muted">Browsing the mathematics roadmap does not generate datasets, update neural weights, connect a cloud notebook or launch a training process.</p><span class="status-pill">MODEL TRAINING DISABLED</span>')
  +'</div>';
}
function renderAgent(){
<<<<<<< HEAD
 return `${heading('MATHEMATICAL WORKSPACE / STAGE 1','Math Agent','Tutor-first browser workspace. Explicit slash commands run supported deterministic tools; ordinary questions receive hints, and unsupported equations are rejected.','<span class="status-pill">LOCAL · DETERMINISTIC</span>')}
 ${card('<div class="eyebrow">CONVERSATIONAL MATHEMATICS / STAGE 1</div><h2>Talk through a maths question</h2><p class="muted">ULTRON guides a bounded set of English arithmetic word problems. Explicit slash commands calculate supported expressions; simple linear equations are checked for supported grammar and handled in guided mode. Unsupported equations are rejected rather than guessed.</p><div class="chat-log" id="chat-log" aria-live="polite"><div class="chat-message system-message">Try a word problem: <b>Mia has three apples and gets five more. How many altogether?</b> Or enter 12 + 5 or 2x + 3 = 11.</div></div><label class="field-label" for="agent-input">Your message</label><textarea id="agent-input" rows="3" maxlength="240" placeholder="Example: Mia has three apples and gets five more. How many altogether?"></textarea><div class="agent-actions"><button class="primary-button" id="agent-send">Send</button><button class="outline-button" id="agent-reset">Reset conversation</button></div><div class="examples"><span>TRY:</span><button data-example="12 + 5">12 + 5</button><button data-example="(1/3) + (1/6)">(1/3) + (1/6)</button><button data-example="2x + 3 = 11">2x + 3 = 11</button><button data-example="Mia has three apples and gets five more. How many altogether?">Word problem: addition</button><button data-example="24 stickers are shared equally among 6 children. How many each?">Word problem: division</button><button data-example="/graph y=x^2">Graph: y = x²</button><button data-example="/graph sin(x)">Graph: sin(x)</button></div>')}
 ${card(`<div class="eyebrow">MATH TOOLS</div><h2>Use a math tool</h2><p class="muted">Tools perform a supported operation locally. Try <code>/graph y=x^2</code>, <code>/graph sin(x)</code>, or <code>/graph 1/(x)</code>. Graph syntax supports x, pi, e, +, −, ×, ÷, powers, parentheses, and sin, cos, tan, sqrt, abs, ln, log, exp.</p><div class="examples"><button type="button" data-topic-command="/graph y=x^2">/graph y=x^2</button><button type="button" data-topic-command="/graph sin(x)">/graph sin(x)</button><button type="button" data-topic-command="/calc 3^4">/calc 3^4</button><button type="button" data-topic-command="/table x^2 -2 2 1">/table x^2 -2 2 1</button><button type="button" data-topic-command="/derivative x^2 at 3">/derivative x^2 at 3</button><button type="button" data-topic-command="/integral x^2 from 0 to 2">/integral x^2 from 0 to 2</button><button type="button" data-topic-command="/quadratic 1 -3 2">/quadratic 1 -3 2</button><button type="button" data-topic-command="/system 2 1 1 -1 5 1">/system 2 1 1 -1 5 1</button></div><div class="eyebrow">TOPIC COMMANDS</div><h2>Open a topic reference</h2><p class="muted">Use a command to view a topic outline. Planned topics are not yet supported by the deterministic solver.</p><div class="examples topic-command-list"><button type="button" data-topic-command="/help">/help</button><button type="button" data-topic-command="/topics">/topics</button>${topics.map(topic=>`<button type="button" data-topic-command="${topic.command}">${topic.command}</button>`).join('')}</div>`)}
 ${card('<div class="eyebrow">SUPPORTED OPERATIONS</div><h2>Current engine boundaries</h2><div class="capability-list"><div><b>Arithmetic</b><span class="tag available">SUPPORTED</span></div><div><b>Linear equations in x</b><span class="tag available">LIMITED</span></div><div><b>Symbolic algebra</b><span class="tag planned">NOT SUPPORTED</span></div><div><b>Calculus and proofs</b><span class="tag planned">NOT SUPPORTED</span></div></div><details class="input-contract"><summary>Supported and unsupported input formats</summary><p><b>Arithmetic:</b> numbers (including decimals and scientific notation), parentheses, unary signs, +, −, *, /, ×, ÷ and ^. Write fractions as division (1/2). Numeric roots may use fractional powers such as 9^(1/2).</p><p><b>Linear equations:</b> one equation with variable x, including 2x + 3 = 11, x/2 = 3 and 2(x + 1) = 10. Uppercase X is accepted.</p><p><b>Unsupported by this parser:</b> function names in ordinary arithmetic, other variables, systems, nonlinear equations (x^2 = 4), symbolic radicals, complex results, proofs and general symbolic algebra. Use a named tool only when it explicitly supports the requested operation.</p><p>Input limit: 240 characters / 120 tokens. Invalid, malformed or unsupported equations are identified; ULTRON does not guess their solutions. Conversational mode gives hints and withholds final answers.</p><p><a href="./docs/MATH_AGENT_INPUTS.md" target="_blank" rel="noopener noreferrer">Full Math Agent input specification ↗</a></p></details>','compact-panel')}`;
=======
 return `${heading('MATHEMATICAL WORKSPACE / STAGE 1','Math Agent','Direct-answer browser workspace. Explicit slash commands run supported deterministic tools; ordinary questions are computed and answered directly. Unsupported input is rejected rather than guessed.','<span class="status-pill">LOCAL · DETERMINISTIC</span>')}
 ${card('<div class="eyebrow">CONVERSATIONAL MATHEMATICS / STAGE 1</div><h2>Talk through a maths question</h2><p class="muted">ULTRON automatically routes your question to the right math tool — arithmetic, linear equations, word problems, or graphing — and gives the direct answer. No slash commands needed.</p><div class="chat-log" id="chat-log" aria-live="polite"><div class="chat-message system-message">Try a word problem: <b>Mia has three apples and gets five more. How many altogether?</b> Or enter 12 + 5 or 2x + 3 = 11.</div></div><label class="field-label" for="agent-input">Your message</label><textarea id="agent-input" rows="3" maxlength="240" placeholder="Example: Mia has three apples and gets five more. How many altogether?"></textarea><div class="agent-actions"><button class="primary-button" id="agent-send">Send</button><button class="outline-button" id="agent-reset">Reset conversation</button></div><div class="examples"><span>TRY:</span><button data-example="12 + 5">12 + 5</button><button data-example="(1/3) + (1/6)">(1/3) + (1/6)</button><button data-example="2x + 3 = 11">2x + 3 = 11</button><button data-example="Mia has three apples and gets five more. How many altogether?">Word problem: addition</button><button data-example="24 stickers are shared equally among 6 children. How many each?">Word problem: division</button><button data-example="/graph y=x^2">Graph: y = x²</button><button data-example="/graph sin(x)">Graph: sin(x)</button></div>')}
 ${card(`<div class="eyebrow">MATH TOOLS</div><h2>Use a math tool</h2><p class="muted">Tools perform a supported operation locally. Try <code>/graph y=x^2</code>, <code>/graph sin(x)</code>, or <code>/graph 1/(x)</code>. Graph syntax supports x, pi, e, +, −, ×, ÷, powers, parentheses, and sin, cos, tan, sqrt, abs, ln, log, exp.</p><div class="examples"><button type="button" data-topic-command="/graph y=x^2">/graph y=x^2</button><button type="button" data-topic-command="/graph sin(x)">/graph sin(x)</button><button type="button" data-topic-command="/calc 3^4">/calc 3^4</button><button type="button" data-topic-command="/table x^2 -2 2 1">/table x^2 -2 2 1</button><button type="button" data-topic-command="/derivative x^2 at 3">/derivative x^2 at 3</button><button type="button" data-topic-command="/integral x^2 from 0 to 2">/integral x^2 from 0 to 2</button><button type="button" data-topic-command="/quadratic 1 -3 2">/quadratic 1 -3 2</button><button type="button" data-topic-command="/system 2 1 1 -1 5 1">/system 2 1 1 -1 5 1</button></div><div class="eyebrow">TOPIC COMMANDS</div><h2>Open a topic reference</h2><p class="muted">Use a command to view a topic outline. Planned topics are not yet supported by the deterministic solver.</p><div class="examples topic-command-list"><button type="button" data-topic-command="/help">/help</button><button type="button" data-topic-command="/topics">/topics</button>${topics.map(topic=>`<button type="button" data-topic-command="${topic.command}">${topic.command}</button>`).join('')}</div>`)}
 ${card('<div class="eyebrow">SUPPORTED OPERATIONS</div><h2>Current engine boundaries</h2><div class="capability-list"><div><b>Arithmetic</b><span class="tag available">SUPPORTED</span></div><div><b>Linear equations in x</b><span class="tag available">LIMITED</span></div><div><b>Symbolic algebra</b><span class="tag planned">NOT SUPPORTED</span></div><div><b>Calculus and proofs</b><span class="tag planned">NOT SUPPORTED</span></div></div><details class="input-contract"><summary>Supported and unsupported input formats</summary><p><b>Arithmetic:</b> numbers (including decimals and scientific notation), parentheses, unary signs, +, −, *, /, ×, ÷ and ^. Write fractions as division (1/2). Numeric roots may use fractional powers such as 9^(1/2).</p><p><b>Linear equations:</b> one equation with variable x, including 2x + 3 = 11, x/2 = 3 and 2(x + 1) = 10. Uppercase X is accepted.</p><p><b>Unsupported by this parser:</b> function names in ordinary arithmetic, other variables, systems, nonlinear equations (x^2 = 4), symbolic radicals, complex results, proofs and general symbolic algebra. Use a named tool only when it explicitly supports the requested operation.</p><p>Input limit: 240 characters / 120 tokens. Invalid, malformed or unsupported equations are identified; ULTRON does not guess their solutions. Conversational mode computes and gives direct answers.</p><p><a href="./docs/MATH_AGENT_INPUTS.md" target="_blank" rel="noopener noreferrer">Full Math Agent input specification ↗</a></p></details>','compact-panel')}`;
>>>>>>> arena/97bfe80c-ultron
}
function renderServers(){
 return `${heading('INFRASTRUCTURE / ORDERED ROTATION','Free compute servers','Provider directory is informational only. This page cannot start or control training.','<button class="outline-button" id="servers-refresh">↻ Refresh</button>')}
 <div id="server-alert" class="warning-banner" role="status">Loading provider directory…</div>
 ${card('<div class="eyebrow">ORDERED ROTATION</div><h2>Provider directory</h2><p class="muted">The directory is loaded from servers.json. Availability and free-tier terms can change; verify current provider terms directly before use.</p><div id="server-list" class="empty-state"><span>⌁</span><b>Checking directory</b><p>Provider information has not been verified yet.</p></div>')}
 ${card('<div class="eyebrow">EXECUTION SAFETY</div><h2>Informational only</h2><p class="muted">The public website does not authenticate with providers, submit jobs, allocate hosted memory or run training. No provider should be used until its terms and integration are independently verified.</p><span class="status-pill">REMOTE EXECUTION DISABLED</span>')}`;
}

function renderTraining(){
 return `${heading('TRAINING CONTROL / PRE-TRAINING GATE','Training control','Generic public status and readiness snapshot. This page does not launch jobs, generate training data or mutate checkpoints.','<span class="status-pill">EXECUTION DISABLED</span>')}
 <div class="status-grid">
 ${[['MODEL CONFIGURATION','61.8M TRAINABLE','Configured foundation model: 61,826,048 trainable / 63,400,451 total parameters. No trained weights are published in this repository.'],['TRAINING DATA','NOT COMMITTED','Generator v0.4.0 has eight narrow exact-synthetic topics; no training corpus is committed to this repository.'],['RUNTIME','NOT CONNECTED','Colab is listed for future manual use only. No provider session is connected.'],['CHECKPOINT','NONE PUBLISHED','No trained checkpoint or optimizer state is published here; checkpoint code is covered by tests only.']].map(([a,b,c])=>card(`<div class="mini-label">${a}</div><strong class="status-value">${b}</strong><p>${c}</p>`,'status-card')).join('')}
 </div>
 ${card('<div class="eyebrow">GENERIC SERVICE STATUS</div><h2>Runtime status</h2><p class="muted">This requests only the generic public_status action. It does not authenticate, inspect owner records, or start/stop a job.</p><div class="capability-list"><div><b>Control plane</b><span class="tag planned" id="training-control-plane">CHECKING</span></div><div><b>Model status</b><span class="tag planned" id="training-model-status">UNKNOWN</span></div><div><b>Training enabled</b><span class="tag planned" id="training-enabled-status">CHECKING</span></div><div><b>Remote execution</b><span class="tag planned" id="training-remote-status">CHECKING</span></div><p class="muted small" id="training-status-checked">Last checked: pending</p></div><button class="outline-button" id="training-status-refresh" type="button">Refresh status</button><p class="muted small" id="training-status-feedback" role="status">No user-specific job history is displayed.</p>')}
 ${card('<div class="eyebrow">PRE-TRAINING GATE</div><h2>Outstanding readiness checks</h2><div class="capability-list"><div><b>Owner iPad Safari acceptance</b><span class="tag planned">OWNER TEST</span></div><div><b>Supabase leaked-password protection</b><span class="tag planned">OWNER SETTING</span></div><div><b>Clean Colab runtime and checkpoint transfer</b><span class="tag planned">OWNER TEST</span></div><div><b>Sampler restoration and clean-runtime equivalence</b><span class="tag planned">NOT PROVEN</span></div><div><b>Formal proof checking and broader university mathematics</b><span class="tag planned">INCOMPLETE</span></div></div>')}
 ${card('<div class="eyebrow">NO JOB CONTROLS</div><h2>No job controls</h2><p class="muted">This account-free website shows generic status only. It exposes no Start, Pause, Stop, Resume, Save checkpoint, pairing, or account-specific job-history controls. Training remains disabled; any future training requires a separate authorization and readiness review.</p><div class="agent-actions"><button class="outline-button" data-page="servers" type="button">View provider directory →</button></div><div class="warning-banner">No training, bulk data generation, remote job submission, pairing, or checkpoint mutation is available from this frontend.</div>')}
 ${card('<div class="eyebrow">RESOURCE PREFERENCE</div><h2>Workload budget</h2><p class="muted">The RAM slider in Settings is a saved preference only. It does not allocate physical RAM or change a hosted runtime.</p><button class="outline-button" data-page="settings" type="button">Open workload settings →</button>')}`;
}
function renderBackend(){
 const audit=supabaseBackendAudit;
 const rows=audit.services.map(service=>`<div class="capability-list"><div><b>${esc(service.name)}</b><span class="tag ${service.state==='active'?'available':'planned'}">${esc(service.label)}</span></div><p class="muted">${esc(service.detail)}</p></div>`).join('');
 const blockers=audit.blockers.map(item=>`<div class="warning-banner">${esc(item)}</div>`).join('');
 return `${heading('BACKEND / INTEGRATION AUDIT','Supabase backend','Live public status check, with private records and owner-only actions kept outside the public website.','<button class="outline-button" id="supabase-refresh" type="button">↻ Refresh status</button>')}
 <div class="status-grid">
 ${card('<div class="mini-label">PROJECT AUDIT</div><strong class="status-value">ACTIVE</strong><p>ultron-memory · ap-south-1 · project status checked 28 Nov 2026. Security advisor warnings remain outstanding.</p>','status-card')}
 ${card('<div class="mini-label">SERVICE STATUS API</div><strong class="status-value" id="supabase-status">CHECKING</strong><p id="supabase-status-detail">Requesting generic read-only service state…</p><p class="muted small" id="supabase-status-checked">Last checked: pending</p>','status-card')}
 
 ${card('<div class="mini-label">TRAINING CONTROL</div><strong class="status-value">GENERIC STATUS</strong><p>This site requests generic service state only. It exposes no job, checkpoint, pairing, or account-specific controls.</p>','status-card')}
 </div>
 ${card('<div class="eyebrow">DEPLOYED EDGE FUNCTIONS</div><h2>Service boundaries</h2>'+rows)}
 ${card('<div class="eyebrow">BACKEND SECURITY AUDIT</div><h2>Items kept outside the public frontend</h2>'+blockers)}
 ${card('<div class="eyebrow">ACCOUNT-FREE WEBSITE CONTRACT</div><h2>Account-free public website</h2><p class="muted">The website requires no login or sign-up. It calls only the training-control public_status action for generic read-only status. No owner sign-in route, account-specific training history, checkpoint controls, or pairing controls are exposed in the browser.</p><p class="muted small">Private Supabase records remain protected server-side and are not accessed by this static website. The Memory Vault uses IndexedDB on this device; it does not require an account or cloud sync.</p><span class="status-pill">TRAINING DISABLED · REMOTE EXECUTION DISABLED</span>')}`;
}
function renderSettings(){
 const level=normalizeMemoryPreference(safeGet('ultron-memory-level','6'));
 return `${heading('DEVICE MEMORY SETTINGS','Settings','Local interface preferences. No account is required.')}
 ${card('<div class="eyebrow">DEVICE MEMORY SETTINGS</div><h2>Requested workload memory budget</h2><p class="muted">Choose a target memory budget to include in a future approved runtime configuration. This is a requested setting only: ULTRON does not reserve physical RAM, set a device limit, or guarantee that a hosted runtime provides this amount.</p><div class="memory-box"><div class="memory-heading"><b>Requested workload budget</b><strong id="memory-value">'+level+' GiB</strong></div><input class="memory-slider" id="memory-slider" type="range" min="2" max="10" step="1" value="'+level+'" aria-label="Requested workload memory budget in GiB" aria-valuetext="'+level+' GiB requested"><div class="slider-labels"><span>2 GiB · Lower request</span><span>10 GiB · Higher request</span></div></div><button class="outline-button" id="export-runtime-config" type="button">Export runtime config (JSON)</button><div class="warning-banner">Saved in this browser only. This preference is not connected to remote training or hosted-runner memory controls.</div><p class="muted small">A future approved runtime would need to translate this preference into safe batch sizes and memory-aware settings. The slider does not change physical RAM or GPU VRAM today.</p>')}
 ${card('<div class="eyebrow">LOCAL DATA</div><h2>Browser storage</h2><p class="muted">Interface preferences and a legacy practice counter are stored locally on this device when browser storage is available.</p><button class="outline-button" id="clear-local">Clear local preferences and legacy counter</button><p id="settings-result" class="muted" role="status"></p>')}`;
}
function renderMemory(){
 return `${heading('LOCAL-FIRST STORAGE / DEVICE MEMORY','Memory vault','Previously saved learning attempts are stored in this browser using IndexedDB. It is not uploaded to Supabase and does not sync between devices automatically.')}
 <div class="status-grid" id="memory-summary"><article class="panel status-card"><div class="mini-label">EXPERIENCES</div><strong class="status-value" id="memory-experiences">—</strong><p>Saved learning attempts</p></article><article class="panel status-card"><div class="mini-label">MISTAKES</div><strong class="status-value" id="memory-mistakes">—</strong><p>Incorrect attempts for review</p></article><article class="panel status-card"><div class="mini-label">KNOWLEDGE</div><strong class="status-value" id="memory-knowledge">—</strong><p>Reserved for future verified concepts</p></article></div>
 ${card('<div class="eyebrow">DEVICE HISTORY</div><h2>Recent experiences</h2><p class="muted">History stays on this device and browser profile. Browser storage limits still apply; export backups periodically if you want to move the history to another device.</p><div id="memory-history" class="empty-state"><span>⌁</span><b>Loading local memory</b></div>')}
 ${card('<div class="eyebrow">MISTAKE REVIEW</div><h2>Recent mistakes</h2><p class="muted">Incorrect practice attempts are kept separately so they can be reviewed. These records remain on this browser.</p><div id="memory-mistake-history" class="empty-state"><span>⌁</span><b>Loading mistakes</b></div>')}
 ${card('<div class="eyebrow">PORTABILITY &amp; CONTROL</div><h2>Backup and restore</h2><p class="muted">Export creates a JSON backup you can save and later import on another device. The backup may contain your entered practice content, so store it somewhere private. Import merges records by ID; it does not erase existing records.</p><div class="agent-actions"><button class="primary-button" id="memory-export" type="button">Export memory backup</button><label class="outline-button file-button" for="memory-import-file">Import backup</label><input id="memory-import-file" type="file" accept="application/json,.json" hidden><button class="outline-button" id="memory-clear" type="button">Clear all local memory</button></div><p id="memory-feedback" class="muted small" role="status"></p>')}
 ${card('<div class="eyebrow">PRIVACY BOUNDARY</div><h2>Local memory vs. Supabase</h2><p class="muted">Supabase memory tables remain private and are not accessed by this static website. The vault uses IndexedDB locally; no account or cloud sync is required, and no public RLS policy has been weakened.</p><span class="status-pill">NO LOGIN · NO CLOUD SYNC</span>')}`;
}

function renderCodeStats(){
 return `${heading('PROJECT METRICS / SOURCE INVENTORY','Code Statistics','Measured source-code line counts from tracked project files. This page does not count model parameters or training data.')}
 ${card('<div class="eyebrow">REPOSITORY SNAPSHOT</div><h2>Source inventory</h2><p class="muted" id="code-stats-status" role="status">Loading the committed statistics snapshot…</p><div class="status-grid code-stat-summary" id="code-stats-summary"><article class="panel status-card"><div class="mini-label">SOURCE LINES</div><strong class="status-value">—</strong></article></div>')}
 ${card('<div class="eyebrow">LANGUAGE BREAKDOWN</div><h2>Lines by language</h2><div class="table-scroll"><table class="code-stats-table"><thead><tr><th scope="col">Language</th><th scope="col">Files</th><th scope="col">Code</th><th scope="col">Comments</th><th scope="col">Blank</th><th scope="col">Total</th></tr></thead><tbody id="code-stats-languages"><tr><td colspan="6">Waiting for statistics…</td></tr></tbody></table></div>')}
 ${card('<div class="eyebrow">COUNTING METHOD</div><h2>What is included</h2><ul class="feature-list"><li>Tracked source files: Python, JavaScript, TypeScript, HTML, CSS/SCSS and Shell.</li><li>Includes tests and development tools.</li><li>Excludes dependency folders, generated/bundled files, caches and build output.</li><li>Comment counts use full-line comment heuristics; inline comments remain code. String/docstring contexts are not parsed.</li><li>A terminal newline does not create an extra blank line.</li></ul><p class="muted small">These are source-line statistics, not a measure of project quality, model size, or trained capability.</p>')}`;
}
async function loadCodeStats(){
 const status=document.querySelector('#code-stats-status');
 try{
  const response=await fetch('./code-stats.json',{cache:'no-store'});
  if(!response.ok)throw new Error('Statistics snapshot returned HTTP '+response.status);
  const stats=await response.json();
  const keys=['total_lines','code_lines','comment_lines','blank_lines','file_count'];
  if(stats.schema_version!==1||keys.some(key=>!Number.isSafeInteger(stats[key])||stats[key]<0)||!Array.isArray(stats.languages))throw new Error('Statistics snapshot has an invalid schema.');
  const format=value=>new Intl.NumberFormat().format(value);
  const summary=document.querySelector('#code-stats-summary');
  summary.replaceChildren();
  for(const [label,key,description] of [
   ['SOURCE LINES','total_lines','All included source lines'],
   ['CODE LINES','code_lines','Nonblank, non-comment lines'],
   ['COMMENT LINES','comment_lines','Full-line comments'],
   ['BLANK LINES','blank_lines','Whitespace-only lines'],
   ['SOURCE FILES','file_count','Included tracked files']
  ]){
   const article=document.createElement('article');article.className='panel status-card';
   const mini=document.createElement('div');mini.className='mini-label';mini.textContent=label;
   const value=document.createElement('strong');value.className='status-value';value.textContent=format(stats[key]);
   const note=document.createElement('p');note.textContent=description;
   article.append(mini,value,note);summary.append(article);
  }
  const tbody=document.querySelector('#code-stats-languages');tbody.replaceChildren();
  for(const item of stats.languages){
   if(!item||typeof item.language!=='string'||keys.slice(0,4).some(key=>!Number.isSafeInteger(item[key])||item[key]<0)||!Number.isSafeInteger(item.files)||item.files<0)throw new Error('Language entry has an invalid schema.');
   const row=document.createElement('tr');
   for(const value of [item.language,format(item.files),format(item.code_lines),format(item.comment_lines),format(item.blank_lines),format(item.total_lines)]){
    const cell=document.createElement('td');cell.textContent=value;row.append(cell);
   }
   tbody.append(row);
  }
  status.textContent='Snapshot verified · '+format(stats.file_count)+' tracked source files included.';
 }catch(error){
  status.textContent='Statistics unavailable: '+(error?.message||String(error));
  const tbody=document.querySelector('#code-stats-languages');tbody.replaceChildren();
  const row=document.createElement('tr'),cell=document.createElement('td');cell.colSpan=6;cell.textContent='The statistics snapshot could not be loaded. Refresh the page or report this error.';row.append(cell);tbody.append(row);
 }
}
function render(page){return ({overview:renderOverview,learning:renderLearning,agent:renderAgent,memory:renderMemory,servers:renderServers,training:renderTraining,backend:renderBackend,'code-stats':renderCodeStats,settings:renderSettings})[page]();}
function addChat(role,text,extra=''){const node=document.createElement('div');node.className='chat-message '+(role==='user'?'user-message':'system-message');const label=document.createElement('b');label.textContent=role==='user'?'YOU':'ULTRON';const body=document.createElement('p');body.textContent=text;node.append(label,body);if(extra){const detail=document.createElement('small');detail.textContent=extra;node.append(detail);}const log=document.querySelector('#chat-log');log.append(node);log.scrollTop=log.scrollHeight;return node;}
function attachSaveButton(node,prompt,answer,explanation){const button=document.createElement('button');button.type='button';button.className='outline-button memory-save-button';button.textContent='Save to memory';button.addEventListener('click',async()=>{button.disabled=true;button.textContent='Saving…';try{await saveExperience({prompt,answer,correct:true,topic:'Math Agent',explanation});button.textContent='Saved locally';button.title='Saved in this browser’s ULTRON Memory Vault';}catch(error){button.disabled=false;button.textContent='Retry save';button.title=error.message||'Local memory save failed';}});node.append(button);}

function runAgentCommand(raw){
 if(!raw.startsWith('/'))return false;
 const command=raw.trim().split(/\s+/)[0].toLowerCase();
 if(command==='/help'||command==='/menu'||command==='/commands'||command==='/tools'){
  const list=[...mathToolHelp().split('\n'),...topics.map(topic=>topic.command+' — '+topic.name)];
<<<<<<< HEAD
  addChat('assistant','ULTRON Math Agent commands:\n'+list.join('\n')+'\n\nOrdinary questions receive hints and step checks, not final answers. Calculator, graph and numerical commands run only when explicitly typed; they are tools for a specific step, not automatic word-problem answers.','LOCAL COMMAND DIRECTORY');
=======
  addChat('assistant','ULTRON Math Agent commands:\n'+list.join('\n')+'\n\nOrdinary questions are computed and answered directly. Calculator, graph and numerical commands run only when explicitly typed; they are tools for a specific step, not automatic word-problem answers.','LOCAL COMMAND DIRECTORY');
>>>>>>> arena/97bfe80c-ultron
  return true;
 }
 if(command==='/status'){
  addChat('assistant','Math Agent status: arithmetic and linear equations use the deterministic math engine; graphing and registered calculator tools execute locally. Numerical derivative/integral results are approximations. Unsupported topics are not claimed as solved.','LOCAL · NO AI API · TRAINING DISABLED');
  return true;
 }
 if(command==='/topics'){
  addChat('assistant','Mathematics topic commands:\n'+topics.map(topic=>topic.command+' — '+topic.name+' ['+topic.level+']').join('\n'),'Topic status reflects the current roadmap.');
  return true;
 }
 if(command==='/graph'){
  const expression=raw.trim().slice(command.length).trim();
  if(!expression){addChat('assistant','Usage: /graph <function>\nExamples: /graph y=x^2 · /graph sin(x) · /graph sqrt(abs(x))','LOCAL GRAPH TOOL');return true;}
  try{const node=addChat('assistant','Graph generated for '+expression,'LOCAL FUNCTION PLOT · 600 SAMPLE POINTS · NO API');node.insertAdjacentHTML('beforeend',createGraphSvg(expression));}
  catch(error){addChat('assistant','Graph error: '+error.message,'Check the function syntax and supported functions.');}
  return true;
 }

 const mathTool=executeMathToolCommand(raw);
 if(mathTool.handled){addChat('assistant',mathTool.output,mathTool.detail);return true;}
 const topic=topics.find(item=>item.command===command);
 if(topic){
  const availability=topic.level==='AVAILABLE'?'AVAILABLE FOUNDATION':'PLANNED · NOT SOLVER-SUPPORTED';
  const reply=topic.name+' ['+availability+']\n\n'+topic.intro+'\n\nCore idea: '+topic.formula+'\nExample: '+topic.example+'\nPrerequisite: '+topic.prereq+'\n\nThis is a topic reference, not a claim that ULTRON can solve every problem in this topic.';
  addChat('assistant',reply,'TOPIC REFERENCE · '+topic.command);
  return true;
 }
 addChat('assistant','Unknown command: '+command+'. Type /help to see available Math Agent commands.','Command not recognized.');
 return true;
}

function answerAgent(){
 const input=document.querySelector('#agent-input');const raw=input.value.trim();if(!raw)return;
 addChat('user',raw);input.value='';
<<<<<<< HEAD
 // Explicit slash commands are tools the learner chooses to invoke. Ordinary
 // questions are handled in guided mode and never auto-reveal the final result.
 if(runAgentCommand(raw))return;
 const wordProblem=parseWordProblem(raw);
 if(wordProblem.kind==='solved'){
  const hint={
   addition:'Hint: identify the two quantities being combined. Write an addition expression, then calculate it yourself.',
   subtraction:'Hint: identify the starting amount and the amount removed or the difference requested. Set up a subtraction expression.',
   multiplication:'Hint: look for equal groups or “each”/“per”. Write the number of groups × amount in each group.',
   division:'Hint: identify the total and how many equal groups (or the size of each group). Choose the matching division setup.'
  }[wordProblem.operation]||'Hint: underline the known quantities and identify what the question asks you to find';
  addChat('assistant','Let’s solve it together. '+hint+'\n\nTry the first calculation and send me your answer. I’ll check your work and give the next hint without jumping straight to the final answer.','GUIDED LEARNING · ANSWER WITHHELD');
  return;
 }
 const equation=raw.match(/(?:solve\s+)?([0-9xX+*/().\s^=-]+=[0-9xX+*/().\s^=-]+)/i);
 const expression=raw.replace(/^(what is|calculate|compute)\s+/i,'').replace(/[?]$/,'').trim();
 if(equation){
  try{
   // Parse only to confirm the supported equation grammar; keep tutor mode answer-withheld.
   solveLinearEquation(equation[1]);
  }catch(error){
   addChat('assistant','I can’t solve this equation with the current linear-x engine: '+error.message+'\n\nSupported: one linear variable x, constants, parentheses, and multiplication or division by constants. Nonlinear and multi-variable equations are unsupported. I will not guess a solution.','UNSUPPORTED EQUATION · NO ANSWER FABRICATED');
   return;
  }
  addChat('assistant','Let’s solve this step by step. First, simplify each side and collect the terms containing x on one side. Then isolate x by undoing the remaining operation.\n\nTry that first step and tell me what equation you get; I’ll check it.','GUIDED EQUATION MODE · FINAL VALUE WITHHELD');
  return;
 }
 if(raw.includes('=')){
  addChat('assistant','I can’t parse this as a supported equation. The current equation solver accepts one equals sign and one linear variable x. I will not invent a result.','UNSUPPORTED EQUATION · NO ANSWER FABRICATED');
  return;
 }
 if(/^[0-9+*/().\s^×÷−-]+$/.test(expression)){
  addChat('assistant','I’ll help you work it out rather than give the result immediately.\n\n1. Follow the order of operations: parentheses, powers, multiplication/division, then addition/subtraction.\n2. Calculate the first operation you can do.\n\nSend me your intermediate result and I’ll check it.','GUIDED CALCULATION · FINAL RESULT WITHHELD');
  return;
 }
 addChat('assistant','I’ll act as a tutor, not an answer key. Tell me what you have tried or which step is confusing, and I’ll give a hint, check your work, or explain the next step without revealing the final answer immediately. Unsupported requests are not guessed.','GUIDED LEARNING · TRY FIRST');
}
=======
 // Automatic tool routing: strip a leading slash command (e.g. "/calc 12 + 5" -> "12 + 5")
 // so users never need to type slash prefixes. Every input flows through the same
 // deterministic tools: graphing, word problems, linear equations, arithmetic.
 let query=raw;
 const slashMatch=query.match(/^\/(\w+)\s+(.*)$/);
 if(slashMatch){query=slashMatch[2];}

 // Graphing: explicit graph/plot keyword
 if(/^(graph|plot)\b/i.test(query)||raw.startsWith('/graph')||raw.startsWith('/plot')){
   const expression=query.replace(/^(graph|plot)\s*/i,'').trim();
   if(!expression){addChat('assistant','Usage: graph <function>. Example: graph y=x^2','GRAPH TOOL');return;}
   try{const node=addChat('assistant','Graph generated for '+expression,'LOCAL FUNCTION PLOT · 600 SAMPLE POINTS · NO API');node.insertAdjacentHTML('beforeend',createGraphSvg(expression));}
   catch(error){addChat('assistant','Graph error: '+error.message,'Check the function syntax and supported functions.');}
   return;
 }

 // Word problems: automatic detection
 const wordProblem=parseWordProblem(query);
 if(wordProblem.kind==='solved'){
   addChat('assistant',wordProblem.expression+' = '+wordProblem.result+'. '+wordProblem.explanation,'WORD PROBLEM · DIRECT ANSWER');
   return;
 }

 // Linear equations: automatic detection
 const equation=query.match(/^(?:solve\s+)?([0-9xX+*/().\s^=-]+=[0-9xX+*/().\s^=-]+)$/i);
 if(equation){
   try{
     const result=solveLinearEquation(equation[1]);
     if(result.kind==='unique')addChat('assistant','x = '+result.value,'LINEAR EQUATION · DIRECT ANSWER');
     else if(result.kind==='all-real')addChat('assistant','All real numbers satisfy this equation.','LINEAR EQUATION · DIRECT ANSWER');
     else addChat('assistant','No real number satisfies this equation.','LINEAR EQUATION · DIRECT ANSWER');
   }catch(error){
     addChat('assistant',"I can't solve this equation with the current linear-x engine: "+error.message,'LINEAR EQUATION · UNSUPPORTED');
   }
   return;
 }

 if(query.includes('=')){
   addChat('assistant',"I can't parse this as a supported equation. The current equation solver accepts one equals sign and one linear variable x. I will not invent a result.",'UNSUPPORTED EQUATION · NO ANSWER FABRICATED');
   return;
 }

 // Arithmetic expressions: automatic detection
 if(/^[0-9+*/().\s^×÷−-]+$/.test(query)){
   try{
     const value=evaluateExpression(query);
     addChat('assistant',query+' = '+value,'ARITHMETIC · DIRECT ANSWER');
   }catch(error){
     addChat('assistant',"I can't calculate that expression: "+error.message,'ARITHMETIC · UNSUPPORTED');
   }
   return;
 }

 // Fallback: try as plain expression, then as equation
 try{
   const value=evaluateExpression(query);
   addChat('assistant',query+' = '+value,'ARITHMETIC · DIRECT ANSWER');
   return;
 }catch{/* fall through to equation attempt */}
 const eqMatch=query.match(/^([0-9xX+*/().\s^=-]+=[0-9xX+*/().\s^=-]+)$/i);
 if(eqMatch){
   try{
     const result=solveLinearEquation(eqMatch[1]);
     if(result.kind==='unique')addChat('assistant','x = '+result.value,'LINEAR EQUATION · DIRECT ANSWER');
     else if(result.kind==='all-real')addChat('assistant','All real numbers satisfy this equation.','LINEAR EQUATION · DIRECT ANSWER');
     else addChat('assistant','No real number satisfies this equation.','LINEAR EQUATION · DIRECT ANSWER');
   }catch(error){
     addChat('assistant',"I can't solve that equation: "+error.message,'LINEAR EQUATION · UNSUPPORTED');
   }
   return;
 }

 addChat("assistant","I can't answer that question with the supported math tools. Try an arithmetic expression (e.g. 12 + 5), a linear equation in x (e.g. 2x + 3 = 11), a word problem, or a graph command (e.g. graph y=x^2).","UNSUPPORTED INPUT · NO ANSWER FABRICATED");
}

>>>>>>> arena/97bfe80c-ultron
function bindLearning(){
 const detail=document.querySelector('#topic-detail');
 content.querySelectorAll('[data-topic-index]').forEach(button=>button.addEventListener('click',()=>{
  const index=Number(button.dataset.topicIndex);const topic=topics[index];if(!topic)return;
  content.querySelectorAll('[data-topic-index]').forEach(item=>item.setAttribute('aria-pressed',String(item===button)));
  detail.innerHTML=`<div class="eyebrow">${esc(topic.level==='AVAILABLE'?'AVAILABLE FOUNDATION':'ROADMAP TOPIC')}</div><h3>${esc(topic.symbol)} ${esc(topic.name)}</h3><p>${esc(topic.intro)}</p><p><b>Core idea:</b> ${esc(topic.formula)}</p><p><b>Example:</b> ${esc(topic.example)}</p><p class="muted">Prerequisite: ${esc(topic.prereq)}</p>`;
 }));
}
async function loadMemoryPage(){
 const feedback=document.querySelector('#memory-feedback');const history=document.querySelector('#memory-history');const mistakeHistory=document.querySelector('#memory-mistake-history');
 try{
  const summary=await getMemorySummary();
  for(const [key,id] of Object.entries({experiences:'memory-experiences',mistakes:'memory-mistakes',knowledge:'memory-knowledge'}))document.querySelector('#'+id).textContent=summary[key]??0;
  const [records,mistakes]=await Promise.all([listExperiences(50),listRecords('mistakes',30)]);
  const renderRecords=(items,empty)=>items.length?items.map(record=>`<div class="memory-record"><div><b>${esc(record.prompt||record.title||'Saved record')}</b><p>${esc(record.answer||record.explanation||'No answer recorded')} · ${esc(record.topic||'Uncategorized')}</p><small>${esc(new Date(record.createdAt||Date.now()).toLocaleString())}</small></div><span class="tag ${record.correct?'available':'planned'}">${record.correct?'CORRECT':'REVIEW'}</span></div>`).join(''):empty;
  history.innerHTML=renderRecords(records,'<div class="empty-state"><span>—</span><b>No experiences saved yet</b><p>Saved learning activity will appear here when available.</p></div>');
  mistakeHistory.innerHTML=renderRecords(mistakes,'<div class="empty-state"><span>✓</span><b>No mistakes saved</b><p>Incorrect practice attempts will appear here for review.</p></div>');
 }catch(error){const message=`<div class="empty-state"><span>!</span><b>Local memory unavailable</b><p>${esc(error.message)}</p></div>`;history.innerHTML=message;if(mistakeHistory)mistakeHistory.innerHTML=message;feedback.textContent='This browser may not support IndexedDB or may be in a restricted private-browsing context.';}
 document.querySelector('#memory-export').addEventListener('click',async()=>{
  try{const backup=await exportMemory();const blob=new Blob([JSON.stringify(backup,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const link=document.createElement('a');link.href=url;link.download='ultron-memory-backup.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);feedback.textContent='Memory backup prepared. Check your browser downloads.';}catch(error){feedback.textContent='Could not export memory: '+error.message;}
 });
 document.querySelector('#memory-import-file').addEventListener('change',async event=>{
  const file=event.target.files?.[0];if(!file)return;
  try{if(file.size>20*1024*1024)throw new Error('Backup file exceeds the 20 MB import limit.');const payload=JSON.parse(await file.text());const result=await importMemory(payload);feedback.textContent=`Imported ${result.imported} records. Refreshing memory view…`;navigate('memory');}catch(error){feedback.textContent='Import failed: '+error.message;}finally{event.target.value='';}
 });
 document.querySelector('#memory-clear').addEventListener('click',async()=>{
  if(!window.confirm('Permanently delete all ULTRON memory stored in this browser? Export a backup first if you may need these records.'))return;
  const button=document.querySelector('#memory-clear');button.disabled=true;
  try{await clearMemory();navigate('memory');}
  catch(error){feedback.textContent='Could not clear local memory: '+error.message;}
  finally{const current=document.querySelector('#memory-clear');if(current)current.disabled=false;}
 });
}
async function loadServers(){
 const alert=document.querySelector('#server-alert');const list=document.querySelector('#server-list');if(!alert||!list)return;
 alert.textContent='Loading provider directory…';list.innerHTML='<div class="empty-state"><span>⌁</span><b>Checking directory</b></div>';
 try{
  const response=await fetch('./servers.json',{cache:'no-store'});
  if(!response.ok)throw new Error(`Could not load servers.json (HTTP ${response.status})`);
  const data=validateProviderDirectory(await response.json());
  const entries=data.providers;
  alert.textContent='Provider directory loaded. Availability and terms still require direct verification.';
  list.innerHTML=entries.length?entries.map((item,i)=>{const url=typeof item.url==='string'&&/^https:\/\//i.test(item.url)?item.url:'';const label=String(item.status||'NOT VERIFIED');return `<div class="server-row"><span class="server-number">${i+1}</span><div><b>${esc(item.name||'Unnamed provider')}</b><p>${esc(item.description||item.capabilities||'No capability description supplied.')}</p><p>${esc(item.role||'Informational directory entry')}</p>${url?`<a class="server-link" href="${esc(url)}" target="_blank" rel="noopener noreferrer">Official provider site ↗</a>`:''}</div><span class="tag planned">${esc(label)}</span></div>`;}).join(''):'<div class="empty-state"><span>—</span><b>No providers listed</b><p>The directory contains no providers.</p></div>';
 }catch(error){alert.textContent=`Provider directory unavailable: ${error.message}. Provider terms metadata unavailable; verify current terms directly before using a provider.`;list.innerHTML='<div class="empty-state"><span>!</span><b>Provider directory unavailable</b><p>Check the deployed servers.json path and refresh. No provider is assumed available.</p></div>';}
}
function bind(page){
  if(page==='learning')bindLearning();
 if(page==='code-stats')loadCodeStats();
 if(page==='memory')loadMemoryPage();
 content.querySelectorAll('[data-page]').forEach(el=>el.addEventListener('click',()=>navigate(el.dataset.page)));
 if(page==='agent'){
  document.querySelector('#agent-send').addEventListener('click',answerAgent);
  document.querySelector('#agent-input').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();answerAgent();}});
  document.querySelector('#agent-reset').addEventListener('click',()=>{document.querySelector('#chat-log').innerHTML='<div class="chat-message system-message">Conversation reset. Enter a supported arithmetic expression or linear equation.</div>';});
  content.querySelectorAll('[data-example]').forEach(b=>b.addEventListener('click',()=>{document.querySelector('#agent-input').value=b.dataset.example;document.querySelector('#agent-input').focus();}));
  content.querySelectorAll('[data-topic-command]').forEach(button=>button.addEventListener('click',()=>{const input=document.querySelector('#agent-input');input.value=button.dataset.topicCommand;answerAgent();}));
 }
 if(page==='servers'){document.querySelector('#servers-refresh').addEventListener('click',loadServers);loadServers();}
 if(page==='training'){document.querySelector('#training-status-refresh').addEventListener('click',requestPublicStatus);startPublicStatusPolling();}
 if(page==='backend'){document.querySelector('#supabase-refresh').addEventListener('click',requestPublicStatus);startPublicStatusPolling();}
 if(page==='settings'){
  const slider=document.querySelector('#memory-slider');
  slider.setAttribute('aria-valuetext',slider.value+' GiB requested');
  slider.addEventListener('input',()=>{document.querySelector('#memory-value').textContent=slider.value+' GiB';slider.setAttribute('aria-valuetext',slider.value+' GiB requested');safeSet('ultron-memory-level',slider.value);});
  document.querySelector('#export-runtime-config').addEventListener('click',()=>{
   const config=createRuntimeConfig(Number(slider.value));
   const blob=new Blob([serializeRuntimeConfig(config)],{type:'application/json'});
   const url=URL.createObjectURL(blob);
   const link=document.createElement('a');
   link.href=url;
   link.download='ultron-runtime-config.json';
   document.body.append(link);
   link.click();
   link.remove();
   setTimeout(()=>URL.revokeObjectURL(url),1000);
   document.querySelector('#settings-result').textContent='Exported configuration only. It does not start training or connect a runtime.';
  });
  document.querySelector('#clear-local').addEventListener('click',()=>{try{['ultron-memory-level','ultron-practice-count','ultron-practice-index'].forEach(k=>localStorage.removeItem(k));document.querySelector('#memory-value').textContent='6 GiB';slider.value='6';slider.setAttribute('aria-valuetext','6 GiB requested');document.querySelector('#settings-result').textContent='Local preferences and practice count cleared.';}catch{document.querySelector('#settings-result').textContent='Browser storage is unavailable.';}});
 }
}
nav.addEventListener('click',e=>{const b=e.target.closest('[data-page]');if(b)navigate(b.dataset.page);});
const mobileMenu=document.querySelector('#mobile-menu');
const sidebar=document.querySelector('#sidebar');
mobileMenu.addEventListener('click',()=>{const open=sidebar.classList.toggle('open');mobileMenu.setAttribute('aria-expanded',String(open));});
document.addEventListener('keydown',event=>{if(event.key==='Escape'){sidebar.classList.remove('open');mobileMenu.setAttribute('aria-expanded','false');}});
document.addEventListener('pointerdown',event=>{if(!sidebar.contains(event.target)&&!mobileMenu.contains(event.target)){sidebar.classList.remove('open');mobileMenu.setAttribute('aria-expanded','false');}});
document.querySelector('#theme-toggle').addEventListener('click',()=>{const enabled=!document.body.classList.contains('soft-contrast');document.body.classList.toggle('soft-contrast',enabled);safeSet('ultron-soft-contrast',enabled?'1':'0');document.querySelector('#theme-toggle').setAttribute('aria-pressed',String(enabled));});
applyContrastPreference();
navigate(location.hash.slice(1)||'overview');
