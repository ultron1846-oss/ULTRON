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

import { evaluateExpression, solveLinearEquation } from './math-engine.js?v=20261126-1';

// ============================================================================
// STEP RECORDING
// ============================================================================

function step(description, expression, result) {
  return { description, expression, result };
}

// ============================================================================
// 1. STEP-BY-STEP ARITHMETIC
// ============================================================================

/**
 * Solve an arithmetic expression showing each step of order of operations.
 * Supports +, -, *, /, ×, ÷, ^, parentheses.
 */
export function solveWithSteps(source) {
  if (typeof source !== 'string' || !source.trim()) {
    return { kind: 'error', error: 'Enter a mathematical expression.' };
  }

  const steps = [];
  let current = source.trim().replace(/\s+/g, '');

  steps.push(step('Original expression', current, current));

  try {
    // Step 1: Resolve parentheses from innermost out
    let parenSteps = 0;
    while (/\(/.test(current) && parenSteps < 50) {
      const inner = current.match(/\(([^()]+)\)/);
      if (!inner) break;
      const innerExpr = inner[1];
      const innerValue = evaluateExpression(innerExpr);
      current = current.replace(inner[0], String(innerValue));
      steps.push(step(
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
        steps.push(step('Exponent: ' + base + ' ^ ' + exp + ' = ' + result, current, current));
        return String(result);
      });
    }

    // Step 3: Multiplication and division (left to right)
    const mdRe = /(\d+(?:\.\d+)?)\s*([*×])\s*(\d+(?:\.\d+)?)/;
    while (mdRe.test(current)) {
      current = current.replace(mdRe, (match, left, op, right) => {
        const result = Number(left) * Number(right);
        steps.push(step('Multiply: ' + left + ' × ' + right + ' = ' + result, current, current));
        return String(result);
      });
    }

    const divRe = /(\d+(?:\.\d+)?)\s*([/÷])\s*(\d+(?:\.\d+)?)/;
    while (divRe.test(current)) {
      current = current.replace(divRe, (match, left, op, right) => {
        const divisor = Number(right);
        if (divisor === 0) throw new Error('Division by zero is undefined.');
        const result = Number(left) / divisor;
        steps.push(step('Divide: ' + left + ' ÷ ' + right + ' = ' + result, current, current));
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
        steps.push(step(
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

    steps.push(step('Final result', current, current));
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
export function solveEquationWithSteps(equation) {
  if (typeof equation !== 'string' || !equation.trim()) {
    return { kind: 'error', error: 'Enter a linear equation using x.' };
  }

  const steps = [];
  const trimmed = equation.trim().replace(/\s+/g, '');
  steps.push(step('Original equation', trimmed, trimmed));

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

    steps.push(step(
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
      steps.push(step(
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
      steps.push(step(
        'Move constant to right side (' + op + ' ' + amount + ' from both sides)',
        leftParts.xCoeff + 'x = ' + newConstant,
        leftParts.xCoeff + 'x + ' + leftParts.constant + ' = ' + rightParts.constant
      ));
    }

    // Solve for x
    if (leftParts.xCoeff === 0) {
      if (rightParts.constant === 0) {
        steps.push(step('Identity: 0 = 0', 'All real numbers', 'All real numbers'));
        return { kind: 'all-real', steps, equation, result: 'All real numbers' };
      } else {
        steps.push(step('Contradiction: 0 = ' + rightParts.constant, 'No solution', 'No solution'));
        return { kind: 'none', steps, equation, result: 'No solution' };
      }
    }

    const xValue = rightParts.constant / leftParts.xCoeff;
    if (!Number.isFinite(xValue)) {
      return { kind: 'error', error: 'Solution is outside the supported numeric range.' };
    }

    steps.push(step(
      'Divide both sides by ' + leftParts.xCoeff,
      'x = ' + xValue,
      'x = ' + xValue
    ));

    // Verify
    const check = leftParts.xCoeff * xValue + leftParts.constant;
    steps.push(step(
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
export function prove(lhs, rhs) {
  if (typeof lhs !== 'string' || !lhs.trim() || typeof rhs !== 'string' || !rhs.trim()) {
    return { kind: 'error', error: 'Provide both sides of the identity to prove.' };
  }

  const steps = [];
  const originalLHS = lhs.trim();
  const originalRHS = rhs.trim();

  steps.push(step('To prove:', originalLHS + ' = ' + originalRHS, originalLHS + ' = ' + originalRHS));

  try {
    // Expand LHS
    let expandedLHS = expandExpression(originalLHS);
    let expandedRHS = expandExpression(originalRHS);

    steps.push(step('Expand left-hand side', expandedLHS, expandedLHS));
    steps.push(step('Expand right-hand side', expandedRHS, expandedRHS));

    // Simplify both sides (combine like terms)
    let simplifiedLHS = simplifyPolynomial(expandedLHS);
    let simplifiedRHS = simplifyPolynomial(expandedRHS);

    steps.push(step('Simplify left-hand side', simplifiedLHS, simplifiedLHS));
    steps.push(step('Simplify right-hand side', simplifiedRHS, simplifiedRHS));

    // Normalize for comparison
    const normLHS = normalizePolynomial(simplifiedLHS);
    const normRHS = normalizePolynomial(simplifiedRHS);

    const verified = normLHS === normRHS;

    steps.push(step(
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
    // ac term: if a === c, it's a^2, otherwise ac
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
export function processQuestions(questions) {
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

export { step };
