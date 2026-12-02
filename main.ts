// Nonogram solver: exact line solving by dynamic programming, propagation to a
// fixed point, full probing, and depth-first search branching on whole-line
// placements. Deterministic: every budget is counted in work (line solves and
// search nodes), never in wall-clock time, so two runs write identical bytes.
//
// A grid is an Int8Array, row-major: 0 unknown, 1 filled, 2 empty. Clues are
// arrays of block lengths, one per row (top to bottom) and per column (left to
// right); an empty line's clue is [].
//
// Method:
//  1. solveLine: for one line, a forward/backward feasibility DP over the
//     blocks decides, for every cell, whether it can be empty and whether it
//     can be filled in some placement consistent with the clue and the cells
//     already fixed. Cells forced one way are written out; a line with no
//     consistent placement is a contradiction.
//  2. propagate: run solveLine over dirty rows and columns until nothing
//     changes. Solved when no cell is unknown and every clue is satisfied.
//  3. probe: at shallow depth, try every unknown cell both ways (each trial
//     propagated); a value that contradicts is ruled out, cells both trials
//     agree on are kept. Bounded by a line-solve budget.
//  4. search: pick the line with the fewest consistent placements (> 1),
//     enumerate them, and try each in turn with propagation. Bounded by a
//     node budget scaled by puzzle size, so the whole set stays inside the
//     wall budget on any machine. If the budget runs out, the best partial
//     grid is answered (unknown cells written empty: a valid, zero-point
//     answer for that instance, never a crash and never a nondeterministic
//     clock cutoff).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle input
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// One line, solved exactly.
// ---------------------------------------------------------------------------
// Scratch buffers, sized once for the largest line a puzzle can hold.
function makeScratch(maxLen) {
  const K = maxLen + 1;
  return {
    emp: new Int32Array(maxLen + 1),
    fil: new Int32Array(maxLen + 1),
    fwd: new Uint8Array(K * (maxLen + 1)),
    bwd: new Uint8Array(K * (maxLen + 2)),
    canEmpty: new Uint8Array(maxLen),
    fillMark: new Int32Array(maxLen + 1),
    // Counting DP for countPlacements: (maxK+1) x (maxLen+1), reused.
    dp: new Float64Array(K * (maxLen + 1)),
  };
}

// solveLine(line, clue, out, sc): writes into `out` every cell the line's
// placements all agree on (FILLED / EMPTY / UNKNOWN for cells they disagree
// on). Returns false when no placement of the clue fits the fixed cells.
function solveLine(line, clue, out, sc) {
  const L = line.length;
  const k = clue.length;
  const { emp, fil, fwd, bwd, canEmpty, fillMark } = sc;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const noFilled = (a, b) => fil[b] - fil[a] === 0;
  const W1 = L + 1;
  // fwd[j*W1+i]: blocks 0..j-1 fit inside [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // no block fits in zero cells
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  // bwd[j*W2+i]: blocks j..k-1 fit inside [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // a block cannot fit past the end
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count the placements of `clue` on `line` consistent with its fixed cells,
// capped at cap + 1 (so a huge count costs no more than a capped one).
function countPlacements(line, clue, cap, sc) {
  const L = line.length;
  const k = clue.length;
  const { emp, fil } = sc;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const noFilled = (a, b) => fil[b] - fil[a] === 0;
  // dp[j*(L+1)+i]: ways to place blocks 0..j-1 inside [0, i), capped.
  const dp = sc.dp;
  for (let i = 0; i <= L; i++) dp[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) dp[j * (L + 1)] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * (L + 1);
    const prev = (j - 1) * (L + 1);
    for (let i = 1; i <= L; i++) {
      let n = dp[base + i - 1] * (line[i - 1] !== FILLED ? 1 : 0);
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n += dp[s];
        else if (s >= 1 && line[s - 1] !== FILLED) n += dp[prev + s - 1];
      }
      dp[base + i] = n > cap ? cap + 1 : n;
    }
  }
  return dp[k * (L + 1) + L];
}

// Enumerate every placement of `clue` on `line` consistent with its fixed
// cells, as arrays of block start positions, at most `limit` of them, in
// deterministic (lexicographic) order.
function enumeratePlacements(line, clue, limit) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const starts = new Array(k);
  // suffixMin[j]: earliest cell block j may start at, given the blocks after
  // it need their lengths plus one separator each.
  const suffixMin = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) {
    suffixMin[j] = suffixMin[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  }
  const fits = (j, s) => {
    const len = clue[j];
    const e = s + len;
    if (e > L) return false;
    for (let c = s; c < e; c++) if (line[c] === EMPTY) return false;
    if (j > 0 && line[s - 1] === FILLED) return false;
    if (j + 1 < k && line[e] === FILLED) return false;
    return true;
  };
  const rec = (j, minStart) => {
    if (out.length >= limit) return;
    if (j === k) {
      // No filled cell may remain outside the placed blocks.
      for (let c = 0; c < L; c++) {
        if (line[c] !== FILLED) continue;
        let inside = false;
        for (let b = 0; b < k; b++) {
          if (c >= starts[b] && c < starts[b] + clue[b]) { inside = true; break; }
        }
        if (!inside) return;
      }
      out.push(starts.slice());
      return;
    }
    const maxStart = L - suffixMin[j];
    for (let s = minStart; s <= maxStart; s++) {
      if (!fits(j, s)) continue;
      starts[j] = s;
      rec(j + 1, s + clue[j] + 1);
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Whole-grid propagation
// ---------------------------------------------------------------------------
function lineClueOf(grid, W, H, isRow, index, buf) {
  if (isRow) {
    for (let x = 0; x < W; x++) buf[x] = grid[index * W + x];
  } else {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + index];
  }
  return buf;
}

// Verify a fully-known grid against every clue.
function verifyGrid(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const lineClue = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// propagate(puzzle, grid, st, dirtyRows, dirtyCols): line solving to a fixed
// point, in place. Returns 'solved' | 'stuck' | 'contradiction'. Counts every
// line solve in st.lineSolves.
function propagate(puzzle, grid, st, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const sc = st.scratch;
  const rowBuf = st.rowBuf;
  const rowOut = st.rowOut;
  const colBuf = st.colBuf;
  const colOut = st.colOut;
  const rowDirty = dirtyRows || new Uint8Array(H).fill(1);
  const colDirty = dirtyCols || new Uint8Array(W).fill(1);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      st.lineSolves++;
      if (!solveLine(rowBuf, rows[y], rowOut, sc)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      st.lineSolves++;
      if (!solveLine(colBuf, cols[x], colOut, sc)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(puzzle, grid) ? 'solved' : 'contradiction';
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------
// probe(puzzle, grid, st): try every unknown cell both ways; a value that
// contradicts is ruled out, cells both trials agree on are kept. Repeats
// passes until nothing moves, the probe line-solve budget is spent, or the
// probe proves unproductive (a bounded number of line solves spent while
// fixing almost nothing: on puzzles where probing pays it fixes cells from
// the first cells tried, so bailing out early costs little and saves the
// search budget for puzzles probing cannot move). Returns
// 'solved' | 'stuck' | 'contradiction'.
function probe(puzzle, grid, st) {
  const { width: W, height: H } = puzzle;
  const N = W * H;
  const spentAtStart = st.lineSolves;
  const budget = spentAtStart + st.probeLineBudget;
  let fixedTotal = 0;
  // Progressive bailout: probing's payoff avalanches late, so the first
  // check waits until 20k line solves and then requires real progress, and
  // every further 20k window must keep fixing cells; a probe that fixes a
  // few cells early and then stalls is cut off instead of grinding to the
  // full budget.
  let nextCheckAt = spentAtStart + 20000;
  let fixedAtCheck = 0;
  let firstCheck = true;
  // Passes until a whole pass moves nothing (the budget and the bailout
  // below are the only other exits).
  for (let moved = true; moved; ) {
    moved = false;
    if (st.lineSolves > budget) return 'stuck';
    for (let cell = 0; cell < N; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (st.lineSolves > budget) return 'stuck';
      // Unproductive-probe bailout (progressive: see above).
      if (st.lineSolves > nextCheckAt) {
        const need = firstCheck ? 100 : 50;
        if (fixedTotal - fixedAtCheck < need) return 'stuck';
        fixedAtCheck = fixedTotal;
        nextCheckAt += 20000;
        firstCheck = false;
      }
      const results = [];
      let contradictionCount = 0;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[(cell / W) | 0] = 1;
        dc[cell % W] = 1;
        const s = propagate(puzzle, g, st, dr, dc);
        if (s === 'solved') { grid.set(g); return 'solved'; }
        if (s === 'contradiction') contradictionCount++;
        results.push({ status: s, grid: g });
      }
      if (contradictionCount === 2) return 'contradiction';
      const countFixed = (trial) => {
        let n = 0;
        for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN && trial[i] !== UNKNOWN) n++;
        return n;
      };
      if (results[0].status === 'contradiction') {
        fixedTotal += countFixed(results[1].grid);
        grid.set(results[1].grid);
        moved = true;
      } else if (results[1].status === 'contradiction') {
        fixedTotal += countFixed(results[0].grid);
        grid.set(results[0].grid);
        moved = true;
      } else {
        let changed = false;
        for (let i = 0; i < N; i++) {
          if (grid[i] === UNKNOWN && results[0].grid[i] !== UNKNOWN && results[0].grid[i] === results[1].grid[i]) {
            grid[i] = results[0].grid[i];
            fixedTotal++;
            changed = true;
          }
        }
        if (changed) {
          const s = propagate(puzzle, grid, st);
          if (s !== 'stuck') return s;
          moved = true;
        }
      }
    }
  }
  return propagate(puzzle, grid, st);
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------
function chooseBranch(puzzle, grid, st) {
  const { width: W, height: H, rows, cols } = puzzle;
  const CAP = 64;
  let best = null;
  const consider = (isRow, index, clue, len) => {
    let unknown = 0;
    const buf = isRow ? st.rowBuf : st.colBuf;
    lineClueOf(grid, W, H, isRow, index, buf);
    for (let i = 0; i < len; i++) if (buf[i] === UNKNOWN) unknown++;
    if (unknown === 0) return;
    const n = countPlacements(buf.subarray(0, len), clue, CAP, st.scratch);
    if (n <= 1) return; // propagation would already have settled this line
    if (!best || n < best.count || (n === best.count && unknown > best.unknown)) {
      best = { isRow, index, clue, len, count: n, unknown };
    }
  };
  for (let y = 0; y < H; y++) {
    consider(true, y, rows[y], W);
    if (best && best.count === 2) return best; // cannot do better than 2
  }
  for (let x = 0; x < W; x++) {
    consider(false, x, cols[x], H);
    if (best && best.count === 2) return best;
  }
  return best;
}

function applyPlacement(grid, W, isRow, index, clue, starts) {
  if (isRow) {
    const base = index * W;
    for (let x = 0; x < W; x++) grid[base + x] = EMPTY;
    for (let b = 0; b < clue.length; b++) {
      for (let c = 0; c < clue[b]; c++) grid[base + starts[b] + c] = FILLED;
    }
  } else {
    for (let y = 0; y < grid.length / W; y++) grid[y * W + index] = EMPTY;
    for (let b = 0; b < clue.length; b++) {
      for (let c = 0; c < clue[b]; c++) grid[(starts[b] + c) * W + index] = FILLED;
    }
  }
}

// Depth-first search. Returns a solved grid, or null (contradiction / budget
// spent). st.nodes counts search nodes; st.nodeBudget caps them.
// dirtyRows/dirtyCols mark the lines propagation must revisit: a child grid
// differs from its parent only in the branched line, so propagation there is
// incremental instead of re-solving the whole grid at every node.
function search(puzzle, grid, depth, st, dirtyRows, dirtyCols) {
  if (st.overBudget) return null;
  st.nodes++;
  if (st.nodes > st.nodeBudget) { st.overBudget = true; return null; }
  const status = propagate(puzzle, grid, st, dirtyRows, dirtyCols);
  if (status === 'solved') return grid;
  if (status === 'contradiction') return null;
  if (depth === 0 && st.lineSolves <= st.probeLineBudget) {
    const p = probe(puzzle, grid, st);
    if (p === 'solved') return grid;
    if (p === 'contradiction') return null;
  }
  const branch = chooseBranch(puzzle, grid, st);
  if (!branch) return null; // stuck with no branchable line: should not happen
  const { isRow, index, clue, len } = branch;
  const { width: W, height: H } = puzzle;
  const buf = isRow ? st.rowBuf : st.colBuf;
  lineClueOf(grid, W, H, isRow, index, buf);
  const line = buf.slice(0, len);
  if (branch.count <= 64) {
    const placements = enumeratePlacements(line, clue, 64);
    if (placements.length === 0) return null;
    for (const starts of placements) {
      const g = grid.slice();
      applyPlacement(g, W, isRow, index, clue, starts);
      // The placed line is fully known; only the lines crossing it can move.
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      if (isRow) dc.fill(1); else dr.fill(1);
      const r = search(puzzle, g, depth + 1, st, dr, dc);
      if (r) return r;
      if (st.overBudget) return null;
    }
    return null;
  }
  // The most constrained line still has many placements: branch on one cell
  // of it instead, filled first.
  let cell = -1;
  if (isRow) {
    for (let x = 0; x < W; x++) {
      if (grid[index * W + x] === UNKNOWN) { cell = index * W + x; break; }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (grid[y * W + index] === UNKNOWN) { cell = y * W + index; break; }
    }
  }
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const r = search(puzzle, g, depth + 1, st, dr, dc);
    if (r) return r;
    if (st.overBudget) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// One puzzle, end to end.
// ---------------------------------------------------------------------------
function solvePuzzle(puzzle) {
  const { width: W, height: H } = puzzle;
  const cells = W * H;
  const maxLen = Math.max(W, H);
  const st = {
    scratch: makeScratch(maxLen),
    rowBuf: new Int8Array(W),
    rowOut: new Int8Array(W),
    colBuf: new Int8Array(H),
    colOut: new Int8Array(H),
    lineSolves: 0,
    nodes: 0,
    // Work budgets, scaled by puzzle size only (never by the clock):
    // probing gets a bounded share at the root (150k line solves: twice what
    // the most probe-hungry practice puzzle needs), search nodes cap the
    // rest. Puzzles that do not solve in ~2k nodes have never solved with
    // this search on practice data, so the node cap keeps a futile search
    // from eating the set's wall budget.
    probeLineBudget: 150000,
    nodeBudget: 1200 + Math.floor(cells / 8),
    overBudget: false,
  };
  const grid = new Int8Array(cells);
  const solved = search(puzzle, grid, 0, st);
  return { grid: solved || grid, solved: !!solved, nodes: st.nodes, lineSolves: st.lineSolves, overBudget: st.overBudget };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Entry point: every instance under /input, one answer per instance.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
