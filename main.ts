// Nonogram solver: exact line solving by forward/backward dynamic programming,
// propagation to a fixed point, and depth-first search that branches on the
// placements of the most constrained line. Written from scratch for this entry.
//
// Determinism: every choice is fixed by the puzzle data alone. The search is
// budgeted by counting work (line solves and placement counts), never by the
// wall clock, so two runs on the same set write the same bytes.
//
// Cell states: 0 = unknown, 1 = filled, 2 = empty. Grids are row-major
// Int8Arrays. Lines are solved exactly: a cell is fixed only when every
// placement of the line's blocks consistent with the known cells agrees on it.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget, counted in line solves and placement counts, for the whole set
// (10 puzzles) and for one puzzle. These keep the run far inside the 60 s
// wall on a single CPU while leaving room for a harder final set. The
// solved puzzles use little work; the large ones are given a small attempt
// each so they cannot eat the wall. The per-puzzle allowance is at least 500
// so every puzzle still gets its initial line-solving pass.
const TOTAL_WORK_BUDGET = 600000;
const PER_PUZZLE_WORK_BUDGET = 250000;
const PER_PUZZLE_WORK_BUDGET_LARGE = 100000;
const LARGE_AREA = 2500;
const MIN_PUZZLE_WORK_BUDGET = 500;

type Status = 'solved' | 'stuck' | 'contradiction' | 'abort';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// Reusable scratch for the line routines, sized once per puzzle.
class Scratch {
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyPref: Int32Array;
  filledPref: Int32Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  cnt: Int32Array;

  constructor(maxLen: number, maxBlocks: number) {
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.emptyPref = new Int32Array(maxLen + 1);
    this.filledPref = new Int32Array(maxLen + 1);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    this.cnt = new Int32Array((maxBlocks + 1) * (maxLen + 1));
  }
}

// Prefix counts of EMPTY / FILLED cells in `line`, written into the scratch.
function prefix(line: Int8Array, sc: Scratch): void {
  const L = line.length;
  sc.emptyPref[0] = 0;
  sc.filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    sc.emptyPref[i + 1] = sc.emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    sc.filledPref[i + 1] = sc.filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
}

/**
 * Solve one line exactly. `line` holds the known cells, `clue` its block
 * lengths; writes the cells forced in every consistent placement into `out`
 * (other cells stay UNKNOWN) and returns false when no placement fits.
 *
 * Forward table fwd[j][i]: blocks 0..j-1 fit inside [0, i). Backward table
 * bwd[j][i]: blocks j..k-1 fit inside [i, L). A cell can be empty when some
 * split of the blocks fits around it; it can be filled when some block
 * placement covers it. A cell with neither is a contradiction.
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array, sc: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const { fwd, bwd, emptyPref, filledPref, canEmpty, fillMark } = sc;
  prefix(line, sc);

  for (let i = 0; i <= L; i++) fwd[i] = filledPref[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    fwd[j * W1] = 0;
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) {
        ok = 1;
      } else {
        const s = i - len;
        if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
          if (j === 1) {
            if (fwd[s] === 1) ok = 1;
          } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
            ok = 1;
          }
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    bwd[j * W2 + L] = 0;
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1] === 1) {
        ok = 1;
      } else {
        const e = i + len;
        if (e <= L && emptyPref[e] - emptyPref[i] === 0) {
          if (j === k - 1) {
            if (bwd[k * W2 + e] === 1) ok = 1;
          } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) {
            ok = 1;
          }
        }
      }
      bwd[base + i] = ok;
    }
  }

  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let ce = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        ce = 1;
        break;
      }
    }
    canEmpty[c] = ce;
  }

  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
      let left = 0;
      if (j === 0) {
        if (fwd[s] === 1) left = 1;
      } else if (s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1) {
        left = 1;
      }
      if (!left) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) {
        if (bwd[k * W2 + e] === 1) right = 1;
      } else if (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1) {
        right = 1;
      }
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }

  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// Number of placements of `clue` consistent with `line`, capped at `cap`
// (returns cap when the true count is cap or more).
function countPlacements(line: Int8Array, clue: number[], cap: number, sc: Scratch): number {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const { cnt, emptyPref, filledPref } = sc;
  prefix(line, sc);
  for (let i = 0; i <= L; i++) cnt[i] = filledPref[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && line[i - 1] !== FILLED) v = cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
        let add = 0;
        if (j === 1) {
          add = cnt[s];
        } else if (s >= 1 && line[s - 1] !== FILLED) {
          add = cnt[prev + s - 1];
        }
        v += add;
        if (v > cap) v = cap;
      }
      cnt[base + i] = v;
    }
  }
  return cnt[k * W1 + L];
}

// Every placement of `clue` consistent with `line`, as arrays of block start
// positions, at most `limit` of them. Only called when the count is known
// small, so the list is complete.
function enumeratePlacements(line: Int8Array, clue: number[], limit: number, sc: Scratch): number[][] {
  const L = line.length;
  const k = clue.length;
  const { emptyPref, filledPref } = sc;
  prefix(line, sc);
  const suffixMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) {
    suffixMin[j] = suffixMin[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  }
  const out: number[][] = [];
  const starts: number[] = new Array(k).fill(0);
  const rec = (j: number, minPos: number): void => {
    if (out.length >= limit) return;
    if (j === k) {
      // Every cell after the last block, including the separator cell right
      // after it, must be empty; with no blocks at all the whole line must be.
      if (filledPref[L] - filledPref[k > 0 ? minPos - 1 : 0] === 0) out.push(starts.slice());
      return;
    }
    // The separator cell right after the previous block must be empty, or
    // that block would run longer than its clue.
    if (j > 0 && line[minPos - 1] === FILLED) return;
    const len = clue[j];
    const lastStart = L - suffixMin[j];
    for (let s = minPos; s <= lastStart; s++) {
      if (filledPref[s] - filledPref[minPos] !== 0) break;
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

function lineMatches(grid: Int8Array, start: number, len: number, step: number, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (grid[start + i * step] === FILLED) {
      run++;
    } else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const W = p.width;
  const H = p.height;
  for (let y = 0; y < H; y++) if (!lineMatches(grid, y * W, W, 1, p.rows[y])) return false;
  for (let x = 0; x < W; x++) if (!lineMatches(grid, x, H, W, p.cols[x])) return false;
  return true;
}

interface Ctx {
  p: Puzzle;
  sc: Scratch;
  work: number; // work spent on the whole set so far
  puzzleWork: number; // work spent on the current puzzle
  puzzleBudget: number;
  aborted: boolean;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  lineBuf: Int8Array;
  rowUnk: Int32Array;
  colUnk: Int32Array;
}

function spend(ctx: Ctx, n: number): boolean {
  ctx.work += n;
  ctx.puzzleWork += n;
  if (ctx.puzzleWork > ctx.puzzleBudget) {
    ctx.aborted = true;
    return false;
  }
  return true;
}

// Line solving to a fixed point, only re-solving lines marked dirty. The grid
// is changed in place. Returns 'abort' when the work budget runs out.
function propagate(ctx: Ctx, grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): Status {
  const { p, sc } = ctx;
  const W = p.width;
  const H = p.height;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x];
        ctx.rowBuf[x] = v;
        if (v === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!spend(ctx, 1)) return 'abort';
      if (!solveLine(ctx.rowBuf.subarray(0, W), p.rows[y], ctx.rowOut.subarray(0, W), sc)) {
        return 'contradiction';
      }
      for (let x = 0; x < W; x++) {
        if (ctx.rowOut[x] !== ctx.rowBuf[x]) {
          grid[y * W + x] = ctx.rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        ctx.colBuf[y] = v;
        if (v === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!spend(ctx, 1)) return 'abort';
      if (!solveLine(ctx.colBuf.subarray(0, H), p.cols[x], ctx.colOut.subarray(0, H), sc)) {
        return 'contradiction';
      }
      for (let y = 0; y < H; y++) {
        if (ctx.colOut[y] !== ctx.colBuf[y]) {
          grid[y * W + x] = ctx.colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(p, grid) ? 'solved' : 'contradiction';
}

// A trial: the grid with one cell set to a value, line-solved from the
// dirty lines that cell touches. Returns the trial grid and its status.
function trial(
  ctx: Ctx,
  grid: Int8Array,
  cell: number,
  value: number,
): { grid: Int8Array; status: Status } {
  const { p } = ctx;
  const W = p.width;
  const H = p.height;
  const g = grid.slice();
  g[cell] = value;
  const rd = new Uint8Array(H);
  const cd = new Uint8Array(W);
  rd[(cell / W) | 0] = 1;
  cd[cell % W] = 1;
  const st = propagate(ctx, g, rd, cd);
  return { grid: g, status: st };
}

// Probing on `grid` (changed in place), which must already be line-solved to
// a fixed point: each unknown cell is tried filled and empty; a value that
// contradicts is ruled out (the other one is set), and the cells both trials
// agree on are set. Repeats until a full pass moves nothing. Returns the
// resulting status.
function probe(ctx: Ctx, grid: Int8Array): Status {
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ctx.aborted) return 'abort';
      const a = trial(ctx, grid, cell, FILLED);
      if (ctx.aborted) return 'abort';
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(ctx, grid, cell, EMPTY);
      if (ctx.aborted) return 'abort';
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const st = propagate(ctx, grid, new Uint8Array(ctx.p.height).fill(1), new Uint8Array(ctx.p.width).fill(1));
          if (ctx.aborted) return 'abort';
          if (st !== 'stuck') return st;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

type Branch =
  | { kind: 'line'; isRow: boolean; idx: number; clue: number[]; placements: number[][] }
  | { kind: 'cell'; cell: number };

// Pick the branch: among the rows and columns with the fewest unknown cells,
// the one with the fewest consistent placements. Branch on its placements
// when there are few of them; otherwise branch on a single cell of the most
// constrained line. Returns null when nothing is unknown.
function chooseBranch(ctx: Ctx, grid: Int8Array): Branch | null {
  const { p, sc } = ctx;
  const W = p.width;
  const H = p.height;
  let uMin = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    ctx.rowUnk[y] = n;
    if (n > 0 && n < uMin) uMin = n;
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    ctx.colUnk[x] = n;
    if (n > 0 && n < uMin) uMin = n;
  }
  if (uMin === Infinity) return null;

  // Count placements (capped at 65, so 65 means "more than 64") for the
  // near-minimal lines and keep the most constrained one.
  let bestIsRow = true;
  let bestIdx = -1;
  let bestCount = Infinity;
  let bestClue: number[] = [];
  const consider = (isRow: boolean, idx: number, clue: number[], unk: number): void => {
    if (unk === 0 || unk > uMin + 3) return;
    const L = isRow ? W : H;
    for (let i = 0; i < L; i++) {
      ctx.lineBuf[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
    }
    if (!spend(ctx, 1)) return;
    const c = countPlacements(ctx.lineBuf.subarray(0, L), clue, 65, sc);
    if (c < bestCount) {
      bestCount = c;
      bestIsRow = isRow;
      bestIdx = idx;
      bestClue = clue;
    }
  };
  for (let y = 0; y < H; y++) consider(true, y, p.rows[y], ctx.rowUnk[y]);
  for (let x = 0; x < W; x++) consider(false, x, p.cols[x], ctx.colUnk[x]);
  if (ctx.aborted) return null;

  if (bestIdx >= 0 && bestCount <= 64) {
    const L = bestIsRow ? W : H;
    for (let i = 0; i < L; i++) {
      ctx.lineBuf[i] = bestIsRow ? grid[bestIdx * W + i] : grid[i * W + bestIdx];
    }
    const placements = enumeratePlacements(ctx.lineBuf.subarray(0, L), bestClue, 64, sc);
    return { kind: 'line', isRow: bestIsRow, idx: bestIdx, clue: bestClue, placements };
  }

  // Fall back to a single cell of a most-constrained line, filled first.
  for (let y = 0; y < H; y++) {
    if (ctx.rowUnk[y] !== uMin) continue;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) return { kind: 'cell', cell: y * W + x };
  }
  for (let x = 0; x < W; x++) {
    if (ctx.colUnk[x] !== uMin) continue;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) return { kind: 'cell', cell: y * W + x };
  }
  return null;
}

function applyPlacement(grid: Int8Array, p: Puzzle, isRow: boolean, idx: number, clue: number[], starts: number[]): void {
  const W = p.width;
  const H = p.height;
  if (isRow) {
    const base = idx * W;
    let pos = 0;
    for (let j = 0; j < clue.length; j++) {
      const s = starts[j];
      const e = s + clue[j];
      for (let x = pos; x < s; x++) grid[base + x] = EMPTY;
      for (let x = s; x < e; x++) grid[base + x] = FILLED;
      pos = e;
    }
    for (let x = pos; x < W; x++) grid[base + x] = EMPTY;
  } else {
    let pos = 0;
    for (let j = 0; j < clue.length; j++) {
      const s = starts[j];
      const e = s + clue[j];
      for (let y = pos; y < s; y++) grid[y * W + idx] = EMPTY;
      for (let y = s; y < e; y++) grid[y * W + idx] = FILLED;
      pos = e;
    }
    for (let y = pos; y < H; y++) grid[y * W + idx] = EMPTY;
  }
}

// Depth-first search with propagation at every node. On success the grid
// holds a solution and the function returns true.
function dfs(ctx: Ctx, grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): boolean {
  let st = propagate(ctx, grid, rowDirty, colDirty);
  if (st === 'stuck') st = probe(ctx, grid);
  if (ctx.aborted) return false;
  if (st === 'solved') return true;
  if (st === 'contradiction') return false;
  const branch = chooseBranch(ctx, grid);
  if (ctx.aborted || branch === null) return false;
  const { p } = ctx;
  const W = p.width;
  const H = p.height;
  if (branch.kind === 'line') {
    for (const starts of branch.placements) {
      const g = grid.slice();
      applyPlacement(g, p, branch.isRow, branch.idx, branch.clue, starts);
      const rd = new Uint8Array(H);
      const cd = new Uint8Array(W);
      if (branch.isRow) {
        for (let x = 0; x < W; x++) cd[x] = 1;
      } else {
        for (let y = 0; y < H; y++) rd[y] = 1;
      }
      if (dfs(ctx, g, rd, cd)) {
        grid.set(g);
        return true;
      }
      if (ctx.aborted) return false;
    }
    return false;
  }
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[branch.cell] = v;
    const rd = new Uint8Array(H);
    const cd = new Uint8Array(W);
    rd[(branch.cell / W) | 0] = 1;
    cd[branch.cell % W] = 1;
    if (dfs(ctx, g, rd, cd)) {
      grid.set(g);
      return true;
    }
    if (ctx.aborted) return false;
  }
  return false;
}

function solvePuzzle(p: Puzzle, shared: { work: number }): Int8Array {
  const W = p.width;
  const H = p.height;
  let maxBlocks = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxBlocks) maxBlocks = c.length;
  const sc = new Scratch(Math.max(W, H), maxBlocks);
  const perPuzzle = W * H > LARGE_AREA ? PER_PUZZLE_WORK_BUDGET_LARGE : PER_PUZZLE_WORK_BUDGET;
  const ctx: Ctx = {
    p,
    sc,
    work: shared.work,
    puzzleWork: 0,
    puzzleBudget: Math.max(
      MIN_PUZZLE_WORK_BUDGET,
      Math.min(perPuzzle, TOTAL_WORK_BUDGET - shared.work),
    ),
    aborted: false,
    rowBuf: new Int8Array(W),
    rowOut: new Int8Array(W),
    colBuf: new Int8Array(H),
    colOut: new Int8Array(H),
    lineBuf: new Int8Array(Math.max(W, H)),
    rowUnk: new Int32Array(H),
    colUnk: new Int32Array(W),
  };
  const grid = new Int8Array(W * H);
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  dfs(ctx, grid, rowDirty, colDirty);
  shared.work = ctx.work;
  // Whatever the search reached (a solution, or the best partial grid when
  // the budget ran out) is a valid-format answer: unknowns are written '.'.
  return grid;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const shared = { work: 0 };
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    try {
      const p = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
      const grid = solvePuzzle(p, shared);
      mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
      writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(p, grid));
    } catch {
      // A broken instance must not take down the whole set; that instance
      // simply goes unanswered.
      continue;
    }
  }
}

main();
