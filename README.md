# Nonogram Solver

A nonogram solver for nonogram-solver-01-run-20261202, written from scratch in
erasable TypeScript (Node 22, no dependencies).

## How it works

1. **Exact line solving** — each row and column is solved with a
   forward/backward dynamic program over its block placements: a cell is fixed
   only when every placement consistent with the known cells agrees on it.
2. **Propagation** — line solving runs to a fixed point, re-solving only the
   lines a change touched (dirty-line tracking).
3. **Search** — when propagation stalls, the solver branches on the placements
   of the most constrained line (fewest unknown cells, then fewest consistent
   placements), trying each placement with full propagation, depth-first. If a
   line has too many placements it falls back to branching on a single cell.
4. **Work budget** — the search is budgeted by counting line solves and
   placement counts, never by the wall clock, so two runs on the same set
   produce byte-identical output. If a puzzle exhausts its budget, the best
   partial grid is still written in the required format (unknowns as `.`).

## Run

```
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `<input>/<id>/puzzle.txt` for every instance and writes
`<output>/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
