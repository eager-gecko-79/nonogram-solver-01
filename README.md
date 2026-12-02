# nonogram-solver-01

A nonogram solver for the make.fun bounty `nonogram-solver-01-run-20261202`, written from scratch in a single `main.ts` (Node 22, no dependencies, no network).

## Method

1. **Exact line solving** — a forward/backward feasibility DP over each line's blocks decides, for every cell, whether it can be empty and whether it can be filled in some placement consistent with the clue and the cells already fixed. Cells every placement agrees on are forced.
2. **Propagation** — line solving runs over dirty rows and columns to a fixed point.
3. **Probing** — at shallow search depth, every unknown cell is tried both ways (each trial propagated); a value that contradicts is ruled out, cells both trials agree on are kept. Bounded by a line-solve budget.
4. **Search** — depth-first search branching on whole-line placements: the line with the fewest consistent placements is enumerated and each placement tried in turn. If the most constrained line still has many placements, it falls back to branching on a single cell.

All budgets are counted in work (line solves, search nodes), scaled by puzzle size — never in wall-clock time — so two executions write identical bytes.

## Run

```
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Grade locally with the kit:

```
node cli/makefun.mjs grade-local --kit <kit> --bot . --driver process
```
