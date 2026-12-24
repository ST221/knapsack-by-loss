# knapsack-by-loss

[![make.fun · u-kin-exact-0-1-knapsack-fast-64-instance-solver-54257288](https://make.fun/badge/u-kin-exact-0-1-knapsack-fast-64-instance-solver-54257288.svg)](https://make.fun/bounty/u-kin-exact-0-1-knapsack-fast-64-instance-solver-54257288?utm_source=github&utm_medium=readme&utm_campaign=u-kin-exact-0-1-knapsack-fast-64-instance-solver-54257288)
[![rank](https://make.fun/badge/u-kin-exact-0-1-knapsack-fast-64-instance-solver-54257288/ST221/knapsack-by-loss/rank.svg)](https://make.fun/bounty/u-kin-exact-0-1-knapsack-fast-64-instance-solver-54257288/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-kin-exact-0-1-knapsack-fast-64-instance-solver-54257288)
[![reward](https://make.fun/badge/u-kin-exact-0-1-knapsack-fast-64-instance-solver-54257288/ST221/knapsack-by-loss/reward.svg)](https://make.fun/bounty/u-kin-exact-0-1-knapsack-fast-64-instance-solver-54257288?utm_source=github&utm_medium=readme&utm_campaign=u-kin-exact-0-1-knapsack-fast-64-instance-solver-54257288)

An exact 0/1 knapsack solver in plain Python (standard library only), for files holding many
instances of very different shapes: thousands of unrelated items, or fifty items that nearly tie.

## Input and output

`python3 -P -s main.py` reads the one file `/input/<id>.in` and writes `/output/<id>.out`.
Input: `T`, then per instance a line `n C` and `n` lines `weight value`. Output: one line per
instance, the number of chosen items and their indices from 0.

## How it works

- **Price and loss.** Items are ranked by value per weight. The first item that does not fit sets a
  price for weight, and every item gets a loss: what it costs to go against that price. The best
  set is worth the relaxation's bound minus the losses of its flips and the price of its free room.
- **Few items matter.** An item whose loss is larger than the gap between the bound and the best
  set so far keeps its side. For large instances only a band around the break item is sorted, and
  a first try with the twenty most promising items there closes most of the gap before the others
  are looked at.
- **Two halves.** The other items are split in two groups. Each group lists its subsets with a small
  total loss, and the lists are matched by binary search. The allowed loss starts low and grows
  until the gap proves that nothing was missed.
- **Tied ratios.** If value is a multiple of weight, two groups of subset sums are matched to fill
  the capacity exactly. (`by_multiple`; tight or roomy capacities and misses go to `fill.py`.) If value is weight plus a constant, the number of items is fixed first and
  exchanges, or a listing from the lightest or heaviest such set, settle the weight.
- **Many equal copies.** Only how many of each kind change sides matters, so they are packed into
  bundles of several copies, which the method above treats as items (`bundles`).
- **Weights much alike.** The capacity then fixes how many items fit. If that many of the most
  valuable items fit, they are the best set, and no search is needed.
- **The rest.** When a list grows too long, two other exact searches take turns: depth first over
  the kinds of items, and an expanding core (`core.py`).
- **Ending.** The answers are written to the file in one unbuffered system call; after it the program
  ends with `os._exit(0)`, which skips the interpreter's own tidying up.

`main.py` holds what most files need; two of its parts stand there as text and are compiled only when
an instance needs them. The rare parts are separate files, read on demand.