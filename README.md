# Rare gate disagreements in a two-unit ReLU toy

A seeded two-unit ReLU toy that starts population gradient descent and online SGD from the same near-clone checkpoints, counts every sampled gate disagreement, and maps SGD recovery against the budget b*delta0/eta.

Inspired by Zhao et al., Rare Gate Disagreements Can Limit Plasticity: When Gradient Flow Mispredicts Finite-Batch SGD (arXiv:2610.11475). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/rare-gate-disagreement-toy-1475/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| SGD learning rate (eta) | 0.05 |
| Weight decay strength (lambda) | 0.05 |
| SGD run length (steps) | 1418 |
| Random seeds per grid cell | 20 |
| Starting angles where gradient descent recovered | 7 |
| Gradient descent recovery time, smallest angle (time units) | 47.25 |
| Mean SGD recovery fraction, budget below 0.01 | 0.019 |
| Mean SGD recovery fraction, budget above 1 | 1.0 |
| Share of failed SGD runs with zero disagreements | 0.944 |
| Fewest disagreements in a recovered SGD run (count) | 44 |
| Mean gap to the Poisson guide (fraction) | 0.057 |
| Total run time (seconds) | 0.5 |

- In this toy run, population gradient descent recovered from all 7 near-clone checkpoints, taking longer when the starting angle was smaller (from 19.4 time units at delta0=3.2e-02 up to 47.2 at delta0=3.2e-05).
- Online SGD run for the same 1418 steps often stayed stuck at small angles: when the budget b*delta0/eta was below 0.01 the mean recovery fraction was 0.019, while above 1 it was 1.0.
- Among SGD runs that failed to recover, a fraction of 0.944 never sampled a single input where the two gates disagree.
- Every SGD run that did recover had sampled at least 44 gate disagreements.
- The SGD recovery fraction stayed close to a simple Poisson guide for the chance of at least one disagreement, with a mean gap of 0.057.

## Limits

- This is a toy illustration on synthetic data the code generates (inputs uniform on the unit disk, target the input norm). It does not use the paper's data or models.
- It uses one setting of learning rate and weight decay (eta=0.05, lam=0.05) and only 20 seeds per cell on a 4 x 7 grid, so each recovery fraction is noisy.
- It is not a test of the paper's method or claims. The Poisson curve is only a rough guide, not a fitted model.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
