# Multi-Armed Bandit Example

This example demonstrates the multi-armed bandit problem and compares different exploration-exploitation strategies.

## Overview

The multi-armed bandit problem is a fundamental problem in reinforcement learning where an agent must choose between multiple actions (arms) to maximize cumulative reward over time. The key challenge is balancing **exploration** (trying different arms to learn about their rewards) versus **exploitation** (choosing the arm believed to be best based on current knowledge).

## Strategies Compared

1. **Random (Fully Explorative)** - Selects arms uniformly at random
2. **Greedy (Fully Exploitative)** - Always selects the arm with highest estimated value after initial exploration
3. **ε-Greedy** - With probability ε explores randomly, otherwise exploits greedily
4. **UCB (Upper Confidence Bound)** - Selects arms based on optimistic estimates
5. **Thompson Sampling** - Bayesian approach that samples from posterior distributions

## Running the Notebook

Open the Jupyter notebook:

```bash
cd examples/multi_arm_bandit
jupyter notebook multi_arm_bandit.ipynb
```

Or in VS Code, simply open the `.ipynb` file.

## Results

The notebook includes:
- Average reward over time (smoothed)
- Cumulative regret over time (log scale)
- Final performance comparison table
- Analysis of each strategy's strengths and weaknesses

## Key Insights

- **Pure exploration** (random) never learns and has linear regret
- **Pure exploitation** (greedy) can get stuck with suboptimal choices
- **ε-Greedy** is simple and effective but explores uniformly
- **UCB** achieves logarithmic regret with theoretical guarantees
- **Thompson Sampling** often achieves the lowest regret through Bayesian reasoning

The best strategies (Thompson Sampling and UCB) automatically balance exploration and exploitation, achieving logarithmic regret growth rather than linear.
