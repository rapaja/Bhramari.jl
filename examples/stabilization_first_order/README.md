# First-Order System Stabilization Example

This example demonstrates the stabilization of an unstable first-order dynamical system using reinforcement learning (value iteration).

## System Description

The system is a continuous first-order process described by:

```
ẋ = ax + bu
```

where:

- `x` is the state (scalar)
- `u` is the control input (scalar)
- `a = 1.0` (positive, making the system unstable)
- `b = 1.0` (control effectiveness)

The system is discretized using Euler integration:

```
x[k+1] = x[k] + dt*(ax[k] + bu[k])
```

## Problem Formulation

The goal is to find an optimal control policy that stabilizes the system at the origin (x = 0) while minimizing control effort.

### State Space

- Continuous state `x` discretized into 41 bins
- State range: [-2.0, 2.0]

### Action Space

- Discrete control inputs: {-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0}

### Reward Function

Quadratic cost function:

```
r(x, u) = -(Q*x² + R*u²)
```

where:

- `Q = 1.0` penalizes state deviation from origin
- `R = 0.1` penalizes control effort

## Files

- `first_order_system.jl`: Generic first-order system MDP implementation
- `main.jl`: Example script that solves and simulates the stabilization problem
- `plots.jl`: Plotting functions for visualization
- `README.md`: This file

## Running the Example

```julia
include("examples/stabilization_first_order/main.jl")
```

## Results

The example produces several plots:

1. **State Trajectory**: Shows how different initial conditions converge to x = 0
2. **Control Input**: Shows the control effort required for stabilization
3. **Reward**: Shows the accumulated reward over time
4. **Optimal Control Policy**: Shows the optimal control action as a function of state
5. **Value Function**: Shows the value function V(x)

## Key Observations

- The unstable system (a > 0) is successfully stabilized
- The optimal policy is approximately proportional to the state: u ≈ -Kx
- The value function is approximately quadratic
- Control effort scales with the magnitude of state deviation
- The system exhibits faster convergence for larger control gains

## Comparison with Classical Control

For this simple first-order system, the optimal policy learned through value iteration closely resembles the classical proportional controller:

```
u = -Kp * x
```

where the gain `Kp` is chosen to stabilize the system. The RL approach automatically finds this optimal gain by minimizing the cumulative cost.

## Extensions

This example can be extended to:

- Different system parameters (a, b)
- Time-varying dynamics
- State constraints
- Input saturation
- Stochastic disturbances
- Output feedback (partial observability)
- Nonlinear dynamics
