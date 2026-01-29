# Second-Order System Stabilization Examples

This directory contains MDP-based control examples for second-order dynamical systems, demonstrating stabilization through value iteration.

## Overview

The examples use a general framework for second-order dynamical systems where:
- **State**: `x = [x₁, x₂]` (position and velocity components, discretized)
- **Dynamics**: `x[k+1] = f(x[k], u[k])` (discrete-time dynamics)
- **All states are measurable** (full state feedback)

## Architecture

### Generic Framework

- **`second_order_system.jl`**: Generic MDP implementation
  - `SecondOrderSystemMDP{A}` structure
  - Helper functions for state/bin conversions
  - MDP interface implementation (states, actions, transitions, rewards)

### Specific Examples

Each example subdirectory contains:
1. A system-specific file (e.g., `inverted_pendulum.jl`)
2. A console application (e.g., `inverted_pendulum_console.jl`)

## Inverted Pendulum Example

Classic control problem: balance a pendulum in upright position by applying torque.

### State Space

The state is represented as a tuple `(theta, theta_vel)` where:
- `theta` is the angle from vertical (in radians, discretized)
- `theta_vel` is the angular velocity (in rad/s, discretized)

Both angle and velocity are discretized into bins for computational tractability.

### Action Space

Three actions are available:
- `:left` - Apply negative torque (counterclockwise)
- `:none` - Apply no torque
- `:right` - Apply positive torque (clockwise)

### Reward Function

The reward function encourages:
1. **Upright position**: Higher reward when angle is close to 0 (using `cos(θ)`)
2. **Low velocity**: Penalty for high angular velocity
3. **Energy efficiency**: Small penalty for applying torque

### Physics

The pendulum dynamics follow:
```
theta_acc = (g/l)⋅sin(theta) + torque/(m⋅l²)
```

where:
- `g` = gravitational acceleration (m/s²)
- `l` = length of pendulum (m)
- `m` = mass of pendulum (kg)
- `τ` = applied torque (N⋅m)

## Architecture

### Generic Framework

- **`second_order_system.jl`**: Generic MDP implementation for any second-order system
  - `SecondOrderSystemMDP{A}` parametric structure
  - State discretization and conversion utilities
  - MDP interface implementation

### Inverted Pendulum Implementation

Located in `inverted_pendulum/`:

- **`inverted_pendulum.jl`**: Pendulum-specific implementation
  - Includes generic framework (`second_order_system.jl`)
  - `create_inverted_pendulum_mdp()` function
  - Nonlinear pendulum dynamics and reward function

- **`inverted_pendulum_console.jl`**: Console application
  - Includes pendulum implementation
  - Value iteration solver
  - ASCII visualization of value function and policy

## File Structure

```
stabilization_second_order/
├── second_order_system.jl              # Generic framework
├── inverted_pendulum/
│   ├── inverted_pendulum.jl            # Pendulum-specific MDP
│   └── inverted_pendulum_console.jl    # Console application
└── README.md                            # This file
```

## UsageInverted Pendulum Example

From the repository root:

```bash
julia --project=. examples/stabilization_second_order/inverted_pendulum/inverted_pendulum_console.jl
```

Or from Julia REPL:

```julia
julia> include("examples/stabilization_second_order/inverted_pendulum/
```julia
julia> include("inverted_pendulum_console.jl")
```

This will:
1. Create an inverted pendulum MDP with default parameters
2. Solve it using value iteration
3. Display the value function and optimal policy as ASCII visualizations
4. Show sample state values
Customizing Parameters

The inverted pendulum MDP can be customized:

```julia
pendulum = create_inverted_pendulum_mdpptimal action (←, ·, →) for each state
- **Sample Values**: Detailed view of interesting states

## Parameters

The MDP can be customized with various parameters:

```julia
pendulum = InvertedPendulumMDP(
    n_angle_bins=21,        # Number of angle discretization bins
    n_velocity_bins=21,     # Number of velocity discretization bins
    angle_min=-π,           # Minimum angle (rad)
    angle_max=π,            # Maximum angle (rad)
    velocity_min=-8.0,      # Minimum velocity (rad/s)
    velocity_max=8.0,       # Maximum velocity (rad/s)
    g=10.0,                 # Gravity (m/s²)
    l=1.0,                  # Pendulum length (m)
    m=1.0,                  # Pendulum mass (kg)
    dt=0.05,                # Time step (s)
    max_torque=2.0,         # Maximum torque (N⋅m)
    γ=0.95                  # Discount factor
)
```

## Key Insights

1. **The optimal policy near equilibrium** (upright, zero velocity) is to apply no torque
2. **When falling**, the policy applies torque to bring the pendulum back upright
3. **Higher velocities** require anticipatory control to avoid overshooting
4. **The value function** is highest at the equilibrium point and decreases as the pendulum moves away from upright

## Extensions

Possible extensions:
- Add other second-order systems (cart-pole, double integrator, etc.)
- Add noise/stochasticity to the transitions
- Implement policy iteration and compare with value iteration
- Add interactive web visualization
- Experiment with different reward functions
- Implement model-predictive control (MPC) for comparison
