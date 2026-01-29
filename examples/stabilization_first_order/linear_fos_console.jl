# ====================================================================
# FIRST-ORDER SYSTEM STABILIZATION EXAMPLE
# ====================================================================
# This example demonstrates stabilization of an unstable first-order
# process using value iteration.
# ====================================================================

using Printf

import Bhramari
using Bhramari.MarkovDecisionProcesses

include("first_order_system.jl")
include("plots.jl")

# ====================================================================
# SYSTEM PARAMETERS
# ====================================================================

# Unstable first-order system: ẋ = ax + bu
# Discrete-time approximation: x[k+1] = x[k] + dt*(ax[k] + bu[k])
const a = 1.0           # Positive value makes system unstable
const b = 1.0           # Control effectiveness
const dt = 0.1          # Time step

# ====================================================================
# DYNAMICS FUNCTION
# ====================================================================

"""
First-order system dynamics with Euler integration
x[k+1] = x[k] + dt*(ax[k] + bu[k])
"""
function first_order_dynamics(x::Float64, u::Float64)
    return x + dt * (a * x + b * u)
end

# ====================================================================
# REWARD FUNCTION
# ====================================================================

"""
Quadratic reward function penalizing state deviation and control effort
r(x, u) = -(Q*x² + R*u²)
"""
function quadratic_reward(x::Float64, u::Float64; Q=1.0, R=0.1)
    return -(Q * x^2 + R * u^2)
end

# ====================================================================
# MDP SETUP
# ====================================================================

# Define discrete action set
const actions = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]

# Action to input mapping (identity for this example)
action_to_input(a) = a

# Create the MDP
mdp = FirstOrderSystemMDP{Float64}(
    n_bins=41,
    x_min=-2.0,
    x_max=2.0,
    actions=actions,
    action_to_input=action_to_input,
    dynamics=first_order_dynamics,
    reward_function=quadratic_reward,
    γ=0.95
)

println("First-Order System MDP created with:")
println("  - State bins: $(mdp.n_bins)")
println("  - State range: [$(mdp.x_min), $(mdp.x_max)]")
println("  - Actions: $(length(actions))")
println("  - Discount factor: $(mdp.γ)")
println()

# ====================================================================
# VALUE ITERATION
# ====================================================================

println("Running value iteration...")
optimal_values, convergence_delta, num_iterations = v_by_value_iteration(mdp)
optimal_policy = greedy_policy(optimal_values, mdp)
println("Value iteration completed!")
println()

# ====================================================================
# POLICY EVALUATION
# ====================================================================

"""Simulate the system with the learned policy"""
function simulate_policy(mdp::FirstOrderSystemMDP, policy, x0::Float64, n_steps::Int)
    x_history = Float64[]
    u_history = Float64[]
    r_history = Float64[]

    x = x0
    push!(x_history, x)

    for step in 1:n_steps
        # Convert to discrete state
        state = state_to_bin(mdp, x)

        # Get action from policy
        action = policy[state]
        u = mdp.action_to_input(action)

        # Compute reward
        r = mdp.reward_function(x, u)

        # Apply dynamics
        x_next = mdp.dynamics(x, u)

        push!(u_history, u)
        push!(r_history, r)
        push!(x_history, x_next)

        x = x_next
    end

    return x_history, u_history, r_history
end

# ====================================================================
# SIMULATION AND VISUALIZATION
# ====================================================================

println("Simulating closed-loop system...")

# Initial conditions
initial_conditions = [1.5, 1.0, 0.5, -0.5, -1.0, -1.5]
n_steps = 100

# Simulate for all initial conditions
trajectories = []
for x0 in initial_conditions
    x_hist, u_hist, r_hist = simulate_policy(mdp, optimal_policy, x0, n_steps)
    push!(trajectories, (x0=x0, x=x_hist, u=u_hist, r=r_hist))
end

# Create plots
plot_trajectories(trajectories, n_steps)
plot_policy_and_value(mdp, optimal_policy, optimal_values)

println("\nSimulation completed!")
println("Observations:")
println("  - The system is stabilized around x = 0")
println("  - Control effort scales with state deviation")
println("  - Value function is approximately quadratic")