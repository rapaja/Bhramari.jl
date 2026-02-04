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
const a = -1.0           # Positive value makes system unstable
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

# Define discrete state space
const n_states = 101
const x_min = -2.0
const x_max = 2.0
const states = range(x_min, x_max, length=n_states) |> collect

# Define discrete action set
const n_actions = 101
const a_min = -3.0
const a_max = 3.0
const actions = range(a_min, a_max, length=n_actions) |> collect

# Helper function to find closest state in discrete state space
function find_closest_state(states::Vector{Float64}, x::Float64)
    # Clamp to valid range
    x_clamped = clamp(x, states[1], states[end])

    # Find closest state
    idx = argmin(abs.(states .- x_clamped))
    return states[idx]
end

# Dynamics function that maps between discrete states and actions
function discrete_dynamics(state::Float64, action::Float64)
    # Apply continuous dynamics
    x_next = first_order_dynamics(state, action)

    # Map back to closest discrete state
    return find_closest_state(states, x_next)
end

# Create the MDP
mdp = FirstOrderSystemMDP{Float64,Float64}(
    states=states,
    actions=actions,
    dynamics=discrete_dynamics,
    reward_function=quadratic_reward,
    γ=0.95
)

println("First-Order System MDP created with:")
println("  - States: $(length(states)) discrete values from $(x_min) to $(x_max)")
println("  - Actions: $(length(actions)) discrete values from $(a_min) to $(a_max)")
println("  - Discount factor: $(mdp.γ)")
println()

# ====================================================================
# VALUE ITERATION
# ====================================================================

# Option 1: Use generator-based value iteration with custom progress display
println("Running value iteration with progress display...")
println("="^50)
println("Value Iteration Progress")
println("="^50)
println("Target tolerance: 1e-9")
println("Maximum iterations: 10000")
println("="^50)
using Printf
println(@sprintf("%-10s %-15s %-10s", "Iter", "Delta", "Time (s)"))
println("-"^50)

alg = ValueIterationAlgorithm(mdp; tol=1e-9, max_iter=10000)
num_iterations = 0
deltas = Float64[]
start_time = time()
for progress in alg
    num_iterations = progress.iteration
    push!(deltas, progress.delta)
    elapsed_time = time() - start_time

    if progress.iteration % 50 == 0 || progress.converged
        println(@sprintf("%-10d %-15.6e %-10.2f",
            progress.iteration, progress.delta, elapsed_time))
    end
end

optimal_values = alg.v
optimal_policy = greedy_policy(optimal_values, mdp)

println("="^50)
final_status = deltas[end] < 1e-9 ? "CONVERGED" : "MAX ITERATIONS REACHED"
println("Final Status: $final_status")
println("Final δ: $(deltas[end])")
println("Total iterations: $(num_iterations)")
println("="^50)
println()

# Plot convergence
if length(deltas) > 1
    println("\n" * "="^50)
    println("CONVERGENCE PLOT (LOG SCALE)")
    println("="^50)
    plt_conv = lineplot(1:length(deltas), deltas,
        title="Value Iteration Convergence",
        xlabel="Iteration",
        ylabel="Delta (log scale)",
        width=60,
        height=15,
        yscale=:log10)
    println(plt_conv)
    println()
end

# Option 2: Custom progress handling using the generator directly
# println("Running value iteration with custom progress handling...")
# result = nothing
# for progress in v_by_value_iteration_with_progress(mdp; tol=1e-9, max_iter=10000)
#     # Custom progress display (yields on every iteration)
#     if progress.iteration <= 5 || progress.iteration % 500 == 0 || progress.converged
#         println("  Iter $(lpad(progress.iteration, 4)): δ=$(round(progress.delta, digits=8, sigdigits=3)), " *
#                "time=$(round(progress.elapsed_time, digits=2))s")
#     end
#     result = (progress.value_function, progress.delta, progress.iteration)
#     if progress.converged
#         println("  ✓ Converged!")
#         break
#     end
# end
# optimal_values, convergence_delta, num_iterations = result
# optimal_policy = greedy_policy(optimal_values, mdp)
# println()

# ====================================================================
# POLICY EVALUATION
# ====================================================================

"""Simulate the system with the learned policy"""
function simulate_policy(mdp::FirstOrderSystemMDP, policy, x0::Float64, n_steps::Int)
    x_history = Float64[]
    u_history = Float64[]
    r_history = Float64[]

    # Find closest discrete state to initial condition
    x = find_closest_state(mdp.states, x0)
    push!(x_history, x)

    for step in 1:n_steps
        # Get action from policy using current discrete state
        action = policy[x]

        # Compute reward using current state and action
        r = mdp.reward_function(x, action)

        # Apply dynamics to get next discrete state
        x_next = mdp.dynamics(x, action)

        push!(u_history, action)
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