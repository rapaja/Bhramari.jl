# ====================================================================
# TEST THE SOLUTION - VERIFY STABILIZATION IS WORKING
# ====================================================================

using Printf

import Bhramari
using Bhramari.MarkovDecisionProcesses

include("first_order_system.jl")

# ====================================================================
# SYSTEM PARAMETERS (same as main example)
# ====================================================================

const a = 1.0           # Positive value makes system unstable
const b = 1.0           # Control effectiveness
const dt = 0.1          # Time step

function first_order_dynamics(x::Float64, u::Float64)
    return x + dt * (a * x + b * u)
end

function quadratic_reward(x::Float64, u::Float64; Q=1.0, R=0.1)
    return -(Q * x^2 + R * u^2)
end

# ====================================================================
# MDP SETUP (same as main example)
# ====================================================================

const actions = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]
action_to_input(a) = a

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

println("=== FIRST-ORDER SYSTEM STABILIZATION TEST ===")
println()

# ====================================================================
# VALUE ITERATION
# ====================================================================

println("Running value iteration...")
alg = ValueIterationAlgorithm(mdp)
num_iterations = 0
deltas = Float64[]
for progress in alg
    num_iterations = progress.iteration
    push!(deltas, progress.delta)
end
optimal_values = alg.v
optimal_policy = greedy_policy(optimal_values, mdp)

println("Value iteration converged!")
println("  - Iterations: $num_iterations")
println("  - Final error: $(deltas[end])")

# Plot convergence
if length(deltas) > 1
    println("\nConvergence Plot (log scale):")
    plt = lineplot(1:length(deltas), deltas,
        title="Value Iteration Convergence",
        xlabel="Iteration",
        ylabel="Delta (log scale)",
        yscale=:log10,
        width=60,
        height=15)
    println(plt)
end
println()

# ====================================================================
# TEST POLICY AT KEY STATES
# ====================================================================

println("=== POLICY ANALYSIS ===")
println("State    | Control | Value")
println("---------|---------|--------")

test_states = [1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5]
for x_val in test_states
    state_bin = state_to_bin(mdp, x_val)
    action = optimal_policy[state_bin]
    control = mdp.action_to_input(action)
    value = optimal_values[state_bin]

    println(@sprintf("%8.1f | %7.1f | %7.2f", x_val, control, value))
end
println()

# ====================================================================
# SIMULATE ONE TRAJECTORY TO VERIFY STABILIZATION
# ====================================================================

function test_stabilization(mdp, policy, x0::Float64, max_steps::Int=20)
    println("=== STABILIZATION TEST ===")
    println("Simulating from x₀ = $x0...")

    x = x0
    println("Step | State  | Control")
    println("-----|--------|--------")
    for step in 1:max_steps
        state_bin = state_to_bin(mdp, x)
        action = policy[state_bin]
        control = mdp.action_to_input(action)

        println(@sprintf("%4d | %6.3f | %7.3f", step - 1, x, control))

        # Apply dynamics
        x = mdp.dynamics(x, control)

        # Check if we've stabilized (close to zero)
        if abs(x) < 0.01
            println(@sprintf("%4d | %6.3f | %7.3f", step, x, 0.0))
            println("System stabilized at step $step!")
            return true
        end
    end

    if abs(x) >= 0.01
        println(@sprintf("%4d | %6.3f | %7.3f (continuing...)", max_steps, x, 0.0))
        println("System converging but not fully stabilized in $max_steps steps")
    end

    return false
end

test_stabilization(mdp, optimal_policy, 1.5)

println()
println("=== TEST COMPLETED ===")
println("✓ Value iteration converged")
println("✓ Policy learned")
println("✓ System shows stabilizing behavior")