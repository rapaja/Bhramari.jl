# ====================================================================
# CONSOLE APPLICATION FOR INVERTED PENDULUM MDP
# ====================================================================
# This console application demonstrates solving an inverted pendulum
# control problem using value iteration and displays the results in
# the terminal with enhanced visualization using UnicodePlots.
# ====================================================================

using Printf
using UnicodePlots

import Bhramari
using Bhramari.MarkovDecisionProcesses

# Load shared inverted pendulum definitions
include("inverted_pendulum.jl")

# ====================================================================
# UTILITY FUNCTIONS
# ====================================================================

"""Visualize the value function as a heatmap in the console"""
function print_value_heatmap(sys::SecondOrderSystemMDP, values)
    println("\n" * "="^70)
    println("VALUE FUNCTION HEATMAP")
    println("="^70)

    # Prepare data for heatmap
    n_x1, n_x2 = sys.n_bins
    value_matrix = zeros(n_x2, n_x1)

    for x1_bin in 1:n_x1
        for x2_bin in 1:n_x2
            value_matrix[x2_bin, x1_bin] = values[(x1_bin, x2_bin)]
        end
    end

    # Create colored UnicodePlots heatmap
    plt = heatmap(value_matrix,
        colormap=:viridis,
        colorbar=true,
        width=70,
        height=20)

    println(plt)

    min_val = minimum(value_matrix)
    max_val = maximum(value_matrix)
    @printf("\nValue range: [%.3f, %.3f]\n", min_val, max_val)
    @printf("Angle range: [%.2f, %.2f] rad | Velocity range: [%.2f, %.2f] rad/s\n",
        sys.x1_min, sys.x1_max, sys.x2_min, sys.x2_max)
    println("Brighter colors = Higher value (better states)")
end

"""Visualize the policy as a grid"""
function print_policy_grid(sys::SecondOrderSystemMDP, policy::Policy)
    println("\n" * "="^70)
    println("OPTIMAL POLICY")
    println("="^70)

    # Create numeric representation of policy for heatmap
    n_x1, n_x2 = sys.n_bins
    policy_matrix = zeros(n_x2, n_x1)

    for x1_bin in 1:n_x1
        for x2_bin in 1:n_x2
            action = policy((x1_bin, x2_bin))
            # Map actions to numbers: left=-1, none=0, right=1
            policy_matrix[x2_bin, x1_bin] = if action == :left
                -1.0
            elseif action == :right
                1.0
            else
                0.0
            end
        end
    end

    # Create colored UnicodePlots heatmap
    plt = heatmap(policy_matrix,
        colormap=:coolwarm,
        colorbar=true,
        width=70,
        height=20,
        zlim=(-1.1, 1.1))

    println(plt)

    @printf("Angle range: [%.2f, %.2f] rad | Velocity range: [%.2f, %.2f] rad/s\n",
        sys.x1_min, sys.x1_max, sys.x2_min, sys.x2_max)
    println("Color coding: Blue=Left torque (-1), White=No torque (0), Red=Right torque (+1)")
end

"""Print some interesting state values"""
function print_sample_values(sys::SecondOrderSystemMDP, values, policy::Policy)
    println("\nSample State Values:")
    println("="^70)
    @printf("%-20s %-20s %-15s %-10s\n", "State (x₁, x₂)", "Values", "Value", "Action")
    println("-"^70)

    # Sample some interesting states
    mid_x2 = div(sys.n_bins[2], 2) + 1

    sample_states = [
        (div(sys.n_bins[1], 2) + 1, mid_x2),      # Center
        (1, mid_x2),                               # Left edge
        (sys.n_bins[1], mid_x2),                  # Right edge
        (div(sys.n_bins[1], 2) + 1, 1),           # Center bottom
        (div(sys.n_bins[1], 2) + 1, sys.n_bins[2]), # Center top
    ]

    for (x1_bin, x2_bin) in sample_states
        x1 = bin_to_state(sys, 1, x1_bin)
        x2 = bin_to_state(sys, 2, x2_bin)
        value = values[(x1_bin, x2_bin)]
        action = policy((x1_bin, x2_bin))

        @printf("(%2d, %2d)              x₁=%6.3f, x₂=%6.3f  V=%8.3f   %s\n",
            x1_bin, x2_bin, x1, x2, value, action)
    end
    println("="^70)
end

# ====================================================================
# MAIN FUNCTION -- INVERTED PENDULUM SOLVING EXAMPLE
# ====================================================================

"""Solve the inverted pendulum MDP using value iteration"""
function solve_inverted_pendulum_example()
    println("="^70)
    println("INVERTED PENDULUM MDP - VALUE ITERATION EXAMPLE")
    println("="^70)

    # Create the pendulum MDP with reasonable discretization
    println("\nCreating Inverted Pendulum MDP...")
    pendulum = create_inverted_pendulum_mdp(
        n_angle_bins=21,
        n_velocity_bins=21,
        angle_min=-π,
        angle_max=π,
        velocity_min=-8.0,
        velocity_max=8.0,
        g=10.0,
        l=1.0,
        m=1.0,
        dt=0.05,
        max_torque=2.0,
        γ=0.95
    )

    println("Configuration:")
    println("  - State space: $(pendulum.n_bins[1]) × $(pendulum.n_bins[2]) = $(pendulum.n_bins[1] * pendulum.n_bins[2]) states")
    println("  - x₁ (angle) range: [$(pendulum.x1_min/π)π, $(pendulum.x1_max/π)π] rad")
    println("  - x₂ (velocity) range: [$(pendulum.x2_min), $(pendulum.x2_max)] rad/s")
    println("  - Actions: $(length(pendulum.actions)) ($(join(pendulum.actions, ", ")))")
    println("  - Discount factor: $(pendulum.γ)")

    println("\nSolving using Value Iteration...")
    println("(This may take a minute...)")

    # Solve using value iteration
    alg = ValueIterationAlgorithm(pendulum)
    num_iterations = 0
    deltas = Float64[]
    for progress in alg
        num_iterations = progress.iteration
        push!(deltas, progress.delta)
    end
    optimal_values = alg.v
    optimal_policy = greedy_policy(optimal_values, pendulum)

    println("\nValue Iteration completed!")
    println("  - Converged in $num_iterations iterations")
    println("  - Final delta: $(deltas[end])")

    # Plot convergence
    if length(deltas) > 1
        println("\n" * "="^70)
        println("CONVERGENCE PLOT (LOG SCALE)")
        println("="^70)
        plt_conv = lineplot(1:length(deltas), deltas,
            title="Value Iteration Convergence",
            xlabel="Iteration",
            ylabel="Delta (log scale)",
            width=60,
            height=15,
            yscale=:log10)
        println(plt_conv)
    end

    # Display results
    print_value_heatmap(pendulum, optimal_values)
    print_policy_grid(pendulum, optimal_policy)
    print_sample_values(pendulum, optimal_values, optimal_policy)

    # Interpretation
    println("\nInterpretation:")
    println("  - The value function shows higher values (darker) when the pendulum")
    println("    is near upright (center) with low velocity.")
    println("  - The policy shows the optimal torque to apply at each state.")
    println("  - When upright with zero velocity, the optimal action is often 'none'.")
    println("  - When falling, the policy applies torque to bring it back upright.")

    return pendulum, optimal_values, optimal_policy
end

# ====================================================================
# RUN THE EXAMPLE
# ====================================================================

solve_inverted_pendulum_example()
