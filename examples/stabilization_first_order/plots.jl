# ====================================================================
# PLOTTING FUNCTIONS FOR FIRST-ORDER SYSTEM STABILIZATION
# ====================================================================

using Plots
using Printf

"""
Plot state trajectories, control inputs, and rewards
"""
function plot_trajectories(trajectories, n_steps)
    # Create three subplots
    p1 = plot(title="State Trajectory", xlabel="Time Step", ylabel="State x",
        legend=:topright, size=(800, 600))
    p2 = plot(title="Control Input", xlabel="Time Step", ylabel="Control u",
        legend=:topright, size=(800, 600))
    p3 = plot(title="Reward", xlabel="Time Step", ylabel="Reward",
        legend=:topright, size=(800, 600))

    for traj in trajectories
        x0 = traj.x0
        plot!(p1, 0:n_steps, traj.x, label="x₀ = $x0", linewidth=2)
        plot!(p2, 1:n_steps, traj.u, label="x₀ = $x0", linewidth=2)
        plot!(p3, 1:n_steps, traj.r, label="x₀ = $x0", linewidth=2)
    end

    # Add reference line at x=0
    hline!(p1, [0.0], label="Target", linestyle=:dash, color=:black, linewidth=2)

    display(p1)
    display(p2)
    display(p3)

    return p1, p2, p3
end

"""
Plot the optimal policy and value function
"""
function plot_policy_and_value(mdp, policy)
    states = get_states(mdp)
    state_values = [bin_to_state(mdp, s) for s in states]
    policy_actions = [mdp.action_to_input(policy.π[s]) for s in states]
    value_function = [policy.V[s] for s in states]

    p4 = plot(state_values, policy_actions,
        title="Optimal Control Policy",
        xlabel="State x",
        ylabel="Control u",
        label="Policy π(x)",
        linewidth=2,
        marker=:circle,
        markersize=3,
        size=(800, 600))

    p5 = plot(state_values, value_function,
        title="Value Function",
        xlabel="State x",
        ylabel="V(x)",
        label="V(x)",
        linewidth=2,
        marker=:circle,
        markersize=3,
        size=(800, 600))

    display(p4)
    display(p5)

    return p4, p5
end