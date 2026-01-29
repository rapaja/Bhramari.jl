# ====================================================================
# PLOTTING FUNCTIONS FOR FIRST-ORDER SYSTEM STABILIZATION
# ====================================================================

using UnicodePlots
using Printf

"""
Plot state trajectories, control inputs, and rewards
"""
function plot_trajectories(trajectories, n_steps)
    println("\n=== STATE TRAJECTORIES ===")
    
    # Collect all trajectory data
    all_x_data = []
    all_u_data = []
    all_r_data = []
    labels = []
    
    for traj in trajectories
        push!(all_x_data, traj.x)
        push!(all_u_data, traj.u) 
        push!(all_r_data, traj.r)
        push!(labels, "x₀=$(traj.x0)")
    end
    
    # Plot state trajectories
    p1 = lineplot(0:n_steps, all_x_data[1], 
                 title="State Trajectory", xlabel="Time Step", ylabel="State x",
                 name=labels[1], width=80, height=20)
    
    for i in 2:length(all_x_data)
        lineplot!(p1, 0:n_steps, all_x_data[i], name=labels[i])
    end
    
    # Add zero reference line
    zero_line = zeros(n_steps+1)
    lineplot!(p1, 0:n_steps, zero_line, name="Target")
    println(p1)
    
    println("\n=== CONTROL INPUTS ===")
    
    # Plot control inputs
    p2 = lineplot(1:n_steps, all_u_data[1],
                 title="Control Input", xlabel="Time Step", ylabel="Control u", 
                 name=labels[1], width=80, height=20)
    
    for i in 2:length(all_u_data)
        lineplot!(p2, 1:n_steps, all_u_data[i], name=labels[i])
    end
    println(p2)
    
    println("\n=== REWARDS ===")
    
    # Plot rewards  
    p3 = lineplot(1:n_steps, all_r_data[1],
                 title="Reward", xlabel="Time Step", ylabel="Reward",
                 name=labels[1], width=80, height=20)
    
    for i in 2:length(all_r_data)
        lineplot!(p3, 1:n_steps, all_r_data[i], name=labels[i])
    end
    println(p3)
    
    return p1, p2, p3
end

"""
Plot the optimal policy and value function
"""
function plot_policy_and_value(mdp, policy, value_func)
    states = get_states(mdp)
    state_values = [bin_to_state(mdp, s) for s in states]
    policy_actions = [mdp.action_to_input(policy[s]) for s in states]
    value_function = [value_func[s] for s in states]

    println("\n=== OPTIMAL CONTROL POLICY ===")
    p4 = lineplot(state_values, policy_actions,
        title="Optimal Control Policy",
        xlabel="State x",
        ylabel="Control u",
        width=80,
        height=20)
    println(p4)

    println("\n=== VALUE FUNCTION ===")
    p5 = lineplot(state_values, value_function,
        title="Value Function",
        xlabel="State x",
        ylabel="V(x)",
        width=80,
        height=20)
    println(p5)

    return p4, p5
end