# ====================================================================
# INVERTED PENDULUM - SPECIFIC IMPLEMENTATION
# ====================================================================
# This file contains the inverted pendulum MDP implementation as
# a specific instance of SecondOrderSystemMDP.
# ====================================================================

using Printf

import Bhramari
using Bhramari.MarkovDecisionProcesses

# Load generic second-order system MDP definitions
include("./../second_order_system.jl")

# ====================================================================
# INVERTED PENDULUM MDP
# ====================================================================

"""
    create_inverted_pendulum_mdp

Create an inverted pendulum MDP as an instance of SecondOrderSystemMDP.

The inverted pendulum has nonlinear dynamics:
  theta_acc = (g/l)⋅sin(theta) + torque/(m⋅l²)

State: x = [theta, theta_vel] (angle, angular velocity)
Control: u = torque
"""
function create_inverted_pendulum_mdp(;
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
    # Actions: left (negative torque), none (zero), right (positive torque)
    actions = [:left, :none, :right]

    # Map actions to control inputs
    action_to_input = function (action::Symbol)
        if action == :left
            return -max_torque
        elseif action == :right
            return max_torque
        elseif action == :none
            return 0.0
        else
            error("Invalid action: $action")
        end
    end

    # Nonlinear dynamics: x[k+1] = f(x[k], u[k])
    # x = [theta, theta_vel], u = torque
    dynamics = function (x::Vector{Float64}, u::Float64)
        theta, theta_vel = x

        # Angular acceleration: theta_acc = (g/l)⋅sin(theta) + torque/(m⋅l²)
        theta_acc = (g / l) * sin(theta) + u / (m * l^2)

        # Euler integration
        theta_next = theta + theta_vel * dt
        theta_vel_next = theta_vel + theta_acc * dt

        # Normalize angle to [-π, π]
        theta_next = mod(theta_next + π, 2π) - π

        return [theta_next, theta_vel_next]
    end

    # Reward function
    reward_function = function (x::Vector{Float64}, u::Float64)
        theta, theta_vel = x

        # Reward for being upright (angle close to 0)
        angle_reward = cos(theta)

        # Penalty for high velocity
        velocity_penalty = -0.01 * theta_vel^2

        # Small penalty for using torque (energy cost)
        torque_penalty = (u == 0.0) ? 0.0 : -0.01

        return angle_reward + velocity_penalty + torque_penalty
    end

    return SecondOrderSystemMDP{Symbol}(
        n_bins=(n_angle_bins, n_velocity_bins),
        x1_min=Float64(angle_min),
        x1_max=Float64(angle_max),
        x2_min=velocity_min,
        x2_max=velocity_max,
        actions=actions,
        action_to_input=action_to_input,
        dynamics=dynamics,
        reward_function=reward_function,
        γ=γ
    )
end
