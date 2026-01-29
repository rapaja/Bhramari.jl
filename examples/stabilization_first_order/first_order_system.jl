# ====================================================================
# FIRST-ORDER DYNAMICAL SYSTEM MDP - GENERIC IMPLEMENTATION
# ====================================================================
# This file contains a general MDP implementation for first-order
# dynamical systems in discrete-time.
# ====================================================================

using Printf

import Bhramari
using Bhramari.MarkovDecisionProcesses

# ====================================================================
# GENERAL FIRST-ORDER SYSTEM MDP STRUCTURE
# ====================================================================

"""
    FirstOrderSystemMDP

A general MDP for first-order dynamical systems.

State: x where x is a continuous value (discretized)
All states are assumed measurable.

Dynamics: x[k+1] = f(x[k], u[k])
where x is scalar and u is the control input.
"""
struct FirstOrderSystemMDP{A} <: DeterministicMarkovDecisionProcess{Int,A}
    # Discretization parameters
    n_bins::Int                     # Number of bins for x

    # State range
    x_min::Float64                  # Minimum value for x
    x_max::Float64                  # Maximum value for x

    # Actions
    actions::Vector{A}              # Available actions
    action_to_input::Function       # Maps action to control input u

    # Dynamics function: (x, u) -> x_next
    # x is scalar, u is scalar, returns x_next
    dynamics::Function

    # Reward function: (x, u) -> reward
    # x is the state value, u is the control input
    reward_function::Function

    # MDP parameter
    γ::Float64                      # Discount factor
end

# Constructor
function FirstOrderSystemMDP{A}(;
    n_bins::Int=41,
    x_min::Float64=-2.0,
    x_max::Float64=2.0,
    actions::Vector{A},
    action_to_input::Function,
    dynamics::Function,
    reward_function::Function,
    γ::Float64=0.95
) where A
    return FirstOrderSystemMDP{A}(
        n_bins,
        x_min, x_max,
        actions, action_to_input,
        dynamics,
        reward_function, γ
    )
end

# ====================================================================
# HELPER FUNCTIONS
# ====================================================================

"""Convert continuous state value to discrete bin index"""
function state_to_bin(sys::FirstOrderSystemMDP, value::Float64)
    # Clamp to valid range
    value = clamp(value, sys.x_min, sys.x_max)

    # Convert to bin
    bin_width = (sys.x_max - sys.x_min) / sys.n_bins
    bin = floor(Int, (value - sys.x_min) / bin_width) + 1
    return clamp(bin, 1, sys.n_bins)
end

"""Convert discrete bin to continuous state value"""
function bin_to_state(sys::FirstOrderSystemMDP, bin::Int)
    bin_width = (sys.x_max - sys.x_min) / sys.n_bins
    return sys.x_min + (bin - 0.5) * bin_width
end

# ====================================================================
# MDP INTERFACE IMPLEMENTATION
# ====================================================================

"""Generate all valid states (x_bin)"""
function Bhramari.MarkovDecisionProcesses.get_states(sys::FirstOrderSystemMDP)
    return collect(1:sys.n_bins)
end

"""Available actions"""
Bhramari.MarkovDecisionProcesses.get_actions(sys::FirstOrderSystemMDP) = sys.actions

"""Discount factor"""
Bhramari.MarkovDecisionProcesses.get_discount_factor(sys::FirstOrderSystemMDP) = sys.γ

"""Terminal state check - no terminal states by default"""
Bhramari.MarkovDecisionProcesses.is_terminal_state(::FirstOrderSystemMDP, ::Int) = false

"""Transition function: returns next state given current state and action"""
Bhramari.MarkovDecisionProcesses.get_transition_function(sys::FirstOrderSystemMDP) =
    (state::Int, action) -> begin
        # Convert discrete state to continuous value
        x = bin_to_state(sys, state)

        # Get control input from action
        u = sys.action_to_input(action)

        # Apply dynamics
        x_next = sys.dynamics(x, u)

        # Convert back to discrete state
        return state_to_bin(sys, x_next)
    end

"""Reward function: uses the system's reward function"""
Bhramari.MarkovDecisionProcesses.get_reward_function(sys::FirstOrderSystemMDP) =
    (state::Int, action) -> begin
        # Convert to continuous value
        x = bin_to_state(sys, state)
        u = sys.action_to_input(action)

        # Compute reward
        return sys.reward_function(x, u)
    end