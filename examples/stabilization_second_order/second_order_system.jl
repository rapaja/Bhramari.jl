# ====================================================================
# SECOND-ORDER DYNAMICAL SYSTEM MDP - GENERIC IMPLEMENTATION
# ====================================================================
# This file contains a general MDP implementation for second-order
# dynamical systems in discrete-time.
# ====================================================================

using Printf

import Bhramari
using Bhramari.MarkovDecisionProcesses

# ====================================================================
# GENERAL SECOND-ORDER SYSTEM MDP STRUCTURE
# ====================================================================

"""
    SecondOrderSystemMDP

A general MDP for second-order dynamical systems.

State: (x₁, x₂) where both are continuous values (discretized)
All states are assumed measurable.

Dynamics: x[k+1] = f(x[k], u[k])
where x = [x₁, x₂] and u is the control input.
"""
struct SecondOrderSystemMDP{A} <: DeterministicMarkovDecisionProcess{Tuple{Int,Int},A}
    # Discretization parameters
    n_bins::Tuple{Int,Int}          # Number of bins for (x₁, x₂)

    # State range
    x1_min::Float64                 # Minimum value for x₁
    x1_max::Float64                 # Maximum value for x₁
    x2_min::Float64                 # Minimum value for x₂
    x2_max::Float64                 # Maximum value for x₂

    # Actions
    actions::Vector{A}              # Available actions
    action_to_input::Function       # Maps action to control input u

    # Dynamics function: (x, u) -> x_next
    # x is [x₁, x₂], u is scalar, returns [x₁_next, x₂_next]
    dynamics::Function

    # Reward function: (x, u) -> reward
    # x is the state vector, u is the control input
    reward_function::Function

    # MDP parameter
    γ::Float64                      # Discount factor
end

# Constructor
function SecondOrderSystemMDP{A}(;
    n_bins::Tuple{Int,Int}=(21, 21),
    x1_min::Float64=-1.0,
    x1_max::Float64=1.0,
    x2_min::Float64=-1.0,
    x2_max::Float64=1.0,
    actions::Vector{A},
    action_to_input::Function,
    dynamics::Function,
    reward_function::Function,
    γ::Float64=0.95
) where A
    return SecondOrderSystemMDP{A}(
        n_bins,
        x1_min, x1_max, x2_min, x2_max,
        actions, action_to_input,
        dynamics,
        reward_function, γ
    )
end

# ====================================================================
# HELPER FUNCTIONS
# ====================================================================

"""Convert continuous state component to discrete bin index"""
function state_to_bin(sys::SecondOrderSystemMDP, component_idx::Int, value::Float64)
    # Get min, max, and n_bins for this component
    xmin, xmax = if component_idx == 1
        sys.x1_min, sys.x1_max
    else
        sys.x2_min, sys.x2_max
    end
    n_bins = sys.n_bins[component_idx]

    # Clamp to valid range
    value = clamp(value, xmin, xmax)

    # Convert to bin
    bin_width = (xmax - xmin) / n_bins
    bin = floor(Int, (value - xmin) / bin_width) + 1
    return clamp(bin, 1, n_bins)
end

"""Convert discrete bin to continuous state component value"""
function bin_to_state(sys::SecondOrderSystemMDP, component_idx::Int, bin::Int)
    # Get min, max for this component
    xmin, xmax = if component_idx == 1
        sys.x1_min, sys.x1_max
    else
        sys.x2_min, sys.x2_max
    end
    n_bins = sys.n_bins[component_idx]

    bin_width = (xmax - xmin) / n_bins
    return xmin + (bin - 0.5) * bin_width
end

"""Convert discrete state bins to continuous state vector"""
function bins_to_state_vector(sys::SecondOrderSystemMDP, state_bins::Tuple{Int,Int})
    return [bin_to_state(sys, 1, state_bins[1]),
        bin_to_state(sys, 2, state_bins[2])]
end

"""Convert continuous state vector to discrete state bins"""
function state_vector_to_bins(sys::SecondOrderSystemMDP, x::Vector{Float64})
    return (state_to_bin(sys, 1, x[1]),
        state_to_bin(sys, 2, x[2]))
end

# ====================================================================
# MDP INTERFACE IMPLEMENTATION
# ====================================================================

"""Generate all valid states (x₁_bin, x₂_bin)"""
function Bhramari.MarkovDecisionProcesses.get_states(sys::SecondOrderSystemMDP)
    states = Tuple{Int,Int}[]
    for x1_bin in 1:sys.n_bins[1]
        for x2_bin in 1:sys.n_bins[2]
            push!(states, (x1_bin, x2_bin))
        end
    end
    return states
end

"""Available actions"""
Bhramari.MarkovDecisionProcesses.get_actions(sys::SecondOrderSystemMDP) = sys.actions

"""Discount factor"""
Bhramari.MarkovDecisionProcesses.get_discount_factor(sys::SecondOrderSystemMDP) = sys.γ

"""Terminal state check - no terminal states by default"""
Bhramari.MarkovDecisionProcesses.is_terminal_state(::SecondOrderSystemMDP, ::Tuple{Int,Int}) = false

"""Transition function: returns next state given current state and action"""
Bhramari.MarkovDecisionProcesses.get_transition_function(sys::SecondOrderSystemMDP) =
    (state::Tuple{Int,Int}, action) -> begin
        # Convert discrete state to continuous values
        x = bins_to_state_vector(sys, state)

        # Get control input from action
        u = sys.action_to_input(action)

        # Apply dynamics
        x_next = sys.dynamics(x, u)

        # Convert back to discrete state
        return state_vector_to_bins(sys, x_next)
    end

"""Reward function: uses the system's reward function"""
Bhramari.MarkovDecisionProcesses.get_reward_function(sys::SecondOrderSystemMDP) =
    (state::Tuple{Int,Int}, action) -> begin
        # Convert to continuous values
        x = bins_to_state_vector(sys, state)
        u = sys.action_to_input(action)

        # Compute reward
        return sys.reward_function(x, u)
    end
