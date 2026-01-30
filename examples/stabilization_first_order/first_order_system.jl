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

A general MDP for first-order dynamical systems with discrete states and actions.

State: Discrete state values from a predefined vector
Actions: Discrete action values from a predefined vector

Dynamics: state_next = f(state, action)
where both state and action are discrete values.
"""
struct FirstOrderSystemMDP{S,A} <: DeterministicMarkovDecisionProcess{S,A}
    # Discrete state and action spaces
    states::Vector{S}               # Available discrete states
    actions::Vector{A}              # Available discrete actions

    # Dynamics function: (state, action) -> next_state
    # Takes discrete state and action values, returns next discrete state
    dynamics::Function

    # Reward function: (state, action) -> reward
    # Takes discrete state and action values, returns reward
    reward_function::Function

    # MDP parameter
    γ::Float64                      # Discount factor
end

# Constructor
function FirstOrderSystemMDP{S,A}(;
    states::Vector{S},
    actions::Vector{A},
    dynamics::Function,
    reward_function::Function,
    γ::Float64=0.95
) where {S,A}
    return FirstOrderSystemMDP{S,A}(
        states, actions,
        dynamics,
        reward_function, γ
    )
end

# ====================================================================
# MDP INTERFACE IMPLEMENTATION
# ====================================================================

"""Generate all valid states"""
function Bhramari.MarkovDecisionProcesses.get_states(sys::FirstOrderSystemMDP)
    return sys.states
end

"""Available actions"""
Bhramari.MarkovDecisionProcesses.get_actions(sys::FirstOrderSystemMDP) = sys.actions

"""Discount factor"""
Bhramari.MarkovDecisionProcesses.get_discount_factor(sys::FirstOrderSystemMDP) = sys.γ

"""Terminal state check - no terminal states by default"""
Bhramari.MarkovDecisionProcesses.is_terminal_state(::FirstOrderSystemMDP, ::Any) = false

"""Transition function: returns next state given current state and action"""
Bhramari.MarkovDecisionProcesses.get_transition_function(sys::FirstOrderSystemMDP) =
    (state, action) -> sys.dynamics(state, action)

"""Reward function: uses the system's reward function directly"""
Bhramari.MarkovDecisionProcesses.get_reward_function(sys::FirstOrderSystemMDP) =
    (state, action) -> sys.reward_function(state, action)