module MarkovDecisionProcesses

export MarkovDecisionProcess, DeterministicMarkovDecisionProcess, StochasticMarkovDecisionProcess
export Policy, TabularPolicy, PolicyDistribution
export VFunction, TabularVFunction, QFunction, TabularQFunction
export get_states, get_actions, get_transition_function, get_reward_function, get_discount_factor
export to_std_tuple
export initialize_policy, initialize_v_function, initialize_q_function
export soft_policy


# Module-level configurations and defaults  
# ---------------------------------------------------------
Base.@kwdef mutable struct Config
    tol::Float64 = 1e-6
    max_iter::Int = 1000
    max_iter_policy::Int = 100
end

const CONFIG = Config()


# Abstract data types
# ---------------------------------------------------------

abstract type MarkovDecisionProcess end
abstract type DeterministicMarkovDecisionProcess <: MarkovDecisionProcess end
abstract type StochasticMarkovDecisionProcess <: MarkovDecisionProcess end

abstract type Policy end
abstract type PolicyDistribution end

abstract type VFunction end
abstract type QFunction end

abstract type TabularVFunction <: VFunction end
abstract type TabularQFunction <: QFunction end
abstract type TabularPolicy <: Policy end


# Basic interfaces
# ---------------------------------------------------------

to_std_tuple(mdp::MarkovDecisionProcess) = error("Not implemented for type $(typeof(mdp))")

# Policies and value functions can be copied
Base.copy(p::Policy) = error("Not implemented for Policy type $(typeof(p))")
Base.copy(p::PolicyDistribution) = error("Not implemented for PolicyDistribution type $(typeof(p))")
Base.copy(v::VFunction) = error("Not implemented for VFunction type $(typeof(v))")
Base.copy(q::QFunction) = error("Not implemented for QFunction type $(typeof(q))")

# Policies and value functions can be indexed by state
# In case of policies and V functions, indexing returns a single action and value.
# In case of policy distributions and Q functions, indexing returns a distribution over actions and all action values, respectively.
Base.getindex(p::Policy, s) = error("Not implemented for Policy type $(typeof(p))")
Base.getindex(p::PolicyDistribution, s) = error("Not implemented for PolicyDistribution type $(typeof(p))")
Base.getindex(v::VFunction, s) = error("Not implemented for VFunction type $(typeof(v))")
Base.getindex(q::QFunction, s) = error("Not implemented for QFunction type $(typeof(q))")

# Policies and value functions can be called as functions
# In all cases, a single value is returned.
# In case of policies and V functions, the argument is a state.
# In case of policy distributions and Q functions, the arguments are state and action.
(p::Policy)(s) = error("Not implemented for Policy type $(typeof(p))")
(p::PolicyDistribution)(s, a) = error("Not implemented for PolicyDistribution type $(typeof(p))")
(v::VFunction)(s) = error("Not implemented for VFunction type $(typeof(v))")
(q::QFunction)(s, a) = error("Not implemented for QFunction type $(typeof(q))")

# MDPs, policies and value functions can provide their states
get_states(dmdp::MarkovDecisionProcess) = error("Not implemented for MDP type $(typeof(dmdp))")
get_states(policy::Policy) = error("Not implemented for Policy type $(typeof(policy))")
get_states(policy_dist::PolicyDistribution) = error("Not implemented for PolicyDistribution type $(typeof(policy_dist))")
get_states(v::VFunction) = error("Not implemented for VFunction type $(typeof(v))")
get_states(q::QFunction) = error("Not implemented for QFunction type $(typeof(q))")

# MDPs, policies and Q functions can provide their actions 
get_actions(dmdp::MarkovDecisionProcess) = error("Not implemented for MDP type $(typeof(dmdp))")
get_actions(policy::Policy) = error("Not implemented for Policy type $(typeof(policy))")
get_actions(policy_dist::PolicyDistribution) = error("Not implemented for PolicyDistribution type $(typeof(policy_dist))")
get_actions(q::QFunction) = error("Not implemented for QFunction type $(typeof(q))")

# MDPs can provide their discount factor
get_discount_factor(dmdp::MarkovDecisionProcess) = error("Not implemented for MDP type $(typeof(dmdp))")

# Deterministic MDPs can provide their transition and reward functions
get_transition_function(dmdp::DeterministicMarkovDecisionProcess) = error("Not implemented for MDP type $(typeof(dmdp))")
get_reward_function(dmdp::DeterministicMarkovDecisionProcess) = error("Not implemented for MDP type $(typeof(dmdp))")

# Tabular policies and value functions can be initialized
initialize_policy{T}(::MarkovDecisionProcess) where {T<:TabularPolicy} = error("Not implemented for Policy type $T")
initialize_v_function{T}(::MarkovDecisionProcess) where {T<:TabularVFunction} = error("Not implemented for VFunction type $T")
initialize_q_function{T}(::MarkovDecisionProcess) where {T<:TabularQFunction} = error("Not implemented for QFunction type $T")

# Tabular V and Q functions, as well as tabular policies, can be mutated by indexing
Base.setindex!(v::TabularVFunction, val, s) = error("Not implemented for tabular VFunction type $(typeof(v))")
Base.setindex!(q::TabularQFunction, val, s, a) = error("Not implemented for tabular QFunction type $(typeof(q))")
Base.setindex!(p::TabularPolicy, a, s) = error("Not implemented for tabular Policy type $(typeof(p))")


# Utility functions
# ---------------------------------------------------------

# Standard tuple representation of MDPs
to_std_tuple(mdp::DeterministicMarkovDecisionProcess) = states(mdp), actions(mdp), get_transition_function(mdp), get_reward_function(mdp), get_discount_factor(mdp)

# Policy obtained from another policy by randomization.
struct SoftPolicy
    inner::Policy
    ε::Float64
end

Base.getindex(p::SoftPolicy, s) = begin
    if rand() < p.ε
        return rand(get_actions(p.inner))
    else
        return p.inner(s)
    end
end
(p::SoftPolicy)(s) = p[s]
Base.copy(p::SoftPolicy) = SoftPolicy(copy(p.inner), p.ε)
get_states(p::SoftPolicy) = get_states(p.inner)
get_actions(p::SoftPolicy) = get_actions(p.inner)

soft_policy(policy::Policy; ε=0.1) = SoftPolicy(policy, ε)


# Basic, dictionary-backed implementations of tabular
# policies and value functions.
# ---------------------------------------------------------

struct DictPolicy <: TabularPolicy
    dict::Dict
end

Base.getindex(p::DictPolicy, s) = p.dict[s]
Base.setindex!(p::DictPolicy, a, s) = (p.dict[s] = a)
Base.copy(p::DictPolicy) = DictPolicy(copy(p.dict))
get_actions(p::DictPolicy) = unique(collect(values(p.dict)))
get_states(p::DictPolicy) = collect(keys(p.dict))
(p::DictPolicy)(s) = p.dict[s]

initialize_policy{DictPolicy}(mdp::MarkovDecisionProcess) = DictPolicy(Dict(s => rand(get_actions(mdp)) for s in get_states(mdp)))
initialize_policy(::MarkovDecisionProcess) = initialize_policy{DictPolicy}()

struct DictVFunction <: TabularVFunction
    dict::Dict
end

Base.getindex(p::DictVFunction, s) = p.dict[s]
Base.setindex!(p::DictVFunction, val, s) = (p.dict[s] = val)
(p::DictVFunction)(s) = p.dict[s]
Base.copy(p::DictVFunction) = DictVFunction(copy(p.dict))
get_states(p::DictVFunction) = collect(keys(p.dict))

initialize_v_function{DictVFunction}(mdp::MarkovDecisionProcess) = DictVFunction(Dict(s => rand() for s in get_states(mdp)))
initialize_v_function(::MarkovDecisionProcess) = initialize_v_function{DictVFunction}()


# Core functions and algorithms
# ---------------------------------------------------------

# Tabular policy can be derived from VFunction and environment model
function greedy_policy(T::Type{<:TabularPolicy}, v::VFunction, dmdp::DeterministicMarkovDecisionProcess)
    states, actions, _, _, _ = to_std_tuple(dmdp)
    policy = initialize_policy{T}(dmdp)
    for s in states
        q_values = Dict(a => dmdp.reward(s, a) + dmdp.discount * v[dmdp.next_state(s, a)] for a in actions)
        policy[s] = argmax(q_values)
    end
    return policy
end
greedy_policy(v::VFunction, dmdp::DeterministicMarkovDecisionProcess) = greedy_policy(DictPolicy, v, dmdp)

function value_update!(dmdp::DeterministicMarkovDecisionProcess, v::TabularVFunction, policy::Policy)
    states, _, next_state, reward, discount = to_std_tuple(dmdp)
    δ = 0.0
    for s in states
        a = policy(s)
        v_new = reward(s, a) + discount * v[next_state(s, a)]
        δ = max(δ, abs(v_new - v[s]))
        v[s] = v_new
    end
    return δ
end

function evaluate_policy(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction, policy::Policy; tol=CONFIG.tol, max_iter=CONFIG.max_iter)
    v, δ, iter = copy(v0), Inf, 0
    while iter < max_iter
        δ = value_update!(dmdp, v, policy)
        if δ < tol
            break
        end
        iter += 1
    end
    return v, δ, iter
end
evaluate_policy(T::Type{T<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess, policy::Policy; tol=CONFIG.tol, max_iter=CONFIG.max_iter) =
    evaluate_policy(dmdp, initialize_v_function{T}(dmdp), policy; tol=tol, max_iter=max_iter)
evaluate_policy(dmdp::DeterministicMarkovDecisionProcess, policy::Policy; tol=CONFIG.tol, max_iter=CONFIG.max_iter) =
    evaluate_policy(TabularVFunction, dmdp, policy; tol=tol, max_iter=max_iter)

function bellman_update!(dmdp::DeterministicMarkovDecisionProcess, v::VFunction)
    states, actions, next_state, reward, discount = to_std_tuple(dmdp)
    δ = 0.0
    for s in states
        v_new = maximum(reward(s, a) + discount * v[next_state(s, a)] for a in actions)
        δ = max(δ, abs(v_new - v[s]))
        v[s] = v_new
    end
    return δ
end

function v_by_value_iteration(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction; tol=CONFIG.tol, max_iter=CONFIG.max_iter)
    v, δ, iter = copy(v0), Inf, 0
    while iter < max_iter
        δ = bellman_update!(dmdp, v)
        if δ < tol
            break
        end
        iter += 1
    end
    return v, δ, iter
end
v_by_value_iteration(T::Type{<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess; tol=CONFIG.tol, max_iter=CONFIG.max_iter) =
    v_by_value_iteration(dmdp, initialize_v_function{T}(dmdp); tol=tol, max_iter=max_iter)
v_by_value_iteration(dmdp::DeterministicMarkovDecisionProcess; tol=CONFIG.tol, max_iter=CONFIG.max_iter) =
    v_by_value_iteration(TabularVFunction, dmdp; tol=tol, max_iter=max_iter)


function v_by_policy_iteration(VFuncType::Type{<:TabularVFunction}, PolicyType::Type{<:TabularPolicy}, dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=CONFIG.tol, max_iter=CONFIG.max_iter_policy, max_iter_value=CONFIG.max_iter)
    states = get_states(dmdp)
    @assert Set(states) == Set(get_states(policy0)) "States of MDP and initial policy must match."
    policy = policy0
    v, _... = evaluate_policy(VFuncType, dmdp, policy; tol=tol, max_iter=max_iter_value)
    iter = 0
    while iter < max_iter
        policy_new = greedy_policy(PolicyType, v, dmdp)
        if all(policy[s] == policy_new[s] for s in states)
            break
        end
        v_new, _... = evaluate_policy(VFuncType, dmdp, policy_new; tol=tol, max_iter=max_iter_value)
        if maximum(abs(v_new[s] - v[s]) for s in states) < tol
            break
        end
        policy = policy_new
        v = v_new
        iter += 1
    end
    return policy, v, iter
end
v_by_policy_iteration(VFuncType::Type{<:TabularVFunction}, dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=CONFIG.tol, max_iter=CONFIG.max_iter_policy, max_iter_value=CONFIG.max_iter) =
    v_by_policy_iteration(VFuncType, DictPolicy, dmdp, policy0; tol=tol, max_iter=max_iter, max_iter_value=max_iter_value)
v_by_policy_iteration(dmdp::DeterministicMarkovDecisionProcess, policy0::Policy; tol=CONFIG.tol, max_iter=CONFIG.max_iter_policy, max_iter_value=CONFIG.max_iter) =
    v_by_policy_iteration(DictVFunction, DictPolicy, dmdp, policy0; tol=tol, max_iter=max_iter, max_iter_value=max_iter_value)
v_by_policy_iteration(dmdp::DeterministicMarkovDecisionProcess; tol=CONFIG.tol, max_iter=CONFIG.max_iter_policy, max_iter_value=CONFIG.max_iter) =
    v_by_policy_iteration(DictVFunction, DictPolicy, dmdp, initialize_policy(dmdp); tol=tol, max_iter=max_iter, max_iter_value=max_iter_value)

end # module MarkovDecisionProcesses