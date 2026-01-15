module MarkovDecisionProcesses

export Config, CONFIG
export MarkovDecisionProcess, DeterministicMarkovDecisionProcess
export Policy, PolicyDistribution
export VFunction, QFunction
export to_std_tuple
export PolicyFromVFunction
export get_policy
export value_update!, bellman_update!
export find_optimal_value, find_policy_value
export policy_iteration!

# Global configuration
Base.@kwdef mutable struct Config
    tol::Float64 = 1e-6
    max_iter::Int = 1000
    max_iter_policy::Int = 100
end

const CONFIG = Config()

abstract type MarkovDecisionProcess end
abstract type DeterministicMarkovDecisionProcess <: MarkovDecisionProcess end

abstract type Policy end
abstract type PolicyDistribution end

abstract type VFunction end
abstract type QFunction end

to_std_tuple(mdp::MarkovDecisionProcess) = error("Not implemented for type $(typeof(mdp))")

(p::Policy)(s) = error("Not implemented for Policy type $(typeof(p))")
(v::VFunction)(s) = error("Not implemented for VFunction type $(typeof(v))")
(q::QFunction)(s, a) = error("Not implemented for QFunction type $(typeof(q))")

struct PolicyFromVFunction <: Policy
    dmdp::DeterministicMarkovDecisionProcess
    v::VFunction
    ε::Float64
    actions::Any
    next_state::Function
    reward::Function
    discount::Float64

    function PolicyFromVFunction(dmdp::DeterministicMarkovDecisionProcess, v::VFunction, ε::Float64)
        _, actions, next_state, reward, discount = to_std_tuple(dmdp)
        return new(dmdp, v, ε, actions, next_state, reward, discount)
    end
end

(p::PolicyFromVFunction)(s) = begin
    if p.ε != 0.0 && rand() < p.ε
        return rand(p.actions)
    else
        q_values = Dict(a => p.reward(s, a) + p.discount * p.v[p.next_state(s, a)] for a in p.actions)
        return argmax(q_values)
    end
end

get_policy(dmdp::DeterministicMarkovDecisionProcess, v::VFunction; ε=0.0) = PolicyFromVFunction(dmdp, v, ε)

function value_update!(dmdp::DeterministicMarkovDecisionProcess, v::VFunction, policy::Policy)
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

function value_iteration_basic(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction, update_fcn!::Function, tol, max_iter)
    v, δ, iter = copy(v0), Inf, 0
    while iter < max_iter
        δ = update_fcn!(dmdp, v)
        if δ < tol
            break
        end
        iter += 1
    end
    return v, δ, iter
end

find_optimal_value(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction; tol=CONFIG.tol, max_iter=CONFIG.max_iter) = value_iteration_basic(dmdp, v0, bellman_update!, tol, max_iter)
find_policy_value(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction, policy::Policy; tol=CONFIG.tol, max_iter=CONFIG.max_iter) = value_iteration_basic(dmdp, v0, (dmdp, v) -> value_update!(dmdp, v, policy), tol, max_iter)


function policy_iteration!(dmdp::DeterministicMarkovDecisionProcess, v0::VFunction, policy0::Policy; tol=CONFIG.tol, max_iter=CONFIG.max_iter_policy, max_iter_value=CONFIG.max_iter)
    states, _... = to_std_tuple(dmdp)
    policy = copy(policy0)
    v = copy(v0)
    iter = 0
    while iter < max_iter
        v_new, _, _ = find_policy_value(dmdp, v, policy; tol=tol, max_iter=max_iter_value)
        policy_new = get_policy(dmdp, v_new)

        changed = false
        δ = 0.0
        for s in states
            changed = changed || (policy_new(s) != policy(s))
            δ = max(δ, abs(v_new[s] - v[s]))
        end
        if !changed || δ < tol
            break
        end
        policy = policy_new
        v = v_new
        iter += 1
    end
    return policy, v, iter
end

end # module MarkovDecisionProcesses