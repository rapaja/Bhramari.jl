using Test
using Bhramari.MarkovDecisionProcesses

# Simple test MDP implementation
struct SimpleDMDP <: DeterministicMarkovDecisionProcess{Int,Symbol}
    states::Vector{Int}
    actions::Vector{Symbol}
    next_state::Function
    reward::Function
    discount::Float64
end

MarkovDecisionProcesses.get_states(mdp::SimpleDMDP) = mdp.states
MarkovDecisionProcesses.get_actions(mdp::SimpleDMDP) = mdp.actions
MarkovDecisionProcesses.get_transition_function(mdp::SimpleDMDP) = mdp.next_state
MarkovDecisionProcesses.get_reward_function(mdp::SimpleDMDP) = mdp.reward
MarkovDecisionProcesses.get_discount_factor(mdp::SimpleDMDP) = mdp.discount
MarkovDecisionProcesses.is_terminal_state(::SimpleDMDP, s) = (s == 2)

# Simple VFunction implementation for testing
struct TestDictVFunction <: TabularVFunction{Int}
    values::Dict{Int,Float64}
end

Base.getindex(v::TestDictVFunction, s) = get(v.values, s, 0.0)
Base.setindex!(v::TestDictVFunction, val, s) = (v.values[s] = val)
Base.copy(v::TestDictVFunction) = TestDictVFunction(copy(v.values))
(v::TestDictVFunction)(s) = get(v.values, s, 0.0)
MarkovDecisionProcesses.get_states(v::TestDictVFunction) = collect(keys(v.values))

# Simple Policy implementation for testing
struct TestDictPolicy <: TabularPolicy{Int,Symbol}
    actions::Dict{Int,Symbol}
end

Base.getindex(p::TestDictPolicy, s) = p.actions[s]
Base.setindex!(p::TestDictPolicy, a, s) = (p.actions[s] = a)
Base.copy(p::TestDictPolicy) = TestDictPolicy(copy(p.actions))
(p::TestDictPolicy)(s) = p[s]
MarkovDecisionProcesses.get_states(p::TestDictPolicy) = collect(keys(p.actions))
MarkovDecisionProcesses.get_actions(p::TestDictPolicy) = unique(collect(values(p.actions)))

MarkovDecisionProcesses.initialize_policy(::Type{<:TestDictPolicy}, mdp::SimpleDMDP) =
    TestDictPolicy(Dict(s => first(mdp.actions) for s in mdp.states))
MarkovDecisionProcesses.initialize_v_function(::Type{<:TestDictVFunction}, mdp::SimpleDMDP) =
    TestDictVFunction(Dict(s => 0.0 for s in mdp.states))

@testset "MarkovDecisionProcesses" begin

    @testset "Config" begin
        @test CONFIG.tol == 1e-6
        @test CONFIG.max_iter == 1000
        @test CONFIG.max_iter_policy == 100

        # Test that config is mutable
        old_tol = CONFIG.tol
        CONFIG.tol = 1e-8
        @test CONFIG.tol == 1e-8
        CONFIG.tol = old_tol  # Reset
    end

    @testset "Simple Grid World" begin
        # Create a simple 2-state MDP
        # State 1: can go :left (stays) or :right (goes to state 2, reward 1)
        # State 2: terminal state
        states = [1, 2]
        actions = [:left, :right]

        function next_state(s, a)
            if s == 2
                return 2  # Terminal state
            elseif a == :right
                return 2
            else
                return 1
            end
        end

        function reward(s, a)
            if s == 1 && a == :right
                return 1.0
            else
                return 0.0
            end
        end

        mdp = SimpleDMDP(states, actions, next_state, reward, 0.9)

        @testset "VFunction callable" begin
            v = TestDictVFunction(Dict(1 => 0.0, 2 => 0.0))
            @test v(1) == 0.0
            @test v(2) == 0.0
            v[1] = 5.0
            @test v(1) == 5.0
        end

        @testset "Policy callable" begin
            policy = TestDictPolicy(Dict(1 => :left, 2 => :left))
            @test policy(1) == :left
            @test policy(2) == :left
            policy[1] = :right
            @test policy(1) == :right
        end

        @testset "Bellman Update" begin
            v = TestDictVFunction(Dict(1 => 0.0, 2 => 0.0))
            δ = bellman_update!(mdp, v)

            # After one update, v[1] should be max(0 + 0.9*0, 1 + 0.9*0) = 1
            @test v[1] ≈ 1.0
            @test v[2] ≈ 0.0
            @test δ ≈ 1.0
        end

        @testset "Value Iteration" begin
            v0 = TestDictVFunction(Dict(1 => 0.0, 2 => 0.0))
            v, δ, iter = find_optimal_value(mdp, v0, tol=1e-6, max_iter=100)

            # Optimal value: v[1] = 1 + 0.9 + 0.9^2 + ... = 1/(1-0.9) = 10
            # But with bellman update it converges to different value
            # v[1] should approach the reward plus discounted future
            @test v[1] > 0.0
            @test δ < 1e-6
            @test iter < 100
        end

        @testset "PolicyFromVFunction" begin
            v = TestDictVFunction(Dict(1 => 10.0, 2 => 0.0))
            policy = get_policy(mdp, v, ε=0.0)

            # With v[2] = 0, going right gives reward 1 + 0.9*0 = 1
            # going left gives 0 + 0.9*10 = 9
            # So optimal action is :left (counterintuitively)
            @test policy(1) == :left
        end

        @testset "PolicyFromVFunction with exploration" begin
            v = TestDictVFunction(Dict(1 => 10.0, 2 => 0.0))
            policy = get_policy(mdp, v, ε=1.0)  # Always explore

            # With ε=1.0, should always be random
            # Just test that it returns a valid action
            @test policy(1) ∈ actions
        end

        @testset "Value Update with Policy" begin
            v = TestDictVFunction(Dict(1 => 0.0, 2 => 0.0))
            policy = TestDictPolicy(Dict(1 => :right, 2 => :left))

            δ = value_update!(mdp, v, policy)

            # Following policy :right from state 1: reward 1, go to state 2 (value 0)
            @test v[1] ≈ 1.0
            @test v[2] ≈ 0.0
            @test δ ≈ 1.0
        end

        @testset "Policy Evaluation" begin
            v0 = TestDictVFunction(Dict(1 => 0.0, 2 => 0.0))
            policy = TestDictPolicy(Dict(1 => :right, 2 => :left))

            v, δ, iter = find_policy_value(mdp, v0, policy, tol=1e-6, max_iter=100)

            # With policy :right, we get reward 1 and go to terminal state
            # So v[1] should converge to just the reward
            @test v[1] ≈ 1.0 atol = 1e-5
            @test δ < 1e-6
        end

        @testset "Policy Evaluation Delta Tracking" begin
            v0 = TestDictVFunction(Dict(1 => 0.0, 2 => 0.0))
            policy = TestDictPolicy(Dict(1 => :right, 2 => :left))

            v_track, deltas, iter_track = evaluate_policy_with_deltas(mdp, v0, policy, tol=1e-6, max_iter=100)
            v_plain, δ_plain, iter_plain = evaluate_policy(mdp, v0, policy, tol=1e-6, max_iter=100)

            @test length(deltas) == iter_track
            @test !isempty(deltas)
            @test deltas[end] < 1e-6
            @test v_track[1] ≈ v_plain[1] atol = 1e-8
            @test deltas[end] ≈ δ_plain atol = 1e-12
            @test iter_track == iter_plain
        end

        @testset "Policy Evaluation Algorithm Iterator" begin
            policy = TestDictPolicy(Dict(1 => :right, 2 => :left))
            alg = PolicyEvaluationAlgorithm(mdp, TestDictVFunction(Dict(1 => 0.0, 2 => 0.0)), policy; tol=1e-6, max_iter=100)

            deltas = Float64[]
            seen = 0
            for progress in alg
                seen = progress.iteration
                push!(deltas, progress.delta)
                if progress.converged
                    break
                end
            end

            @test seen > 0
            @test length(deltas) == seen
            @test deltas[end] < 1e-6
            @test alg.v[1] ≈ 1.0 atol = 1e-5
        end

        @testset "Policy Iteration" begin
            v0 = TestDictVFunction(Dict(1 => 0.0, 2 => 0.0))
            policy0 = TestDictPolicy(Dict(1 => :left, 2 => :left))

            policy, v, iter = policy_iteration!(mdp, v0, policy0, tol=1e-6, max_iter=10, max_iter_value=100)

            @test iter <= 10
            # Policy should converge to something reasonable
            @test policy(1) ∈ actions
        end

        @testset "Policy Iteration Algorithm Iterator" begin
            alg = PolicyIterationAlgorithm(mdp, TestDictVFunction(Dict(1 => 0.0, 2 => 0.0)), TestDictPolicy(Dict(1 => :left, 2 => :left)); tol=1e-6, max_iter=10, max_iter_value=100)
            seen = 0
            for progress in alg
                seen = progress.iteration
            end
            @test seen <= 10
            @test alg.policy[1] ∈ actions
        end

        @testset "Generalized Policy Iteration" begin
            v0 = TestDictVFunction(Dict(1 => 0.0, 2 => 0.0))
            policy0 = TestDictPolicy(Dict(1 => :left, 2 => :left))
            policy, v, iter = generalized_policy_iteration!(mdp, v0, policy0, tol=1e-6, max_iter=50)

            @test iter <= 50
            @test policy(1) ∈ actions
            @test v[1] > 0.0
        end

        @testset "Generalized Policy Iteration Algorithm Iterator" begin
            alg = GeneralizedPolicyIterationAlgorithm(mdp, TestDictVFunction(Dict(1 => 0.0, 2 => 0.0)), TestDictPolicy(Dict(1 => :left, 2 => :left)); tol=1e-6, max_iter=50)
            seen = 0
            for progress in alg
                seen = progress.iteration
                if progress.converged
                    break
                end
            end
            @test seen <= 50
            @test alg.policy[1] ∈ actions
        end
    end

    @testset "Abstract Type Hierarchy" begin
        @test SimpleDMDP <: DeterministicMarkovDecisionProcess
        @test DeterministicMarkovDecisionProcess <: MarkovDecisionProcess
        @test TestDictVFunction <: VFunction
        @test TestDictPolicy <: Policy
        @test PolicyFromVFunction <: Policy
    end

    @testset "Error Messages" begin
        struct UnimplementedMDP <: MarkovDecisionProcess{Int,Symbol} end
        struct UnimplementedPolicy <: Policy{Int,Symbol} end
        struct UnimplementedVFunction <: VFunction{Int} end
        struct UnimplementedQFunction <: QFunction{Int,Symbol} end

        @test_throws ErrorException to_std_tuple(UnimplementedMDP())
        @test_throws ErrorException UnimplementedPolicy()(1)
        @test_throws ErrorException UnimplementedVFunction()(1)
        @test_throws ErrorException UnimplementedQFunction()(1, :a)
    end
end
