export RLEnvironment

abstract type RLEnvironment end

next_state(env::RLEnvironment, state, action) = error("next_state not implemented for $(typeof(env))")
reward(env::RLEnvironment, state, action) = error("reward not implemented for $(typeof(env))")
is_terminal(env::RLEnvironment, state) = error("is_terminal not implemented for $(typeof(env))")