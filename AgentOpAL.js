/**
 * Class interface for reinforcement learning agent using the Opponent Actor Learning Model (OpAL*) by Collins and Frank.
 * 
 * Intended loop:
 * 
 * let bot = new AgentOpAL(...);
 * 
 * while(condition) {
 *     bot.state = get_state();
 *     let chosen_action = bot.step();
 *     update_world(chosen_action);
 *     bot.reward = get_reward();
 *     bot.update();
 * }
 */

class AgentOpAL {
    #prev_reward;
    #reward;

    constructor(input_dimensionality, action_dimensionality, lambda_go, lambda_no_go, lambda_critic, gamma, go_learning_rate, no_go_learning_rate, critic_learning_rate) {
        this.input_dimensionality = input_dimensionality;
        this.action_dimensionality = action_dimensionality;

        this.input = new Float32Array(input_dimensionality).fill(0);

        this.go_path_weights = new Float32Array(input_dimensionality * action_dimensionality).fill(0);
        this.no_go_path_weights = new Float32Array(input_dimensionality * action_dimensionality).fill(0);

        this.go_path_traces = new Float32Array(input_dimensionality * action_dimensionality).fill(0);
        this.no_go_path_traces = new Float32Array(input_dimensionality * action_dimensionality).fill(0);
        this.lambda_go = lambda_go;
        this.lambda_no_go = lambda_no_go;

        this.go_activations = new Float32Array(action_dimensionality).fill(0);
        this.no_go_activations = new Float32Array(action_dimensionality).fill(0);
        
        this.action_space = new Float32Array(action_dimensionality).fill(0);
        this.rho_raw = 0;
        this.rho = 0;
        this.beta_raw = 0;
        this.beta = 1;
        this.chosen_action = -1;

        this.critic_weights = new Float32Array(input_dimensionality).fill(0);
        this.critic_traces = new Float32Array(input_dimensionality).fill(0);
        this.lambda_critic = lambda_critic;

        this.prev_valuation = 0;
        this.valuation = 0;

        this.go_learning_rate = go_learning_rate;
        this.no_go_learning_rate = no_go_learning_rate;
        this.critic_learning_rate = critic_learning_rate;
        this.gamma = gamma;
        this.delta = 0;

        this.#prev_reward = 0;
        this.#reward = 0;

        for(let i = 0; i < input_dimensionality*action_dimensionality; i++) {
            this.go_path_weights[i] = Math.random();
            this.no_go_path_weights[i] = Math.random();
        }
        for(let i = 0; i < input_dimensionality; i++) this.critic_weights[i] = 2 * Math.random() - 1;
    }

    step() {
        this.calculate_critic();
        this.rho_raw = this.rho_raw * 0.9 + this.#reward * 0.1;
        this.rho = Math.tanh(this.rho_raw);
        this.beta_raw = Math.min(this.beta_raw * 0.9 + this.delta * 0.1, 10);
        this.beta = Math.exp(this.beta_raw);
        this.calculate_actor();
        this.choose_action();
        return this.chosen_action;
    }

    set reward(value) {
        this.#prev_reward = this.#reward;
        this.#reward = value;
    }

    get reward() {
        return this.#reward;
    }

    set state(value) {
        for(let i = 0; i < this.input_dimensionality; i++) this.input[i] = value[i];
    }

    get state() {
        return new Float32Array(this.input);
    }

    update() {
        this.delayed_learn();
        this.update_traces();
    }

    calculate_actor() {
        this.go_activations.fill(0);
        this.no_go_activations.fill(0);
        this.action_space.fill(0);

        for(let i = 0; i < this.input_dimensionality; i++) {
            for(let j = 0; j < this.action_dimensionality; j++) {
                this.go_activations[j] += this.go_path_weights[this.action_dimensionality * i + j] * this.input[i];
                this.no_go_activations[j] += this.no_go_path_weights[this.action_dimensionality * i + j] * this.input[i];
            }
        }
        
        for(let i = 0; i < this.action_dimensionality; i++) {
            this.action_space[i] = this.beta * ((1 + this.rho) * this.go_activations[i] - (1 - this.rho) * this.no_go_activations[i]);
        }

        let max = this.action_space[0];
        for(let i = 1; i < this.action_dimensionality; i++) if(this.action_space[i] > max) max = this.action_space[i];

        let sum = 0;
        for(let i = 0; i < this.action_dimensionality; i++) {
            this.action_space[i] = Math.exp(this.action_space[i] - max);
            sum += this.action_space[i];
        }

        for(let i = 0; i < this.action_dimensionality; i++) this.action_space[i] /= sum;
    }

    choose_action() {
        let acc = 0;
        let rand = Math.random();
        this.chosen_action = -1;
        for(let i = 0; i < this.action_dimensionality; i++) {
            acc += this.action_space[i];
            if(rand <= acc) {
                this.chosen_action = i;
                break;
            }
        }
        if(this.chosen_action == -1) this.chosen_action = this.action_dimensionality - 1;
    }

    calculate_critic() {
        this.prev_valuation = this.valuation;
        this.valuation = 0;
        for(let i = 0; i < this.input_dimensionality; i++) this.valuation += this.critic_weights[i] * this.input[i];
    }

    update_traces() {
        for(let i = 0; i < this.input_dimensionality; i++) {
            for(let j = 0; j < this.action_dimensionality; j++) {
                let index = this.action_dimensionality * i + j;
                let gradient = ((this.chosen_action == j ? 1 : 0) - this.action_space[j]) * this.input[i];
                this.go_path_traces[index] = this.lambda_go * this.gamma * this.go_path_traces[index] + gradient;
                this.no_go_path_traces[index] = this.lambda_no_go * this.gamma * this.no_go_path_traces[index] - gradient;
            }

            this.critic_traces[i] = this.lambda_critic * this.gamma * this.critic_traces[i] + this.input[i];
        }
    }

    // Intentionally delayed by one step, since it's meant for online continuous learning
    delayed_learn() {
        this.delta = this.#prev_reward + this.gamma * this.valuation - this.prev_valuation;

        for(let i = 0; i < this.input_dimensionality * this.action_dimensionality; i++) {
            this.go_path_weights[i] += this.go_learning_rate * this.delta * this.go_path_weights[i] * this.go_path_traces[i];
            this.no_go_path_weights[i] += this.no_go_learning_rate * this.delta * this.no_go_path_weights[i] * this.no_go_path_traces[i];

            this.go_path_weights[i] = Math.max(1e-4, Math.min(500, this.go_path_weights[i]));
            this.no_go_path_weights[i] = Math.max(1e-4, Math.min(500, this.no_go_path_weights[i]));
        }
        for(let i = 0; i < this.input_dimensionality; i++) {
            this.critic_weights[i] += this.critic_learning_rate * this.delta * this.critic_traces[i];
            this.critic_weights[i] = Math.max(-500, Math.min(500, this.critic_weights[i]));
        }
    }
}

module.exports = { AgentOpAL };