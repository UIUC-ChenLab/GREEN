import os
import pickle
import random
import time
from copy import deepcopy
from itertools import permutations 
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
import dgl

from .utils import ReplayBuffer, PrioritizedReplayBuffer, Logger, TestMetric, set_global_seed

class DQN:
    """
    # Required parameters.
    envs : List of environments to use.
    network : Choice of neural network.

    # Initial network parameters.
    init_network_params : Pre-trained network to load upon initialisation.
    init_weight_std : Standard deviation of initial network weights.

    # DQN parameters
    double_dqn : Whether to use double DQN (DDQN).
    update_target_frequency : How often to update the DDQN target network.
    gamma : Discount factor.

    # Replay buffer.
    replay_start_size : The capacity of the replay buffer at which training can begin.
    replay_buffer_size : Maximum buffer capacity.
    minibatch_size : Minibatch size.
    update_frequency : Number of environment steps taken between parameter update steps.

    # Learning rate
    update_learning_rate : Whether to dynamically update the learning rate (if False, initial_learning_rate is always used).
    initial_learning_rate : Initial learning rate.
    peak_learning_rate : The maximum learning rate.
    peak_learning_rate_step : The timestep (from the start, not from when training starts) at which the peak_learning_rate is found.
    final_learning_rate : The final learning rate.
    final_learning_rate_step : The timestep of the final learning rate.

    # Optional regularization.
    max_grad_norm : The norm grad to clip gradients to (None means no clipping).
    weight_decay : The weight decay term for regularisation.

    # Exploration
    update_exploration : Whether to update the exploration rate (False would tend to be used with NoisyNet layers).
    initial_exploration_rate : Inital exploration rate.
    final_exploration_rate : Final exploration rate.
    final_exploration_step : Timestep at which the final exploration rate is reached.

    # Loss function
    adam_epsilon : epsilon for ADAM optimisation.
    loss="mse" : Loss function to use.

    # Saving the agent
    network_save_path : Folder into which the network parameters are saved.

    # Testing the agent
    evaluate : Whether to test the agent during training.
    test_envs : List of test environments.  None means the training environments (envs) are used.
    test_episodes : Number of episodes at each test point.

    # Other
    logging : Whether to log.
    log_columns : types of data to record.
    log_filepath : filepath of the train log file.
    seed : The global seed to set.  None means randomly selected.
    """
    def __init__(
        self,
        envs,
        network,     # should have already been initialized
        device = None,  # the device we put GNN on

        # DQN parameters
        double_dqn = True,
        update_target_frequency=10000,
        gamma=0.99,
        reward_config='server_only',
        n_steps=[1],

        # Replay buffer.
        replay_start_size=5000,
        replay_buffer_size=50000,
        minibatch_size=64,
        update_frequency=1,
        use_priortized_replay_buffer=False,

        # Learning rate
        update_learning_rate = True,
        initial_learning_rate = 0,
        peak_learning_rate = 1e-3,
        peak_learning_rate_step = 10000,
        final_learning_rate = 5e-5,
        final_learning_rate_step = 200000,

        # Optional regularization.
        max_grad_norm=None,
        weight_decay=0,

        # Exploration
        update_exploration=True,
        initial_exploration_rate=1,
        final_exploration_rate=0.1,
        final_exploration_step=1000000,
        allow_init_random_acts=True,    # if True, allow doing random actions when filling in replay buffer before training

        # lookahead
        lookahead_length=0,
        lookahead_num_branches=1,
        lookahead_deviation_prob=0.1,
        lookahead_train_keep_primary_path=False,
        lookahead_test_keep_primary_path=True,
        lookahead_thresh=0.9,
        lookahead_step_prob=1.0,
        lookahead_use_thresh=False,

        # Loss function
        adam_epsilon=1e-8,
        loss="mse",
        loss_reduction='mean',

        # Saving the agent
        network_save_path='network',

        COSCO_max_intervals=288,
        use_COSCO = False,
        COSCO_results_filepath = 'COSCO_results.csrt',

        # Testing the agent
        evaluate=True,
        test_envs=None,
        test_all=True,
        test_ratios=False,
        test_batchsize=400,
        test_episodes=20,    # invalidated if test_all==True
        test_frequency=20000,
        test_metric_weights={'energytotalinterval': 1/3600/1000, 'slaviolations': 1/1000}, 
        parallel_eval=False,

        # Other
        logging=True,
        log_columns = ['timestep', 'loss', 'train_score', 'test_score', 'train_ratio', 'test_ratio'],
        log_filepath='./trainlogs.csv',
        seed=None
    ):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        self.double_dqn = double_dqn
        self.replay_start_size = replay_start_size
        self.replay_buffer_size = replay_buffer_size
        self.gamma = gamma
        self.update_target_frequency = update_target_frequency
        self.minibatch_size = minibatch_size
        self.n_steps = n_steps
        self.reward_config = reward_config
        if "MC" in self.reward_config:
            print("INFO: 'MC' is detected in reward_config, using Monte-Carlo reward and training configs...")
            if self.n_steps != 1:
                print("Monte-Carlo Q learning does not need n_steps, resetting to default n_steps...")
            self.n_steps = 1
        # lookahead predict settings
        self.lookahead_length = lookahead_length
        self.lookahead_num_branches = lookahead_num_branches
        self.lookahead_deviation_prob = lookahead_deviation_prob
        self.lookahead_train_keep_primary_path = lookahead_train_keep_primary_path
        self.lookahead_test_keep_primary_path = lookahead_test_keep_primary_path
        self.lookahead_step_prob = lookahead_step_prob
        self.lookahead_thresh = lookahead_thresh
        self.lookahead_use_thresh = lookahead_use_thresh
        if self.lookahead_length > 0:
            print("Lookahead with length", self.lookahead_length, ", doing lookahead in training and testing...")
            if self.lookahead_use_thresh:
                print("Lookahead with threshold:", self.lookahead_thresh)
            else:
                print("Lookahead in random explorations using deviation prob:", self.lookahead_deviation_prob)
        # training settings
        self.timestep = 0
        self.best_score = -np.inf   # higher is better
        self.update_learning_rate = update_learning_rate
        self.initial_learning_rate = initial_learning_rate
        self.peak_learning_rate = peak_learning_rate
        self.peak_learning_rate_step = peak_learning_rate_step
        self.final_learning_rate = final_learning_rate
        self.final_learning_rate_step = final_learning_rate_step
        self.allow_init_random_acts = allow_init_random_acts
        self.max_grad_norm = max_grad_norm
        self.weight_decay=weight_decay
        self.update_frequency = update_frequency
        self.update_exploration = update_exploration
        self.initial_exploration_rate = initial_exploration_rate
        self.epsilon = self.initial_exploration_rate
        self.final_exploration_rate = final_exploration_rate
        self.final_exploration_step = final_exploration_step
        self.adam_epsilon = adam_epsilon
        self.logging = logging
        self.log_columns = log_columns
        self.log_filepath = log_filepath
        self.loss_reduction = loss_reduction
        self.seed = random.randint(0, 1e6) if seed is None else seed
        set_global_seed(self.seed)

        if callable(loss):
            self.loss = loss
        else:
            try:
                self.loss = {'huber': F.smooth_l1_loss, 'mse': F.mse_loss, 'l1': F.l1_loss}[loss]
            except KeyError:
                raise ValueError("loss must be 'huber', 'mse', 'l1', or a callable")

        if type(envs)!=list:
            envs = [envs]
        self.envs = envs
        if type(test_envs) != list:
            test_envs = [test_envs]
        self.test_envs = test_envs
        self.env  = self.get_random_env()

        self.replay_buffer = ReplayBuffer(self.replay_buffer_size)

        self.network = network.to(self.device)
        self.target_network = deepcopy(network).to(self.device)
        for param in self.target_network.parameters():
            param.requires_grad = False

        self.optimizer = optim.Adam(self.network.parameters(), lr=self.initial_learning_rate, eps=self.adam_epsilon,
                                    weight_decay=self.weight_decay)

        self.evaluate = evaluate
        if test_all:
            self.train_eval_episodes = len(self.envs)
            self.test_eval_episodes = len(self.test_envs)
        else:
            self.train_eval_episodes = int(test_episodes)
            self.test_eval_episodes = int(test_episodes)
        self.test_ratios = test_ratios
        self.use_COSCO = use_COSCO
        if self.use_COSCO:
            self.test_ratios = False
        if test_ratios:
            for i in range(len(self.test_envs)):
                try:
                    float(self.test_envs[i].backend_data['global_best_sol']['value'])
                except:
                    print("test_env", i, "does not have global best sol, setting test_ratios=False...")
                    self.test_ratios = False
                    break
        self.COSCO_max_intervals = COSCO_max_intervals
        self.COSCO_results_filepath = COSCO_results_filepath
        self.test_batchsize = test_batchsize
        self.test_frequency = test_frequency
        self.test_metric_weights = test_metric_weights
        self.parallel_eval = parallel_eval
        self.network_save_path = network_save_path


    def get_random_env(self, envs=None):
        if envs is None:
            env = random.sample(self.envs, k=1)[0]
        else:
            env = random.sample(envs, k=1)[0]
        return env


    def learn(self, timesteps, reset_timestep=False, verbose=False):
        if self.logging:
            logger = Logger(columns=self.log_columns)
        if reset_timestep:
            self.timestep = 0

        # Initialise the state and score
        state = self.env.reset(reset_backend=(self.env.backend.simulator.interval >= self.COSCO_max_intervals), 
                               refresh_backend_data=True)
        if not self.use_COSCO:
            score = self.env.curScore()
        else:
            score = 0.0
        
        losses_eps = []
        t1 = time.time()
        experiences = []

        is_training_ready = False
        last_update_timestep = self.timestep
        last_update_target_timestep = self.timestep
        last_test_timestep = self.timestep

        while self.timestep < timesteps:
            # check if is training ready
            if not is_training_ready:
                if len(self.replay_buffer) >= self.replay_start_size:
                    print('\nAll buffers have {} transitions stored - training is starting!\n'.format(self.replay_start_size))
                    is_training_ready=True
            else:
                self.timestep += 1
            # Choose action
            if self.lookahead_length > 0:
                if not self.lookahead_use_thresh:
                    PA = self.predict_lookahead(envs=[self.env], H=self.lookahead_length, M=self.lookahead_num_branches, 
                        deviation_prob=max(self.lookahead_deviation_prob, self.epsilon), use_target_nn=True, 
                        one_path_without_deviation=self.lookahead_train_keep_primary_path)
                else:
                    PA = self.predict_lookahead_thresh(envs=[self.env], H=self.lookahead_length, M=self.lookahead_num_branches, 
                        thresh=self.lookahead_thresh, use_target_nn=True)
            else:
                PA = self.act(state=state, PA_name=self.env.next_PA_name(), is_training_ready=is_training_ready, allow_init_random_acts=self.allow_init_random_acts)
            # Update epsilon
            if self.update_exploration:
                self.update_epsilon(self.timestep)
            # Update learning rate
            if self.update_learning_rate:
                self.update_lr(self.timestep)
            # Perform action in environment
            if self.env.return_exprs_together == False:
                # get transitions step by step.
                state_next, reward, done, _ = self.env.partialStep(PA)
                env_done = done
                score += reward
                reward = torch.as_tensor([reward], dtype=torch.float)
                done = torch.as_tensor([done], dtype=torch.float)
                # convert PA to PAT, partial action tensor, with format:
                # tensor([pod_idx, - n_servers - 1]) or tensor([- n_pods - 1, server_idx])
                PA_name = next(iter(PA))
                if PA_name == 'pod':
                    PAT = torch.tensor([PA[PA_name], -state.num_nodes("server")-1], device=state.device)
                    experiences.append([state, PAT, reward, state_next, done])
                elif PA_name == 'server':
                    PAT = torch.tensor([-state.num_nodes("pod")-1, PA[PA_name]], device=state.device)
                    experiences.append([state, PAT, reward, state_next, done])
                else:
                    raise ValueError("PA_name: "+str(PA_name)+" is not understood")
            else:
                # get transitions only when self.env is done, else get next state.
                state_next, reward, done, cur_experiences = self.env.partialStep(PA)
                env_done = done
                if env_done:
                    for cur_expr in cur_experiences:
                        state_next, reward, done = cur_expr
                        score += reward
                        # Store transition in replay buffer
                        reward = torch.as_tensor([reward], dtype=torch.float)
                        done = torch.as_tensor([done], dtype=torch.float)
                        # convert PA to PAT, partial action tensor, with format:
                        # tensor([pod_idx, - n_servers - 1]) or tensor([- n_pods - 1, server_idx])
                        PA_name = next(iter(PA))
                        if PA_name == 'pod':
                            PAT = torch.tensor([PA[PA_name], -state.num_nodes("server")-1], device=state.device)
                            experiences.append([state, PAT, reward, state_next, done])
                        elif PA_name == 'server':
                            PAT = torch.tensor([-state.num_nodes("pod")-1, PA[PA_name]], device=state.device)
                            experiences.append([state, PAT, reward, state_next, done])
                        else:
                            raise ValueError("PA_name: "+str(PA_name)+" is not understood")
            # check if env is done or not
            if env_done:
                if verbose:
                    metrics_to_print = OrderedDict()
                    metrics_to_print['timestep'] = self.timestep
                    metrics_to_print['episode time'] = self.env.current_step
                    metrics_to_print['score'] = np.round(score, 5)
                    if self.test_ratios:
                        metrics_to_print['ratio'] = np.round(score / self.env.backend_data['global_best_sol']['value'], 5)
                    if not is_training_ready:
                        metrics_to_print['replay buffer size'] = len(self.replay_buffer)
                    else:
                        metrics_to_print['loss'] = "{:.3e}".format(np.mean(losses_eps))
                    metrics_to_print['time(s)'] = round(time.time() - t1, 3)
                    print(", ".join([str(key)+": "+str(value)for key, value in metrics_to_print.items()]))
                # update replay buffer
                assert len(experiences) % 2 == 0, "experiences collected in this env is not all pod-server PA pairs, length is odd"
                self.update_replay_buffer(experiences=experiences, reward_config=self.reward_config, n_steps=self.n_steps)
                experiences = []
                # update target network, evaluate agent
                if is_training_ready:
                    # Periodically update target network
                    if self.timestep - last_update_target_timestep >= self.update_target_frequency:
                        last_update_target_timestep = (self.timestep // self.update_target_frequency) * self.update_target_frequency
                        self.target_network.load_state_dict(self.network.state_dict())
                        # test agent on train and/or envs
                        if self.timestep - last_test_timestep >= self.test_frequency and self.evaluate:
                            last_test_timestep = (self.timestep // self.test_frequency) * self.test_frequency
                            log_data = {'timestep':[self.timestep], 'loss': [np.mean(losses_eps)]}  # dict of {str: list}
                            if not self.use_COSCO:
                                if self.test_ratios:
                                    train_score, train_ratio = self.evaluate_agent(eval_ratio=True, use_test_envs=False)
                                    print('\nTrain score: {}\n'.format(np.round(train_score, 6)), 'Train ratio: {}\n'.format(np.round(train_ratio, 6)))
                                    test_score, test_ratio = self.evaluate_agent(eval_ratio=True, use_test_envs=True)
                                    print('\nTest score: {}\n'.format(np.round(test_score, 6)), 'Test ratio: {}\n'.format(np.round(test_ratio, 6)))
                                    log_data['train_score'], log_data['test_score'] = [train_score], [test_score]
                                    log_data['train_ratio'], log_data['test_ratio'] = [train_ratio], [test_ratio]
                                else:
                                    train_score = self.evaluate_agent(use_test_envs=False)
                                    print('\nTrain score: {}\n'.format(np.round(train_score,6)))
                                    test_score = self.evaluate_agent(use_test_envs=True)
                                    print('\nTest score: {}\n'.format(np.round(test_score, 6)))
                                    log_data['train_score'], log_data['test_score'] = [train_score], [test_score]
                            else:
                                # obtain cosco results and save to files
                                # train_score = self.evaluate_agent_COSCO(num_intervals=self.COSCO_max_intervals, eval_ratio=False,
                                #                     use_test_envs=False, return_per_env=False, eval_unscs=False, verbose=verbose,
                                #                     results_save_path=self.COSCO_results_filepath)
                                # print('\nTrain score: {}\n'.format(np.round(train_score, 6)))
                                test_score = self.evaluate_agent_COSCO(num_intervals=self.COSCO_max_intervals, eval_ratio=False, 
                                                    use_test_envs=True, return_per_env=False, eval_unscs=False, verbose=verbose,
                                                    results_save_path=self.COSCO_results_filepath)
                                print('\nTest score: {}\n'.format(np.round(test_score, 6)))
                                log_data['test_score'] = [test_score]
                            # save network
                            if test_score > self.best_score:
                                self.saveAgent(os.path.splitext(self.network_save_path)[0] + "_best")
                                self.best_score = test_score
                            self.saveAgent(os.path.splitext(self.network_save_path)[0] + str(self.timestep))
                            # update log
                            if self.logging:
                                logger.addRows(data=log_data)
                                logger.appendToFile()
                # get new env and corrsponding replay buffer, update scores and loss
                self.env = self.get_random_env()
                state = self.env.reset(reset_backend=(self.env.backend.simulator.interval >= self.COSCO_max_intervals), refresh_backend_data=True)
                if not self.use_COSCO:
                    score = self.env.curScore()
                else:
                    score = 0.0
                losses_eps = []
                t1 = time.time()
            else:
                # if env is not done, update state and continue
                state = state_next
            # train the main network
            if self.timestep - last_update_timestep >= self.update_frequency and is_training_ready:
                last_update_timestep = (self.timestep // self.update_frequency) * self.update_frequency
                # Sample a batch of transitions
                transitions = self.replay_buffer.sample(self.minibatch_size, self.device)
                # Train on selected batch
                loss = self.train_step(transitions, loss_MC=('MC' in self.reward_config))
                losses_eps.append(loss)



    def update_replay_buffer(self, experiences, reward_config='server_only', n_steps=[2]):
        # calibrate the experiences based on different reward configurations
        calib_exprs = []
        if self.reward_config == "server_only":
            calib_exprs = experiences
        elif self.reward_config == "even_split":
            for i in range(len(experiences)//2):
                pod_exp = experiences[2*i]
                server_exp = experiences[2*i + 1]
                pod_state, pod_PAT, pod_rew, pod_state_next, pod_done = pod_exp
                server_state, server_PAT, server_rew, server_state_next, server_done = server_exp
                calib_exprs.append([pod_state, pod_PAT, server_rew/2, pod_state_next, pod_done])
                calib_exprs.append([server_state, server_PAT, server_rew/2, server_state_next, server_done])
        elif self.reward_config == 'even_split_final_high':
            for i in range(len(experiences)//2):
                pod_exp = experiences[2*i]
                server_exp = experiences[2*i + 1]
                pod_state, pod_PAT, pod_rew, pod_state_next, pod_done = pod_exp
                server_state, server_PAT, server_rew, server_state_next, server_done = server_exp
                if i < len(experiences)//2 - 1:
                    server_rew = server_rew / len(experiences)
                calib_exprs.append([pod_state, pod_PAT, server_rew/2, pod_state_next, pod_done])
                calib_exprs.append([server_state, server_PAT, server_rew/2, server_state_next, server_done])
        elif self.reward_config == 'final_only':
            final_score = self.env.curScore()
            for i in range(len(experiences)):
                cur_state, cur_PAT, cur_rew, cur_state_next, cur_done = experiences[i]
                if i < len(experiences) - 1:
                    cur_rew = torch.zeros_like(cur_rew)
                calib_exprs.append([cur_state, cur_PAT, cur_rew, cur_state_next, cur_done])
        elif self.reward_config == 'server_only_final_high':
            for i in range(len(experiences)):
                state, PAT, rew, state_next, done = experiences[i]
                if i < len(experiences) - 1:
                    rew = rew / len(experiences)
                calib_exprs.append([state, PAT, rew, state_next, done])
        elif self.reward_config == 'FV_MC':
            # first-visit Monte-Carlo learning, each state is visited at most once, we don't allow regrets on envs
            assert self.env.allow_regret==False 
            G_cur = 0.0
            for i in range(len(experiences)-1, -1, -1):
                state, PAT, rew, state_next, done = experiences[i]
                G_cur = G_cur * self.gamma + rew
                calib_exprs.append([state, PAT, G_cur.detach().clone(), state_next, done])
        else:
            raise ValueError("DQN class parameter self.reward_config not recognized, cannot be: "+str(self.reward_config))
        # generate n-step TD calibrated experiences and add to replay buffer
        assert len(calib_exprs) == len(experiences)
        for n_step in n_steps:
            for i in range(len(calib_exprs) - n_step + 1):
                cur_state, cur_PAT, cur_reward, cur_state_next, cur_done = calib_exprs[i]
                nst_state, nst_PAT, nst_reward, nst_state_next, nst_done = calib_exprs[i+n_step-1] # the next step state's transition
                n_step_rewards = cur_reward
                for j in range(i+1, i+n_step):
                    _, _, rew, _, _ = calib_exprs[j]
                    n_step_rewards += rew * self.gamma ** (j-i) 
                self.replay_buffer.add(deepcopy(cur_state), cur_PAT.detach().clone(), n_step_rewards.detach().clone(), 
                        deepcopy(nst_state_next), nst_done.detach().clone(), torch.tensor([n_step], device=cur_state.device))
        # after we add all transitions into replay buffer, we (optionally) clear experiences
        experiences = []


    def pretrain(self, timesteps, reset_timestep=False, verbose=False, print_frequency=100, soft_env_swap=False):
        # soft_env_swap: if we gradually change envs in replay buffer as we pretrain, or update a lot at a time
        #TODO: add support for return_exprs_together
        if reset_timestep:
            self.timestep = 1
        losses_eps = []
        t1 = time.time()
        is_training_ready = False
        
        # init settings for number of envs cached in replay buffer
        valid_envs = [env for env in self.envs if -1 not in env.backend_data['global_best_sol']['sol']]
        valid_n_trans = [int(np.math.factorial(env.n_nodes('pod')) * 2 * env.n_nodes('pod')) for env in valid_envs]
        # determine how frequent we need to re-generate transitions from global optimally solved envs 
        if not soft_env_swap:
            envs_switch_freq = int(timesteps * self.replay_buffer_size / np.sum(valid_n_trans))
        else:
            envs_switch_freq = 1

        # sample reuse factor is the average times of each transition being reused
        sample_reuse_factor = self.minibatch_size * timesteps / np.sum(valid_n_trans)
        print("The pretraining sample reuse factor is:", sample_reuse_factor)

        # main pretrain loop            
        while self.timestep < timesteps:
            self.timestep += 1
            # Periodically update replay buffer by generating new transitions from train envs
            if self.timestep % envs_switch_freq == 0:
                print("re-filling replay buffer...")
                buffer_filled_count = 0
                if not soft_env_swap:
                    # randomly select a set of envs, use their global best solutions to fill replay buffer
                    np.random.shuffle(valid_envs)
                    for i in range(len(valid_envs)):
                        pod_sol = np.array(valid_envs[i].backend_data['global_best_sol']['sol'])
                        for order in list(permutations(np.arange(len(pod_sol)))):
                            valid_envs[i].reset(reset_backend=False)
                            experiences = []
                            for pod_idx in order:
                                last_state = valid_envs[i].curState()
                                last_state_next, last_reward, last_done, _ = valid_envs[i].partialStep({'pod':pod_idx})
                                last_PAT = torch.tensor([pod_idx, -last_state.num_nodes("server")-1], device=last_state.device)
                                last_reward = torch.as_tensor([last_reward], dtype=torch.float)
                                last_done = torch.as_tensor([last_done], dtype=torch.float)
                                
                                state = valid_envs[i].curState()
                                state_next, reward, done, _ = valid_envs[i].partialStep({'server':pod_sol[pod_idx]})
                                PAT = torch.tensor([-state.num_nodes("pod")-1, pod_sol[pod_idx]], device=state.device)
                                reward = torch.as_tensor([reward], dtype=torch.float)
                                done = torch.as_tensor([done], dtype=torch.float)
                            
                                experiences.append([last_state, last_PAT, last_reward, last_state_next, last_done])
                                experiences.append([state, PAT, reward, state_next, done])
                                buffer_filled_count += 2
                            self.update_replay_buffer(experiences=experiences, reward_config=self.reward_config, n_steps=self.n_steps)
                        if buffer_filled_count >= self.replay_buffer_size:
                            break
                else:
                    raise NotImplementedError()
            # Sample a batch of transitions and train on this sampled batch
            transitions = self.replay_buffer.sample(self.minibatch_size, self.device)
            loss = self.pretrain_step(transitions, loss_MC=("MC" in self.reward_config))
            losses_eps.append(loss)
            if verbose and self.timestep%print_frequency==0:
                loss_str = "{:.4e}".format(np.mean(losses_eps))
                print("pretrain step : {}, loss: {}, time : {} s".format(
                        (self.timestep), loss_str, round(time.time() - t1, 3)))
                t1 = time.time()
                losses_eps = []
            # Periodically update target network
            if self.timestep % self.update_target_frequency == 0:
                self.target_network.load_state_dict(self.network.state_dict())
                # evaluate network
                if self.evaluate:
                    if self.test_ratios:
                        train_score, train_ratio = self.evaluate_agent(eval_ratio=True, use_test_envs=False)
                        print('\nTrain score: {}'.format(np.round(train_score, 3)))
                        print('Train ratio: {}\n'.format(np.round(train_ratio, 3)))
                        test_score, test_ratio = self.evaluate_agent(eval_ratio=True, use_test_envs=True)
                        print('\nTest score: {}'.format(np.round(test_score, 3)))
                        print('Test ratio: {}\n'.format(np.round(test_ratio, 3)))
                    else:
                        train_score = self.evaluate_agent(use_test_envs=False)
                        print('\nTrain score: {}\n'.format(np.round(train_score,3)))
                        test_score = self.evaluate_agent(use_test_envs=True)
                        print('\nTest score: {}\n'.format(np.round(test_score,3)))
                    # save network
                    if test_score > self.best_score:
                        self.saveAgent(os.path.splitext(self.network_save_path)[0] + "_best")
                        self.best_score = test_score
                    self.saveGNN(os.path.splitext(self.network_save_path) + str(self.timestep))



    def train_step(self, transitions, loss_MC=False):
        # unpack transistions
        states, PPG, ASRG, PATs, rewards, next_states, next_PPG, next_ASRG, dones, n_steps = transitions
        if not loss_MC:
            # temporal difference learning, use rewards and target Q network to train Q network
            loss = self._loss_TD(
                states=states, PPG=PPG, ASRG=ASRG, next_states=next_states, next_PPG=next_PPG, next_ASRG=next_ASRG, 
                PATs=PATs, rewards=rewards, dones=dones, n_steps=n_steps, reduction=self.loss_reduction
            )
        else:
            # monte-carlo learning, directly use rewards to train Q network
            loss = self._loss_MC(
                states=states, PPG=PPG, ASRG=ASRG, PATs=PATs, rewards=rewards, reduction=self.loss_reduction)
        # update weights
        self.optimizer.zero_grad()
        loss.backward()
        #Optional gradient clipping
        if self.max_grad_norm is not None: 
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        # gradient descent step and return loss
        self.optimizer.step()
        return loss.item()

    
    def pretrain_step(self, transitions, loss_MC=False):
        # unpack transistions
        states, PPG, ASRG, PATs, rewards, next_states, next_PPG, next_ASRG, dones, n_steps = transitions
        if not loss_MC:
            # temporal difference learning, use rewards and target Q network to train Q network
            loss = self.pretrain_loss(
                states=states, next_states=next_states, next_PPG=next_PPG, next_ASRG=next_ASRG, PATs=PATs, 
                rewards=rewards, dones=dones, n_steps=n_steps, reduction=self.loss_reduction
            )
        else:
            # monte-carlo learning, directly use rewards to train Q network
            loss = self._loss_MC(
                states=states, PPG=PPG, ASRG=ASRG, PATs=PATs, rewards=rewards, reduction=self.loss_reduction)
        # update weights
        self.optimizer.zero_grad()
        loss.backward()
        #Optional gradient clipping
        if self.max_grad_norm is not None: 
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        # gradient descent step and return loss
        self.optimizer.step()
        return loss.item()


    def _calculate_allowed_q_preds(self, states, preds):
        '''
        Given (batched or single) DGL heterograph as states, and inferencing output preds from GNN,
            select the corresponding allowed maxed q-values, collect in a squeezed tensor and return it.
        Return:
            1-d tensor of q values.
        '''
        num_pods_pergraph = tuple(states.batch_num_nodes('pod'))
        num_servers_pergraph = tuple(states.batch_num_nodes('server'))
        B_pod_masks = torch.split(states.ndata['PAsAllowedMask']['pod'], num_pods_pergraph)
        B_server_masks = torch.split(states.ndata['PAsAllowedMask']['server'], num_servers_pergraph)
        B_pod_preds = torch.split(preds['pod'], num_pods_pergraph)
        B_server_preds = torch.split(preds['server'], num_servers_pergraph)
        # batched PA_values calculation
        num_graphs = len(B_pod_masks)
        q_values = []
        for i in range(num_graphs):
            node_masks = torch.hstack([B_pod_masks[i].squeeze(), B_server_masks[i].squeeze()]).nonzero()
            if len(node_masks) > 0:
                node_preds = torch.hstack([B_pod_preds[i].squeeze(), B_server_preds[i].squeeze()])
                cur_q_value = torch.max(node_preds[node_masks])
                q_values.append(cur_q_value)
            else:
                # in case no actions are available, take 0 as q value as 'placeholder'
                q_values.append(torch.tensor([0.0], dtype=B_pod_preds.dtype, device=B_pod_preds.device))
        q_values = torch.hstack(q_values).squeeze()
        return q_values
    

    def _extract_q_values(self, states, PATs, preds, check_PAsAllowedMask=False):
        '''
        Given (batched or single) DGL heterograph as states, inferencing output from GNN as preds,
            and partial action tensors as PATs (with shape [n_graphs, 2]), extract the sections of 
            preds corrsponding to PATs. No PAsAllowedMask error check is used.
        Return: 
            1-d tensor of q values.
        '''
        if not check_PAsAllowedMask:
            # faster implementation
            assert PATs.shape[1] == 2
            # preds are concatenated, first section is pod, last section is server
            preds = torch.hstack([preds['pod'].squeeze(), preds['server'].squeeze()])
            # do the exclusive cumulative sum
            concat_n_nodes = torch.hstack([states.batch_num_nodes('pod').squeeze(), states.batch_num_nodes('server').squeeze()])
            concat_n_nodes = concat_n_nodes.roll(1)
            concat_n_nodes[0] = 0
            batch_stacked_offsets = torch.vstack(torch.tensor_split(torch.cumsum(concat_n_nodes, dim=0), 2)).T # shape=(n_graphs, 2)
            batch_stacked_idxes = (PATs.flatten() >= 0).nonzero()   # shape=(n_graphs, 2)
            offsets = torch.take(batch_stacked_offsets, batch_stacked_idxes).squeeze()
            PA_idxes = torch.take(PATs, batch_stacked_idxes).squeeze()
            pred_idxes = offsets + PA_idxes
            return torch.take(preds, pred_idxes)
        else:
            # slower implementation with checking PAsAllowedMasks
            num_pods_pergraph = tuple(states.batch_num_nodes('pod'))
            num_servers_pergraph = tuple(states.batch_num_nodes('server'))
            B_pod_masks = torch.split(states.ndata['PAsAllowedMask']['pod'], num_pods_pergraph)
            B_server_masks = torch.split(states.ndata['PAsAllowedMask']['server'], num_servers_pergraph)
            B_pod_preds = torch.split(preds['pod'], num_pods_pergraph)
            B_server_preds = torch.split(preds['server'], num_servers_pergraph)
            num_graphs = len(B_pod_masks)
            q_values = []
            for i in range(num_graphs):
                node_masks = torch.hstack([B_pod_masks[i].squeeze(), B_server_masks[i].squeeze()])
                node_preds = torch.hstack([B_pod_preds[i].squeeze(), B_server_preds[i].squeeze()])
                if PATs[i][0] >= 0:
                    assert PATs[i][1] < 0
                    assert node_masks[PATs[i, 0]] > 0
                    q_values.append(node_preds[PATs[i, 0]])
                else:
                    assert PATs[i][0] < 0
                    server_idx = PATs[i, 1] + num_pods_pergraph[i]
                    assert node_masks[server_idx] > 0
                    q_values.append(node_preds[server_idx])
            q_values = torch.hstack(q_values).squeeze() 
            return q_values


    def _loss_imitation(self, states, true_PATs, q_preds, margin=0.8, reduction='mean'):
        num_pods_pergraph = tuple(states.batch_num_nodes('pod'))
        num_servers_pergraph = tuple(states.batch_num_nodes('server'))
        B_pod_masks = torch.split(states.ndata['PAsAllowedMask']['pod'], num_pods_pergraph)
        B_server_masks = torch.split(states.ndata['PAsAllowedMask']['server'], num_servers_pergraph)
        B_pod_preds = torch.split(q_preds['pod'], num_pods_pergraph)
        B_server_preds = torch.split(q_preds['server'], num_servers_pergraph)
        PATs = true_PATs.clone()
        PATs[:, 1] = PATs[:, 1] + torch.tensor(num_pods_pergraph, device=true_PATs.device) * (PATs[:, 1] > 0)
        PA_node_idxes = torch.max(PATs, dim=1, keepdim=False).values
        # batched PA_values calculation
        num_graphs = len(B_pod_masks)
        q_values = []
        for i in range(num_graphs):
            node_masks = torch.hstack([B_pod_masks[i].squeeze(), B_server_masks[i].squeeze()]).nonzero()
            node_preds = torch.hstack([B_pod_preds[i].squeeze(), B_server_preds[i].squeeze()])
            offsets = margin * torch.ones_like(node_preds)
            offsets[PA_node_idxes[i]] = 0.0
            node_preds = node_preds + offsets
            cur_q_value = torch.max(node_preds[node_masks])
            q_values.append(cur_q_value)
        q_values = torch.hstack(q_values).squeeze() 
        losses = q_values - self._extract_q_values(states=states, PATs=true_PATs, preds=q_preds)
        if reduction == 'sum':
            return torch.sum(losses)
        elif reduction == 'mean':
            return torch.mean(losses)
        else:
            raise ValueError("reduction can only be one of ['sum', 'mean'], but is: "+str(reduction))


    def _loss_TD(self, states, PPG, ASRG, next_states, next_PPG, next_ASRG, PATs, rewards, dones, n_steps, reduction='mean'):
        # do network inferences
        preds = self.network(bg=states, PPG=PPG, ASRG=ASRG)
        target_preds = self.target_network(bg=next_states, PPG=next_PPG, ASRG=next_ASRG)
        with torch.no_grad():
            if self.double_dqn:
                next_preds = self.network(bg=next_states, PPG=next_PPG, ASRG=next_ASRG)
                greedy_PATs = self._predict(states=next_states, preds=next_preds, use_PATs=True)
                q_value_target = self._extract_q_values(states=next_states, PATs=greedy_PATs, preds=target_preds)
            else:
                q_value_target = self._calculate_allowed_q_preds(states=states, preds=target_preds)
        # Calculate TD target
        rewards, dones, n_steps = rewards.flatten(), dones.flatten(), n_steps.flatten()
        td_target = rewards + (1 - dones) * self.gamma**(n_steps) * q_value_target
        # Calculate Q value
        q_values = self._extract_q_values(states=states, PATs=PATs, preds=preds)
        # Calculate loss
        return self.loss(q_values, td_target, reduction=reduction)


    def _loss_MC(self, states, PPG, ASRG, PATs, preds, rewards, reduction='mean'):
        # do network inferences
        preds = self.network(bg=states, PPG=PPG, ASRG=ASRG)
        # Calculate Q value
        q_values = self._extract_q_values(states=states, PATs=PATs, preds=preds)
        # Calculate loss
        return self.loss(q_values, rewards.flatten().type(q_values.dtype), reduction=reduction)


    def pretrain_loss(self, states, PPG, ASRG, next_states, next_PPG, next_ASRG, PATs, target_preds, rewards, dones, 
                      reduction='mean', lamb=1):
        # from https://danieltakeshi.github.io/2019/04/30/il-and-rl/
        # weight decay in torch optimizers can work for GNN parameter regularization,
        # so we don't have parameter regularization here.
        J_DQ = self._loss_TD(
            states=states, PPG=PPG, ASRG=ASRG, next_states=next_states, next_PPG=next_PPG, next_ASRG=next_ASRG, 
            PATs=PATs, preds=preds, target_preds=target_preds, rewards=rewards, dones=dones, reduction=reduction
        )
        J_E  = self._loss_imitation(states=states, true_PATs=PATs, q_preds=preds, reduction=reduction)
        return J_DQ  + lamb * J_E


    def act(self, state, PA_name, is_training_ready=True, allow_init_random_acts=True):
        if (not is_training_ready or random.uniform(0, 1) < self.epsilon) and allow_init_random_acts:
            # perform an allowed random partial action
            if PA_name == 'pod':
                allowed_pod_idxes = state.ndata['PAsAllowedMask']['pod'].nonzero(as_tuple=False).cpu().numpy().flatten()
                PA = {'pod': np.random.choice(allowed_pod_idxes, size=None)}    #size=None means we return an int
            elif PA_name == 'server':
                allowed_server_idxes = state.ndata['PAsAllowedMask']['server'].nonzero(as_tuple=False).cpu().numpy().flatten()
                PA = {'server': np.random.choice(allowed_server_idxes, size=None)}
            else:
                raise ValueError("PA_name: "+PA_name+" is not understood")
        else:
            # partial action that maximises Q function
            PA = self.predict(states=state, PPG=state['communication'], ASRG=state['physical_connection_ss'])
        return PA


    def update_epsilon(self, timestep):
        eps = self.initial_exploration_rate - (self.initial_exploration_rate - self.final_exploration_rate) * (
            timestep / self.final_exploration_step
        )
        self.epsilon = max(eps, self.final_exploration_rate)


    def update_lr(self, timestep):
        if timestep <= self.peak_learning_rate_step:
            lr = self.initial_learning_rate - (self.initial_learning_rate - self.peak_learning_rate) * (
                    timestep / self.peak_learning_rate_step
                )
        elif timestep <= self.final_learning_rate_step:
            lr = self.peak_learning_rate - (self.peak_learning_rate - self.final_learning_rate) * (
                    (timestep - self.peak_learning_rate_step) / (self.final_learning_rate_step - self.peak_learning_rate_step)
                )
        else:
            lr = None

        if lr is not None:
            for g in self.optimizer.param_groups:
                g['lr'] = lr


    @torch.no_grad()
    def predict(self, states, PPG, ASRG):
        preds = self.network(bg=states.to(self.device), PPG=PPG.to(self.device), ASRG=ASRG.to(self.device))
        PAs = self._predict(states, preds, use_PATs=False)
        if len(PAs) == 1:
            PAs = PAs[0]
        return PAs


    @torch.no_grad()
    def predict_lookahead(self, envs, H, M, deviation_prob, use_target_nn, allow_parallel=False, one_path_without_deviation=True):
        '''
        Look-ahead predictions using H-steps per-partial path and M different partial paths, 
            guided by virtual_rewards. Gives predictions in batches.
            envs: list of envs, in the same ordering of states. Assume none of envs are already done.
            use_target_nn: use target network for terminating Q value predictions if True.
            one_path_without_deviation: if we allow one of the M partial paths to be exactly GNN's choice
                without any random deviation.
        '''
        from joblib import Parallel, delayed

        def env_partial_step(test_env, PA):
            # function for doing partialStep in parallel
            partial_step_result = test_env.partialStep(PA)
            return test_env, partial_step_result

        assert H > 0 and M > 1
        batch_size = len(envs)
        # pseudo_envs, pseudo_PAs, pseudo_Qs, and pseudo_dones are all in length batch_size*M,
        # with ordering: [env0, ..., env0, env1, ..., env1, ..., env_{batch_size-1},..., env_{batch_size-1}]
        pseudo_envs = [deepcopy(env) for env in envs for _ in range(M)]
        pseudo_PAs = [[] for _ in range(batch_size) for _ in range(M)]
        pseudo_Qs = np.zeros(shape=(batch_size*M,), dtype=np.float32)
        pseudo_dones = np.zeros(shape=(batch_size*M,), dtype=bool)
        # for each env, we lookahead in M different partial paths, each by H-steps
        cur_states = [pseudo_envs[i].curState() for i in range(batch_size*M) if pseudo_dones[i] == False]
        not_done_idxes = np.nonzero(pseudo_dones==False)[0]
        for h in range(H):
            assert len(cur_states) == len(not_done_idxes)
            # finish lookahead if all M branches of the whole batch's envs are done
            if len(not_done_idxes) == 0:
                break
            # predicts by a batch on all M branches that are not done
            cur_states_batch = dgl.batch(cur_states).to(self.device)
            ## WARNING: we must first take subgraphs per graph, then do dgl batching on all subgraphs,
            ## because dgl's subgraph extraction is not batch-aware.
            cur_PPG_batch = dgl.batch([obs['communication'] for obs in cur_states]).to(self.device)
            cur_ASRG_batch = dgl.batch([obs['physical_connection_ss'] for obs in cur_states]).to(self.device)
            cur_nn_preds = self.network(bg=cur_states_batch, PPG=cur_PPG_batch, ASRG=cur_ASRG_batch)
            cur_PAs = self._predict(cur_states_batch, cur_nn_preds, use_PATs=False)
            # make random deviations with probability deviation_prob
            rand_mask = np.random.choice([True, False], size=len(cur_PAs), p=[deviation_prob, 1-deviation_prob], replace=True)
            for i in range(len(cur_PAs)):
                if (not one_path_without_deviation or not_done_idxes[i] != 0) and rand_mask[i]:
                    next_PA_name = pseudo_envs[not_done_idxes[i]].next_PA_name()
                    allowed_idxes = cur_states[i].ndata['PAsAllowedMask'][next_PA_name].nonzero(as_tuple=False).cpu().numpy().flatten()
                    cur_PAs[i] = {next_PA_name: np.random.choice(allowed_idxes, size=None)}    #size=None means we return an int
            # perform PAs on envs
            if allow_parallel:
                parallel_results = Parallel(n_jobs=-1, prefer="threads")(delayed(env_partial_step)(pseudo_envs[not_done_idxes[i]], cur_PAs[i]) for i in range(len(cur_PAs)))
                pseudo_PA_results = []
                for i in range(len(cur_PAs)):
                    pseudo_envs[not_done_idxes[i]] = parallel_results[i][0]
                    pseudo_PA_results.append(parallel_results[i][1])
            else:
                pseudo_PA_results = [pseudo_envs[not_done_idxes[i]].partialStep(cur_PAs[i]) for i in range(len(cur_PAs))]
            # update pseudo_PAs, pseudo_Qs, pseudo_dones, and cur_states
            cur_rewards = [res.virtual_reward for res in pseudo_PA_results]
            cur_dones = [res.is_done for res in pseudo_PA_results]
            for i in range(len(cur_PAs)):
                pseudo_dones[not_done_idxes[i]] = cur_dones[i]
                pseudo_PAs[not_done_idxes[i]].append(cur_PAs[i])
                pseudo_Qs[not_done_idxes[i]] += cur_rewards[i]
            not_done_idxes = np.nonzero(pseudo_dones==False)[0]
            cur_states = [pseudo_PA_results[i].observation for i in range(len(pseudo_PA_results)) if pseudo_PA_results[i].is_done == False]
        # after H-iterations, predict the terminating q values on not-done envs
        if len(not_done_idxes) > 0:
            cur_states_batch = dgl.batch(cur_states).to(self.device)
            ## WARNING: we must first take subgraphs per graph, then do dgl batching on all subgraphs,
            ## because dgl's subgraph extraction is not batch-aware.
            cur_PPG_batch = dgl.batch([obs['communication'] for obs in cur_states]).to(self.device)
            cur_ASRG_batch = dgl.batch([obs['physical_connection_ss'] for obs in cur_states]).to(self.device)
            if use_target_nn:
                nn_preds = self.network(bg=cur_states_batch, PPG=cur_PPG_batch, ASRG=cur_ASRG_batch)
            else:
                nn_preds = self.target_network(bg=cur_states_batch, PPG=cur_PPG_batch, ASRG=cur_ASRG_batch)
            q_values = self._calculate_allowed_q_preds(states=cur_states_batch, preds=nn_preds)
            q_values = q_values.detach().clone().cpu().numpy()
            pseudo_Qs[not_done_idxes] += q_values
        # find the largest Q-values 
        pseudo_Qs = pseudo_Qs.reshape(batch_size, M)
        M_batch_idxes = np.argmax(pseudo_Qs, axis=1)
        M_idxes = M_batch_idxes + np.cumsum([0]+[M]*(batch_size-1))
        lookahead_PAs = [pseudo_PAs[M_idx][0] for M_idx in M_idxes]
        # post processing
        if len(lookahead_PAs) == 1:
            lookahead_PAs = lookahead_PAs[0]
        return lookahead_PAs

    
    @torch.no_grad()
    def predict_lookahead_thresh(self, envs, H, M, thresh, use_target_nn, allow_parallel=False):
        '''
        Look-ahead predictions with threshold-based path selections, in H-steps per-partial path 
            and M different partial paths, guided by virtual_rewards. Gives predictions in batches.
            envs: list of envs, in the same ordering of states. Assume none of envs are already done.
            thresh: float in [0,1]. States s with Q(s) >= thresh * Q_max will be considered.
            use_target_nn: use target network for terminating Q value predictions if True.
        '''
        from joblib import Parallel, delayed

        def env_partial_step(test_env, PA):
            # function for doing partialStep in parallel
            partial_step_result = test_env.partialStep(PA)
            return test_env, partial_step_result

        def exclusive_cumsum(arr):
            res = np.roll(np.cumsum(arr), 1)
            res[0] = 0
            return res

        assert H > 0 and M > 1
        batch_size = len(envs)
        # pseudo_envs, pseudo_first_PAs, pseudo_prev_Rs are each at most B x M, with ordering:
        # [[env0, ..., env0], [env1, ..., env1], ..., [env_{batch_size-1},..., env_{batch_size-1}]]
        pseudo_envs = [[deepcopy(env)] for env in envs]
        pseudo_first_PAs = None
        pseudo_prev_Rs = [[0.0] for _ in range(batch_size)]
        done_first_PAs_and_Qs = [[] for _ in range(batch_size)]  # (first_PA, Q as sum of received Rs)
        # for each env, we lookahead in at most M different partial paths, each by at most H-steps
        cur_states = [pseudo_envs[i][j].curState() for i in range(batch_size) for j in range(len(pseudo_envs[i]))]
        for h in range(H):
            # finish lookahead if all envs are done
            if len(cur_states) == 0:
                break
            # predicts by a batch on all M branches that are not done
            cur_states_batch = dgl.batch(cur_states).to(self.device)
            ## WARNING: we must first take subgraphs per graph, then do dgl batching on all subgraphs,
            ## because dgl's subgraph extraction is not batch-aware.
            cur_PPG_batch = dgl.batch([obs['communication'] for obs in cur_states]).to(self.device)
            cur_ASRG_batch = dgl.batch([obs['physical_connection_ss'] for obs in cur_states]).to(self.device)
            cur_nn_preds = self.network(bg=cur_states_batch, PPG=cur_PPG_batch, ASRG=cur_ASRG_batch)
            cur_PA_and_Qs = self._predict_thresh(cur_states_batch, cur_nn_preds, thresh=thresh, M=M)    # top M within threshold for each 
            cur_PA_and_Qs_per_pseudo_env = exclusive_cumsum([len(pseudo_envs[i]) for i in range(len(pseudo_envs))])
            cur_PA_and_Qs = [[cur_PA_and_Qs[cur_PA_and_Qs_per_pseudo_env[i]+j] for j in range(len(pseudo_envs[i]))] for i in range(batch_size)]
            ## cur_PA_and_Qs: (PA_dict, Q_est) for every PA for every branch of every env in this batch, shape at most B x M x M
            # select at most B x M from at most B x M x M, idx_PA_Qs_filtered's elements in format: (prev branch idx, PA_dict, Qs)
            idx_PA_Qs_filtered = [  sorted([(j, cur_PA_and_Qs[i][j][k][0], pseudo_prev_Rs[i][j] + cur_PA_and_Qs[i][j][k][1]) 
                                            for j in range(len(cur_PA_and_Qs[i])) for k in range(len(cur_PA_and_Qs[i][j]))],
                                    key=lambda x: x[2], reverse=True)[:M]  # sort by each env's estimated Qs and take first M for each env
                                 for i in range(len(cur_PA_and_Qs))]         # for all envs in this batch
            # update envs, first_PAs, prev_Rs 
            pseudo_envs = [ [deepcopy(pseudo_envs[i][idx_PA_Qs_filtered[i][j][0]]) for j in range(len(idx_PA_Qs_filtered[i]))] 
                            for i in range(len(idx_PA_Qs_filtered))]
            cur_PAs = [ [idx_PA_Qs_filtered[i][j][1] for j in range(len(idx_PA_Qs_filtered[i]))] 
                                     for i in range(len(idx_PA_Qs_filtered))]
            if pseudo_first_PAs == None:
                pseudo_first_PAs = cur_PAs
            else:
                pseudo_first_PAs = [ [pseudo_first_PAs[i][idx_PA_Qs_filtered[i][j][0]] for j in range(len(idx_PA_Qs_filtered[i]))] 
                                   for i in range(len(idx_PA_Qs_filtered))]
            pseudo_prev_Rs = [ [pseudo_prev_Rs[i][idx_PA_Qs_filtered[i][j][0]] for j in range(len(idx_PA_Qs_filtered[i]))] 
                             for i in range(len(idx_PA_Qs_filtered))]
            # perform PAs on envs
            if allow_parallel:
                parallel_results = Parallel(n_jobs=-1, prefer="threads")(
                    delayed(env_partial_step)(pseudo_envs[i][j], cur_PAs[i][j]) for i in range(len(cur_PAs) for j in range(len(cur_PAs[i])))
                )
                parallel_offsets = exclusive_cumsum([len(cur_PAs[i]) for i in range(len(cur_PAs))])
                pseudo_PA_results = [[] for _ in range(len(cur_PAs))]
                for i in range(len(cur_PAs)):
                    for j in range(len(cur_PAs[i])):
                        pseudo_envs[i][j] = parallel_results[parallel_offsets[i]+j][0]
                        pseudo_PA_results[i].append(parallel_results[parallel_offsets[i]+j][1])
            else:
                pseudo_PA_results = [[pseudo_envs[i][j].partialStep(cur_PAs[i][j]) for j in range(len(cur_PAs[i]))] for i in range(len(cur_PAs))]
            # update pseudo_prev_Rs
            for i in range(len(cur_PAs)):
                for j in range(len(cur_PAs[i])):
                    pseudo_prev_Rs[i][j] += pseudo_PA_results[i][j].virtual_reward
            # update pseudo_envs, pseudo_first_PAs, pseudo_prev_Rs, pseudo_PA_results, and cur_states
            for i in range(len(cur_PAs)):
                for j in range(len(cur_PAs[i])-1, -1, -1):
                    if pseudo_PA_results[i][j].is_done:
                        done_first_PAs_and_Qs[i].append((pseudo_first_PAs[i][j], pseudo_prev_Rs[i][j]))
                        pseudo_envs[i].pop(j)
                        pseudo_first_PAs[i].pop(j)
                        pseudo_prev_Rs[i].pop(j)
                        pseudo_PA_results[i].pop(j)
            cur_states = [pseudo_PA_results[i][j].observation for i in range(len(pseudo_PA_results)) for j in range(len(pseudo_PA_results[i]))]
        # after H-iterations, predict the terminating q values on not-done envs
        if len(cur_states) > 0:
            cur_states_batch = dgl.batch(cur_states).to(self.device)
            ## WARNING: we must first take subgraphs per graph, then do dgl batching on all subgraphs,
            ## because dgl's subgraph extraction is not batch-aware.
            cur_PPG_batch = dgl.batch([obs['communication'] for obs in cur_states]).to(self.device)
            cur_ASRG_batch = dgl.batch([obs['physical_connection_ss'] for obs in cur_states]).to(self.device)
            if use_target_nn:
                nn_preds = self.network(bg=cur_states_batch, PPG=cur_PPG_batch, ASRG=cur_ASRG_batch)
            else:
                nn_preds = self.target_network(bg=cur_states_batch, PPG=cur_PPG_batch, ASRG=cur_ASRG_batch)
            q_values = self._calculate_allowed_q_preds(states=cur_states_batch, preds=nn_preds)
            q_values = np.atleast_1d(q_values.detach().clone().cpu().numpy())
            prev_R_offsets = exclusive_cumsum([len(pseudo_prev_Rs[i]) for i in range(len(pseudo_prev_Rs))])
            for i in range(len(pseudo_prev_Rs)):
                for j in range(len(pseudo_prev_Rs[i])):
                    pseudo_prev_Rs[i][j] += q_values[prev_R_offsets[i]+j]
                    done_first_PAs_and_Qs[i].append((pseudo_first_PAs[i][j], pseudo_prev_Rs[i][j]))
        # find the largest Q-values 
        lookahead_PAs = [max(done_first_PAs_and_Qs[i], key=lambda x:x[1]) for i in range(batch_size)]
        lookahead_PAs = [lookahead_PAs[i][0] for i in range(batch_size)]
        # post processing
        if len(lookahead_PAs) == 1:
            lookahead_PAs = lookahead_PAs[0]
        return lookahead_PAs


    def _predict(self, states, preds, use_PATs) -> torch.Tensor:
        # if pod_server_concat, return PA_index of concat(pods, servers),
        # else return PA_index for corresponding kind of node.
        # split states and predicted values per-graph
        B_pod_masks = states.ndata['PAsAllowedMask']['pod'].detach().cpu().numpy().squeeze()
        B_server_masks = states.ndata['PAsAllowedMask']['server'].detach().cpu().numpy().squeeze()
        B_pod_preds = preds['pod'].detach().cpu().numpy().squeeze()
        B_server_preds = preds['server'].detach().cpu().numpy().squeeze()
        num_pods_pergraph = tuple(states.batch_num_nodes('pod').detach().cpu().numpy())
        num_servers_pergraph = tuple(states.batch_num_nodes('server').detach().cpu().numpy())
        B_pod_preds = np.where(B_pod_masks > 0, B_pod_preds, -np.inf)
        B_server_preds = np.where(B_server_masks > 0, B_server_preds, -np.inf)
        if len(B_pod_preds.shape) < 1:
            B_pod_preds = B_pod_preds.reshape(1)
        else:
            B_pod_preds = np.split(B_pod_preds, np.cumsum(num_pods_pergraph))[:-1]
        if len(B_server_preds.shape) < 1:
            B_server_preds = B_server_preds.reshape(1)
        else:
            B_server_preds = np.split(B_server_preds, np.cumsum(num_servers_pergraph))[:-1]
        # batched PA_values calculation
        num_graphs = len(B_pod_preds)
        PA_values = []
        for i in range(num_graphs):
            node_preds = np.hstack([B_pod_preds[i], B_server_preds[i]])
            if np.sum(node_preds > -np.inf) > 0:
                PA_value = node_preds.argmax()
                if PA_value < num_pods_pergraph[i]:
                    # cur PA is pod
                    if use_PATs:
                        cur_PA = np.array([PA_value, -num_servers_pergraph[i]-1])
                    else:
                        cur_PA = {'pod': PA_value}
                else:
                    # cur PA is server
                    PA_value = PA_value - num_pods_pergraph[i]
                    if use_PATs:
                        cur_PA = np.array([-num_pods_pergraph[i]-1, PA_value])
                    else:
                        cur_PA = {'server': PA_value}
                PA_values.append(cur_PA)
            else:
                # if no nodes are available, we are done, currently use {'pod':0} as a 'placeholder'
                if use_PATs:
                    cur_PA = np.array([0, -num_servers_pergraph[i]-1])
                    PA_values.append(cur_PA)
                else:
                    PA_values.append({'pod:': 0})
        if use_PATs:
            PA_values = torch.from_numpy(np.vstack(PA_values)).to(states.device)
        return PA_values


    def _predict_thresh(self, states, preds, thresh, M) -> torch.Tensor:
        # return a list of list of ({PA_type: PA_idx}, Q_pred} for allowed nodes within threshold for all graphs in a batch.
        # For each graph in a batch, its list of PA_index is sorted from large Q_pred to small Q_pred.
        # thresh is a float in range of [0,1].
        # split states and predicted values per-graph
        B_pod_masks = states.ndata['PAsAllowedMask']['pod'].detach().cpu().numpy().squeeze()
        B_server_masks = states.ndata['PAsAllowedMask']['server'].detach().cpu().numpy().squeeze()
        B_pod_preds = preds['pod'].detach().cpu().numpy().squeeze()
        B_server_preds = preds['server'].detach().cpu().numpy().squeeze()
        num_pods_pergraph = tuple(states.batch_num_nodes('pod').detach().cpu().numpy())
        num_servers_pergraph = tuple(states.batch_num_nodes('server').detach().cpu().numpy())
        B_pod_preds = np.where(B_pod_masks > 0, B_pod_preds, -np.inf)
        B_server_preds = np.where(B_server_masks > 0, B_server_preds, -np.inf)
        B_pod_preds = np.split(B_pod_preds, np.cumsum(num_pods_pergraph))[:-1]
        B_server_preds = np.split(B_server_preds, np.cumsum(num_servers_pergraph))[:-1]
        # batched PA_and_Qs calculation
        num_graphs = len(B_pod_preds)
        PA_and_Qs = [[] for _ in range(num_graphs)]
        for i in range(num_graphs):
            node_preds = np.hstack([B_pod_preds[i], B_server_preds[i]])
            num_valid_preds = np.sum(node_preds > -np.inf)
            if num_valid_preds > 0:
                sorted_pred_idxes = np.flip(node_preds.argsort())   # sorted from large Q to small Q
                max_PA_value = node_preds[sorted_pred_idxes[0]]
                if max_PA_value > 0:
                    pred_threshold = max_PA_value * thresh
                else:
                    pred_threshold = max_PA_value - abs((1-thresh)*max_PA_value)
                for j in range(min(num_valid_preds, M)):
                    PA_value = sorted_pred_idxes[j]
                    if node_preds[PA_value] >= pred_threshold:
                        if PA_value < num_pods_pergraph[i]:
                            # cur PA is pod
                            cur_PA_and_Q = ({'pod': PA_value}, node_preds[PA_value])
                        else:
                            # cur PA is server
                            PA_value = PA_value - num_pods_pergraph[i]
                            cur_PA_and_Q = ({'server': PA_value}, node_preds[PA_value])
                        PA_and_Qs[i].append(cur_PA_and_Q)
            else:
                # if no nodes are available, we are done, currently use {'pod':0} as a 'placeholder'
                PA_and_Qs[i].append(({'pod:': 0}, 0.0))
        return PA_and_Qs


    @torch.no_grad()
    def evaluate_agent(self, eval_ratio=False, use_test_envs=True, return_per_env=False, eval_unscs=False, refresh_backend_data=False):
        """
        Evaluates agent's current inferencing scores.  Run multiple evaluations at once
        so the network predictions can be done in batches.
            return_per_env: if True, then return list of results; else return mean(results)
                Note: return_per_env's returned element order is not the same as self.test_envs due to 
                    possibly different order of env completion.
            eval_unscs: evalutate the number of unscheduled pods per solution instance, only used if return_per_env=True
        """
        from joblib import Parallel, delayed

        def env_partial_step(i, test_env, PA):
            # function for doing partialStep in parallel
            next_state, _, done, _ = test_env.partialStep(PA)
            return test_env, next_state, done

        batch_size = self.test_batchsize

        i_test = 0
        i_comp = 0
        test_scores = []
        if eval_ratio:
            test_ratios = []
        if return_per_env and eval_unscs:
            op_num_unscs = []
            gnn_num_unscs = []

        test_envs = [None] * batch_size
        obs_batch = [None] * len(test_envs)

        if use_test_envs:
            eval_episodes = min(self.test_eval_episodes, len(self.test_envs))
        else:
            eval_episodes = min(self.train_eval_episodes, len(self.train_envs))

        while i_comp < eval_episodes:
            for i, env in enumerate(test_envs):
                if env is None and i_test < eval_episodes:
                    if use_test_envs:
                        env = self.test_envs[i_test]
                    else:
                        env = self.envs[i_test]
                    obs = env.reset(reset_backend=False, refresh_backend_data=True)
                    test_envs[i] = env
                    obs_batch[i] = obs

                    i_test += 1

            # compress and remove extra 'None' items
            test_envs = [env for env in test_envs if env != None]
            if self.lookahead_length > 0 and np.random.uniform(low=0.0, high=1.0, size=None) <= self.lookahead_step_prob:
                if not self.lookahead_use_thresh:
                    PAs = self.predict_lookahead(test_envs, H=self.lookahead_length, M=self.lookahead_num_branches,
                            deviation_prob=self.lookahead_deviation_prob, use_target_nn=False,
                            one_path_without_deviation=self.lookahead_test_keep_primary_path)
                else:
                    PAs = self.predict_lookahead_thresh(test_envs, H=self.lookahead_length, M=self.lookahead_num_branches,
                            thresh=self.lookahead_thresh, use_target_nn=False)
            else:
                ## WARNING: we must first take subgraphs per graph, then do dgl batching on all subgraphs,
                ## because dgl's subgraph extraction is not batch-aware.
                obs_batch = [obs for obs in obs_batch if obs != None]
                PPG_batch = [obs['communication'] for obs in obs_batch]
                ASRG_batch = [obs['physical_connection_ss'] for obs in obs_batch]
                PAs = self.predict(states=dgl.batch(obs_batch), PPG=dgl.batch(PPG_batch), ASRG=dgl.batch(ASRG_batch))

            # when batch_size is 1, PAs returned by self.predict() is a single dict, not list of dict
            # need to fix convert to list of dict later processing
            if type(PAs) != list:
                PAs = [PAs]

            if not self.parallel_eval:
                for i in range(len(test_envs)):
                    obs, _, done, _ = test_envs[i].partialStep(PAs[i])

                    if done:
                        env_test_score = test_envs[i].score
                        test_scores.append(env_test_score)
                        if eval_ratio:
                            test_ratios.append(env_test_score / test_envs[i].backend_data['global_best_sol']['value'])
                        if return_per_env and eval_unscs:
                            gnn_num_unscs.append(np.sum(np.array(test_envs[i]._get_psol()) < 0))
                            op_num_unscs.append(np.sum(np.array(test_envs[i].backend_data['global_best_sol']['sol']) < 0))
                        i_comp += 1
                        # test_envs[i].reset(reset_backend=False, refresh_backend_data=refresh_backend_data) # reset env in case it is used again in training later
                        test_envs[i] = None
                        obs_batch[i] = None
                    else:
                        obs_batch[i] = obs
            else:
                pa_res = Parallel(n_jobs=-1)(delayed(env_partial_step)(i, test_envs[i], PAs[i]) for i in range(len(test_envs)))
                test_envs = [pa_res[i][0] for i in range(len(pa_res))]
                for i in range(len(test_envs)):
                    if pa_res[i][2]:
                        env_test_score = test_envs[i].score
                        test_scores.append(env_test_score)
                        if eval_ratio:
                            test_ratios.append(env_test_score / test_envs[i].backend_data['global_best_sol']['value'])
                        if return_per_env and eval_unscs:
                            gnn_num_unscs.append(np.sum(np.array(test_envs[i]._get_psol()) < 0))
                            op_num_unscs.append(np.sum(np.array(test_envs[i].backend_data['global_best_sol']['sol']) < 0))
                        i_comp += 1
                        # test_envs[i].reset(reset_backend=False, refresh_backend_data=refresh_backend_data) # reset env in case it is used again in training later
                        test_envs[i] = None
                        obs_batch[i] = None
                    else:
                        obs_batch[i] = pa_res[i][1]     # obs, next state

        if eval_ratio:
            if return_per_env:
                if eval_unscs:
                    return test_scores, test_ratios, gnn_num_unscs, op_num_unscs
                else:
                    return test_scores, test_ratios
            else:
                return np.mean(test_scores), np.mean(test_ratios)
        else:
            if return_per_env:
                if eval_unscs:
                    return test_scores, gnn_num_unscs, op_num_unscs
                else:
                    return test_scores
            else:
                return np.mean(test_scores)


    def evaluate_agent_COSCO(self, num_intervals, metric_weights={'energytotalinterval': 1/3600/1000, 'slaviolations': 1/1000}, 
                            COSCO_batchsize=40, eval_ratio=False, use_test_envs=True, return_per_env=False, eval_unscs=False, verbose=False,
                            saveCOSCOstats=False, results_save_path=None):
        '''
        Evaluate agent on multi-episode envs by evaluting each env for num_intervals, and return the 
            total_score on the given metrics on all evaluated envs through all num_intervals.
        metric_weights: {metric_str: scale_factor_to_be_multiplied}

        if return_per_env: 
            return (total_score, avg evaluation metrics for all envs)
        else:
            return total_score
        '''
        if use_test_envs:
            all_envs = self.test_envs
        else:
            all_envs = self.envs
        original_test_envs = self.test_envs
        for i in range(len(all_envs)):
            if all_envs[i] != None:
                all_envs[i].reset(reset_backend=True)
        if verbose:
            print('All', len([env for env in all_envs if env != None]), 'test envs are ready for evaluation.', end='\r')
        # evaluate COSCO envs in COSCO_batchsize
        all_results = []
        for b in range(int(np.ceil(len(all_envs)/COSCO_batchsize))):
            self.test_envs = all_envs[(b*COSCO_batchsize):min((b+1)*COSCO_batchsize, len(all_envs))]
            for i in range(num_intervals):
                self.evaluate_agent(eval_ratio=eval_ratio, use_test_envs=True, 
                                    return_per_env=False, eval_unscs=eval_unscs, refresh_backend_data=True)
                if verbose:
                    print('Interval', i+1, 'finished on all test envs in batch', b+1,'.  ', end='\r')
            if verbose:
                print("Batch", b+1, " finished.   ", end='\r')
            all_results.extend([env.backend.getCOSCOGlobalStats() for env in self.test_envs if env != None])
            # reset envs again to save memory
            if not saveCOSCOstats:
                for j in range(len(self.test_envs)):
                    if self.test_envs[j] != None:
                        self.test_envs[j].reset(reset_backend=True)
        # all_results = [env.backend.getCOSCOGlobalStats() for env in all_envs if env != None]
        eval_metric_scores = [np.mean([res[metric] for res in all_results])*metric_weights[metric] for metric in metric_weights.keys()]
        total_score = -np.sum(eval_metric_scores)
        # save results
        if results_save_path != None:
            if not saveCOSCOstats:
                if os.path.isfile(results_save_path):
                    existing_all_results = torch.load(results_save_path)
                else:
                    existing_all_results = []
                existing_all_results.append([self.timestep, all_results])
                torch.save(existing_all_results, results_save_path)
            else:
                if os.path.dirname(results_save_path) != "":
                    os.makedirs(os.path.dirname(results_save_path), exist_ok=True)
                torch.save([[env_idx, all_envs[env_idx].backend.stats] for env_idx in range(len(all_envs))], results_save_path)
                for i in range(len(all_envs)):
                    if all_envs[i] != None:     
                        all_envs[i].reset(reset_backend=True)       
        # clean-up
        self.test_envs = original_test_envs
        # return overall results
        if return_per_env:
            return total_score, all_results
        else:
            return total_score



    # def saveGNN(self, path='network.pth'):
    #     # deprecated
    #     if os.path.splitext(path)[-1]=='':
    #         path + '.pth'
    #     torch.save(self.network.state_dict(), path)


    # def loadGNN(self, path):
    #     # deprecated
    #     self.network.load_state_dict(torch.load(path,map_location=self.device))
    #     self.target_network = deepcopy(self.network).to(self.device)
    #     for param in self.target_network.parameters():
    #         param.requires_grad = False


    def saveAgent(self, path='network.cpth', network_only=False, save_notes=""):
        if os.path.splitext(path)[-1]=='':
            path += '.cpth'
        if network_only:
            torch.save(self.network.state_dict(), path)
        else:
            torch.save({
                'timestep': self.timestep,
                'best_score': self.best_score,
                'network': self.network.state_dict(),
                'notes': save_notes,
            }, path)
        print("\nModel checkpoint saved to:", path, "\n")


    def loadAgent(self, path='network.cpth', network_only=False):
        if os.path.splitext(path)[-1]=='':
            path += '.cpth'
        loaded = torch.load(path, map_location=self.device)
        if type(loaded) == dict:
            self.timestep = loaded['timestep']
            self.best_score = loaded['best_score']
            self.network.load_state_dict(loaded['network'])
            self.network.to(self.device)
            self.target_network = deepcopy(self.network).to(self.device)
            for param in self.target_network.parameters():
                param.requires_grad = False
        else:
            self.network.load_state_dict(loaded)
            self.network.to(self.device)
            self.target_network = deepcopy(self.network).to(self.device)
            for param in self.target_network.parameters():
                param.requires_grad = False

