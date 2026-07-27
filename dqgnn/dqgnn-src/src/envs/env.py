import dgl
import torch
from abc import ABC, abstractmethod
from copy import deepcopy
import numpy as np

from .utils import PAType, RewardSignal, Observable, DEFAULT_OBSERVABLES, \
    DEFAULT_POD_OBSERVABLES, DEFAULT_SERVER_OBSERVABLES, PSdecision, PSresultVirtual, PSresultReal

class EnvBase(ABC):
    '''
    Class for basic functionalities of a graph exploration RL environment. 
    This RL environment is intended for a graph mapping problem: 
        Each state is a graph, each partial action is a node selection (on possibly different node types),
        and each action is a sequence of partial actions with fixed size and type orderings.
        With this data structure, we can model a large set of graph optimization problems including 
        those which includes nodes into partial solution sequences and those which includes edges into
        partial solution sequences.
    '''
    def __init__(self,
            backend,
            PA_names,
            PA_types,
            HistoryBufferClass,
            memory_length=None,  # None means an infinite memory.
            horizon_length=None, # None means an infinite horizon.
            max_steps_factor=2,
            observables={},
            stag_punishment=None,
            reward_signal=RewardSignal.DENSE,
            norm_rewards=False,
            basin_reward=None,
            feature_include_mask=True,
            default_hetero_edges=True,
            allow_regret=True,
            return_exprs_together=False,
            device=torch.device("cpu"),
            dtype=np.float64,
            output_dtype=torch.float32,
        ):
        '''
        Init method.

        Args:
            backend: An object that generates meaningful data structure which can be converted into a heterogeneous graph.
            max_steps_factor: Maximum number of steps before termination = max_{t in ntypes}(num_nodes(t)) * max_steps_factor.
            PA_names: list of strings of corrsponding node type names on which we perform partial actions.
            PA_types: list of PATypes, partial action types in the sequence of partial actions.
            allow_regret: whether we allow agent to 'de-select' some edge after already selecting it. If False then max_steps_factor=1.
            
            ...
        '''
        super().__init__()
        # self.graph: undirected dgl.heterograph with edge attributes and node attributes (only including problem-specific node features)
        self._node_idx_dtype = np.int32    # the default dtype for saving node indices
        self.dtype = dtype                  # default data dtype for node, edge, and global attributes
        self.out_dtype = output_dtype       # data type used for output graph node/edge attributes 
        self.device = device                # device where self.graph is in
        self.A_len = len(PA_names)
        self.PA_names = tuple(PA_names)
        self.PA_types = tuple(PA_types)
        assert len(self.PA_names) == len(self.PA_types), \
            "PA_names length: "+str(len(self.PA_names))+" is different from PA_types length: "+str(len(self.PA_types))+"."
        self._ndata = {PA_name: {} for PA_name in self.PA_names}    # inmutable node data 
        self._edata = {PA_name: {} for PA_name in self.PA_names}    # inmutable edge data
        self._gdata = {PA_name: {} for PA_name in self.PA_names}    # inmutable global data
        self._nexplore = {PA_name: {} for PA_name in self.PA_names} # mutable node data
        self._eexplore = {PA_name: {} for PA_name in self.PA_names} # mutable edge data
        self._gexplore = {PA_name: {} for PA_name in self.PA_names} # mutable global data 
        self.HistoryBufferClass = HistoryBufferClass
        self.memory_length = memory_length
        self.horizon_length = horizon_length
        self.max_steps_factor = max_steps_factor
        self.feature_include_mask = feature_include_mask
        self.observables = {PA_name: list(enumerate(observables[PA_name])) for PA_name in self.PA_names}
        self.stag_punishment = stag_punishment
        self.reward_signal = reward_signal
        self.norm_rewards = norm_rewards
        self.basin_reward = basin_reward
        self.default_hetero_edges = default_hetero_edges
        self.allow_regret = allow_regret
        self.return_exprs_together = return_exprs_together
        if not self.allow_regret:
            self.max_steps_factor = 1
        self.backendInit(backend)
        self.reset()


    def reset(self, reset_backend=True, refresh_backend_data=False) -> None:
        '''
        Reset RL explore environment together with its backend.
        '''
        self.current_step = 0
        self.cur_PAs_taken = {}         # partial actions so far in this action, used only when self.A_len > 1.
        if reset_backend:
            self.backend.reset()
        if reset_backend or refresh_backend_data:
            self.refresh_backend_data()
        else:
            if not hasattr(self, 'graph'):
                self.graph = self.backendGraph()
            else:
                self.resetGraph()

        self.max_steps = round(self.n_nodes(self.PA_names[0]) * self.max_steps_factor)

        self._reset_nexplore()
        self._reset_eexplore()
        self._reset_gexplore()

        self.score = self.curScore()
        self.best_score = self.score
        self.best_obs_score = self.score

        if self.A_len == 1:
            self.best_psol = deepcopy(self._gexplore['psol'])
            self.best_obs_psol = deepcopy(self._gexplore['psol'])
        else:
            self.best_psol = self._gexplore['psol']         # best partial solution, list of tuples
            self.best_obs_psol = self._gexplore['psol']     # best partial solution observed so far, list of tuples

        if self.memory_length is not None:
            self.score_memory = np.array([self.best_score] * self.memory_length, dtype=self.dtype)
            self.spins_memory = [self.best_psol] * self.memory_length
            self.idx_memory = 1

        if self.stag_punishment is not None or self.basin_reward is not None:
            if self.PA_names == ('pod', 'server'):
                self.history_buffer = self.HistoryBufferClass(n_pods=self.n_nodes('pod'))
            else:
                self.history_buffer = self.HistoryBufferClass()

        if self.reward_signal == RewardSignal.SINGLE:
            self.init_score = self.score
        if self.A_len > 1:
            # write PAsAllowedMask into ndata, allowed: 1/True; not allowed: 0/False.
            mask_dtype = bool
            pod_masks = self.PAsAllowedMask({'pod':None}).astype(mask_dtype, copy=False)
            server_masks = np.zeros(shape=(self.n_nodes('server'),), dtype=mask_dtype)
            self._nexplore['pod']['PAsAllowedMask'] = pod_masks
            self._nexplore['server']['PAsAllowedMask'] = server_masks
        if self.return_exprs_together == True:
            self._pstep_decisions = []
        return self.curState()


    def n_nodes(self, PA_name):
        return self._ndata[PA_name]['n_nodes']


    def next_PA_name(self):
        return self.PA_names[len(self.cur_PAs_taken) % self.A_len]


    def _reset_nexplore(self) -> None:
        # set basic node-wise explore stats
        for PA_name, PA_type in zip(self.PA_names, self.PA_types):
            # 'included': array of bool. True: included into partial solution.
            if PA_type == PAType.STATEFUL:
                self._nexplore[PA_name]['included'] = np.zeros(self.n_nodes(PA_name), dtype=bool)
            # 'observables': array of self.dtype. Init to all zeros.
            self._nexplore[PA_name]['observables'] = np.zeros((len(self.observables[PA_name]), self.n_nodes(PA_name)), dtype=self.dtype)
            # set specical explore stats
            if PA_name == 'server':
                assert self.backend_data['U_servers'].shape == self._ndata['server']['C'].shape
                self._nexplore[PA_name]['U'] = np.array(self.backend_data['U_servers'], copy=True, dtype=self.dtype)
        # set other explore stats
        first_PA_name = self.PA_names[0]
        # for idx, obs in self.observables[first_PA_name]:
        #     if obs==Observable.IMMEDIATE_REWARD_AVAILABLE:
        #         # only reset partial rewards for the first action, partial rewards for later actions are kept zeros.
        #         try:
        #             immediate_rewards_available
        #         except NameError:
        #             immediate_rewards_available = self.nextPartialRewards(PA_name=first_PA_name)
        #         self._nexplore[first_PA_name]['observables'][idx, :] = immediate_rewards_available
        #     elif obs==Observable.NUMBER_OF_GREEDY_ACTIONS_AVAILABLE:
        #         # only reset partial rewards for the first action, greedy actions for later actions are kept zeros.
        #         try:
        #             immediate_rewards_available
        #         except NameError:
        #             immediate_rewards_available = self.nextPartialRewards(PA_name=first_PA_name)
        #         self._nexplore[first_PA_name]['observables'][idx, :] = 1 - np.sum(immediate_rewards_available <= 0) / self.n_nodes(first_PA_name)
        for PA_name in self.PA_names:
            for idx, obs in self.observables[PA_name]:
                if obs==Observable.INCLUDE_STATE:
                    # included into partial solution: -1, not included: 1
                    # pod only features
                    if PA_name == 'pod':
                        self._nexplore[PA_name]['observables'][idx, :] = np.where(self._nexplore[PA_name]['included'], -1, 1)
                if obs==Observable.TOTAL_SERVER_AVAILABLE_FRAC:
                    self._nexplore[PA_name]['observables'][idx, :] = 1
                elif obs==Observable.TOTAL_UNSCHEDULED_FRAC:
                    self._nexplore[PA_name]['observables'][idx, :] = 1
                elif obs==Observable.TOTAL_POD_SERVER_RATIO:
                    self._nexplore[PA_name]['observables'][idx, :] = np.sum(self._ndata['pod']['C'] / np.sum(self._ndata['server']['C']))
        

    def _reset_eexplore(self) -> None:
        pass


    def _reset_gexplore(self):
        # psol: partial solution. int array of length n_pods
        self._gexplore['psol'] = -np.ones(self.n_nodes('pod'), dtype=self._node_idx_dtype)


    @torch.no_grad()
    def curState(self) -> dgl.DGLGraph:
            # the ordering of curState().ndata for each node type is: ['observables', 'Prop', 'C', 'U', 'PAsAllowedMask']
            # write GNN input features
            if self.A_len == 1:
                state = {
                    PA_name: torch.tensor(self._nexplore[PA_name]['observables'].T, dtype=self.out_dtype, device=self.device) 
                    for PA_name in self.PA_names}
                self.graph.ndata['n_in'] = state[self.PA_names[0]]
            else:
                state = {
                    PA_name: torch.tensor(self._nexplore[PA_name]['observables'].T, dtype=self.out_dtype, device=self.device) 
                    for PA_name in self.PA_names}
                # assign fixed_ndata
                if 'fixed_ndata' in self.backend_data.keys():
                    for ntype in self.backend_data['fixed_ndata'].keys():
                        if ntype in state.keys():
                            state[ntype] = torch.column_stack([self.backend_data['fixed_ndata'][ntype], state[ntype]])
                        else:
                            state[ntype] = self.backend_data['fixed_ndata'][ntype]
                # TODO: assign fixed_edata
                # TODO: assign fixed_gdata
                state['pod'] = torch.column_stack([state['pod'],
                                            torch.tensor(self._ndata['pod']['C']*self.backend_data['nfeat_norms']['C&U'], 
                                                dtype=self.out_dtype, device=self.device)])
                state['server'] = torch.column_stack([state['server'], 
                                                torch.tensor(self._ndata['server']['C']*self.backend_data['nfeat_norms']['C&U'], 
                                                    dtype=self.out_dtype, device=self.device),
                                                torch.tensor(self._nexplore['server']['U']*self.backend_data['nfeat_norms']['C&U'], 
                                                    dtype=self.out_dtype, device=self.device)])
                if self.feature_include_mask:
                    state['pod'] = torch.column_stack([
                        state['pod'], 
                        torch.tensor(self._nexplore['pod']['PAsAllowedMask'], dtype=self.out_dtype, device=self.device)
                    ])
                    state['server'] = torch.column_stack([
                        state['server'], 
                        torch.tensor(self._nexplore['server']['PAsAllowedMask'], dtype=self.out_dtype, device=self.device)
                    ])
                self.graph.ndata['n_in'] = state
            cur_state_graph = deepcopy(self.graph)
            cur_state_graph.ndata['PAsAllowedMask'] = {
                'pod': torch.tensor(self._nexplore['pod']['PAsAllowedMask'], dtype=torch.int8, device=cur_state_graph.device),
                'server': torch.tensor(self._nexplore['server']['PAsAllowedMask'], dtype=torch.int8, device=cur_state_graph.device)
            }
            if self.next_execution_edges:
                ps_starts, ps_ends = cur_state_graph.edges(etype=('pod', 'execution_ps', 'server'))
                sp_starts, sp_ends = cur_state_graph.edges(etype=('server', 'execution_sp', 'pod'))
                cur_state_graph.add_edges(ps_starts, ps_ends, etype=('pod', 'next_execution_ps', 'server'))
                cur_state_graph.add_edges(sp_starts, sp_ends, etype=('server', 'next_execution_sp', 'pod'))
                if len(self.cur_PAs_taken) == 1:
                    # if last action is choosing a pod, then we should add "next edges" into next_execution_egdes
                    last_pod_selected = self.cur_PAs_taken['pod']
                    pod_idx = torch.tensor([last_pod_selected]*self.n_nodes('server'), device=cur_state_graph.device)
                    server_idxes = torch.arange(self.n_nodes('server'), device=cur_state_graph.device)
                    cur_state_graph.add_edges(pod_idx, server_idxes, etype=('pod', 'next_execution_ps', 'server'))
                    cur_state_graph.add_edges(server_idxes, pod_idx, etype=('server', 'next_execution_sp', 'pod'))
            if self.use_execution_edges == False:
                cur_state_graph = cur_state_graph.edge_type_subgraph(
                    [etype for etype in cur_state_graph.etypes if etype not in ['execution_ps', 'execution_sp']]
                )
            return cur_state_graph

    
    def partialStep(self, PA: dict[str, int], check_PA_allowed=True):
        done = False
        cur_PA_name = next(iter(PA))    # there should be only one key in dict PA.
        PA_idx = int(PA[cur_PA_name])
        #TODO: modify PA from dict[str, int] to 2-tuple(str, int)

        if check_PA_allowed:
            if cur_PA_name != self.PA_names[len(self.cur_PAs_taken) % self.A_len]:
                print("Warning: partial action", PA, "is rejected because PA_name is incorrect or in wrong order.")
                return

        rew = 0 # Default reward to zero.
        if len(self.cur_PAs_taken) == self.A_len-1:
            self.current_step += 1

        if self.current_step > self.max_steps:
            raise RuntimeError("The environment has already returned done. Stop it!")

        #############################################################################################
        # 1. Calculate the score change, then perform partial action and update self.cur_PAs_taken.
        #############################################################################################
        delta_score = self.calculate_score_change(PA)
        self.score += delta_score
        self._perform_PA(PA)

        #############################################################################################
        # 2. Calculate reward for action and update anymemory buffers.                              #
        #   a) Calculate reward (always w.r.t best observable score).                              #
        #   b) If new global best has been found: update best ever score and spin parameters.      #
        #   c) If the memory buffer is finite (i.e. self.memory_length is not None):                #
        #          - Add score/spins to their respective buffers.                                  #
        #          - Update best observable score and spins w.r.t. the new buffers.                #
        #      else (if the memory is infinite):                                                    #
        #          - If new best has been found: update best observable score and spin parameters. #
        #############################################################################################
        next_PA_name = self.PA_names[len(self.cur_PAs_taken) % self.A_len]
        #TODO: after fully supporting COSCO with good results:
        # remove nextPartialRewards and remove support for immediate_rewards_avaialble
        # immediate_rewards_available = self.nextPartialRewards(PA_name=next_PA_name)

        if self.stag_punishment is not None or self.basin_reward is not None:
            visiting_new_state = self.history_buffer.update(PA)

        if len(self.cur_PAs_taken) == 0:
            # udpate reward etc. after we have already completed one action
            if self.score > self.best_obs_score:
                if self.reward_signal == RewardSignal.BLS:
                    rew = self.score - self.best_obs_score
                elif self.reward_signal == RewardSignal.CUSTOM_BLS:
                    rew = self.score - self.best_obs_score
                    rew = rew / (rew + 0.1)

            if self.reward_signal == RewardSignal.DENSE:
                rew = delta_score
            elif self.reward_signal == RewardSignal.SINGLE and done:
                rew = self.score - self.init_score

            if self.norm_rewards:
                rew /= self.n_nodes(self.PA_names[0])

            if self.stag_punishment is not None:
                if not visiting_new_state:
                    rew -= self.stag_punishment

            # if self.basin_reward is not None:
            #     if np.all(immediate_rewards_available <= 0):
            #         # All immediate score changes are +ive <--> we are in a local minima.
            #         if visiting_new_state:
            #             # #####TEMP####
            #             # if self.reward_signal != RewardSignal.BLS or (self.score > self.best_obs_score):
            #             # ####TEMP####
            #             rew += self.basin_reward

            if self.score > self.best_score:
                self.best_score = self.score
                self.best_psol = deepcopy(self._gexplore['psol'])

            if self.memory_length is not None:
                # For case of finite memory length.
                self.score_memory[self.idx_memory] = self.score
                self.spins_memory[self.idx_memory] = {
                    PA_name: self._nexplore[PA_name][include_bool].copy()  
                    for (PA_name, PA_type) in zip(self.PA_names, self.PA_types) if PA_type == PAType.STATEFUL
                }
                self.idx_memory = (self.idx_memory + 1) % self.memory_length
                self.best_obs_score = self.score_memory.max()
                self.best_obs_psol = deepcopy(self.spins_memory[self.score_memory.argmax()])
            else:
                self.best_obs_score = self.best_score
                self.best_obs_psol = deepcopy(self.best_psol)

        #############################################################################################
        # 3. Updates the state of the system   
        #    configuration and has already been done.                                             
        #   a) Update self._nexplore local features to reflect the chosen action.                  
        #############################################################################################
        self.update_other_nexplore(
            # immediate_rewards_available=immediate_rewards_available,
            cur_PA_name=cur_PA_name, next_PA_name=next_PA_name, PA_idx=PA_idx, 
            cur_score=self.score
        )

        #############################################################################################
        # 4. Check termination criteria.                                                            #
        #############################################################################################
        if self.current_step >= self.max_steps:
            done = True
        
        if np.sum(self._nexplore[next_PA_name]['PAsAllowedMask']) == 0:
            # if no more PAs are allowed, we are done
            done = True

        if done:
            rew_prune_actions = self.pruneActions(cur_PA_name, next_PA_name, PA_idx)
            rew += rew_prune_actions
            self.score += rew_prune_actions

        # return next state, reward, is_done, and info.
        if self.return_exprs_together == True:
            next_state = self.curState()
            self._pstep_decisions.append(PSdecision(PA, next_state, rew, done))
            if not done:
                return PSresultVirtual(next_state, 0, done, None)
            else:
                psteps_results_real = self.episodeAct(self._pstep_decisions)
                self.score = np.sum([pa_res.real_reward for pa_res in psteps_results_real])
                return PSresultVirtual(next_state, 0, done, psteps_results_real)
        else:
            return PSresultVirtual(self.curState(), rew, done, None)


    def episodeAct(self, pstep_decisions: list[PSdecision]) -> list[PSresultReal]:
        # perform action on backend when an episode finishes, and get a list of PSresultReal.
        assert len(pstep_decisions) % self.A_len == 0, "pstep_decisions has invalid length of:"+str(len(pstep_decisions))
        # convert pstep_decisions to list of pod-server tuples, preserve the ordering
        solution = []
        for i in range(len(pstep_decisions)//self.A_len):
            cur_decision = []
            for j in range(self.A_len):
                cur_PA = pstep_decisions[self.A_len*i+j].PA
                cur_PA_name = next(iter(cur_PA))
                cur_PA_idx = int(cur_PA[cur_PA_name])
                assert cur_PA_name == self.PA_names[j]
                cur_decision.append(cur_PA_idx)
            solution.append(tuple(cur_decision))
        solution_costs = self.backend.getSolutionCosts(solution)
        # collect deterministic scores, list, perserve the ordering
        deterministic_scores = [pstep_decisions[self.A_len*i+1].virtual_reward for i in range(len(pstep_decisions)//self.A_len)]
        # calculate real rewards
        real_rewards = self.getRealRewards(solution_costs=solution_costs, deterministic_scores=deterministic_scores)
        # return partial step results with real rewards
        pstep_results_real = []
        for i in range(len(pstep_decisions)):
            cur_real_reward = 0 if (i+1) % self.A_len != 0 else real_rewards[i//self.A_len]
            pstep_results_real.append(PSresultReal(pstep_decisions[i].observation, cur_real_reward, i==len(pstep_decisions)-1))
        return pstep_results_real


    def update_other_nexplore(self, #immediate_rewards_available,
                             cur_PA_name, next_PA_name, PA_idx, cur_score):
        for PA_name in self.PA_names:
            for idx, observable in self.observables[PA_name]:
                ### Local observables ###
                if observable==Observable.INCLUDE_STATE:
                    # included into partial solution: -1, not included: 1
                    # pod only features, only refresh when a pod node is selected
                    if PA_name == 'pod' and cur_PA_name == 'pod':
                        self._nexplore[PA_name]['observables'][idx, :] = np.where(self._nexplore['pod']['included'], -1, 1)

                # elif observable==Observable.IMMEDIATE_REWARD_AVAILABLE:
                #     if PA_name == cur_PA_name:
                #         # clear the immediate rewards on current action since it has already been done.
                #         self._nexplore[cur_PA_name]['observables'][idx, :] = 0
                #     elif PA_name == next_PA_name:
                #         # assign new immediate rewards to next kind of action
                #         self._nexplore[next_PA_name]['observables'][idx, :] = immediate_rewards_available

                elif observable==Observable.TIME_SINCE_FLIP:
                    if PA_name == cur_PA_name:
                        self._nexplore[cur_PA_name]['observables'][idx, :] += (1. / self.max_steps)
                        self._nexplore[cur_PA_name]['observables'][idx, PA_idx] = 0

                ### Global observables ###
                elif observable==Observable.EPISODE_TIME:
                    self._nexplore[PA_name]['observables'][idx, :] += (1. / self.max_steps)

                elif observable==Observable.TERMINATION_IMMANENCY:
                    # Update 'Immanency of episode termination'
                    if self.horizon_length != None:
                        self._nexplore[PA_name]['observables'][idx, :] = max(0, ((self.current_step - self.max_steps) / self.horizon_length) + 1)
                    else:
                        self._nexplore[PA_name]['observables'][idx, :] = max(0, ((self.current_step - self.max_steps) / self.max_steps) + 1)

                # elif observable==Observable.NUMBER_OF_GREEDY_ACTIONS_AVAILABLE:
                #     self._nexplore[PA_name]['observables'][idx, :] = 1 - np.sum(immediate_rewards_available <= 0) / self.n_nodes(PA_name)

                elif observable==Observable.DISTANCE_FROM_BEST_SCORE:
                    self._nexplore[PA_name]['observables'][idx, :] = self._get_score_distance(cur_score, self.best_obs_score)

                elif observable==Observable.DISTANCE_FROM_BEST_STATE:
                    self._nexplore[PA_name]['observables'][idx, :] = self._get_psol_distance(self.best_obs_psol, self._gexplore['psol'])
                
                elif observable==Observable.POD_SELECTION:
                    # pod-only feature
                    if cur_PA_name == 'pod':
                        self._nexplore[cur_PA_name]['observables'][idx, :] = 0
                        self._nexplore[cur_PA_name]['observables'][idx, PA_idx] = 1
                    else:
                        self._nexplore['pod']['observables'][idx, :] = 0

                elif observable==Observable.SERVER_ON:
                    # server-only feature, only refresh when a server node is selected
                    if PA_name == 'server' and cur_PA_name == 'server':
                        if PA_idx in self._gexplore['psol']:
                            self._nexplore[cur_PA_name]['observables'][idx, PA_idx] = 1
                        else:
                            self._nexplore[cur_PA_name]['observables'][idx, PA_idx] = 0

                elif observable==Observable.TOTAL_SERVER_AVAILABLE_FRAC:
                    total_server_capacities = np.sum(self._ndata['server']['C'])
                    total_server_available = total_server_capacities - np.sum(self._nexplore['server']['U'])
                    self._nexplore[PA_name]['observables'][idx, :] = total_server_available / total_server_capacities

                elif observable==Observable.TOTAL_UNSCHEDULED_FRAC:
                    total_pod_capacities = np.sum(self._ndata['pod']['C'])
                    total_pod_unscheduled = np.sum( self._ndata['pod']['C'][np.where(self._nexplore['pod']['included'])[0]] ) 
                    self._nexplore[PA_name]['observables'][idx, :] = total_pod_unscheduled / total_pod_capacities


    def nextGraph(self, actions: dict[str, int]):
        graph_reward = self.backendAct(actions)
        #TODO, add sequence of actions to graph-level replay memory for stateful backends
        return self.backendGraph()


    ##################################################################################
    # ----------------------------- abstract methods ---------------------------------
    @abstractmethod
    def backendInit(self, backend) -> None:
        raise NotImplementedError

    @abstractmethod
    def refresh_backend_data(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def backendGraph(self) -> dgl.DGLGraph:
        # get graph from backend
        raise NotImplementedError

    @abstractmethod
    def PAsAllowedMask(self, spins: dict={'':None}) -> np.ndarray:
        # before taking a partial action, return which PAs are allowed to be taken.
        # allowed: 1; not allowed: 0. Return binary mask for the only PA_name key in spins.
        raise NotImplementedError
    
    # @abstractmethod
    # def nextPartialRewards(self, PA_name: str) -> np.ndarray:
    #     # given spins on next kind of nodes of partial actions, return the next partial rewards 
    #     # over this kind of nodes
    #     raise NotImplementedError

    @abstractmethod
    def getRealRewards(self, solution_costs, deterministic_scores) -> list[float]:
        raise NotImplementedError

    @abstractmethod
    def curScore(self) -> float:
        raise NotImplementedError

    @abstractmethod
    def calculate_score_change(self, PA):
        raise NotImplementedError

    @abstractmethod
    def globalBestSolution(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    @abstractmethod
    def _get_psol_distance(self, psol1, psol2):
        # get the partial solution difference (can be normalized) as a feature for explores
        raise NotImplementedError

    @abstractmethod
    def _get_score_distance(self, score1, score2):
        # get the score difference (can be noramlized) as a feature for explores
        raise NotImplementedError

    @abstractmethod
    def _perform_PA(self, PA):
        # update self.graph and self._nexplore['included'] according to PA and self.cur_PAs_taken
        raise NotImplementedError

    @abstractmethod
    def pruneActions(self, cur_PA_name, next_PA_name, PA_idx) -> float:
        # in some cases we may need to prune some previous PAs or actions on done. return the 
        # reward change after the pruning actions.
        raise NotImplementedError