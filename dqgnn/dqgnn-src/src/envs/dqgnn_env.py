import dgl
import torch
import numpy as np
import networkx as nx

import os
import sys
# sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
from .env import (
    EnvBase,
    PAType,
    Observable,
    RewardSignal,
    DEFAULT_POD_OBSERVABLES,
    DEFAULT_SERVER_OBSERVABLES
)
from .utils import TopologyType
from .dqgnn_backend import MiniClusterBackend, COSCOBackend, COSCOFrameworkBackend

almost_zero_ep = 1e-7
COSCOBackend_types = [COSCOBackend, COSCOFrameworkBackend]


class MiniClusterHistoryBuffer(object):
    def __init__(self, n_pods):
        self.psol_set = set()
        self.cur_psol = [-1]*n_pods
        self.last_pod_selected = n_pods
        self.psol_set.add(tuple(self.cur_psol))

    def update(self, PA):
        # after this PA, return if we have reached a new state or not.
        # assume the PAs are sent in correct ordering, first 'pod' then 'server'.
        PA_name = next(iter(PA))
        PA_idx = PA[PA_name]
        if PA_name == 'pod':
            self.last_pod_selected = PA_idx
            return True
        elif PA_name == 'server':
            if self.cur_psol[self.last_pod_selected] < 0:
                self.cur_psol[self.last_pod_selected] = PA_idx
            else:
                self.cur_psol[self.last_pod_selected] = -1
            psol_tuple = tuple(self.cur_psol)
            if psol_tuple in self.psol_set:
                return False
            else:
                self.psol_set.add(psol_tuple)
                return True
        else:
            raise ValueError("PA_name: "+PA_name+" is not understood")



class MiniClusterEnv(EnvBase):
    '''
    Environment class for the mini-cluster problem.
    Note that we assume the hardware graph (ASRG) should be a connected graph.
    '''
    def __init__(self,
        backend,
        PA_types=[PAType.STATEFUL, PAType.STATELESS],
        cost_type = 'sc_cost',  # single-category resource cost
        cost_params = {
            'sc_cost': {
                'alpha': 0.8,
                'beta' : 0.2,
                'gamma': 0.6,
                'ita'  : 0.8, 
            },
            'mc_cost_avg' :{        # multi-category resource cost, first version
                'alpha': 0.8,
                'beta' : 0.2,
                'gamma': 0.6,
                'ita'  : 0.8, 
                'rc_ws': np.array([0.6, 0.4]),  # weight vector on each resource category 
                'det_frac': 0.4,
                'egy_frac': 0.4,
                'slo_frac': 0.2,
            },
        },
        memory_length=None,
        horizon_length=None,
        max_steps_factor=2,
        observables={'pod': DEFAULT_POD_OBSERVABLES, 'server': DEFAULT_SERVER_OBSERVABLES},
        stag_punishment=None,
        reward_signal=RewardSignal.DENSE,
        norm_rewards=False,
        basin_reward=None,
        default_hetero_edges=True, # whether we include all possible pod-to-server and server-to-pod edges 
        allow_regret=True,
        return_exprs_together=False,
        feature_include_mask=True,
        include_distance_edges=False,
        parametrized_edges=False,
        next_execution_edges=False,
        use_execution_edges = True,
        device=torch.device("cpu"),
        dtype=np.float64,
        output_dtype=torch.float32,
    ):
        # set parameters for cost function
        self._cost_type = cost_type
        self._cost_params = cost_params
        self.include_distance_edges = include_distance_edges
        self.parametrized_edges = parametrized_edges
        self.next_execution_edges = next_execution_edges
        self.use_execution_edges = use_execution_edges
        super().__init__(
            backend=backend,
            # note some member functions are partial action ordering sensitive, 
            # if we swap 'pod' and 'server' in PA_names, then behaviors of these 
            # member functions need to be rewritten.
            PA_names=('pod', 'server'), 
            PA_types=PA_types,
            HistoryBufferClass=MiniClusterHistoryBuffer,
            memory_length=memory_length,
            horizon_length=horizon_length,
            max_steps_factor=max_steps_factor,
            observables=observables,
            stag_punishment=stag_punishment,
            reward_signal=reward_signal,
            norm_rewards=norm_rewards,
            basin_reward=basin_reward,
            feature_include_mask=feature_include_mask,
            default_hetero_edges=default_hetero_edges,
            allow_regret=allow_regret,
            return_exprs_together=return_exprs_together,
            device=device,
            dtype=dtype,
            output_dtype=output_dtype
        )

    
    def cost_params(self):
        return self._cost_params[self._cost_type]


    @torch.no_grad()
    def backendInit(self, 
            backend,
            #TODO: backend_params should be changed to fit COSCO
            backend_params= {
                'n_servers': 2,
                'n_pods': 4,
                'T_servers': TopologyType.BINARY_TREE,
                'T_pods': TopologyType.RANDOM,
            }
        ) -> None:
        self.backend = backend
        self.backend_params = backend_params
        # for sanity check
        self._num_resources = self.backend.get_num_resources()      # a positive int
        self._node_num_properties = self.backend.get_node_num_properties()    # {node_type: a positive int}


    @torch.no_grad()
    def refresh_backend_data(self, backend_params: dict={}, backend_data: dict={}) -> dgl.DGLGraph:

        def unsqueeze_if_needed(input_array):
            # force output to be of shape (#elements, 1) if input array is 1d
            # if input_array is not 1d array (None, or 2d, 3d, ...), then return itself
            if input_array != None and len(input_array.shape) < 2:
                if type(input_array) == torch.Tensor:
                    return input_array.unsqueeze(1)
                else:
                    return np.array(input_array[:, np.newaxis])
            else:
                return input_array

        def unsqueeze_if_exists_and_needed(data_dict, key_str):
            return unsqueeze_if_needed(data_dict[key_str]) if key_str in data_dict.keys() else None
        
        if backend_params != {}:
            self.backend_params = backend_params
        
        if type(self.backend) == MiniClusterBackend or type(self.backend).__base__ == MiniClusterBackend:
            # the simplified mini-cluster backend
            if backend_data != {}:
                # load backend_data from input
                G_servers = backend_data['G_servers']
                C_servers = unsqueeze_if_needed(backend_data['C_servers'])
                U_servers = unsqueeze_if_exists_and_needed(backend_data, 'U_servers')
                if U_servers == None:
                    U_servers = np.zeros_like(C_servers) if U_servers==None else U_servers
                G_pods = backend_data['G_pods']
                self.backend_data = {
                    'PPG': self.backend.get_PPG_from_G_pods(G_pods),
                    'ASRG': self.backend.get_ASRG_from_G_servers(G_servers.to_undirected()),
                    'U_servers': U_servers,
                    'C_servers': C_servers,
                    'C_pods': unsqueeze_if_needed(backend_data['C_pods']),
                    'G_pods': G_pods,
                    'floyd_G_servers': np.array(nx.floyd_warshall_numpy(G_servers), dtype=int),
                    'nfeat_norms': {'C&U': np.ones_like(C_servers[0])},
                    'efeat_norms': None,
                    'gfeat_norms': None
                }
            else:
                # load backend_data from backend
                self.backend_data = self.backend.sendStatus(
                    n_servers = self.backend_params['n_servers'],
                    n_pods = self.backend_params['n_pods'],
                    T_servers = self.backend_params['T_servers'],
                    T_pods = self.backend_params['T_pods'],
                )
        elif type(self.backend) in COSCOBackend_types or type(self.backend).__base__ in COSCOBackend_types:
            # COSCO simulation backend
            if backend_data != {}:
                # load backend_data from input
                C_servers = backend_data['C_servers']
                U_servers = unsqueeze_if_exists_and_needed(backend_data, 'U_servers')
                if U_servers == None:
                    U_servers = np.zeros_like(C_servers) if U_servers==None else U_servers
                self.backend_data = {
                    'PPG': backend_data['PPG'],
                    'ASRG': backend_data['ASRG'],
                    'U_servers': U_servers,
                    'C_servers': unsqueeze_if_needed(backend_data['C_servers']),
                    'C_pods': unsqueeze_if_needed(backend_data['C_pods']),
                    'G_pods': self.backend.calculate_ppg_nx(backend_data['PPG']),
                    'floyd_G_servers': self.backend.calculate_server_floyd_mat(backend_data['ASRG']),
                    'fixed_ndata': backend_data['fixed_ndata'],
                    'fixed_edata': backend_data['fixed_edata'],
                    'fixed_gdata': backend_data['fixed_gdata'],
                    'nfeat_norms': backend_data['nfeat_norms'],
                    'efeat_norms': backend_data['efeat_norms'],
                    'gfeat_norms': backend_data['gfeat_norms']
                }
                if 'prevPlacements' in backend_data.keys():
                    self.backend_data['prevPlacements'] = backend_data['prevPlacements']
            else:
                # load backend_data from backend
                self.backend_data = self.backend.sendStatus(force_refresh=True)
        else:
            raise RuntimeError("loading backend_data from backend type "+str(type(self.backend))+" is not implemented!")
        if 'global_best_sol' in backend_data.keys():
            self.backend_data['global_best_sol'] = backend_data['global_best_sol']
        if 'floyd_G_servers' in self.backend_data.keys():
            if type(self.backend_data['floyd_G_servers']) == torch.Tensor:
                backend_data['floyd_G_servers'] = np.array(self.backend_data['floyd_G_servers'])
            self.backend_data['floyd_G_servers'] = self.backend_data['floyd_G_servers'].astype(self.dtype, copy=False)
        else:
            raise ValueError('floyd_G_servers not in status dict from backend!')
        # reset the node, edge, and global data (at this moment only capacities on nodes are needed)
        self._ndata['pod']['C'] = np.array(self.backend_data['C_pods'], dtype=self.dtype)
        self._ndata['server']['C'] = np.array(self.backend_data['C_servers'], dtype=self.dtype)
        self._ndata['pod']['n_nodes'] = self.backend_data['PPG'].num_nodes('pod')
        self._ndata['server']['n_nodes'] = self.backend_data['ASRG'].num_nodes('server')
        # convert fixed negdata to output dkinds on output device
        for ftype in ['fixed_ndata', 'fixed_edata', 'fixed_gdata']:
            if ftype in self.backend_data.keys():
                for negtype in self.backend_data[ftype].keys():
                    self.backend_data[ftype][negtype] = self.backend_data[ftype][negtype].to(device=self.device, dtype=self.out_dtype)
        # sanity check
        assert self._ndata['pod']['C'].shape == (self._ndata['pod']['n_nodes'], self._num_resources)
        assert self._ndata['server']['C'].shape == (self._ndata['server']['n_nodes'], self._num_resources)
        # reset graph
        self.graph = self.backendGraph()

    @torch.no_grad()
    def backendStep(self) -> dgl.DGLGraph:
        #TDOO
        return

    @torch.no_grad()
    def backendGraph(self) -> dgl.DGLGraph:
        ppg = self.backend_data['PPG']
        asrg = self.backend_data['ASRG']
        ppg_nodes_dict = {cur_ntype: ppg.num_nodes(cur_ntype) for cur_ntype in ppg.ntypes}
        asrg_nodes_dict = {cur_ntype: asrg.num_nodes(cur_ntype) for cur_ntype in asrg.ntypes}
        ppg_edges_dict = {cur_etype: ppg.edges(etype=cur_etype) for cur_etype in ppg.canonical_etypes}
        asrg_edges_dict = {cetype: asrg.edges(etype=cetype) for cetype in asrg.canonical_etypes}
        # merge graph nodes and edges dicts, then generate joined graph
        graph_nodes_dict = ppg_nodes_dict | asrg_nodes_dict
        graph_edges_dict = ppg_edges_dict | asrg_edges_dict
        # generate dgl graph
        graph_edges_dict[('pod', 'execution_ps', 'server')] = ([], [])
        graph_edges_dict[('server', 'execution_sp', 'pod')] = ([], [])
        if type(self.backend) in COSCOBackend_types or type(self.backend).__base__ in COSCOBackend_types:
            if 'prevPlacements' in self.backend_data.keys():
                prev_placed_pod_idxes = self.backend_data['prevPlacements'][0]
                prev_placed_server_idxes = self.backend_data['prevPlacements'][1]
                graph_edges_dict[('pod', 'prev_execution_ps', 'server')] = (
                    prev_placed_pod_idxes, prev_placed_server_idxes)
                graph_edges_dict[('server', 'prev_execution_sp', 'pod')] = (
                    prev_placed_server_idxes, prev_placed_pod_idxes)
            else:
                graph_edges_dict[('pod', 'prev_execution_ps', 'server')] = ([], [])
                graph_edges_dict[('server', 'prev_execution_sp', 'pod')] = ([], [])
        if self.default_hetero_edges:
            graph_edges_dict[('pod', 'comp_ps', 'server')] = (
                np.repeat(np.arange(self.n_nodes('pod')), self.n_nodes('server')),
                np.tile(np.arange(self.n_nodes('server')), self.n_nodes('pod'))
            )
            graph_edges_dict[ ('server', 'comp_sp', 'pod')] = (
                np.repeat(np.arange(self.n_nodes('server')), self.n_nodes('pod')),
                np.tile(np.arange(self.n_nodes('pod')), self.n_nodes('server'))
            )
        if self.parametrized_edges:
            graph_edges_dict[('pod', 'execc_ps', 'server')] = (
                np.repeat(np.arange(self.n_nodes('pod')), self.n_nodes('server')),
                np.tile(np.arange(self.n_nodes('server')), self.n_nodes('pod'))
            )
            graph_edges_dict[ ('server', 'execc_sp', 'pod')] = (
                np.repeat(np.arange(self.n_nodes('server')), self.n_nodes('pod')),
                np.tile(np.arange(self.n_nodes('pod')), self.n_nodes('server'))
            )
        if self.include_distance_edges:
            # note: self-edges are also included, and later assigned with distance 0.
            graph_edges_dict[('server', 'spd_ss', 'server')] = (
                np.tile(np.arange(self.n_nodes('server')), self.n_nodes('server')),
                np.repeat(np.arange(self.n_nodes('server')), self.n_nodes('server')),
            )
        if self.next_execution_edges:
            # the next immediate pod-server and server-pod topologies per-server node
            graph_edges_dict[('pod', 'next_execution_ps', 'server')] = ([], [])
            graph_edges_dict[('server', 'next_execution_sp', 'pod')] = ([], [])
        g = dgl.heterograph(graph_edges_dict, graph_nodes_dict)
        # write node and edge data
        if self.include_distance_edges:
            g.edata['SPD'] = {
                ('server', 'spd_ss', 'server'): torch.flatten(torch.tensor(self.backend_data['floyd_G_servers'], dtype=self.out_dtype))
            }
        return g.to(self.device)


    @torch.no_grad()
    def resetGraph(self):
        num_exec_edges = max([
            self.graph.num_edges(etype=('pod', 'execution_ps', 'server')), 
            self.graph.num_edges(etype=('server', 'execution_sp', 'pod'))])
        if num_exec_edges > 0:
            self.graph.remove_edges(np.arange(num_exec_edges), etype=('pod', 'execution_ps', 'server'))
            self.graph.remove_edges(np.arange(num_exec_edges), etype=('server', 'execution_sp', 'pod'))
        if self.next_execution_edges:
            num_next_exec_edges = max([
                self.graph.num_edges(etype=('pod', 'next_execution_ps', 'server')),
                self.graph.num_edges(etype=('server', 'next_execution_sp', 'pod'))])
            if num_next_exec_edges > 0:
                self.graph.remove_edges(np.arange(num_next_exec_edges), etype=('pod', 'next_execution_ps', 'server'))
                self.graph.remove_edges(np.arange(num_next_exec_edges), etype=('server', 'next_execution_sp', 'pod'))

        if self.parametrized_edges:
            g.edata['execc'] = {
                ('pod', 'execc_ps', 'server'): torch.zeros(size=(self.n_nodes('pod')*self.n_nodes('server'),), dtype=self.out_dtype),
                ('server', 'execc_sp', 'pod'): torch.zeros(size=(self.n_nodes('pod')*self.n_nodes('server'),), dtype=self.out_dtype)
            }


    def PAsAllowedMask(self, spins: dict={'':None}) -> np.ndarray:
        # allowed: True; not allowed: False. Return mask for PA_name.
        PA_name = next(iter(spins))
        if PA_name == '':
            PA_name = self.PA_names[len(self.cur_PAs_taken) % self.A_len]
        if PA_name == 'pod':
            # scheduling a pod with capacities > max_{server in all servers}(U_server) into
            # partial solution is not allowed.
            if type(spins[PA_name]) != np.ndarray:
                pods_included = self._nexplore['pod']['included']
            else:
                pods_included = spins[PA_name]
            available_U_servers = self._ndata['server']['C'] - self._nexplore['server']['U']
            include_bool = np.logical_not(np.array(pods_included, copy=True, dtype=bool))
            for i in range(len(include_bool)):
                if include_bool[i] == True:
                    include_bool[i] = np.any(np.all(self._ndata['pod']['C'][i] <= available_U_servers + almost_zero_ep, axis=1))
            if self.allow_regret:
                return np.logical_or(include_bool, pods_included == True)    # exclude scheduled pods, all can be unscheduled.
            else:
                return np.logical_and(include_bool, pods_included == False)   # only allow currently unscheduled pods.
        elif PA_name == 'server':
            # given a selected pod, choosing a server with not enough resources is not allowed
            assert 'pod' in self.cur_PAs_taken.keys(), "incorrect ordering of PAs detected."
            last_pod_selected = self.cur_PAs_taken['pod']
            if self._nexplore['pod']['included'][last_pod_selected] == False:
                # last pod has just been unscheduled, only the previous placed server can be selected
                mask = np.zeros(shape=(self.n_nodes('server'),), dtype=bool)
                mask[self._gexplore['psol'][last_pod_selected]] = True
                return mask
            else:
                # last pod has just been scheduled, check utilizations of servers
                available_U_servers = self._ndata['server']['C'] - self._nexplore['server']['U']
                return np.all(available_U_servers >= self._ndata['pod']['C'][last_pod_selected] - almost_zero_ep, axis=1) # for float error issues
        else:
            raise ValueError("PA_name: "+PA_name+" is not understood")


    # def nextPartialRewards(self, PA_name) -> np.ndarray:
    #     # return the 'greedy' predictions on partial rewards for next partial actions to take.
    #     if type(PA_name) == dict:
    #         PA_name = next(iter(PA_name))
    #     if PA_name == 'pod':
    #         # calculate the expected change in costs for each pod, w.r.t. all servers available
    #         pods_included = self._nexplore['pod']['included']
    #         sign = np.where(pods_included, -1, 1)   # included: -1, not included: 1
    #         num_neighbor_pods = np.array(self.backend_data['G_pods'].degree())[:, 1]    # array of length n_pods
    #         scheduled_neighbors = np.array([
    #             np.sum([
    #                 self._nexplore['pod']['included'][neighbor] for neighbor in self.backend_data['G_pods'].neighbors(pod)
    #             ])
    #             for pod in range(self.n_nodes('pod'))
    #         ])   # array of length n_pods
    #         sn_frac = 0.8
    #         comm_term = (1-sn_frac)*num_neighbor_pods + sn_frac * scheduled_neighbors
    #         unsc_term = self._ndata['pod']['C']    # term that tries to match changes in 'unsc_cost'
    #         beta, gamma = self.cost_params()['beta'], self.cost_params()['gamma']
    #         PR_next = sign * (beta * comm_term + gamma * unsc_term)
    #         mask = np.logical_not(self.PAsAllowedMask({'pod':None}))
    #         PR_next[mask] = 0.0
    #         return PR_next
    #     elif PA_name == 'server':
    #         last_pod_selected = self.cur_PAs_taken['pod']
    #         sign = 1 if self._nexplore['pod']['included'][last_pod_selected] else -1    # -1: unscheduling a pod, +1: scheduling a pod.
    #         ita = self.cost_params()['ita']
    #         U_servers, C_servers = self._nexplore['server']['U'], self._ndata['server']['C']
    #         C_pods = self._ndata['pod']['C']
    #         # change in util_costs
    #         end_util_costs = np.abs( U_servers + sign*C_pods[last_pod_selected] - ita * C_servers )
    #         target_state_server_off = np.isclose(U_servers + sign*C_pods[last_pod_selected], 
    #                                         np.array([0.0], dtype=self.dtype))
    #         end_util_costs[target_state_server_off] = 0.0
    #         start_util_costs = np.abs( U_servers - ita * C_servers )
    #         start_state_server_off = np.isclose(U_servers, np.array([0.0], dtype=self.dtype))
    #         start_util_costs[start_state_server_off] = 0.0
    #         d_util_costs = end_util_costs - start_util_costs
    #         # change in comm_costs
    #         neighbor_pods = [n for n in self.backend_data['G_pods'].neighbors(last_pod_selected)]
    #         neighbor_servers = self._gexplore['psol'][neighbor_pods]
    #         neighbor_servers = neighbor_servers[neighbor_servers >= 0]  # exclude the invalid (-1) servers
    #         if len(neighbor_servers) > 0:
    #             d_comm_costs = sign * np.sum(self.backend_data['floyd_G_servers'][:, neighbor_servers], axis=1)
    #         else:
    #             d_comm_costs = 0.0
    #         # change in unsc_cost
    #         d_unsc_cost = - sign * C_pods[last_pod_selected]
    #         alpha, beta, gamma = self.cost_params()['alpha'], self.cost_params()['beta'], self.cost_params()['gamma']
    #         PR_next = - alpha * d_util_costs - beta * d_comm_costs - gamma * d_unsc_cost
    #         mask = np.logical_not(self.PAsAllowedMask({'server':None}))
    #         PR_next[mask] = 0.0
    #         return PR_next
    #     else:
    #         raise ValueError("PA_name: "+PA_name+" is not understood")
        

    def getRealRewards(self, solution_costs, deterministic_scores):
        '''
        Real reward for each action is calculated by its deterministic score and its solution cost,
            where deterministic scores area calculated by utilization and property without evaluating 
            solution from 'real world', and solution costs are from 'real world' evaluations.
        Length of solution_costs, deterministic_scores, and returned real_rewards are all equal to 
            num actions, or (total number of partial actions) / (number of partial action types).
        '''
        real_rewards = []
        assert len(solution_costs) == len(deterministic_scores)
        energy_frac = self.cost_params()['egy_frac'] if 'egy_frac' in self.cost_params().keys() else 0.0
        slo_frac = self.cost_params()['slo_frac'] if 'slo_frac' in self.cost_params().keys() else 0.0
        det_frac = self.cost_params()['det_frac'] if 'det_frac' in self.cost_params().keys() else 1.0 - slo_frac - slo_frac
        assert energy_frac >= 0.0 and slo_frac >= 0.0 and det_frac >= 0.0
        for i in range(len(solution_costs)):
            # costs are negative rewards, scores are positive rewards
            cur_real_reward =  - solution_costs[i][0] * energy_frac - solution_costs[i][1] * slo_frac \
                               + deterministic_scores[i] * det_frac
            real_rewards.append(cur_real_reward)
        return real_rewards


    def curScore(self) -> float:
        if type(self.backend) == MiniClusterBackend or type(self.backend).__base__ == MiniClusterBackend:
            return self._calculate_curScore_MiniClusterBackend()
        elif type(self.backend) in COSCOBackend_types or type(self.backend).__base__ in COSCOBackend_types:
            return self._calculate_curScore_COSCOBackend()
        else:
            raise RuntimeError("backend type "+str(type(self.backend))+" is not known!")


    def calculate_score_change(self, PA: dict[str, int]) -> float:
        if type(self.backend) == MiniClusterBackend or type(self.backend).__base__ == MiniClusterBackend:
            return self._calculate_score_change_MiniClusterBackend(PA=PA)
        elif type(self.backend) in COSCOBackend_types or type(self.backend).__base__ in COSCOBackend_types:
            return self._calculate_score_change_COSCOBackend(PA=PA)
        else:
            raise RuntimeError("backend type "+str(type(self.backend))+" is not known!")


    def _calculate_curScore_MiniClusterBackend(self) -> float:
        # calculate utilization cost
        servers_with_pods = np.unique(self._gexplore['psol'][ self._gexplore['psol'] > -1 ])
        C_servers_with_pods = self._ndata['server']['C'][servers_with_pods]
        U_servers_with_pods = self._nexplore['server']['U'][servers_with_pods]
        util_cost = np.sum(np.abs(U_servers_with_pods - self.cost_params()['ita'] * C_servers_with_pods))
        # calculate communication cost, note that communication edges are not bi-directional in networkx graph
        comm_edge_src_servers = []
        comm_edge_dst_servers = []
        for edge in self.backend_data['G_pods'].edges():
            if self._gexplore['psol'][edge[0]] > -1 and self._gexplore['psol'][edge[1]] > -1:
                comm_edge_src_servers.append(self._gexplore['psol'][edge[0]])
                comm_edge_dst_servers.append(self._gexplore['psol'][edge[1]])
        comm_cost = np.sum(self.backend_data['floyd_G_servers'][comm_edge_src_servers, comm_edge_dst_servers])
        # calcuate unscheduled cost
        pods_unscheduled = np.where(self._gexplore['psol'] < 0)[0]
        unsc_cost = np.sum(self._ndata['pod']['C'][pods_unscheduled])
        # calculate total cost
        alpha, beta, gamma = self.cost_params()['alpha'], self.cost_params()['beta'], self.cost_params()['gamma']
        total_cost = alpha * util_cost + beta * comm_cost + gamma * unsc_cost
        return - total_cost.item()

    
    def _calculate_curScore_COSCOBackend(self) -> float:
        # #TODO
        # # calculate utilization cost
        # servers_with_pods = np.unique(self._gexplore['psol'][ self._gexplore['psol'] > -1 ])
        # C_servers_with_pods = self._ndata['server']['C'][servers_with_pods]
        # U_servers_with_pods = self._nexplore['server']['U'][servers_with_pods]
        # util_cost = np.sum(np.abs(U_servers_with_pods - self.cost_params()['ita'] * C_servers_with_pods))
        # # calculate communication cost, note that communication edges are not bi-directional in networkx graph
        # comm_edge_src_servers = []
        # comm_edge_dst_servers = []
        # for edge in self.backend_data['G_pods'].edges():
        #     if self._gexplore['psol'][edge[0]] > -1 and self._gexplore['psol'][edge[1]] > -1:
        #         comm_edge_src_servers.append(self._gexplore['psol'][edge[0]])
        #         comm_edge_dst_servers.append(self._gexplore['psol'][edge[1]])
        # comm_cost = np.sum(self.backend_data['floyd_G_servers'][comm_edge_src_servers, comm_edge_dst_servers])
        # # calcuate unscheduled cost
        # pods_unscheduled = np.where(self._gexplore['psol'] < 0)[0]
        # unsc_cost = np.sum(self._ndata['pod']['C'][pods_unscheduled])
        # # calculate total cost
        # alpha, beta, gamma = self.cost_params()['alpha'], self.cost_params()['beta'], self.cost_params()['gamma']
        # total_cost = alpha * util_cost + beta * comm_cost + gamma * unsc_cost
        # return - total_cost.item()
        return 0.0


    def _calculate_score_change_MiniClusterBackend(self, PA: dict[str, int]) -> float:
        PA_name = next(iter(PA))
        # on pod spin, return 0
        if PA_name == "pod":
            return 0.0
        elif PA_name == 'server':
            last_pod_selected = self.cur_PAs_taken['pod']
            cur_server = PA[PA_name]
            sign = 1 if self._nexplore['pod']['included'][last_pod_selected] else -1    # -1 for unscheduling a inlcuded pod, +1 for scheduling.
            ita = self.cost_params()['ita']
            U_servers, C_servers = self._nexplore['server']['U'], self._ndata['server']['C']
            C_pods = self._ndata['pod']['C']
            # change in util_cost
            if np.all(np.isclose(U_servers[cur_server] + sign*C_pods[last_pod_selected], np.array([0.0], dtype=self.dtype))):
                d_util_cost = 0.0
            else:
                d_util_cost = np.abs( U_servers[cur_server] + sign*C_pods[last_pod_selected] - ita * C_servers[cur_server] )
            if not np.all(np.isclose(U_servers[cur_server], np.array([0.0], dtype=self.dtype))):
                d_util_cost -= np.abs( U_servers[cur_server] - ita * C_servers[cur_server] )
            d_util_cost = d_util_cost.item()
            # change in comm_cost
            neighbor_pods = [n for n in self.backend_data['G_pods'].neighbors(last_pod_selected)]
            neighbor_servers = self._gexplore['psol'][neighbor_pods]
            neighbor_servers = neighbor_servers[neighbor_servers >= 0]  # exclude the invalid (-1) servers
            if len(neighbor_servers) > 0:
                d_comm_cost = sign * np.sum(self.backend_data['floyd_G_servers'][cur_server, neighbor_servers])
                d_comm_cost = d_comm_cost.item()
            else:
                d_comm_cost = 0.0
            # change in unsc_cost
            d_unsc_cost = - sign * C_pods[last_pod_selected]
            d_unsc_cost = d_unsc_cost.item()
            # change in total_cost
            alpha, beta, gamma = self.cost_params()['alpha'], self.cost_params()['beta'], self.cost_params()['gamma']
            d_total_cost = alpha * d_util_cost + beta * d_comm_cost + gamma * d_unsc_cost
            return - d_total_cost
        else:
            raise ValueError("PA_name in PA: "+str(PA)+" is not understood")

    
    def _calculate_score_change_COSCOBackend(self, PA: dict[str, int]) -> float:
        #TODO
        # PA_name = next(iter(PA))
        # # on pod spin, return 0
        # if PA_name == "pod":
        #     return 0.0
        # elif PA_name == 'server':
        #     last_pod_selected = self.cur_PAs_taken['pod']
        #     cur_server = PA[PA_name]
        #     sign = 1 if self._nexplore['pod']['included'][last_pod_selected] else -1    # -1 for unscheduling a inlcuded pod, +1 for scheduling.
        #     ita = self.cost_params()['ita']
        #     U_servers, C_servers = self._nexplore['server']['U'], self._ndata['server']['C']
        #     C_pods = self._ndata['pod']['C']
        #     # change in util_cost
        #     if np.all(np.isclose(U_servers[cur_server] + sign*C_pods[last_pod_selected], np.array([0.0], dtype=self.dtype))):
        #         d_util_cost = 0.0
        #     else:
        #         d_util_cost = np.abs( U_servers[cur_server] + sign*C_pods[last_pod_selected] - ita * C_servers[cur_server] )
        #     if not np.all(np.isclose(U_servers[cur_server], np.array([0.0], dtype=self.dtype))):
        #         d_util_cost -= np.abs( U_servers[cur_server] - ita * C_servers[cur_server] )
        #     #TODO: figure out multi-category utilization costs, mean is just a temporary patch
        #     d_util_cost = np.mean(d_util_cost)
        #     # change in comm_cost
        #     neighbor_pods = [n for n in self.backend_data['G_pods'].neighbors(last_pod_selected)]
        #     neighbor_servers = self._gexplore['psol'][neighbor_pods]
        #     neighbor_servers = neighbor_servers[neighbor_servers >= 0]  # exclude the invalid (-1) servers
        #     if len(neighbor_servers) > 0:
        #         d_comm_cost = sign * np.sum(self.backend_data['floyd_G_servers'][cur_server, neighbor_servers])
        #     else:
        #         d_comm_cost = 0.0
        #     # change in unsc_cost
        #     d_unsc_cost = - sign * C_pods[last_pod_selected]
        #     #TODO: figure out multi-category unscheduled costs, mean is just a temporary patch
        #     d_unsc_cost = np.mean(d_unsc_cost)
        #     # change in total_cost
        #     alpha, beta, gamma = self.cost_params()['alpha'], self.cost_params()['beta'], self.cost_params()['gamma']
        #     d_total_cost = alpha * d_util_cost + beta * d_comm_cost + gamma * d_unsc_cost
        #     return - d_total_cost.item()
        # else:
        #     raise ValueError("PA_name in PA: "+str(PA)+" is not understood")
        return 0.0


    def globalBestSolution(self, force_calc=False, use_cplex=False, verbose=False, tag_str='default') -> np.ndarray:
        if (force_calc) or ('global_best_sol' not in self.backend_data.keys()):
            self.backend_data['global_best_sol'] = self._calculate_global_best_sol(
                use_cplex=use_cplex, tag_str=tag_str, verbose=verbose
            )
        return self.backend_data['global_best_sol'].copy()


    def _calculate_global_best_sol(self, use_cplex=False, verbose=False, tag_str='default'):
        import cvxpy as cp
        import time
        # sanity check: only supports MiniClusterBackend and its inherited backend with one category of resource
        assert type(self.backend)==MiniClusterBackend or type(self.backend).__base__==MiniClusterBackend, \
            'Global Optimal calculation only supports ENV with MiniClusterBackend or backend inherited from it, not '+type(self.backend)
        assert self.backend_data['C_pods'].shape[1] == 1, \
            'Global Optimal calculation only supports 1 resource on pod, but is given: '+str(self.backend_data['C_pods'].shape[1])
        assert self.backend_data['C_servers'].shape[1] == 1, \
            'Global Optimal calculation only supports 1 resource on server, but is given: '+str(self.backend_data['C_pods'].shape[1])
        # only use self.backend_data to obtain solution
        start_time = time.time()
        # backend_data stores graphs in networkx graph format
        n_servers = self.n_nodes('server')
        c_servers = np.array(self.backend_data['C_servers']).squeeze()
        n_pods = self.n_nodes('pod')
        c_pods = np.array(self.backend_data['C_pods']).squeeze()
        floyd_mat = np.array(self.backend_data['floyd_G_servers'], dtype=int)
        pod_comm_edges = list(self.backend_data['G_pods'].edges)
        # solution boolean vars
        P = cp.Variable( (n_servers+1, n_pods), boolean=True) # placement matrix with extra row for "unscheduled" option
        power_on_bools = cp.Variable( (n_servers,), boolean=True)
        # ------------------------------------------------------------------------
        # add constraints
        constraints = []
        # constraint set 1: each column (for each pod) has only one term being 1, and power on indications.
        for i in range(n_pods):
            constraints.append( cp.sum(P[:, i]) == 1 )
        for j in range(n_servers):
            constraints.append( cp.max(P[j, :]) <= power_on_bools[j] )
        # constraint set 2: each server cannot be over capacity
        for j in range(n_servers):
            constraints.append( np.array(c_pods).T @ P[j, :] <= float(c_servers[j]) )
        # constraint set 3: on each edge, the scheduling status of the two pods must be the same
        for edge in pod_comm_edges:
            constraints.append( cp.abs(P[-1, edge[0]] - P[-1, edge[1]]) <= 0 )
        # ------------------------------------------------------------------------
        # add objective
        util_cost = cp.sum([
            cp.abs( P[j, :].T @ np.array(c_pods) - self.cost_params()['ita']*float(c_servers[j])*power_on_bools[j] ) 
            for j in range(n_servers)
        ])
        edges_comm_costs = []
        for edge in pod_comm_edges:
            all_combs = [floyd_mat[j1,j2] * (P[j1, edge[0]] + P[j2, edge[1]] - 1) 
                            for j1 in range(n_servers) for j2 in range(n_servers)]
            all_combs.append(0.0)
            edges_comm_costs.append(cp.max(cp.hstack(all_combs)))
        comm_cost = cp.sum(edges_comm_costs)
        unsc_cost = np.array(c_pods).T @ P[-1, :]
        alpha, beta, gamma = self.cost_params()['alpha'], self.cost_params()['beta'], self.cost_params()['gamma']
        total_cost = alpha * util_cost + beta * comm_cost + gamma * unsc_cost
        objective = cp.Minimize(total_cost)
        # ------------------------------------------------------------------------
        # solve the problem
        prob = cp.Problem(objective, constraints)
        if use_cplex:
            total_cost_op = prob.solve(solver=cp.CPLEX, verbose=verbose)
        else:
            total_cost_op = prob.solve(solver=cp.SCIP, verbose=verbose)
        optimal_val = - total_cost_op
        # post processing, return results
        total_time = time.time() - start_time
        solution = np.argmax(P.value, axis=0)
        solution[solution >= n_servers] = -1
        result = {
            'status': prob.status,
            'value': optimal_val,
            'sol': solution,
            'time(s)': total_time,
            'tag_str': tag_str
        }
        return result


    def _get_psol_distance(self, psol1: np.ndarray, psol2: np.ndarray) -> float:
        # get the partial solution difference (can be normalized) as a feature for explores
        psol1_sign, psol2_sign = np.sign(psol1), np.sign(psol2)
        same_status_idxes = psol1_sign == psol2_sign    # pods that are both scheduled or both unscheduled
        diff_status_idxes = psol1_sign != psol2_sign    # one is scheduled while the other is not
        distance = np.sum( (psol1[same_status_idxes] - psol2[same_status_idxes]) != 0 ) / 2
        distance = distance + np.sum( (psol1[diff_status_idxes] - psol2[diff_status_idxes]) != 0 )
        # normed_dist = distance / psol1.shape[0]
        return distance


    def _get_score_distance(self, score1: float, score2: float) -> float:
        # get the score difference (can be noramlized) as a feature for explores
        return np.abs(score1 - score2) # / self.n_nodes('pod')


    def _perform_PA(self, PA: dict[str, int]) -> None:
        # update self.graph and self._nexplore['included'] according to PA and self.cur_PAs_taken
        # take current partial action
        PA_name = next(iter(PA))
        assert self._nexplore[PA_name]['PAsAllowedMask'][PA[PA_name]] > 0, str(PA_name)+" selection at "+str(PA[PA_name])+" is not allowed!"
        if PA_name == 'pod':
            self._nexplore['pod']['included'][PA[PA_name]] = not self._nexplore['pod']['included'][PA[PA_name]]

        elif PA_name == 'server':
            pass
        else:
            raise ValueError("PA_name in PA: "+str(PA)+" is not understood")

        # update and record current partial actions taken
        if type(PA[PA_name]) == np.ndarray:
            self.cur_PAs_taken[PA_name] = PA[PA_name][0]
        elif type(PA[PA_name]) == torch.Tensor:
            self.cur_PAs_taken[PA_name] = PA[PA_name].item()
        else:
            self.cur_PAs_taken[PA_name] = PA[PA_name]
        
        # update on a full action
        if len(self.cur_PAs_taken) == 2:
            cur_pod_idx = self.cur_PAs_taken['pod']
            cur_server_idx = self.cur_PAs_taken['server']
            if self._nexplore['pod']['included'][cur_pod_idx] == True:
                # add an edge
                self._nexplore['server']['U'][cur_server_idx] += self._ndata['pod']['C'][cur_pod_idx]
                self._gexplore['psol'][cur_pod_idx] = cur_server_idx
                self.graph.add_edges(cur_pod_idx, cur_server_idx, etype='execution_ps')
                self.graph.add_edges(cur_server_idx, cur_pod_idx, etype='execution_sp')
                if self.parametrized_edges:
                    ps_edge_idx = self.graph.edge_ids(cur_pod_idx, cur_server_idx, etype='execc_ps')
                    sp_edge_idx = self.graph.edge_ids(cur_server_idx, cur_pod_idx, etype='execc_sp')
                    self.graph.edata['execc'][('pod', 'execc_ps', 'server')][ps_edge_idx] = 1
                    self.graph.edata['execc'][('server', 'execc_sp', 'pod')][sp_edge_idx] = 1
            else:
                # remove an edge
                self._nexplore['server']['U'][cur_server_idx] -= self._ndata['pod']['C'][cur_pod_idx]
                self._gexplore['psol'][cur_pod_idx] = -1
                self.graph.remove_edges(
                    self.graph.edge_ids(cur_pod_idx, cur_server_idx, etype='execution_ps'),
                    etype='execution_ps')
                self.graph.remove_edges(
                    self.graph.edge_ids(cur_server_idx, cur_pod_idx, etype='execution_sp'),
                    etype='execution_sp')
                if self.parametrized_edges:
                    ps_edge_idx = self.graph.edge_ids(cur_pod_idx, cur_server_idx, etype='execc_ps')
                    sp_edge_idx = self.graph.edge_ids(cur_server_idx, cur_pod_idx, etype='execc_sp')
                    self.graph.edata['execc'][('pod', 'execc_ps', 'server')][ps_edge_idx] = 0
                    self.graph.edata['execc'][('server', 'execc_sp', 'pod')][sp_edge_idx] = 0
            # Note: this function does not do error handling, when an error shows up in the following assertions
            # then the env data in graph and explores already becomes inconsistent, must reset before next use.
            assert np.all(self._ndata['server']['C'][cur_server_idx] >= self._nexplore['server']['U'][cur_server_idx] - almost_zero_ep)
            assert np.all(self._nexplore['server']['U'][cur_server_idx] >= - almost_zero_ep)
            # cur_PA_steps cleared for next action's PAs
            self.cur_PAs_taken = {}
        
        # write PAsAllowedMask into ndata
        PA_name = self.next_PA_name()
        mask_dtype = bool     # DGL graph only allows numerical node features, not bool
        if PA_name == 'pod':
            pod_masks = self.PAsAllowedMask({'pod':None}).astype(mask_dtype)
            server_masks = np.zeros(shape=(self.n_nodes('server'),), dtype=mask_dtype)
        else:
            # next PA is 'server'
            pod_masks = np.zeros(shape=(self.n_nodes('pod'),), dtype=mask_dtype)
            server_masks = self.PAsAllowedMask({'server':None}).astype(mask_dtype)
        self._nexplore['pod']['PAsAllowedMask'] = pod_masks
        self._nexplore['server']['PAsAllowedMask'] = server_masks
        

    def pruneActions(self, cur_PA_name, next_PA_name, PA_idx) -> float:
        # at the end, prune all the pods that are connected to some unscheduled pod
        score_before_prune = self.curScore()
        PPG_connected_sets = [i for i in nx.connected_components(self.backend_data['G_pods'])]
        desired_pod_bool = np.copy(self._nexplore['pod']['included'])
        for pod_set in PPG_connected_sets:
            desired_pod_bool[list(pod_set)] = np.min(desired_pod_bool[list(pod_set)])
        pods_to_prune = np.where(desired_pod_bool < self._nexplore['pod']['included'])[0]
        # clear cur_PAs_taken in case we stop before a complete action.
        if len(self.cur_PAs_taken) != 0:
            PA_name = next(iter(self.cur_PAs_taken))
            last_pod_selected = self.cur_PAs_taken[PA_name]
            self._nexplore[PA_name]['included'][last_pod_selected] = not self._nexplore[PA_name]['included'][last_pod_selected]
            self.cur_PAs_taken = {}
        # given pods to unschedule since they are connected to some unscheduled pod, 
        # remove their edges in type execution_sp and execution_ps, re-calculate curScore
        for cur_pod_idx in pods_to_prune:
            if self._gexplore['psol'][cur_pod_idx] > -1:
                cur_server_idx = self._gexplore['psol'][cur_pod_idx]
                self._nexplore['server']['U'][cur_server_idx] -= self._ndata['pod']['C'][cur_pod_idx]
                self._nexplore['pod']['included'][cur_pod_idx] = False
                self._gexplore['psol'][cur_pod_idx] = -1
                self.graph.remove_edges(
                    self.graph.edge_ids(cur_pod_idx, cur_server_idx, etype='execution_ps'),
                    etype='execution_ps')
                self.graph.remove_edges(
                    self.graph.edge_ids(cur_server_idx, cur_pod_idx, etype='execution_sp'),
                    etype='execution_sp')
        score_after_prune = self.curScore()
        self.update_other_nexplore(
            # immediate_rewards_available=np.zeros(self.n_nodes(next_PA_name), dtype=self.dtype),
            cur_PA_name=cur_PA_name, next_PA_name=next_PA_name, PA_idx=PA_idx,
            cur_score=score_after_prune
        )
        return score_after_prune - score_before_prune


    def saveToFile(self, filepath, use_pickle=False) -> None:
        # save self.backend_params and self.backend_data.
        import pickle
        with open(filepath, 'wb') as f:
            if use_pickle:
                pickle.dump((self.backend_params, self.backend_data), f)
            else:
                torch.save((self.backend_params, self.backend_data), f)


    def loadFromFile(self, filepath, use_pickle=False) -> None:
        # load backend_params, backend_data, and then generate graph.
        import pickle
        with open(filepath, 'rb') as f:
            if use_pickle:
                self.backend_params, self.backend_data = pickle.load(f)
            else:
                self.backend_params, self.backend_data = torch.load(f, map_location=self.device)
        self.refresh_backend_data(
            backend_params=self.backend_params, 
            backend_data=self.backend_data
        )
        self.reset(reset_backend=False)

