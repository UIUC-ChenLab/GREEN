import time
import os, sys
import dgl, torch
import numpy as np
import networkx as nx
from copy import deepcopy
# the Scheduler class from COSCO
COSCO_GGCN_PATH = os.path.join(os.path.dirname(__file__), "../../../../COSCO_exp/COSCO_ggcn/")
# COSCO_CLOUDLAB_PATH = os.path.join(os.path.dirname(__file__), "../../../../COSCO_exp/COSCO_cloudlab/")
sys.path.append(COSCO_GGCN_PATH)
from scheduler.Scheduler import Scheduler
# GNN-RL building blocks
from .envs.utils import Observable
from .envs.dqgnn_env import MiniClusterEnv, TopologyType, MiniClusterBackend, COSCOFrameworkBackend
from .networks.HGPN_GF_COSCO import HGPN_GF_COSCO
from .agents.dqn import DQN

# DQGNN configs 
enable_host_suspend = True
node_feats_dict = {
    'pod': ['C', 'createdAt', 'startedAt', 'totalExecTime', 'totalMigrTime', 'sla', 'timeToDDL'],
    'server': ['C', 'U', 'cpu%', 'ntwBWtotal', 'T', 'pwr', 'powerState'],
    'router': ['ntwBWTotal'],
    'pwrspl': ['pwrTotal']
}
norm_C = [1e-3, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4]
node_norm_dict = {
    'pod': {'C':norm_C, 'createdAt':[1], 'startedAt':[1e-2], 'totalExecTime':[1e-2], 
            'totalMigrTime':[1e-2], 'sla':[1e-2], 'timeToDDL':[1e-2]},
    'server': {'C':norm_C, 'U':norm_C, 'cpu%':[1e-2], 'ntwBWtotal':[1e-4], 'T':[1e-2], 'pwr':[1e-3], 'powerState':[1.0]},
    'router': {'ntwBWTotal':[1e-4]},
    'pwrspl': {'pwrTotal':[1e-3]}  # W to kW
}
output_norms = [1e-3, 1e-2]
energy_frac = 0.8
slo_frac = 1 - energy_frac
edge_feats_dict = {}
global_feats_list = ['prevPlacements']
include_feats = [node_feats_dict, edge_feats_dict, global_feats_list]
run_observables = {'pod': [Observable.INCLUDE_STATE, Observable.POD_SELECTION], 'server': [Observable.SERVER_ON]}
cost_type = 'mc_cost_avg'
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
        'det_frac': 0.0,
        'egy_frac': energy_frac,
        'slo_frac': slo_frac,
    },
}


class DQGNNScheduler(Scheduler):
    def __init__(self, workload, datacenter, database, env, logger, num_servers, interval_time, total_power, router_bw, container_limit, allow_migration=True, enable_training=False, gnn=None, load_agent_from_path=None, device=None, use_libxsmm=False):
        super().__init__()
        if not use_libxsmm:
            # set DGL to be compatible with old CPUs
            dgl.use_libxsmm(False)
        # set device
        self.device = device
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # set DQGNN env
        self.datacenter = datacenter
        cosco_simulator_params = {'TotalPower': total_power, 'RouterBw': router_bw, 'ContainerLimit':container_limit, 'IntervalTime': interval_time}
        cosco_backend = COSCOFrameworkBackend(n_resources=7, COSCOworkload=workload, COSCOservers=datacenter, 
                                    database=database, env=env, logger=logger,
                                    COSCOframework_params=cosco_simulator_params, COSCOuse_stats=True, 
                                    status_data=[], include_feats=include_feats, node_norm_dict=node_norm_dict,
                                    output_norms=output_norms, enable_host_suspend=enable_host_suspend, enable_migration=allow_migration)
        env = MiniClusterEnv(cosco_backend, device=self.device, default_hetero_edges=True,
            cost_type=cost_type, cost_params=cost_params,
            allow_regret=False, max_steps_factor=1, observables=run_observables, include_distance_edges=True,
            next_execution_edges=True, return_exprs_together=True, output_dtype=torch.float32)
        env_list = [env]
        # set gnn
        self.gnn = gnn
        if self.gnn == None:
            self.gnn = HGPN_GF_COSCO(in_pod_ndim=16, in_server_ndim=22, in_router_ndim=1, in_pwrspl_ndim=1,
                        activation_name='relu', default_message_passing=True,
                        mlp_pod_nlayers=2, mlp_server_nlayers=2,
                        layer_types = ['GraphConvFin', 'nodeMLP', 'MaxPooling', 'GraphConv', 'nodeMLP', 'MaxPooling', 
                                    'GraphConvFin', 'nodeMLP', 'MaxPooling', 'GraphConv', 'nodeMLP', 'MaxPooling'],
                        pod_hidden_dims =    [96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], 
                        server_hidden_dims = [96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96],
                        router_hidden_dims = [16, 16, 0, 16, 16, 0, 16, 16, 0, 16, 16, 0],
                        pwrspl_hidden_dims = [16, 16, 0, 16, 16, 0, 16, 16, 0, 16, 16, 0],                              
                        pod_readout_dims = [48, 24, 12], server_readout_dims = [48, 24, 12], bias=True)
        # set agent
        self.agent = DQN(envs=env_list, test_envs=env_list, network=self.gnn, minibatch_size=1, test_ratios=False, test_batchsize=1,
                        allow_init_random_acts=False, peak_learning_rate=5e-4, #weight_decay=1e-5,
                        # lookahead_length=1, lookahead_num_branches=2, lookahead_use_thresh=True, lookahead_step_prob=0.125,
                        n_steps=[1], update_frequency=4, peak_learning_rate_step=1, final_learning_rate_step=200000, 
                        initial_exploration_rate=1, final_exploration_rate=0.1, final_exploration_step=200000,
                        replay_start_size=100, replay_buffer_size=100, update_target_frequency=200,
                        test_frequency=400, parallel_eval=False, use_COSCO=True, COSCO_max_intervals=100,
                        log_columns = ['timestep', 'loss', 'test_score'],
                        test_metric_weights={'energytotalinterval': output_norms[0]*energy_frac, 'slaviolations': output_norms[1]*slo_frac}, 
                        reward_config='server_only', loss='l1')
        if load_agent_from_path != None:
            self.agent.loadAgent(load_agent_from_path)
        self.agent.network = self.agent.target_network
        # set other misc settings
        self.allow_migration = allow_migration
        self.enable_training = enable_training


    def decide(self, num_intervals):
        return self.agent.evaluate_agent_COSCO(num_intervals=num_intervals, COSCO_batchsize=40, eval_ratio=False, 
            use_test_envs=True, return_per_env=False, eval_unscs=False, verbose=False,saveCOSCOstats=False, 
            results_save_path=None)
    