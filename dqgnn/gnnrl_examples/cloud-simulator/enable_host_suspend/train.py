import os
os.environ['OMP_NUM_THREADS'] = '1'
import dgl
import torch
import unittest
import time
import networkx as nx
import numpy as np
from copy import deepcopy
import sys

COSCO_PATH = "../../../../COSCO_exp/COSCO_ggcn"
sys.path.append(COSCO_PATH)
from simulator.environment.CloudlabFog import *
# from simulator.workload.PresavedBitbrainWorkload2 import PresavedBWGD2, get_preloaded_traces
from simulator.workload.PresavedBitbrainWorkloadTopo2 import PresavedBWGDTopo2, get_preloaded_traces
# from simulator.workload.StaticWorkload_StaticAssigned import SWSA
# from simulator.Simulator import *
# from scheduler.Scheduler import Scheduler
# from stats.Stats import Stats

sys.path.append('../../../dqgnn-src/src/')
from envs.utils import Observable
from envs.dqgnn_env import MiniClusterEnv, TopologyType, MiniClusterBackend, COSCOBackend
from networks.HGPN_GF_COSCO import HGPN_GF_COSCO
from agents.dqn import DQN

# load BitBrains dataset
BITBRAIN_DATASET_PATH = os.path.join(os.path.dirname(COSCO_PATH), "_datasets", 'simulator/workload/datasets/bitbrain/')
BWGD2_WORKLOADS_PATH = '../../../_datasets/BWGDT2_576_workloads/'
preloaded_workload_traces = get_preloaded_traces(BITBRAIN_DATASET_PATH)
workload_file_paths = ["BWGDT2_1_1.5_20_3_"+str(i).zfill(3)+".workload" for i in range(100)]

# training configs 
enable_host_suspend = False
AUTO_CONTINUE_TRAINING = True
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
num_servers = 10
cosco_simulator_params = {'TotalPower': 20*num_servers, 'RouterBw': 200*num_servers, 'ContainerLimit':num_servers, 'IntervalTime':300}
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

#--------------------------------------------------------------------
train_envs = []
for workload_file in workload_file_paths[:60]:
    workload = PresavedBWGDTopo2(numTotalIntervals=105, workloadFilePath=os.path.join(BWGD2_WORKLOADS_PATH, workload_file), 
                            dataset_path=BITBRAIN_DATASET_PATH, preloaded_traces=preloaded_workload_traces,
                            memory_efficient=True, MaxContainersPerJob=2)
    datacenter = CloudlabFog(num_servers)
    cosco_backend = COSCOBackend(n_resources=7, COSCOworkload=workload, COSCOservers=datacenter, 
                                COSCOsimulator_params=cosco_simulator_params, COSCOuse_stats=True, 
                                status_data=[], include_feats=include_feats, node_norm_dict=node_norm_dict,
                                output_norms=output_norms, enable_host_suspend=enable_host_suspend)
    env = MiniClusterEnv(cosco_backend, device=torch.device("cpu"), default_hetero_edges=True,
        cost_type=cost_type, cost_params=cost_params,
        allow_regret=False, max_steps_factor=1, observables=run_observables, include_distance_edges=True,
        next_execution_edges=True, return_exprs_together=True, output_dtype=torch.float32)
    train_envs.append(env)

#--------------------------------------------------------------------
test_envs = []
for workload_file in workload_file_paths[60:]:
    workload = PresavedBWGDTopo2(numTotalIntervals=105, workloadFilePath=os.path.join(BWGD2_WORKLOADS_PATH, workload_file), 
                            dataset_path=BITBRAIN_DATASET_PATH, preloaded_traces=preloaded_workload_traces,
                            memory_efficient=False, MaxContainersPerJob=2)
    datacenter = CloudlabFog(num_servers)
    cosco_backend = COSCOBackend(n_resources=7, COSCOworkload=workload, COSCOservers=datacenter, 
                                COSCOsimulator_params=cosco_simulator_params, COSCOuse_stats=True, 
                                status_data=[], include_feats=include_feats, node_norm_dict=node_norm_dict,
                                output_norms=output_norms, enable_host_suspend=enable_host_suspend)
    env = MiniClusterEnv(cosco_backend, device=torch.device("cpu"), default_hetero_edges=True,
        cost_type=cost_type, cost_params=cost_params,
        allow_regret=False, max_steps_factor=1, observables=run_observables, include_distance_edges=True,
        next_execution_edges=True, return_exprs_together=True, output_dtype=torch.float32)
    test_envs.append(env)

print(len(train_envs), "train_envs loaded")
print(len(test_envs), "test_envs loaded")


gnn = HGPN_GF_COSCO(in_pod_ndim=16, in_server_ndim=22, in_router_ndim=1, in_pwrspl_ndim=1,
            activation_name='relu', default_message_passing=True,
            mlp_pod_nlayers=2, mlp_server_nlayers=2,
            layer_types = ['GraphConvFin', 'nodeMLP', 'MaxPooling', 'GraphConv', 'nodeMLP', 'MaxPooling', 
                           'GraphConvFin', 'nodeMLP', 'MaxPooling', 'GraphConv', 'nodeMLP', 'MaxPooling'],
            pod_hidden_dims =    [96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96], 
            server_hidden_dims = [96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96, 96],
            router_hidden_dims = [16, 16, 0, 16, 16, 0, 16, 16, 0, 16, 16, 0],
            pwrspl_hidden_dims = [16, 16, 0, 16, 16, 0, 16, 16, 0, 16, 16, 0],                              
            pod_readout_dims = [48, 24, 12], server_readout_dims = [48, 24, 12], bias=True)

# gnn.load_state_dict(torch.load('./network1995004.pth'))

agent = DQN(envs=train_envs, test_envs=test_envs, network=gnn, minibatch_size=256, test_ratios=False, test_batchsize=40,
            allow_init_random_acts=False, #weight_decay=1e-5,
            peak_learning_rate=5e-5,
            n_steps=[1], update_frequency=4, peak_learning_rate_step=1, final_learning_rate_step=200000, 
            initial_exploration_rate=1, final_exploration_rate=0.1, final_exploration_step=200000,
            replay_start_size=2500, replay_buffer_size=5000, update_target_frequency=200,
            test_frequency=4000, parallel_eval=False, use_COSCO=True, COSCO_max_intervals=100,
            log_columns = ['timestep', 'loss', 'test_score'],
            test_metric_weights={'energytotalinterval': output_norms[0]*energy_frac, 'slaviolations': output_norms[1]*slo_frac}, 
            reward_config='server_only', loss='l1')

if AUTO_CONTINUE_TRAINING:
    checkpoint_filenames = [f for f in os.listdir('.') if os.path.splitext(f)[1]=='.cpth' and "network" in f and f!='network_best.cpth']
    checkpoint_timesteps = [int(f.strip("network").strip('.cpth')) for f in checkpoint_filenames]
    if len(checkpoint_timesteps) > 0:
        latest_checkpoint_filename = 'network'+str(max(checkpoint_timesteps))+".cpth"
        agent.loadAgent(latest_checkpoint_filename)
        print("Latest agent checkpoint loaded from file:", latest_checkpoint_filename)

agent.learn(6000000, verbose=True)