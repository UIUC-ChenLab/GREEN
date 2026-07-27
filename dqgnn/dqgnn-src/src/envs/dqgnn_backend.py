import dgl
import torch
import networkx as nx
import numpy as np
import math
import time
from copy import deepcopy

from .utils import TopologyType, extractCOSCOGlobalStats

import os, sys
COSCO_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'COSCO_exp', 'COSCO_ggcn')
sys.path.append(COSCO_PATH)
from simulator.Simulator import Simulator
from scheduler.Scheduler import Scheduler
from stats.Stats import Stats

COSCO_FRAMEWORK_PATH = os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'COSCO_exp', 'COSCO_cloudlab')
sys.path.append(COSCO_FRAMEWORK_PATH)
from framework.Framework import Framework

class MiniClusterBackend(object):
    def __init__(self, n_resources=1, 
            C_servers_dist = torch.distributions.uniform.Uniform(low=0.3, high=1), 
            C_pods_dist = torch.distributions.uniform.Uniform(low=0.1, high=0.5), 
        ):
        '''
        C: capacity.
        T: topology type.
        '''
        super().__init__()
        self.C_servers_dist = C_servers_dist
        self.C_pods_dist = C_pods_dist
        self.n_resources = n_resources


    def reset(self):
        # placeholder function
        return


    def get_num_resources(self):
        '''
        Number of different categories of computational resources.
        '''
        return self.n_resources

    
    def get_node_num_properties(self):
        '''
        Number of different immutable properties (within a short period of time) for each 
            kind of node in the graph representation of hybrid-cloud, including device 
            temperature, estimated energy availability, pod priority level, etc.
        '''
        return {"pod": 0, "server": 0}

    
    def getSolutionCosts(self, solution):
        '''
        solution: list of 2-tuples of ints in form of [(pod0, server0), (pod1, server1), ...]
        ---------------
        return:
            list of 2-tuples in the form of [(E_cost0, SLO_cost0), (E_cost1, SLO_cost1), ...]
            Note that the len(returned_list) equals to len(solution), and the corresponding 
            order of pod-server pairs are preserved.
        '''
        return [(0.0, 0.0)] * len(solution)


    def get(self, n_servers, n_pods, 
            T_servers=TopologyType.BINARY_TREE,
            T_pods=TopologyType.RANDOM,
            n_server_edges=None,
            n_pod_edges=None
        ):
        '''
        Legacy function from mini-experiment.
        '''
        C_servers = self.C_servers_dist.sample((n_servers, self.n_resources))
        C_pods = self.C_pods_dist.sample((n_pods, self.n_resources))
        G_servers = self._get_graph(topology=T_servers, n_nodes=n_servers, n_edges=n_server_edges)
        G_pods = self._get_graph(topology=T_pods, n_nodes=n_pods, n_edges=n_pod_edges)
        return G_servers.to_undirected(), G_pods.to_undirected(), C_servers, C_pods


    def get_PPG_from_G_pods(self, G_pods):
        G_pods_adjlist = np.array([(edge[0], edge[1]) for edge in list(nx.to_edgelist(G_pods))], dtype=int)
        if len(G_pods_adjlist) > 0:
            Gp_srcs = np.concatenate([G_pods_adjlist[:, 0], G_pods_adjlist[:, 1]])
            Gp_dsts = np.concatenate([G_pods_adjlist[:, 1], G_pods_adjlist[:, 0]])
        else:
            Gp_srcs, Gp_dsts= [], []
        ppg_node_dict = {'pod': len(G_pods)}
        ppg_edge_dict = {('pod', 'communication', 'pod'): (Gp_srcs, Gp_dsts)}
        return dgl.heterograph(ppg_edge_dict, num_nodes_dict=ppg_node_dict)


    def get_ASRG_from_G_servers(self, G_servers):
        G_servers_adjlist = np.array([(edge[0], edge[1]) for edge in list(nx.to_edgelist(G_servers))], dtype=int)
        if len(G_servers_adjlist) > 0:
            Gs_srcs = np.concatenate([G_servers_adjlist[:, 0], G_servers_adjlist[:,1]])
            Gs_dsts = np.concatenate([G_servers_adjlist[:, 1], G_servers_adjlist[:,0]])
        else:
            Gs_srcs, Gs_dsts = [], []
        asrg_node_dict = {'server': len(G_servers)}
        asrg_edge_dict = {('server', 'physical_connection_ss', 'server'): (Gs_srcs, Gs_dsts)}
        return dgl.heterograph(asrg_edge_dict, num_nodes_dict=asrg_node_dict)

    
    def sendStatus(self, n_servers, n_pods, 
            T_servers=TopologyType.BINARY_TREE,
            T_pods=TopologyType.RANDOM,
            n_server_edges=None,
            n_pod_edges=None
        ):
        '''
        Get current status of backend, returns a dict.
        '''
        C_servers = self.C_servers_dist.sample((n_servers, self.n_resources))
        C_pods = self.C_pods_dist.sample((n_pods, self.n_resources))
        G_servers = self._get_graph(topology=T_servers, n_nodes=n_servers, n_edges=n_server_edges)
        G_pods = self._get_graph(topology=T_pods, n_nodes=n_pods, n_edges=n_pod_edges)
        U_servers = np.zeros_like(C_servers)
        P_servers = None
        P_pods = None 
        # generate status data
        ppg = self.get_PPG_from_G_pods(G_pods)
        asrg = self.get_ASRG_from_G_servers(G_servers)
        status_data = {
            # necessary features:
            'n_pods': len(G_pods),
            'n_servers': len(G_servers),
            'PPG': ppg,
            'ASRG': asrg,
            'U_servers': U_servers,
            'C_servers': C_servers, # capacities of servers, shape = (n_servers, self._num_resources)
            'U_servers': U_servers, # starting utilizations of servers, shape = (n_servers, self._num_resources)
            'P_servers': P_servers, # property array of servers, shape = (n_servers, self._num_properties['server'])
            'C_pods': C_pods,       # capacities of pods, shape = (n_pods, self._num_resources)
            'P_pods': P_pods,       # property array of pods, shape = (n_pods, self._num_properties['pod'])
            'floyd_G_servers': np.array(nx.floyd_warshall_numpy(G_servers), dtype=int),
            'G_pods': G_pods,       # for fast neighborhood retrieveing and calculation on CPU side
            'nfeat_norms': {'C&U': np.ones_like(C_servers[0])},
            'efeat_norms': None,
            'gfeat_norms': None
        }
        return status_data


    def _get_graph(self, topology, n_nodes, n_edges=None):
        if topology == TopologyType.RANDOM:
            if n_edges == None:
                n_edges = int(0.3 * n_nodes)
            return nx.gnm_random_graph(n_nodes, n_edges, directed=False)

        elif topology == TopologyType.STAR:
            return nx.star_graph(n_nodes-1) # star graph does not count the center node

        elif topology == TopologyType.CIRCLE:
            return nx.cycle_graph(n_nodes)

        elif topology == TopologyType.BINARY_TREE:
            n_levels = int(math.ceil(math.log2(n_nodes)))
            g = nx.balanced_tree(2, n_levels)
            return g.subgraph(list(g.nodes)[:n_nodes])

        elif topology == TopologyType.MESH:
            mesh_size = int(math.ceil(math.sqrt(n_nodes)))
            g = nx.grid_graph(dim=(mesh_size, mesh_size))
            g = g.subgraph(list(g.nodes)[:n_nodes])
            return nx.convert_node_labels_to_integers(g)

        elif topology == TopologyType.COMPLETE:
            return nx.complete_graph(n_nodes)

        elif topology == TopologyType.GROWING_NETWORK:
            return nx.gn_graph(n_nodes).to_undirected()

        elif topology == TopologyType.RANDOM_TREE:
            return nx.random_tree(n_nodes)

        else:
            raise ValueError("Graph topology type: "+str(topology)+" not understood.")



class COSCOBackend(object):
    def __init__(self, n_resources=1, COSCOworkload=None, COSCOservers=None, 
                COSCOsimulator_params={"ContainerLimit":100, "IntervalTime":300, "TotalPower":1e5, "RouterBw":2e5}, 
                COSCOuse_stats=True, status_data=[], include_feats=[{}, {}, {}], node_norm_dict={}, output_norms=[1.0, 1.0], 
                enable_host_suspend=False, memory_efficient=True):
        '''
        n_resources is the number of compute resources on which we can check utilization
            and plan utilization before finalizing resource management solutions.
        -------------------------------
        status_data: [ppg_node_dict, ppg_edge_dict, asrg_node_dict, asrg_edge_dict, ndata, edata, gdata]
        Example of status_data:
            [
                {'pod': 1},
                {},
                {'server': 2, router:0, pwrspl:0},
                {('server', 'physical_connection_ss', 'server'): ([0], [1])},
                {   'pod': {'C': [[1.0, 0.5]]}, 
                    'server': {'U': [[0.0,0,0], [0.0,0.0]]}
                               'C': [[2.0,4.0], [5.0, 3.0]]},
                {},
                {('pod', 'prev_execution_ps', 'server'): ([], [])}
            ]
        inlcude_feats: [node_feats_dict, edge_feats_dict, global_feats_list]
            node_feats_dict and edge_feats_dict are of format: {n(e)type: [dkind0str, dtyp1str, ...]},
            global_feat_dict is of format: [dkind0str, dkind1str,...]
            Note that by default 'pod':['C'], 'server':['U', 'C'] are always included, does not need to be 
            assigned in include_feats.
        node_norm_dict: node feature normalization factors, to be multiplied with original input data.
            Example of node_norm_dict:
            {
                'pod':{'C': [1e-3, 1e-2]}, 
                'server':{'C': [1e-3, 1e-2], 'U': [1e-3, 1e-2]},
                'router': {'ntwBWTotal': [1e-4]},
                'pwrspl': {'pwrTotal': [1e-2]}
            }
        output_norms: [energy_factor_to_be_multiplied, SLO_factor_to_be_multiplied]
        '''
        super().__init__()
        self.memory_efficient = memory_efficient
        self.__set_valid_neg_types()
        # sanity check: check COSCOsimulator type and check if n_resources match with COSCO simulator
        if (COSCOworkload == None) != (COSCOservers == None):
            raise ValueError("Cannot provide only one of COSCOworkload and COSCOservers.")
        if (COSCOworkload==None and COSCOservers==None) and status_data == []:
            raise ValueError("COSCO simulator's workload and servers are not set, status data is also missing")
        assert len(include_feats) == 3, "include_feats should have exactly three dicts: nfeats_dict, efeats_dict, and gfeats_dict"
        self.enable_host_suspend = enable_host_suspend
        # take a copy for later reset
        if self.memory_efficient:
            self.__copied_inputs = {'n_resources':deepcopy(n_resources), 
                                    'COSCOworkload': deepcopy(COSCOworkload, memo={id(COSCOworkload.preloaded_traces): COSCOworkload.preloaded_traces}),
                                    'COSCOservers': deepcopy(COSCOservers), 'COSCOsimulator_params': deepcopy(COSCOsimulator_params),
                                    'COSCOuse_stats': deepcopy(COSCOuse_stats), 'status_data': deepcopy(status_data), 
                                    'include_feats': deepcopy(include_feats), 'node_norm_dict': deepcopy(node_norm_dict),
                                    'output_norms': deepcopy(output_norms)}
        else:
            self.__copied_inputs = {'n_resources':deepcopy(n_resources), 
                                    'COSCOworkload': deepcopy(COSCOworkload),
                                    'COSCOservers': deepcopy(COSCOservers), 'COSCOsimulator_params': deepcopy(COSCOsimulator_params),
                                    'COSCOuse_stats': deepcopy(COSCOuse_stats), 'status_data': deepcopy(status_data), 
                                    'include_feats': deepcopy(include_feats), 'node_norm_dict': deepcopy(node_norm_dict),
                                    'output_norms': deepcopy(output_norms)}
        self.reset()


    def backend_init(self, n_resources, COSCOworkload, COSCOservers, COSCOsimulator_params, COSCOuse_stats, 
                    status_data, include_feats, node_norm_dict, output_norms):
        self.n_resources = n_resources
        self.include_feats = deepcopy(include_feats)
        self.__node_norm_dict = self.get_node_norm_dict(node_norm_dict=node_norm_dict)
        assert len(output_norms) == 2
        self.__output_norms = output_norms
        if COSCOworkload != None and COSCOservers != None:
            self.simulator = Simulator(Scheduler=Scheduler(), hostinit=COSCOservers.generateHosts(), **COSCOsimulator_params, enableHostSuspend=self.enable_host_suspend)
            self.stats = Stats(self.simulator, COSCOworkload, COSCOservers, Scheduler())
            # generate initial workload 
            self.workload = COSCOworkload
            self.cosco_deployed, self.cosco_destroyed = self.add_new_pods_to_simulator(is_initial_interval=True)
            self.refreshFromSimulator()
        else:
            self.simulator = None
            self.refreshFromStatusData(status_data=status_data)


    def add_new_pods_to_simulator(self, is_initial_interval):
        newcontainerinfos = self.workload.generateNewContainers(self.simulator.interval)
        if is_initial_interval:
            deployed = self.simulator.addContainersInit(newcontainerinfos)
            destroyed = []
        else:
            deployed, destroyed = self.simulator.addContainers(newcontainerinfos)
        return deployed, destroyed


    def __set_valid_neg_types(self):
        self.__ppg_node_valid_types = ['pod']
        self.__asrg_node_valid_types = ['pwrspl', 'router', 'server']
        self.__ppg_edge_valid_types = [('pod', 'communication', 'pod')]
        self.__asrg_edge_valid_types = [
            ('router', 'physical_connection_rr', 'router'),
            ('server', 'physical_connection_ss', 'server'),
            ('router', 'physical_connection_rs', 'server'),
            ('server', 'physical_connection_sr', 'router'),
            ('pwrspl', 'power_delivery_pr', 'router'),
            ('pwrspl', 'power_delivery_ps', 'server'),
            ('router', 'power_delivery_rp', 'pwrspl'),
            ('server', 'power_delivery_sp', 'pwrspl')
        ]
        self.__valid_ntypes = self.__ppg_node_valid_types + self.__asrg_node_valid_types
        self.__valid_etypes = self.__ppg_edge_valid_types + self.__asrg_edge_valid_types
        # self.__valid_gtypes = [('pod', 'prev_execution_ps', 'server')]


    def get_node_norm_dict(self, node_norm_dict):
        ret_node_norm_dict = {}
        if node_norm_dict != {}:
            # self.include_feats[0] is dict of included node features
            for ntype in self.include_feats[0].keys():
                ret_node_norm_dict[ntype] = {}
                for feature in self.include_feats[0][ntype]:
                    ret_node_norm_dict[ntype][feature] = np.array(node_norm_dict[ntype][feature])
        return ret_node_norm_dict


    def reset(self):
        '''
        Reset the backend to the state immediately after initialization.
        '''
        self.recv_status_time = 0.0
        if self.memory_efficient:
            self.backend_init(n_resources=deepcopy(self.__copied_inputs['n_resources']), 
                COSCOworkload=deepcopy(self.__copied_inputs['COSCOworkload'], 
                            memo={id(self.__copied_inputs['COSCOworkload'].preloaded_traces): self.__copied_inputs['COSCOworkload'].preloaded_traces}),
                COSCOservers=deepcopy(self.__copied_inputs['COSCOservers']), COSCOsimulator_params=deepcopy(self.__copied_inputs['COSCOsimulator_params']), 
                COSCOuse_stats=deepcopy(self.__copied_inputs['COSCOuse_stats']), status_data=deepcopy(self.__copied_inputs['status_data']),
                include_feats=deepcopy(self.__copied_inputs['include_feats']), node_norm_dict=deepcopy(self.__copied_inputs['node_norm_dict']),
                output_norms=deepcopy(self.__copied_inputs['output_norms']))
        else:
            self.backend_init(n_resources=deepcopy(self.__copied_inputs['n_resources']), 
                COSCOworkload=deepcopy(self.__copied_inputs['COSCOworkload']),
                COSCOservers=deepcopy(self.__copied_inputs['COSCOservers']), COSCOsimulator_params=deepcopy(self.__copied_inputs['COSCOsimulator_params']), 
                COSCOuse_stats=deepcopy(self.__copied_inputs['COSCOuse_stats']), status_data=deepcopy(self.__copied_inputs['status_data']),
                include_feats=deepcopy(self.__copied_inputs['include_feats']), node_norm_dict=deepcopy(self.__copied_inputs['node_norm_dict']),
                output_norms=deepcopy(self.__copied_inputs['output_norms']))

    def refresh(self, ppg_ndict, ppg_edict, asrg_ndict, asrg_edict, ndata, edata, gdata):
        '''
        Refresh this backend class on new backend status data, needs to be called from other
            functions that generates new backend data to work properly.
        '''
        self.ppg, self.asrg = self.generate_ppg_and_asrg(ppg_node_dict=ppg_ndict, ppg_edge_dict=ppg_edict, 
                                                        asrg_node_dict=asrg_ndict, asrg_edge_dict=asrg_edict)
        self.ndata = self.process_ndata(ndata)
        self.edata = self.process_edata(edata)
        self.gdata = self.process_gdata(gdata)
        # check for features (node, edge, and global) to include
        inc_nfeats, inc_efeats, inc_gfeats = self.include_feats
        self.include_nfeats = self.process_nfeats_to_include(inc_nfeats)
        self.include_efeats = self.process_efeats_to_include(inc_efeats)
        self.include_gfeats = self.process_gfeats_to_include(inc_gfeats)


    def refreshFromSimulator(self):
        '''
        Refresh this backend class by retrieveing latest status data from COSCO simulator.
        '''
        assert self.simulator != None
        ppg_ndict, ppg_edict, asrg_ndict, asrg_edict, ndata, edata, gdata = self.recv_status_from_simulator()
        # refresh necessary metadata from COSCO simulator
        if not hasattr(self, 'COSCO_metadata'):
            self.COSCO_metadata = {}
        self.COSCO_metadata['podCreationID'] = gdata['podCreationID']
        # refresh graph representations
        self.refresh(ppg_ndict=ppg_ndict, ppg_edict=ppg_edict, asrg_ndict=asrg_ndict, asrg_edict=asrg_edict, 
                        ndata=ndata, edata=edata, gdata=gdata)

    
    def refreshFromStatusData(self, status_data):
        '''
        Refresh this backend class using the input status_data.
        '''
        ppg_ndict, ppg_edict, asrg_ndict, asrg_edict, ndata, edata, gdata = status_data
        self.refresh(ppg_ndict=ppg_ndict, ppg_edict=ppg_edict, asrg_ndict=asrg_ndict, asrg_edict=asrg_edict, 
                        ndata=ndata, edata=edata, gdata=gdata)


    def recv_status_from_simulator(self):
        '''
        Obtain the latest status data by iteratively querying objects in COSCO simulator.
        '''
        # record the time at the start of receiving simulator status
        self.recv_status_time = time.time()
        # generate settings for PPG
        container_creationIDs = set()     # container with neighbor not in containerlist (because list is overfull) won't get scheduled
        container_comm_edges = []
        for container in self.simulator.containerlist:
            if container != None and container.active == True:
                _creationID = container.creationID
                container_creationIDs.add(_creationID)
                for _neighbor_creationID in container.neighborCreationIDs:
                    container_comm_edges.append( (_creationID, _neighbor_creationID) )
        for start_cID, end_cID in container_comm_edges:
            if end_cID not in container_creationIDs and self.simulator.getContainerByCID(end_cID) == None:
                if start_cID in container_creationIDs:
                    container_creationIDs.remove(start_cID)
        container_creationID_list = [_container.creationID for _container in self.simulator.containerlist 
            if _container and _container.active and (_container.creationID in container_creationIDs)]
        pod_starts, pod_ends = [], []
        for start_cID, end_cID in container_comm_edges:
            if start_cID in container_creationIDs and end_cID in container_creationIDs:
                pod_starts.append(container_creationID_list.index(start_cID))
                pod_ends.append(container_creationID_list.index(end_cID))
        ppg_ndict = {'pod': len(container_creationID_list)}
        ppg_edict = {('pod', 'communication', 'pod'): (np.array(pod_starts), np.array(pod_ends))}
        # generate settings for ASRG
        n_servers = len(self.simulator.hostlist)
        asrg_ndict = {'server': n_servers, 'router':1, 'pwrspl': 1}
        asrg_edict = {
            ('router', 'physical_connection_rs', 'server'): (np.zeros(n_servers), np.arange(n_servers)),
            ('pwrspl', 'power_delivery_ps', 'server'): (np.zeros(n_servers), np.arange(n_servers)),
            ('pwrspl', 'power_delivery_pr', 'router'): (np.array([0]), np.array([0])),
        }
        # generate node, edge, and global embeddings
        ndata = {'pod': {}, 'server': {}, 'router': {}, 'pwrspl': {}}
        edata = {}
        gdata = {'prevPlacements': [], 'podCreationID': []}
        #- write pod ndata and prevPlacement gdata
        pod_ndata_features = ['C', 'createdAt', 'startedAt', 'totalExecTime', 'totalMigrTime', 'sla', 'timeToDDL']
        pod_ndata = {feat: [] for feat in pod_ndata_features}
        for container in self.simulator.containerlist:
            if container and container.active and (container.creationID in container_creationIDs):
                pod_ndata['C'].append([container.getBaseIPS(), *container.getRAM(), *container.getDisk()])
                pod_ndata['createdAt'].append(container.createAt)
                pod_ndata['startedAt'].append(container.startAt)
                pod_ndata['totalExecTime'].append(container.totalExecTime)
                pod_ndata['totalMigrTime'].append(container.totalMigrationTime)
                pod_ndata['sla'].append(container.sla-container.createAt)
                pod_ndata['timeToDDL'].append(container.sla-self.simulator.interval)
                gdata['prevPlacements'].append(container.getHostID())    # -1 if container not scheduled, else server idx
                gdata['podCreationID'].append(container.creationID)
        ndata['pod'] = {feat: np.array(pod_ndata[feat]) for feat in pod_ndata.keys()}
        #- write server ndata
        server_ndata_features = ['C', 'U', 'cpu%', 'ntwBWtotal', 'T', 'pwr', 'powerState']
        server_ndata = {feat: [] for feat in server_ndata_features}
        for host in self.simulator.hostlist:
            server_ndata['C'].append([host.ipsCap, 
                                    host.ramCap.size, host.ramCap.read, host.ramCap.write, 
                                    host.diskCap.size, host.diskCap.read, host.diskCap.write])
            available_RAM_size, available_RAM_read, available_RAM_write = host.getRAMAvailable()
            available_disk_size, available_disk_read, available_disk_write = host.getDiskAvailable()
            server_ndata['U'].append([host.ipsCap-host.getIPSAvailable(), host.ramCap.size-available_RAM_size, 
                                    host.ramCap.read-available_RAM_read, host.ramCap.write-available_RAM_write,
                                    host.diskCap.size-available_disk_size, host.diskCap.read-available_disk_read, 
                                    host.diskCap.write-available_disk_write])
            server_ndata['cpu%'].append([host.getCPU()])
            server_ndata['ntwBWtotal'].append([host.bwCap.uplink, host.bwCap.downlink])
            server_ndata['T'].append([host.getTemp()])
            server_ndata['pwr'].append([host.getPower()])
            cur_power_state = host.getPowerState()
            cur_power_state_val = 1.0 if cur_power_state in ["on", "waking_from_suspend"] else 0.0
            server_ndata['powerState'].append([cur_power_state_val])
        ndata['server'] = {feat: np.array(server_ndata[feat]) for feat in server_ndata.keys()}
        #- write router ndata
        # router_ndata_features = ['ntwBWTotal']
        # router_ndata = {feat: [] for feat in router_ndata_features}
        ndata['router'] = {'ntwBWTotal': np.array([self.simulator.totalbw])}
        #- write power supply ndata
        # pwrspl_ndata_features = ['pwrTotal']
        # pwrspl_ndata = {feat: [] for feat in pwrspl_ndata_features}
        ndata['pwrspl'] = {'pwrTotal': np.array([self.simulator.totalpower])}
        # write gdata
        prev_placement = np.array(gdata['prevPlacements'])
        placed_idxes = np.where(prev_placement > -1)[0]
        gdata['prevPlacements'] = np.vstack([np.arange(len(prev_placement))[placed_idxes], prev_placement[placed_idxes]])
        gdata['podCreationID'] = np.array(gdata['podCreationID'], dtype=int)
        return ppg_ndict, ppg_edict, asrg_ndict, asrg_edict, ndata, edata, gdata

    
    def getSolutionCosts(self, solution, return_migrations=False):
        '''
        Realize the solution in COSCO simulator, perform a simulation step, collect results, 
            and then generate new pods for the next time interval.
        ---------------
        solution: list of 2-tuples of ints in form of [(pod0, server0), (pod1, server1), ...]
        ---------------
        return:
            list of 2-tuples in the form of [(E_cost0, SLO_cost0), (E_cost1, SLO_cost1), ...]
            Note that the len(returned_list) equals to len(solution), and the corresponding 
            order of pod-server pairs are preserved.
        '''
        # translate pod index to creationID in COSCO simulator, filter decisions, perform a simulation step
        decision = [(self.COSCO_metadata['podCreationID'][c_idx], h_idx) for (c_idx, h_idx) in solution]
        filtered_decision = [(self.simulator.getContainerByCID(cid).id, hid) for (cid, hid) in decision
                            if self.simulator.getContainerByCID(cid).getHostID() != hid]
        # measure time from start of calling recv_status_from_simulator to now
        schedulingtime_used_by_dqgnn = time.time() - self.recv_status_time  # in the unit of 'second'
        decision_nonidle_servers = set([hid for (cid, hid) in decision])
        if self.enable_host_suspend:
            for hid in range(len(self.simulator.hostlist)):
                if hid in decision_nonidle_servers:
                    self.simulator.hostlist[hid].setPowerState("on")
                else:
                    self.simulator.hostlist[hid].setPowerState("suspended")
        self.recv_status_time = 0.0
        if self.simulator.interval <= 1:
            migrations = self.simulator.allocateInit(filtered_decision)
        else:
            migrations = self.simulator.simulationStep(filtered_decision)
        self.workload.updateDeployedContainers(self.simulator.getCreationIDs(migrations, self.cosco_deployed))
        #- optionally we can save stats here
        if self.stats != None:
            self.stats.saveStats(deployed=self.cosco_deployed, migrations=migrations, destroyed=self.cosco_destroyed, 
                              selectedcontainers=[], decision=filtered_decision, schedulingtime=schedulingtime_used_by_dqgnn)
        # one simulation step finished, collect results
        #- collect power consumptions from all servers
        server_powers = []
        server_apparentIPSs = []
        for host in self.simulator.hostlist:
            server_powers.append(host.getPower())
            server_apparentIPSs.append(host.getApparentIPS())
        #- collect SLO metrics from all containers
        pod_SLAs = []
        pod_hostIDs = []
        pod_startAts = []
        pod_apparentIPSs = []
        pod_exec_time_left = []
        for podCreationID, _ in decision:
            container = self.simulator.getContainerByCID(podCreationID)
            if container:
                pod_SLAs.append(container.sla)
                pod_hostIDs.append(container.getMostRecentHostID())
                pod_startAts.append(container.startAt)
                pod_apparentIPSs.append(container.getApparentIPS())    # if container != None and container.active==True
                pod_exec_time_left.append(
                    (container.ipsmodel.totalInstructions-container.ipsmodel.completedInstructions)/container.getApparentIPS() 
                    if container.getApparentIPS() else 0 )
            else:
                # pod cost is 0 if not scheduled
                pod_SLAs.append(0)
                pod_hostIDs.append(None)
                pod_startAts.append(0)
                pod_apparentIPSs.append(0)
                pod_exec_time_left.append(0)
        # calculate rewards form collected results and return
        energy_costs = []
        for i in range(len(decision)):
            if pod_hostIDs[i] == None:
                _cur_energy_cost = 0.0 
            elif server_apparentIPSs[pod_hostIDs[i]] == 0:
                assert pod_apparentIPSs[i] == 0, "when server_apparentIPSs[pod_hostIDs[i]] is 0, pod is not paused correctly with IPS:"+str(pod_apparentIPSs[i])
                _cur_energy_cost = 0.0
            else:
                _cur_energy_cost = pod_apparentIPSs[i]/server_apparentIPSs[pod_hostIDs[i]]*server_powers[pod_hostIDs[i]]*self.__output_norms[0]
            energy_costs.append(_cur_energy_cost)
        slo_costs = [
            max(pod_startAts[i]+pod_exec_time_left[i]/self.simulator.intervaltime - pod_SLAs[i], 0)*self.__output_norms[1] for i in range(len(decision))
        ]
        solution_costs = [z for z in zip(energy_costs, slo_costs)]
        # solution costs collection and calculations finished, then generate new pods for the next time interval
        next_deployed, next_destroyed = self.add_new_pods_to_simulator(is_initial_interval=False)
        self.cosco_deployed, self.cosco_destroyed = next_deployed, next_destroyed
        if not return_migrations:
            return solution_costs
        else:
            return solution_costs, migrations


    def _unsqueeze_to_1xK(self, input_tensor):
        '''
        unsqueeze input_tensor to shape of 1xK where K is the original length of input_tensor.
            Only modifies tensor with shape [K,] (vector) and [] (scalar).
        '''
        if len(input_tensor.shape) >= 2:
            return input_tensor
        elif len(input_tensor.shape) == 1:
            return input_tensor.unsqueeze(0)
        else:
            return input_tensor.reshape(1,1)


    def sendStatus(self, force_refresh=True):
        '''
        Send current status of backend to a graph env by returning a dict of "backend_data".
            Note that fixed_ndata, fixed_edata, and fixed_gdata's orders are the same as the 
            order in include_feats as a COSCOBackend init parameter.
        '''
        if force_refresh and self.simulator != None:
            self.refreshFromSimulator()
        # assign fixed ndata
        exclude_ndata_list = [('pod', 'C'), ('server', 'C'), ('server', 'U')]
        fixed_ndata = {}
        for ntype in self.include_nfeats.keys():
            if (ntype=='pod' and self.ppg.num_nodes('pod') > 0) or (ntype!='pod' and self.asrg.num_nodes(ntype) > 0):
                if self.__node_norm_dict != {}:
                    fixed_ndata[ntype] = torch.column_stack([
                        torch.as_tensor(self.ndata[ntype][dkind]*self.__node_norm_dict[ntype][dkind]) for dkind in self.include_nfeats[ntype] 
                        if (ntype, dkind) not in exclude_ndata_list])
                else:
                    fixed_ndata[ntype] = torch.column_stack([
                        torch.as_tensor(self.ndata[ntype][dkind]) for dkind in self.include_nfeats[ntype] 
                        if (ntype, dkind) not in exclude_ndata_list])
        # assign fixed edata
        fixed_edata = {}
        for etype in self.include_efeats.keys():
            fixed_edata[etype] = torch.column_stack([torch.as_tensor(self.edata[etype][dkind]) for dkind in self.include_efeats[etype]])
        # assign fixed gdata
        fixed_gdata = {gtype: torch.tensor(self.gdata[gtype]) for gtype in self.include_gfeats if gtype not in ['prevPlacement']}
        # assign nfeat_norms 
        if self.__node_norm_dict != {}:
            nfeat_norms = {'C&U': np.array(self.__node_norm_dict['pod']['C'])}
        else:
            nfeat_norms = {'C&U': np.ones_like(self.ndata['server']['C'][0])}
        # generate overall status data
        status_data = {
            # necessary features:
            'PPG': self.ppg,
            'ASRG': self.asrg,
            'C_servers': self.ndata['server']['C'], # capacities of servers, shape = (n_servers, self._num_resources)
            'U_servers': self.ndata['server']['U'], # starting utilizations of servers, shape = (n_servers, self._num_resources)
            'C_pods': self.ndata['pod']['C'],       # capacities of pods, shape = (n_pods, self._num_resources)
            'floyd_G_servers': self.calculate_server_floyd_mat(self.asrg),
            'G_pods': self.calculate_ppg_nx(self.ppg),       # for fast neighborhood retrieveing and calculation on CPU side
            'fixed_ndata': fixed_ndata,
            'fixed_edata': fixed_edata,
            'fixed_gdata': fixed_gdata,
            'nfeat_norms': nfeat_norms,
            'efeat_norms': None,
            'gfeat_norms': None,
        }
        if 'prevPlacements' in self.gdata.keys():
            status_data['prevPlacements'] = self.gdata['prevPlacements']
        return status_data


    def getCOSCOGlobalStats(self, metrics=[
                'numdestroyed', 'nummigrations', 'energytotalinterval', 'avgresponsetime', 'avgmigrationtime',
                'slaviolations', 'slaviolationspercentage', 'waittime', 'avgcontainerenergy', 'avgwaittime',
                'Total Energy (Kilowatt-hr)', 'Average Energy (Kilowatt-hr)', 'Interval Energy (Kilowatt-hr)', 'Average Interval Energy (Kilowatt-hr)',\
                'Number of completed tasks', 'Number of completed tasks per interval', 'Average Response Time (seconds)', 'Total Response Time (seconds)',\
                'Average Migration Time (seconds)', 'Total Migration Time (seconds)', 'Number of Task migrations', 'Average Wait Time (intervals)',\
                "Fairness (Jain's index)", 'Fairness', 'Cost per container (US Dollars)',\
                'Average CPU Utilization (%)', 'Average number of containers per Interval', 'Average RAM Utilization (%)', 'Scheduling Time (seconds)',\
                'Average Execution Time (seconds)', 'Temperature (C)',
            ]):
        assert self.stats != None, 'This COSCObackend does not have COSCO stats in initialization.'
        return extractCOSCOGlobalStats(self.stats, metrics=metrics, return_CI=False)


    def calculate_server_floyd_mat(self, asrg_dgl):
        # generate ASRG subgraph with only routers and servers
        asrg_rs = asrg_dgl.edge_type_subgraph([etype for etype in asrg_dgl.etypes if etype in [
                'physical_connection_ss', 'physical_connection_sr', 'physical_connection_rs', 'physical_connection_rr'
            ]])
        if asrg_rs.num_nodes('router') == 0:
            asrg_rs_homo = asrg_rs.node_type_subgraph(['server'])
            asrg_rs_nx = dgl.to_networkx(asrg_rs_homo).to_undirected()
            server_floyd_mat = nx.floyd_warshall_numpy(asrg_rs_nx)
        else:
            # convert the ASRG-server-router subgraph to homogeneous graph with type IDs stored
            asrg_rs_homo = dgl.to_homogeneous(asrg_rs, store_type=True)
            server_idxes_in_asrg_rs = np.where(asrg_rs_homo.ndata['_TYPE'] == asrg_rs.get_ntype_id('server'))[0]
            asrg_rs_nx = dgl.to_networkx(asrg_rs_homo).to_undirected()
            floyd_mat = nx.floyd_warshall_numpy(asrg_rs_nx)
            server_floyd_mat = floyd_mat[server_idxes_in_asrg_rs,:][:, server_idxes_in_asrg_rs]
        return np.array(server_floyd_mat, dtype=int)


    def calculate_ppg_nx(self, ppg_dgl):
        return nx.Graph(ppg_dgl.to_networkx().to_undirected())


    def generate_ppg_and_asrg(self, ppg_node_dict, ppg_edge_dict, asrg_node_dict, asrg_edge_dict, remove_self_loop=True):
        '''
        Given node dicts as {node_type_str: node_num} and edge dicta as {edge_type_str: (edge_src_arr, edge_dst_arr)},
            return (PPG, ASRG) that are both coverted to bidirected dgl.heterograph without ndata, edata, or gdata.
        '''
        # sanity check
        dicts_to_check = [
            ('ppg_node_dict', ppg_node_dict, self.__ppg_node_valid_types),
            ('ppg_edge_dict', ppg_edge_dict, self.__ppg_edge_valid_types),
            ('asrg_node_dict', asrg_node_dict, self.__asrg_node_valid_types),
            ('asrg_edge_dict', asrg_edge_dict, self.__asrg_edge_valid_types)
        ]
        for cur_type_str, cur_type_dict, cur_valid_types in dicts_to_check:
            for cur_type in cur_type_dict.keys():
                if cur_type not in cur_valid_types:
                    raise ValueError("In "+cur_type_str+", "+str(cur_type)+" is no a valid type in: "+str(cur_valid_types))
            # assign default values to non-assigned node types and edge types
            for cur_type in cur_valid_types:
                if cur_type not in cur_type_dict.keys():
                    if type(cur_valid_types[0]) == str:
                        # cur_type is node, add default value 0 to non-assigned keys 
                        cur_type_dict[cur_type] = 0
                    else:
                        # cur_type is edge, add default value ([], []) to non-assigned keyss
                        cur_type_dict[cur_type] = [], []
        # convert to to bidirected hetero-edges
        ppg_edge_dict[('pod', 'communication', 'pod')] = self._to_bidirected(
                                                        srcs=ppg_edge_dict[('pod', 'communication', 'pod')][0], 
                                                        dsts=ppg_edge_dict[('pod', 'communication', 'pod')][1])
        asrg_edge_dict[('server', 'physical_connection_ss', 'server')] = self._to_bidirected(
                                                        srcs=asrg_edge_dict[('server', 'physical_connection_ss', 'server')][0], 
                                                        dsts=asrg_edge_dict[('server', 'physical_connection_ss', 'server')][1])
        asrg_edge_dict[('router', 'physical_connection_rr', 'router')] = self._to_bidirected(
                                                        srcs=asrg_edge_dict[('router', 'physical_connection_rr', 'router')][0], 
                                                        dsts=asrg_edge_dict[('router', 'physical_connection_rr', 'router')][1])
        hetero_edge_pairs = [
            ( ('router', 'physical_connection_rs', 'server'), ('server', 'physical_connection_sr', 'router') ),
            ( ('pwrspl', 'power_delivery_pr', 'router'), ('router', 'power_delivery_rp', 'pwrspl') ),
            ( ('pwrspl', 'power_delivery_ps', 'server'), ('server', 'power_delivery_sp', 'pwrspl') )
        ]
        for cur_edge_type, cur_edge_rev_type in hetero_edge_pairs:
            asrg_edge_dict[cur_edge_type], asrg_edge_dict[cur_edge_rev_type] = self._to_bidirected_hetero(
                                    srcs0 = asrg_edge_dict[cur_edge_type][0], dsts1 = asrg_edge_dict[cur_edge_type][1], 
                                    srcs1 = asrg_edge_dict[cur_edge_rev_type][0], dsts0 = asrg_edge_dict[cur_edge_rev_type][1])
        # generate dgl graphs
        ppg = dgl.heterograph(ppg_edge_dict, num_nodes_dict=ppg_node_dict)
        asrg = dgl.heterograph(asrg_edge_dict, num_nodes_dict=asrg_node_dict)
        if remove_self_loop:
            ppg = dgl.remove_self_loop(ppg, etype=('pod', 'communication', 'pod'))
            asrg = dgl.remove_self_loop(asrg, etype=('server', 'physical_connection_ss', 'server'))
            asrg = dgl.remove_self_loop(asrg, etype=('router', 'physical_connection_rr', 'router'))
        return ppg, asrg


    def _to_bidirected(self, srcs, dsts):
        '''
        Given a 1d-enumerable of edge src nodes and a 1d-enumerable of edge dst nodes,
            return a 2-tuple of a 1d-enumerable of edge src nodes (1d numpy ndarray) and a 
            1d-enumerable of edge dst nodes (1d numpy ndarray) that represent a bidirected graph
            (no duplicate edges). If both src nodes and dst nodes are empty, the returned 2-tuple 
            will contain two empty arrays. It does not remove self-loops.
        '''
        assert len(srcs) == len(dsts)
        srcs, dsts = np.array(srcs, dtype=int).reshape(len(srcs),), np.array(dsts, dtype=int).reshape(len(dsts),)
        repeated_srcs, repeated_dsts = np.concatenate([srcs, dsts]), np.concatenate([dsts, srcs])
        repeated_stacked_adjs = np.vstack([repeated_srcs, repeated_dsts])
        unique_stacked_adjs = np.unique(repeated_stacked_adjs, axis=1)
        bidir_srcs, bidir_dsts = unique_stacked_adjs[0, :], unique_stacked_adjs[1, :]
        return bidir_srcs, bidir_dsts 


    def _to_bidirected_hetero(self, srcs0, dsts1, srcs1, dsts0):
        '''
        Given 2 1d-enumerable of edge src nodes and 2 1d-enumerable of edge dst nodes where
            srcs0 to dsts1 are edges from node type 0 to node type 1 and 
            srcs1 to dsts0 are edges from node type 1 to node type 0,
            generate 2 1d-enumerable of edge src nodes and 2 1d-enumerable of edge dst nodes
            as returned two 2-tuple (bidir_srcs0, bidir_dsts1), (bidir_srcs1, bidir_dsts0) such that
            bidir_srcs0 to bidir_dsts1 are edges from node type 0 to node type 1,
            bidir_srcs1 to bidir_dsts0 are edges from node type 1 to node type 0, and 
            both these two types of edges are bidirectional, without duplicate edges.
        '''
        assert len(srcs0) == len(dsts1) and len(srcs1) == len(dsts0)
        repeated_srcs0, repeated_dsts1 = np.concatenate([srcs0, dsts0]), np.concatenate([dsts1, srcs1])
        repeated_stacked_adjs = np.vstack([repeated_srcs0, repeated_dsts1])
        unique_stacked_adjs = np.unique(repeated_stacked_adjs, axis=1)
        bidir_srcs0, bidir_dsts1 = unique_stacked_adjs[0, :], unique_stacked_adjs[1,:]
        bidir_srcs1, bidir_dsts0 = bidir_dsts1, bidir_srcs0
        return (bidir_srcs0, bidir_dsts1), (bidir_srcs1, bidir_dsts0)


    def process_ndata(self, ndata):
        '''
        Return a reshaped and copied dict of ndata in the form of {ntype: {dkind: data_arr} },
            with ntype verified.
        '''
        ret_ndata = {}
        for ntype in ndata.keys():
            ret_ndata[ntype] = {}
            for dkind in ndata[ntype].keys():
                ret_ndata[ntype][dkind] = self._unsqueeze_if_needed_and_copy(ndata[ntype][dkind])
        return ret_ndata

    def process_edata(self, edata):
        '''
        Return a reshaped and copied dict of edata in the form of {etype: {dkind: data_arr} },
            with etype verified.
        '''
        ret_edata = {}
        for etype in edata.keys():
            assert etype in self.__valid_etypes, str(etype)+" is not a valid etype in: "+str(self.__valid_etypes)
            ret_edata[etype] = {}
            for dkind in edata[etype].keys():
                ret_edata[etype][dkind] = self._unsqueeze_if_needed_and_copy(edata[etype][dkind])
        return ret_edata

    def process_gdata(self, gdata):
        '''
        Return a reshaped and copied dict of gdata in the form of {gtype: data_arr}
        '''
        ret_gdata = {}
        for gtype in gdata.keys():
            ret_gdata[gtype] = self._unsqueeze_if_needed_and_copy(gdata[gtype])
        return ret_gdata

    def process_nfeats_to_include(self, include_nfeats):
        '''
        Return a copied dict in the form of {ntype: [dkind0str, dkind1str,...]}, with ntype verified
            and each dkind str checked with existence in self.ndata[ntype].
        '''
        ret_nfeats = deepcopy(include_nfeats)
        for ntype in ret_nfeats.keys():
            for dkind in ret_nfeats[ntype]:
                if dkind not in self.ndata[ntype].keys():
                    raise ValueError(str(dkind)+" is set as included feature for node type "+str(ntype)+", but data is not given.")
        return ret_nfeats

    def process_efeats_to_include(self, include_efeats):
        '''
        Return a copied dict in the form of {etype: [dkind0str, dkind1str,...]}, with etype verified
            and each dkind str checked with existence in self.edata[etype].
        '''
        ret_efeats = deepcopy(include_efeats)
        for etype in ret_efeats.keys():
            for dkind in ret_efeats[etype]:
                if dkind not in self.edata[etype].keys():
                    raise ValueError(str(dkind)+" is set as included feature for edge type "+str(etype)+", but data is not given.")
        return ret_efeats

    def process_gfeats_to_include(self, include_gfeats):
        '''
        Return a copied list in the form of [dkind0str, dkind1str,...], with each dkind str checked with 
            existence in self.gdata.
        '''
        ret_gfeats = deepcopy(include_gfeats)
        for dkind in ret_gfeats:
            if dkind not in self.gdata.keys():
                raise ValueError(str(dkind)+" is set as included global feature, but data is not given.")
        return ret_gfeats


    def _unsqueeze_if_needed_and_copy(self, input_array):
        # force output to be of shape (#elements, 1) if input array is 1d
        # if input_array is not 1d array (None, or 2d, 3d, ...), then return itself
        # output is copied and reshaped (if needed)
        if len(input_array.shape) < 2:
            if type(input_array) == torch.Tensor:
                return deepcopy(input_array.unsqueeze(1))
            else:
                return deepcopy(np.array(input_array[:, np.newaxis]))
        else:
            return deepcopy(input_array)

        
    def get_num_resources(self):
        '''
        Number of different categories of computational resources.
        '''
        return self.n_resources

    
    def get_node_num_properties(self):
        '''
        Number of different immutable properties (immutable within a short period of time, like cpu 
            temperature) for each kind of node in the graph representation of hybrid-cloud, including 
            device temperature, estimated energy availability, pod priority level, etc.
        '''
        exclude_ndata_list = [('pod', 'C'), ('server', 'C'), ('server', 'U')]
        ret_num_properties = {ntype: 0 for ntype in self.__valid_ntypes}
        for ntype in self.__valid_ntypes:
            if ntype in self.ndata.keys():
                for dkind in self.ndata[ntype].keys():
                    if dkind in self.ndata[ntype].keys() and (ntype, dkind) not in exclude_ndata_list:
                        ret_num_properties[ntype] += self.ndata[ntype][dkind].shape[1]
        return ret_num_properties




class COSCOBackendTest(COSCOBackend):
    '''
    A class for COSCO and RL ENV correctness testing.
    '''
    def __init__(self, n_resources):
        # set an initial PPG and ASRG for test cases
        ppg_node_dict = {'pod': 7}
        ppg_edge_dict = {('pod', 'communication', 'pod'): ([1, 3, 4], [2, 4, 5])}
        asrg_node_dict = {'server': 6, 'router': 2, 'pwrspl': 2}
        asrg_edge_dict = {
            # physical connection links
            ('server', 'physical_connection_ss', 'server'): ([1], [2]),
            ('router', 'physical_connection_rr', 'router'): ([0], [1]),
            ('router', 'physical_connection_rs', 'server'): ([0, 0, 0, 1, 1, 1], [0, 1, 2, 3, 4, 5]),
            ('server', 'physical_connection_sr', 'router'): ([0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 1, 1]),
            # power delivery edges
            ('pwrspl', 'power_delivery_ps', 'server'): ([0, 0, 0, 1, 1, 1], [0, 1, 2, 3, 4, 5]),
            ('pwrspl', 'power_delivery_pr', 'router'): ([0, 1], [0, 1]),
            ('server', 'power_delivery_sp', 'pwrspl'): ([0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 1, 1]),
            ('router', 'power_delivery_rp', 'pwrspl'): ([0, 1], [0, 1]),
        }
        status_data = [ppg_node_dict, ppg_edge_dict, asrg_node_dict, asrg_edge_dict,
                        {
                            'pod':{'C': np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]).reshape(7,2)},
                            'server': {
                                'U': np.zeros((6,2)),
                                'C': np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5,2.0,2.1,2.2,2.3,2.4,2.5]).reshape(6,2),
                            }
                        }, {}, {}]
        super().__init__(n_resources=n_resources, status_data=status_data, 
            include_feats={'pod': ['C'], 'server':['U', 'C'], 'router': [], 'pwrspl': []})



class COSCOFrameworkBackend(object):
    def __init__(self, n_resources=1, COSCOworkload=None, COSCOservers=None, database=None, env=None, logger=None,
                COSCOframework_params={"ContainerLimit":100, "IntervalTime":300, "TotalPower":1e5, "RouterBw":2e5}, 
                COSCOuse_stats=True, status_data=[], include_feats=[{}, {}, {}], node_norm_dict={}, output_norms=[1.0, 1.0], 
                enable_host_suspend=False, enable_migration=True):
        '''
        n_resources is the number of compute resources on which we can check utilization
            and plan utilization before finalizing resource management solutions.
        -------------------------------
        status_data: [ppg_node_dict, ppg_edge_dict, asrg_node_dict, asrg_edge_dict, ndata, edata, gdata]
        Example of status_data:
            [
                {'pod': 1},
                {},
                {'server': 2, router:0, pwrspl:0},
                {('server', 'physical_connection_ss', 'server'): ([0], [1])},
                {   'pod': {'C': [[1.0, 0.5]]}, 
                    'server': {'U': [[0.0,0,0], [0.0,0.0]]}
                               'C': [[2.0,4.0], [5.0, 3.0]]},
                {},
                {('pod', 'prev_execution_ps', 'server'): ([], [])}
            ]
        inlcude_feats: [node_feats_dict, edge_feats_dict, global_feats_list]
            node_feats_dict and edge_feats_dict are of format: {n(e)type: [dkind0str, dtyp1str, ...]},
            global_feat_dict is of format: [dkind0str, dkind1str,...]
            Note that by default 'pod':['C'], 'server':['U', 'C'] are always included, does not need to be 
            assigned in include_feats.
        node_norm_dict: node feature normalization factors, to be multiplied with original input data.
            Example of node_norm_dict:
            {
                'pod':{'C': [1e-3, 1e-2]}, 
                'server':{'C': [1e-3, 1e-2], 'U': [1e-3, 1e-2]},
                'router': {'ntwBWTotal': [1e-4]},
                'pwrspl': {'pwrTotal': [1e-2]}
            }
        output_norms: [energy_factor_to_be_multiplied, SLO_factor_to_be_multiplied]
        '''
        super().__init__()
        self.__set_valid_neg_types()
        # sanity check: check COSCOframework type and check if n_resources match with COSCO framework
        if (COSCOworkload == None) != (COSCOservers == None):
            raise ValueError("Cannot provide only one of COSCOworkload and COSCOservers.")
        if (COSCOworkload==None and COSCOservers==None) and status_data == []:
            raise ValueError("COSCO Framework's workload and servers are not set, status data is also missing")
        assert len(include_feats) == 3, "include_feats should have exactly three dicts: nfeats_dict, efeats_dict, and gfeats_dict"
        self.framework_database = database
        self.framework_env = env
        self.framework_logger = logger
        self.enable_host_suspend = enable_host_suspend
        self.enable_migration = enable_migration
        # take a copy for later reset
        # self.__copied_inputs = {'n_resources':deepcopy(n_resources), 
        #                             'COSCOworkload': deepcopy(COSCOworkload),
        #                             'COSCOservers': deepcopy(COSCOservers), 'COSCOframework_params': deepcopy(COSCOframework_params),
        #                             'COSCOuse_stats': deepcopy(COSCOuse_stats), 'status_data': deepcopy(status_data), 
        #                             'include_feats': deepcopy(include_feats), 'node_norm_dict': deepcopy(node_norm_dict),
        #                             'output_norms': deepcopy(output_norms)}
        self.backend_init(n_resources=n_resources, COSCOworkload=COSCOworkload, COSCOservers=COSCOservers, 
            COSCOframework_params=COSCOframework_params, COSCOuse_stats=COSCOuse_stats, status_data=status_data, 
            include_feats=include_feats, node_norm_dict=node_norm_dict, output_norms=output_norms)
        self.reset()


    def backend_init(self, n_resources, COSCOworkload, COSCOservers, COSCOframework_params, COSCOuse_stats, 
                    status_data, include_feats, node_norm_dict, output_norms):
        self.n_resources = n_resources
        self.include_feats = deepcopy(include_feats)
        self.__node_norm_dict = self.get_node_norm_dict(node_norm_dict=node_norm_dict)
        assert len(output_norms) == 2
        self.__output_norms = output_norms
        if COSCOworkload != None and COSCOservers != None:
            self.framework = Framework(Scheduler=Scheduler(), **COSCOframework_params, hostinit=COSCOservers.generateHosts(), 
                database=self.framework_database, env=self.framework_env, logger=self.framework_logger)
            # enableHostSuspend=self.enable_host_suspend)
            self.stats = Stats(self.framework, COSCOworkload, COSCOservers, Scheduler())
            # generate initial workload 
            self.workload = COSCOworkload
            self.cosco_deployed, self.cosco_destroyed = self.add_new_pods_to_framework(is_initial_interval=True)
            self.refreshFromFramework()
        else:
            # self.framework = None
            self.refreshFromStatusData(status_data=status_data)


    def add_new_pods_to_framework(self, is_initial_interval):
        newcontainerinfos = self.workload.generateNewContainers(self.framework.interval)
        if is_initial_interval:
            deployed = self.framework.addContainersInit(newcontainerinfos)
            destroyed = []
        else:
            deployed, destroyed = self.framework.addContainers(newcontainerinfos)
        return deployed, destroyed


    def __set_valid_neg_types(self):
        self.__ppg_node_valid_types = ['pod']
        self.__asrg_node_valid_types = ['pwrspl', 'router', 'server']
        self.__ppg_edge_valid_types = [('pod', 'communication', 'pod')]
        self.__asrg_edge_valid_types = [
            ('router', 'physical_connection_rr', 'router'),
            ('server', 'physical_connection_ss', 'server'),
            ('router', 'physical_connection_rs', 'server'),
            ('server', 'physical_connection_sr', 'router'),
            ('pwrspl', 'power_delivery_pr', 'router'),
            ('pwrspl', 'power_delivery_ps', 'server'),
            ('router', 'power_delivery_rp', 'pwrspl'),
            ('server', 'power_delivery_sp', 'pwrspl')
        ]
        self.__valid_ntypes = self.__ppg_node_valid_types + self.__asrg_node_valid_types
        self.__valid_etypes = self.__ppg_edge_valid_types + self.__asrg_edge_valid_types
        # self.__valid_gtypes = [('pod', 'prev_execution_ps', 'server')]


    def get_node_norm_dict(self, node_norm_dict):
        ret_node_norm_dict = {}
        if node_norm_dict != {}:
            # self.include_feats[0] is dict of included node features
            for ntype in self.include_feats[0].keys():
                ret_node_norm_dict[ntype] = {}
                for feature in self.include_feats[0][ntype]:
                    ret_node_norm_dict[ntype][feature] = np.array(node_norm_dict[ntype][feature])
        return ret_node_norm_dict


    def reset(self):
        '''
        Reset the backend to the state immediately after initialization.
        '''
        self.recv_status_time = 0.0
        # self.backend_init(n_resources=deepcopy(self.__copied_inputs['n_resources']), 
        #     COSCOworkload=deepcopy(self.__copied_inputs['COSCOworkload']),
        #     COSCOservers=deepcopy(self.__copied_inputs['COSCOservers']), COSCOframework_params=deepcopy(self.__copied_inputs['COSCOframework_params']), 
        #     COSCOuse_stats=deepcopy(self.__copied_inputs['COSCOuse_stats']), status_data=deepcopy(self.__copied_inputs['status_data']),
        #     include_feats=deepcopy(self.__copied_inputs['include_feats']), node_norm_dict=deepcopy(self.__copied_inputs['node_norm_dict']),
        #     output_norms=deepcopy(self.__copied_inputs['output_norms']))

    def refresh(self, ppg_ndict, ppg_edict, asrg_ndict, asrg_edict, ndata, edata, gdata):
        '''
        Refresh this backend class on new backend status data, needs to be called from other
            functions that generates new backend data to work properly.
        '''
        self.ppg, self.asrg = self.generate_ppg_and_asrg(ppg_node_dict=ppg_ndict, ppg_edge_dict=ppg_edict, 
                                                        asrg_node_dict=asrg_ndict, asrg_edge_dict=asrg_edict)
        self.ndata = self.process_ndata(ndata)
        self.edata = self.process_edata(edata)
        self.gdata = self.process_gdata(gdata)
        # check for features (node, edge, and global) to include
        inc_nfeats, inc_efeats, inc_gfeats = self.include_feats
        self.include_nfeats = self.process_nfeats_to_include(inc_nfeats)
        self.include_efeats = self.process_efeats_to_include(inc_efeats)
        self.include_gfeats = self.process_gfeats_to_include(inc_gfeats)


    def refreshFromFramework(self):
        '''
        Refresh this backend class by retrieveing latest status data from COSCO framework.
        '''
        assert self.framework != None
        ppg_ndict, ppg_edict, asrg_ndict, asrg_edict, ndata, edata, gdata = self.recv_status_from_framework()
        # refresh necessary metadata from COSCO framework
        if not hasattr(self, 'COSCO_metadata'):
            self.COSCO_metadata = {}
        self.COSCO_metadata['podCreationID'] = gdata['podCreationID']
        # refresh graph representations
        self.refresh(ppg_ndict=ppg_ndict, ppg_edict=ppg_edict, asrg_ndict=asrg_ndict, asrg_edict=asrg_edict, 
                        ndata=ndata, edata=edata, gdata=gdata)

    
    def refreshFromStatusData(self, status_data):
        '''
        Refresh this backend class using the input status_data.
        '''
        ppg_ndict, ppg_edict, asrg_ndict, asrg_edict, ndata, edata, gdata = status_data
        self.refresh(ppg_ndict=ppg_ndict, ppg_edict=ppg_edict, asrg_ndict=asrg_ndict, asrg_edict=asrg_edict, 
                        ndata=ndata, edata=edata, gdata=gdata)


    def recv_status_from_framework(self):
        '''
        Obtain the latest status data by iteratively querying objects in COSCO framework.
        '''
        if self.enable_migration:
            return self.recv_status_from_framework_incremental()
        else:
            return self.recv_status_from_framework_nonincremental()


    def recv_status_from_framework_nonincremental(self):
        # record the time at the start of receiving framework status
        self.recv_status_time = time.time()
        # generate settings for PPG
        container_creationIDs = set()     # container with neighbor not in containerlist (because list is overfull) won't get scheduled
        container_comm_edges = []
        for container in self.framework.containerlist:
            if container != None and container.active and container.hostid == None:
                _creationID = container.creationID
                container_creationIDs.add(_creationID)
                for _neighbor_creationID in container.connectedCIDs:
                    container_comm_edges.append( (_creationID, _neighbor_creationID) )
        # for start_cID, end_cID in container_comm_edges:
        #     if end_cID not in container_creationIDs and self.framework.getContainerByCID(end_cID) == None:
        #         if start_cID in container_creationIDs:
        #             container_creationIDs.remove(start_cID)
        container_creationID_list = [_container.creationID for _container in self.framework.containerlist 
            if _container and _container.active and (_container.creationID in container_creationIDs)]
        pod_starts, pod_ends = [], []
        for start_cID, end_cID in container_comm_edges:
            if start_cID in container_creationIDs and end_cID in container_creationIDs:
                pod_starts.append(container_creationID_list.index(start_cID))
                pod_ends.append(container_creationID_list.index(end_cID))
        ppg_ndict = {'pod': len(container_creationID_list)}
        ppg_edict = {('pod', 'communication', 'pod'): (np.array(pod_starts), np.array(pod_ends))}
        # generate settings for ASRG
        n_servers = len(self.framework.hostlist)
        asrg_ndict = {'server': n_servers, 'router':1, 'pwrspl': 1}
        asrg_edict = {
            ('router', 'physical_connection_rs', 'server'): (np.zeros(n_servers), np.arange(n_servers)),
            ('pwrspl', 'power_delivery_ps', 'server'): (np.zeros(n_servers), np.arange(n_servers)),
            ('pwrspl', 'power_delivery_pr', 'router'): (np.array([0]), np.array([0])),
        }
        # generate node, edge, and global embeddings
        ndata = {'pod': {}, 'server': {}, 'router': {}, 'pwrspl': {}}
        edata = {}
        gdata = {'prevPlacements': [], 'podCreationID': []}
        #- write pod ndata and prevPlacement gdata
        pod_ndata_features = ['C', 'createdAt', 'startedAt', 'totalExecTime', 'totalMigrTime', 'sla', 'timeToDDL']
        pod_ndata = {feat: [] for feat in pod_ndata_features}
        for container in self.framework.containerlist:
            if container and container.active and (container.creationID in container_creationIDs):
                _pod_c_src_data = [container.application['required_resources']['ncpus']*1024, *container.getRAM(), *container.getDisk()]
                _pod_c_src_data[1] = container.application['required_resources']['DRAM(GB)'] * 1024
                _pod_c_src_data[4] = container.application['required_resources']['storage(GB)'] * 1024
                pod_ndata['C'].append(_pod_c_src_data)
                pod_ndata['createdAt'].append(container.createAt)
                pod_ndata['startedAt'].append(container.startAt)
                pod_ndata['totalExecTime'].append(container.totalExecTime)
                pod_ndata['totalMigrTime'].append(container.totalMigrationTime)
                pod_ndata['sla'].append(container.sla-container.createAt)
                pod_ndata['timeToDDL'].append(container.sla-self.framework.interval)
                gdata['prevPlacements'].append(container.getHostID())    # None if container not scheduled, else server idx
                gdata['podCreationID'].append(container.creationID)
        ndata['pod'] = {feat: np.array(pod_ndata[feat]) for feat in pod_ndata.keys()}
        #- write server ndata
        server_ndata_features = ['C', 'U', 'cpu%', 'ntwBWtotal', 'T', 'pwr', 'powerState']
        server_ndata = {feat: [] for feat in server_ndata_features}
        for host in self.framework.hostlist:
            available_RAM_size, available_RAM_read, available_RAM_write = host.getRAMAvailable()
            available_disk_size, available_disk_read, available_disk_write = host.getDiskAvailable()
            used_CPU_n, used_RAM_GB, used_disk_GB = host.getResourcesUsed()
            server_ndata['C'].append([host.metadata['ncpus']*1024 - used_CPU_n*1024, 
                                    host.ramCap.size - used_RAM_GB*1024, 
                                    available_RAM_read, 
                                    available_RAM_write, 
                                    host.diskCap.size - used_disk_GB*1024, 
                                    available_disk_read, 
                                    available_disk_write])
            server_ndata['U'].append([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            server_ndata['cpu%'].append([host.getCPU()])
            server_ndata['ntwBWtotal'].append([host.bwCap.uplink, host.bwCap.downlink])
            server_ndata['T'].append([host.getTemp()])
            server_ndata['pwr'].append([host.getPower()])
            cur_power_state = host.getPowerState()
            cur_power_state_val = 1.0 if cur_power_state in ["on", "waking_from_suspend"] else 0.0
            server_ndata['powerState'].append([cur_power_state_val])
        #debug
        # print("container creationIDs:", container_creationID_list)
        # print("container IDs:", [self.framework.getContainerByCID(i).id for i in container_creationID_list])
        # print("all framework container IDs:", [(self.framework.containerlist[i].id if self.framework.containerlist[i] else None) for i in range(len(self.framework.containerlist))])
        # print("pod_ndata:", pod_ndata)
        # print("server_ndata C:", np.array(server_ndata['C'], dtype=int))
        # print("server_ndata U:", np.array(server_ndata['U']))
        #debug
        ndata['server'] = {feat: np.array(server_ndata[feat]).clip(min=0.0) for feat in server_ndata.keys()}
        #- write router ndata
        # router_ndata_features = ['ntwBWTotal']
        # router_ndata = {feat: [] for feat in router_ndata_features}
        ndata['router'] = {'ntwBWTotal': np.array([self.framework.totalbw])}
        #- write power supply ndata
        # pwrspl_ndata_features = ['pwrTotal']
        # pwrspl_ndata = {feat: [] for feat in pwrspl_ndata_features}
        ndata['pwrspl'] = {'pwrTotal': np.array([self.framework.totalpower])}
        # write gdata
        prev_placement = np.array([(i if i != None else -1) for i in gdata['prevPlacements']])
        placed_idxes = np.where(prev_placement > -1)[0]
        gdata['prevPlacements'] = np.vstack([np.arange(len(prev_placement))[placed_idxes], prev_placement[placed_idxes]])
        gdata['podCreationID'] = np.array(gdata['podCreationID'], dtype=int)
        return ppg_ndict, ppg_edict, asrg_ndict, asrg_edict, ndata, edata, gdata


    def recv_status_from_framework_incremental(self):
        # record the time at the start of receiving framework status
        self.recv_status_time = time.time()
        # generate settings for PPG
        container_creationIDs = set()     # container with neighbor not in containerlist (because list is overfull) won't get scheduled
        container_comm_edges = []
        for container in self.framework.containerlist:
            if container != None and container.active == True:
                _creationID = container.creationID
                container_creationIDs.add(_creationID)
                for _neighbor_creationID in container.connectedCIDs:
                    container_comm_edges.append( (_creationID, _neighbor_creationID) )
        # for start_cID, end_cID in container_comm_edges:
        #     if end_cID not in container_creationIDs and self.framework.getContainerByCID(end_cID) == None:
        #         if start_cID in container_creationIDs:
        #             container_creationIDs.remove(start_cID)
        container_creationID_list = [_container.creationID for _container in self.framework.containerlist 
            if _container and _container.active and (_container.creationID in container_creationIDs)]
        pod_starts, pod_ends = [], []
        for start_cID, end_cID in container_comm_edges:
            if start_cID in container_creationIDs and end_cID in container_creationIDs:
                pod_starts.append(container_creationID_list.index(start_cID))
                pod_ends.append(container_creationID_list.index(end_cID))
        ppg_ndict = {'pod': len(container_creationID_list)}
        ppg_edict = {('pod', 'communication', 'pod'): (np.array(pod_starts), np.array(pod_ends))}
        # generate settings for ASRG
        n_servers = len(self.framework.hostlist)
        asrg_ndict = {'server': n_servers, 'router':1, 'pwrspl': 1}
        asrg_edict = {
            ('router', 'physical_connection_rs', 'server'): (np.zeros(n_servers), np.arange(n_servers)),
            ('pwrspl', 'power_delivery_ps', 'server'): (np.zeros(n_servers), np.arange(n_servers)),
            ('pwrspl', 'power_delivery_pr', 'router'): (np.array([0]), np.array([0])),
        }
        # generate node, edge, and global embeddings
        ndata = {'pod': {}, 'server': {}, 'router': {}, 'pwrspl': {}}
        edata = {}
        gdata = {'prevPlacements': [], 'podCreationID': []}
        #- write pod ndata and prevPlacement gdata
        pod_ndata_features = ['C', 'createdAt', 'startedAt', 'totalExecTime', 'totalMigrTime', 'sla', 'timeToDDL']
        pod_ndata = {feat: [] for feat in pod_ndata_features}
        for container in self.framework.containerlist:
            if container and container.active and (container.creationID in container_creationIDs):
                _pod_c_src_data = [container.application['required_resources']['ncpus']*1024, *container.getRAM(), *container.getDisk()]
                _pod_c_src_data[1] = container.application['required_resources']['DRAM(GB)'] * 1024
                _pod_c_src_data[4] = container.application['required_resources']['storage(GB)'] * 1024
                pod_ndata['C'].append(_pod_c_src_data)
                pod_ndata['createdAt'].append(container.createAt)
                pod_ndata['startedAt'].append(container.startAt)
                pod_ndata['totalExecTime'].append(container.totalExecTime)
                pod_ndata['totalMigrTime'].append(container.totalMigrationTime)
                pod_ndata['sla'].append(container.sla-container.createAt)
                pod_ndata['timeToDDL'].append(container.sla-self.framework.interval)
                gdata['prevPlacements'].append(container.getHostID())    # None if container not scheduled, else server idx
                gdata['podCreationID'].append(container.creationID)
        ndata['pod'] = {feat: np.array(pod_ndata[feat]) for feat in pod_ndata.keys()}
        #- write server ndata
        server_ndata_features = ['C', 'U', 'cpu%', 'ntwBWtotal', 'T', 'pwr', 'powerState']
        server_ndata = {feat: [] for feat in server_ndata_features}
        for host in self.framework.hostlist:
            server_ndata['C'].append([host.metadata['ncpus']*1024*2, 
                                    host.ramCap.size, host.ramCap.read, host.ramCap.write, 
                                    host.diskCap.size, host.diskCap.read, host.diskCap.write])
            available_RAM_size, available_RAM_read, available_RAM_write = host.getRAMAvailable()
            available_disk_size, available_disk_read, available_disk_write = host.getDiskAvailable()
            used_CPU_n, used_RAM_GB, used_disk_GB = host.getResourcesUsed()
            server_ndata['U'].append([used_CPU_n*1024*2, used_RAM_GB*1024, 
                                    host.ramCap.read-available_RAM_read, host.ramCap.write-available_RAM_write,
                                    used_disk_GB*1024, 
                                    host.diskCap.read-available_disk_read, host.diskCap.write-available_disk_write])
            server_ndata['cpu%'].append([host.getCPU()])
            server_ndata['ntwBWtotal'].append([host.bwCap.uplink, host.bwCap.downlink])
            server_ndata['T'].append([host.getTemp()])
            server_ndata['pwr'].append([host.getPower()])
            cur_power_state = host.getPowerState()
            cur_power_state_val = 1.0 if cur_power_state in ["on", "waking_from_suspend"] else 0.0
            server_ndata['powerState'].append([cur_power_state_val])
        #debug
        # print("container creationIDs:", container_creationID_list)
        # print("container IDs:", [self.framework.getContainerByCID(i).id for i in container_creationID_list])
        # print("pod_ndata:", pod_ndata)
        # print("server_ndata:", server_ndata)
        #debug
        ndata['server'] = {feat: np.array(server_ndata[feat]).clip(min=0.0) for feat in server_ndata.keys()}
        #- write router ndata
        # router_ndata_features = ['ntwBWTotal']
        # router_ndata = {feat: [] for feat in router_ndata_features}
        ndata['router'] = {'ntwBWTotal': np.array([self.framework.totalbw])}
        #- write power supply ndata
        # pwrspl_ndata_features = ['pwrTotal']
        # pwrspl_ndata = {feat: [] for feat in pwrspl_ndata_features}
        ndata['pwrspl'] = {'pwrTotal': np.array([self.framework.totalpower])}
        # write gdata
        prev_placement = np.array([(i if i != None else -1) for i in gdata['prevPlacements']])
        placed_idxes = np.where(prev_placement > -1)[0]
        gdata['prevPlacements'] = np.vstack([np.arange(len(prev_placement))[placed_idxes], prev_placement[placed_idxes]])
        gdata['podCreationID'] = np.array(gdata['podCreationID'], dtype=int)
        return ppg_ndict, ppg_edict, asrg_ndict, asrg_edict, ndata, edata, gdata

    
    def getSolutionCosts(self, solution, return_migrations=False):
        '''
        Realize the solution in COSCO framework, perform a simulation step, collect results, 
            and then generate new pods for the next time interval.
        ---------------
        solution: list of 2-tuples of ints in form of [(pod0, server0), (pod1, server1), ...]
        ---------------
        return:
            list of 2-tuples in the form of [(E_cost0, SLO_cost0), (E_cost1, SLO_cost1), ...]
            Note that the len(returned_list) equals to len(solution), and the corresponding 
            order of pod-server pairs are preserved.
        '''
        # translate pod index to creationID in COSCO framework, filter decisions, perform a simulation step
        decision = [(self.COSCO_metadata['podCreationID'][c_idx], h_idx) for (c_idx, h_idx) in solution]
        filtered_decision = [(self.framework.getContainerByCID(cid).id, hid) for (cid, hid) in decision
                            if self.framework.getContainerByCID(cid).getHostID() != hid]
        # measure time from start of calling recv_status_from_framework to now
        schedulingtime_used_by_dqgnn = time.time() - self.recv_status_time  # in the unit of 'second'
        decision_nonidle_servers = set([hid for (cid, hid) in decision])
        if self.enable_host_suspend:
            for hid in range(len(self.framework.hostlist)):
                if hid in decision_nonidle_servers:
                    self.framework.hostlist[hid].setPowerState("on")
                else:
                    self.framework.hostlist[hid].setPowerState("suspended")
        self.recv_status_time = 0.0
        if self.framework.interval <= 1:
            migrations = self.framework.allocateInit(filtered_decision)
        else:
            migrations = self.framework.simulationStep(filtered_decision)
        self.workload.updateDeployedContainers(self.framework.getCreationIDs(migrations, self.cosco_deployed))
        #- optionally we can save stats here
        if self.stats != None:
            self.stats.saveStats(deployed=self.cosco_deployed, migrations=migrations, destroyed=self.cosco_destroyed, 
                              selectedcontainers=[], decision=filtered_decision, schedulingtime=schedulingtime_used_by_dqgnn)
        # one simulation step finished, collect results
        #- collect power consumptions from all servers
        server_powers = []
        server_apparentIPSs = []
        for host in self.framework.hostlist:
            server_powers.append(host.getPower())
            server_apparentIPSs.append(host.getApparentIPS())
        #- collect SLO metrics from all containers
        pod_SLAs = []
        pod_hostIDs = []
        pod_startAts = []
        pod_apparentIPSs = []
        pod_exec_time_left = []
        for podCreationID, _ in decision:
            container = self.framework.getContainerByCID(podCreationID)
            if container:
                pod_SLAs.append(container.sla)
                pod_hostIDs.append(container.getMostRecentHostID())
                pod_startAts.append(container.startAt)
                pod_apparentIPSs.append(container.getApparentIPS())    # if container != None and container.active==True
                pod_exec_time_left.append(
                # (container.ipsmodel.totalInstructions-container.ipsmodel.completedInstructions)/container.getApparentIPS() 
                # if container.getApparentIPS() else 
                0 )
            else:
                pod_SLAs.append(0)
                pod_hostIDs.append(None)
                pod_startAts.append(0)
                pod_apparentIPSs.append(0)
                pod_exec_time_left.append(0)
        # calculate rewards form collected results and return
        energy_costs = []
        for i in range(len(decision)):
            if pod_hostIDs[i] == None:
                _cur_energy_cost = 0.0
            elif server_apparentIPSs[pod_hostIDs[i]] == 0:
                # assert pod_apparentIPSs[i] == 0, "when server_apparentIPSs[pod_hostIDs[i]] is 0, pod is not paused correctly with IPS:"+str(pod_apparentIPSs[i])
                _cur_energy_cost = 0.0
            else:
                _cur_energy_cost = pod_apparentIPSs[i]/server_apparentIPSs[pod_hostIDs[i]]*server_powers[pod_hostIDs[i]]*self.__output_norms[0]
            energy_costs.append(_cur_energy_cost)
        slo_costs = [
            max(pod_startAts[i]+pod_exec_time_left[i]/self.framework.intervaltime - pod_SLAs[i], 0)*self.__output_norms[1] for i in range(len(decision))
        ]
        solution_costs = [z for z in zip(energy_costs, slo_costs)]
        # solution costs collection and calculations finished, then generate new pods for the next time interval
        next_deployed, next_destroyed = self.add_new_pods_to_framework(is_initial_interval=False)
        self.cosco_deployed, self.cosco_destroyed = next_deployed, next_destroyed
        if not return_migrations:
            return solution_costs
        else:
            return solution_costs, migrations


    def _unsqueeze_to_1xK(self, input_tensor):
        '''
        unsqueeze input_tensor to shape of 1xK where K is the original length of input_tensor.
            Only modifies tensor with shape [K,] (vector) and [] (scalar).
        '''
        if len(input_tensor.shape) >= 2:
            return input_tensor
        elif len(input_tensor.shape) == 1:
            return input_tensor.unsqueeze(0)
        else:
            return input_tensor.reshape(1,1)


    def sendStatus(self, force_refresh=True):
        '''
        Send current status of backend to a graph env by returning a dict of "backend_data".
            Note that fixed_ndata, fixed_edata, and fixed_gdata's orders are the same as the 
            order in include_feats as a COSCOBackend init parameter.
        '''
        if force_refresh and self.framework != None:
            self.refreshFromFramework()
        # assign fixed ndata
        exclude_ndata_list = [('pod', 'C'), ('server', 'C'), ('server', 'U')]
        fixed_ndata = {}
        for ntype in self.include_nfeats.keys():
            if (ntype=='pod' and self.ppg.num_nodes('pod') > 0) or (ntype!='pod' and self.asrg.num_nodes(ntype) > 0):
                if self.__node_norm_dict != {}:
                    fixed_ndata[ntype] = torch.column_stack([
                        torch.as_tensor(self.ndata[ntype][dkind]*self.__node_norm_dict[ntype][dkind]) for dkind in self.include_nfeats[ntype] 
                        if (ntype, dkind) not in exclude_ndata_list])
                else:
                    fixed_ndata[ntype] = torch.column_stack([
                        torch.as_tensor(self.ndata[ntype][dkind]) for dkind in self.include_nfeats[ntype] 
                        if (ntype, dkind) not in exclude_ndata_list])
        # assign fixed edata
        fixed_edata = {}
        for etype in self.include_efeats.keys():
            fixed_edata[etype] = torch.column_stack([torch.as_tensor(self.edata[etype][dkind]) for dkind in self.include_efeats[etype]])
        # assign fixed gdata
        fixed_gdata = {gtype: torch.tensor(self.gdata[gtype]) for gtype in self.include_gfeats if gtype not in ['prevPlacement']}
        # assign nfeat_norms 
        if self.__node_norm_dict != {}:
            nfeat_norms = {'C&U': np.array(self.__node_norm_dict['pod']['C'])}
        else:
            nfeat_norms = {'C&U': np.ones_like(self.ndata['server']['C'][0])}
        # generate overall status data
        status_data = {
            # necessary features:
            'PPG': self.ppg,
            'ASRG': self.asrg,
            'C_servers': self.ndata['server']['C'], # capacities of servers, shape = (n_servers, self._num_resources)
            'U_servers': self.ndata['server']['U'], # starting utilizations of servers, shape = (n_servers, self._num_resources)
            'C_pods': self.ndata['pod']['C'],       # capacities of pods, shape = (n_pods, self._num_resources)
            'floyd_G_servers': self.calculate_server_floyd_mat(self.asrg),
            'G_pods': self.calculate_ppg_nx(self.ppg),       # for fast neighborhood retrieveing and calculation on CPU side
            'fixed_ndata': fixed_ndata,
            'fixed_edata': fixed_edata,
            'fixed_gdata': fixed_gdata,
            'nfeat_norms': nfeat_norms,
            'efeat_norms': None,
            'gfeat_norms': None,
        }
        if 'prevPlacements' in self.gdata.keys():
            status_data['prevPlacements'] = self.gdata['prevPlacements']
        return status_data


    def getCOSCOGlobalStats(self, metrics=[
                'numdestroyed', 'nummigrations', 'energytotalinterval', 'avgresponsetime', 'avgmigrationtime',
                'slaviolations', 'slaviolationspercentage', 'waittime', 'avgcontainerenergy', 'avgwaittime',
                'Total Energy (Kilowatt-hr)', 'Average Energy (Kilowatt-hr)', 'Interval Energy (Kilowatt-hr)', 'Average Interval Energy (Kilowatt-hr)',\
                'Number of completed tasks', 'Number of completed tasks per interval', 'Average Response Time (seconds)', 'Total Response Time (seconds)',\
                'Average Migration Time (seconds)', 'Total Migration Time (seconds)', 'Number of Task migrations', 'Average Wait Time (intervals)',\
                "Fairness (Jain's index)", 'Fairness', 'Cost per container (US Dollars)',\
                'Average CPU Utilization (%)', 'Average number of containers per Interval', 'Average RAM Utilization (%)', 'Scheduling Time (seconds)',\
                'Average Execution Time (seconds)', 'Temperature (C)',
            ]):
        assert self.stats != None, 'This COSCObackend does not have COSCO stats in initialization.'
        return extractCOSCOGlobalStats(self.stats, metrics=metrics, return_CI=False)


    def calculate_server_floyd_mat(self, asrg_dgl):
        # generate ASRG subgraph with only routers and servers
        asrg_rs = asrg_dgl.edge_type_subgraph([etype for etype in asrg_dgl.etypes if etype in [
                'physical_connection_ss', 'physical_connection_sr', 'physical_connection_rs', 'physical_connection_rr'
            ]])
        if asrg_rs.num_nodes('router') == 0:
            asrg_rs_homo = asrg_rs.node_type_subgraph(['server'])
            asrg_rs_nx = dgl.to_networkx(asrg_rs_homo).to_undirected()
            server_floyd_mat = nx.floyd_warshall_numpy(asrg_rs_nx)
        else:
            # convert the ASRG-server-router subgraph to homogeneous graph with type IDs stored
            asrg_rs_homo = dgl.to_homogeneous(asrg_rs, store_type=True)
            server_idxes_in_asrg_rs = np.where(asrg_rs_homo.ndata['_TYPE'] == asrg_rs.get_ntype_id('server'))[0]
            asrg_rs_nx = dgl.to_networkx(asrg_rs_homo).to_undirected()
            floyd_mat = nx.floyd_warshall_numpy(asrg_rs_nx)
            server_floyd_mat = floyd_mat[server_idxes_in_asrg_rs,:][:, server_idxes_in_asrg_rs]
        return np.array(server_floyd_mat, dtype=int)


    def calculate_ppg_nx(self, ppg_dgl):
        return nx.Graph(ppg_dgl.to_networkx().to_undirected())


    def generate_ppg_and_asrg(self, ppg_node_dict, ppg_edge_dict, asrg_node_dict, asrg_edge_dict, remove_self_loop=True):
        '''
        Given node dicts as {node_type_str: node_num} and edge dicta as {edge_type_str: (edge_src_arr, edge_dst_arr)},
            return (PPG, ASRG) that are both coverted to bidirected dgl.heterograph without ndata, edata, or gdata.
        '''
        # sanity check
        dicts_to_check = [
            ('ppg_node_dict', ppg_node_dict, self.__ppg_node_valid_types),
            ('ppg_edge_dict', ppg_edge_dict, self.__ppg_edge_valid_types),
            ('asrg_node_dict', asrg_node_dict, self.__asrg_node_valid_types),
            ('asrg_edge_dict', asrg_edge_dict, self.__asrg_edge_valid_types)
        ]
        for cur_type_str, cur_type_dict, cur_valid_types in dicts_to_check:
            for cur_type in cur_type_dict.keys():
                if cur_type not in cur_valid_types:
                    raise ValueError("In "+cur_type_str+", "+str(cur_type)+" is no a valid type in: "+str(cur_valid_types))
            # assign default values to non-assigned node types and edge types
            for cur_type in cur_valid_types:
                if cur_type not in cur_type_dict.keys():
                    if type(cur_valid_types[0]) == str:
                        # cur_type is node, add default value 0 to non-assigned keys 
                        cur_type_dict[cur_type] = 0
                    else:
                        # cur_type is edge, add default value ([], []) to non-assigned keyss
                        cur_type_dict[cur_type] = [], []
        # convert to to bidirected hetero-edges
        ppg_edge_dict[('pod', 'communication', 'pod')] = self._to_bidirected(
                                                        srcs=ppg_edge_dict[('pod', 'communication', 'pod')][0], 
                                                        dsts=ppg_edge_dict[('pod', 'communication', 'pod')][1])
        asrg_edge_dict[('server', 'physical_connection_ss', 'server')] = self._to_bidirected(
                                                        srcs=asrg_edge_dict[('server', 'physical_connection_ss', 'server')][0], 
                                                        dsts=asrg_edge_dict[('server', 'physical_connection_ss', 'server')][1])
        asrg_edge_dict[('router', 'physical_connection_rr', 'router')] = self._to_bidirected(
                                                        srcs=asrg_edge_dict[('router', 'physical_connection_rr', 'router')][0], 
                                                        dsts=asrg_edge_dict[('router', 'physical_connection_rr', 'router')][1])
        hetero_edge_pairs = [
            ( ('router', 'physical_connection_rs', 'server'), ('server', 'physical_connection_sr', 'router') ),
            ( ('pwrspl', 'power_delivery_pr', 'router'), ('router', 'power_delivery_rp', 'pwrspl') ),
            ( ('pwrspl', 'power_delivery_ps', 'server'), ('server', 'power_delivery_sp', 'pwrspl') )
        ]
        for cur_edge_type, cur_edge_rev_type in hetero_edge_pairs:
            asrg_edge_dict[cur_edge_type], asrg_edge_dict[cur_edge_rev_type] = self._to_bidirected_hetero(
                                    srcs0 = asrg_edge_dict[cur_edge_type][0], dsts1 = asrg_edge_dict[cur_edge_type][1], 
                                    srcs1 = asrg_edge_dict[cur_edge_rev_type][0], dsts0 = asrg_edge_dict[cur_edge_rev_type][1])
        # generate dgl graphs
        ppg = dgl.heterograph(ppg_edge_dict, num_nodes_dict=ppg_node_dict)
        asrg = dgl.heterograph(asrg_edge_dict, num_nodes_dict=asrg_node_dict)
        if remove_self_loop:
            ppg = dgl.remove_self_loop(ppg, etype=('pod', 'communication', 'pod'))
            asrg = dgl.remove_self_loop(asrg, etype=('server', 'physical_connection_ss', 'server'))
            asrg = dgl.remove_self_loop(asrg, etype=('router', 'physical_connection_rr', 'router'))
        return ppg, asrg


    def _to_bidirected(self, srcs, dsts):
        '''
        Given a 1d-enumerable of edge src nodes and a 1d-enumerable of edge dst nodes,
            return a 2-tuple of a 1d-enumerable of edge src nodes (1d numpy ndarray) and a 
            1d-enumerable of edge dst nodes (1d numpy ndarray) that represent a bidirected graph
            (no duplicate edges). If both src nodes and dst nodes are empty, the returned 2-tuple 
            will contain two empty arrays. It does not remove self-loops.
        '''
        assert len(srcs) == len(dsts)
        srcs, dsts = np.array(srcs, dtype=int).reshape(len(srcs),), np.array(dsts, dtype=int).reshape(len(dsts),)
        repeated_srcs, repeated_dsts = np.concatenate([srcs, dsts]), np.concatenate([dsts, srcs])
        repeated_stacked_adjs = np.vstack([repeated_srcs, repeated_dsts])
        unique_stacked_adjs = np.unique(repeated_stacked_adjs, axis=1)
        bidir_srcs, bidir_dsts = unique_stacked_adjs[0, :], unique_stacked_adjs[1, :]
        return bidir_srcs, bidir_dsts 


    def _to_bidirected_hetero(self, srcs0, dsts1, srcs1, dsts0):
        '''
        Given 2 1d-enumerable of edge src nodes and 2 1d-enumerable of edge dst nodes where
            srcs0 to dsts1 are edges from node type 0 to node type 1 and 
            srcs1 to dsts0 are edges from node type 1 to node type 0,
            generate 2 1d-enumerable of edge src nodes and 2 1d-enumerable of edge dst nodes
            as returned two 2-tuple (bidir_srcs0, bidir_dsts1), (bidir_srcs1, bidir_dsts0) such that
            bidir_srcs0 to bidir_dsts1 are edges from node type 0 to node type 1,
            bidir_srcs1 to bidir_dsts0 are edges from node type 1 to node type 0, and 
            both these two types of edges are bidirectional, without duplicate edges.
        '''
        assert len(srcs0) == len(dsts1) and len(srcs1) == len(dsts0)
        repeated_srcs0, repeated_dsts1 = np.concatenate([srcs0, dsts0]), np.concatenate([dsts1, srcs1])
        repeated_stacked_adjs = np.vstack([repeated_srcs0, repeated_dsts1])
        unique_stacked_adjs = np.unique(repeated_stacked_adjs, axis=1)
        bidir_srcs0, bidir_dsts1 = unique_stacked_adjs[0, :], unique_stacked_adjs[1,:]
        bidir_srcs1, bidir_dsts0 = bidir_dsts1, bidir_srcs0
        return (bidir_srcs0, bidir_dsts1), (bidir_srcs1, bidir_dsts0)


    def process_ndata(self, ndata):
        '''
        Return a reshaped and copied dict of ndata in the form of {ntype: {dkind: data_arr} },
            with ntype verified.
        '''
        ret_ndata = {}
        for ntype in ndata.keys():
            ret_ndata[ntype] = {}
            for dkind in ndata[ntype].keys():
                ret_ndata[ntype][dkind] = self._unsqueeze_if_needed_and_copy(ndata[ntype][dkind])
        return ret_ndata

    def process_edata(self, edata):
        '''
        Return a reshaped and copied dict of edata in the form of {etype: {dkind: data_arr} },
            with etype verified.
        '''
        ret_edata = {}
        for etype in edata.keys():
            assert etype in self.__valid_etypes, str(etype)+" is not a valid etype in: "+str(self.__valid_etypes)
            ret_edata[etype] = {}
            for dkind in edata[etype].keys():
                ret_edata[etype][dkind] = self._unsqueeze_if_needed_and_copy(edata[etype][dkind])
        return ret_edata

    def process_gdata(self, gdata):
        '''
        Return a reshaped and copied dict of gdata in the form of {gtype: data_arr}
        '''
        ret_gdata = {}
        for gtype in gdata.keys():
            ret_gdata[gtype] = self._unsqueeze_if_needed_and_copy(gdata[gtype])
        return ret_gdata

    def process_nfeats_to_include(self, include_nfeats):
        '''
        Return a copied dict in the form of {ntype: [dkind0str, dkind1str,...]}, with ntype verified
            and each dkind str checked with existence in self.ndata[ntype].
        '''
        ret_nfeats = deepcopy(include_nfeats)
        for ntype in ret_nfeats.keys():
            for dkind in ret_nfeats[ntype]:
                if dkind not in self.ndata[ntype].keys():
                    raise ValueError(str(dkind)+" is set as included feature for node type "+str(ntype)+", but data is not given.")
        return ret_nfeats

    def process_efeats_to_include(self, include_efeats):
        '''
        Return a copied dict in the form of {etype: [dkind0str, dkind1str,...]}, with etype verified
            and each dkind str checked with existence in self.edata[etype].
        '''
        ret_efeats = deepcopy(include_efeats)
        for etype in ret_efeats.keys():
            for dkind in ret_efeats[etype]:
                if dkind not in self.edata[etype].keys():
                    raise ValueError(str(dkind)+" is set as included feature for edge type "+str(etype)+", but data is not given.")
        return ret_efeats

    def process_gfeats_to_include(self, include_gfeats):
        '''
        Return a copied list in the form of [dkind0str, dkind1str,...], with each dkind str checked with 
            existence in self.gdata.
        '''
        ret_gfeats = deepcopy(include_gfeats)
        for dkind in ret_gfeats:
            if dkind not in self.gdata.keys():
                raise ValueError(str(dkind)+" is set as included global feature, but data is not given.")
        return ret_gfeats


    def _unsqueeze_if_needed_and_copy(self, input_array):
        # force output to be of shape (#elements, 1) if input array is 1d
        # if input_array is not 1d array (None, or 2d, 3d, ...), then return itself
        # output is copied and reshaped (if needed)
        if len(input_array.shape) < 2:
            if type(input_array) == torch.Tensor:
                return deepcopy(input_array.unsqueeze(1))
            else:
                return deepcopy(np.array(input_array[:, np.newaxis]))
        else:
            return deepcopy(input_array)

        
    def get_num_resources(self):
        '''
        Number of different categories of computational resources.
        '''
        return self.n_resources

    
    def get_node_num_properties(self):
        '''
        Number of different immutable properties (immutable within a short period of time, like cpu 
            temperature) for each kind of node in the graph representation of hybrid-cloud, including 
            device temperature, estimated energy availability, pod priority level, etc.
        '''
        exclude_ndata_list = [('pod', 'C'), ('server', 'C'), ('server', 'U')]
        ret_num_properties = {ntype: 0 for ntype in self.__valid_ntypes}
        for ntype in self.__valid_ntypes:
            if ntype in self.ndata.keys():
                for dkind in self.ndata[ntype].keys():
                    if dkind in self.ndata[ntype].keys() and (ntype, dkind) not in exclude_ndata_list:
                        ret_num_properties[ntype] += self.ndata[ntype][dkind].shape[1]
        return ret_num_properties