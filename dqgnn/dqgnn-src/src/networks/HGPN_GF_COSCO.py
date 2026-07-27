import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.function as fn
import dgl.nn.pytorch as dglnn


class HGPN_GF_COSCO(nn.Module):
    '''
    HGPN: Heterogeneous Graph Pooling Network. HeteroGraphConv is used for message passing.
    GF: global feature encoding (no global node).
    default_message_passing: bool for default message passing between all pod and all server nodes.
    '''
    def __init__(self,
            in_pod_ndim: int,
            in_server_ndim: int,
            in_router_ndim: int,
            in_pwrspl_ndim: int,
            mlp_pod_nlayers: int=2,
            mlp_server_nlayers: int=2,
            mlp_router_nlayers: int=2, 
            mlp_pwrspl_nlayers: int=2,
            activation_name='relu',
            default_message_passing=True,
            bias=True,
            layer_types: list[str]=[],
            pod_hidden_dims : list[int]=[],
            server_hidden_dims : list[int]=[],
            router_hidden_dims : list[int]=[],
            pwrspl_hidden_dims : list[int]=[],
            pod_readout_dims : list[int]=[],
            server_readout_dims : list[int]=[],
            gc_norm='both',
        ):
        super().__init__()
        assert len(layer_types) == len(pod_hidden_dims) == len(server_hidden_dims)
        self.layers = []
        self.__layer_types = []
        cur_pod_ndim = in_pod_ndim
        cur_server_ndim = in_server_ndim
        cur_router_ndim = in_router_ndim
        cur_pwrspl_ndim = in_pwrspl_ndim
        for i in range(len(layer_types)):
            if layer_types[i] == 'GraphConv':
                self.layers.append(GraphConvNodeUpdateLayer(
                    pod_nfeats=in_pod_ndim, server_nfeats=in_server_ndim, router_nfeats=in_router_ndim, pwrspl_nfeats=in_pwrspl_ndim,
                    in_pod_ndim=cur_pod_ndim, in_server_ndim=cur_server_ndim, in_router_ndim=cur_router_ndim, in_pwrspl_ndim=cur_pwrspl_ndim,
                    out_pod_ndim=pod_hidden_dims[i], out_server_ndim=server_hidden_dims[i], out_router_ndim=router_hidden_dims[i], 
                    out_pwrspl_ndim=pwrspl_hidden_dims[i], cross_message_passing=False, default_message_passing=default_message_passing, 
                    activation_name=activation_name, gc_norm=gc_norm, include_input_update=False, bias=bias))
                self.__layer_types.append(layer_types[i])
            elif layer_types[i] == 'GraphConvFin':
                self.layers.append(GraphConvNodeUpdateLayer(
                    pod_nfeats=in_pod_ndim, server_nfeats=in_server_ndim, router_nfeats=in_router_ndim, pwrspl_nfeats=in_pwrspl_ndim,
                    in_pod_ndim=cur_pod_ndim, in_server_ndim=cur_server_ndim, in_router_ndim=cur_router_ndim, in_pwrspl_ndim=cur_pwrspl_ndim,
                    out_pod_ndim=pod_hidden_dims[i], out_server_ndim=server_hidden_dims[i], out_router_ndim=router_hidden_dims[i], 
                    out_pwrspl_ndim=pwrspl_hidden_dims[i], cross_message_passing=False, default_message_passing=default_message_passing, 
                    activation_name=activation_name, gc_norm=gc_norm, include_input_update=True, bias=bias))
                self.__layer_types.append(layer_types[i])
            elif layer_types[i] == 'GraphConvCross':
                self.layers.append(GraphConvNodeUpdateLayer(
                    pod_nfeats=in_pod_ndim, server_nfeats=in_server_ndim, router_nfeats=in_router_ndim, pwrspl_nfeats=in_pwrspl_ndim,
                    in_pod_ndim=cur_pod_ndim, in_server_ndim=cur_server_ndim, in_router_ndim=cur_router_ndim, in_pwrspl_ndim=cur_pwrspl_ndim,
                    out_pod_ndim=pod_hidden_dims[i], out_server_ndim=server_hidden_dims[i], out_router_ndim=router_hidden_dims[i], 
                    out_pwrspl_ndim=pwrspl_hidden_dims[i], cross_message_passing=True, default_message_passing=default_message_passing, 
                    activation_name=activation_name, gc_norm=gc_norm, include_input_update=False, bias=bias))
                self.__layer_types.append(layer_types[i])
            elif layer_types[i] == 'GraphConvCrossFin':
                self.layers.append(GraphConvNodeUpdateLayer(
                    pod_nfeats=in_pod_ndim, server_nfeats=in_server_ndim, router_nfeats=in_router_ndim, pwrspl_nfeats=in_pwrspl_ndim,
                    in_pod_ndim=cur_pod_ndim, in_server_ndim=cur_server_ndim, in_router_ndim=cur_router_ndim, in_pwrspl_ndim=cur_pwrspl_ndim,
                    out_pod_ndim=pod_hidden_dims[i], out_server_ndim=server_hidden_dims[i], out_router_ndim=router_hidden_dims[i], 
                    out_pwrspl_ndim=pwrspl_hidden_dims[i], cross_message_passing=True, default_message_passing=default_message_passing, 
                    activation_name=activation_name, gc_norm=gc_norm, include_input_update=True, bias=bias))
                self.__layer_types.append(layer_types[i])
            elif layer_types[i] == 'MaxPooling':
                self.layers.append(HeteroMaxPoolingLayer(in_pod_ndim=cur_pod_ndim, in_server_ndim=cur_server_ndim, 
                                out_pod_ndim=pod_hidden_dims[i], out_server_ndim=server_hidden_dims[i], 
                                activation_name=activation_name, bias=bias))
                self.__layer_types.append(layer_types[i])
            elif layer_types[i] == 'SPDProp':
                self.layers.append(SPDPropLayer(pod_nfeats=in_pod_ndim, server_nfeats=in_server_ndim, 
                                in_pod_ndim=cur_pod_ndim, in_server_ndim=cur_server_ndim, pod_hidden_ndim=4, server_hidden_ndim=4, 
                                out_pod_ndim=pod_hidden_dims[i], out_server_ndim=server_hidden_dims[i], 
                                activation_name=activation_name, gc_norm=gc_norm, bias=bias))
                self.__layer_types.append(layer_types[i])
            elif layer_types[i] == 'nodeMLP':
                self.layers.append(NodeMLPLayer(
                    in_pod_ndim=cur_pod_ndim, in_server_ndim=cur_server_ndim, in_router_ndim=cur_router_ndim, in_pwrspl_ndim=cur_pwrspl_ndim,
                    pod_hidden_dims=pod_hidden_dims[i], server_hidden_dims=server_hidden_dims[i], 
                    router_hidden_dims=router_hidden_dims[i], pwrspl_hidden_dims=pwrspl_hidden_dims[i],
                    pod_nlayers=mlp_pod_nlayers, server_nlayers=mlp_server_nlayers, router_nlayers=mlp_router_nlayers, 
                    pwrspl_nlayers=mlp_pwrspl_nlayers, activation_name=activation_name, bias=bias))
                self.__layer_types.append(layer_types[i])
            else:
                raise ValueError("layer_type: "+str(layer_types[i])+" not understood, should be one of "+
                    "['GraphConv', 'GraphConvFin', 'GraphConvCross', 'GraphConvCrossFin', 'MaxPooling', 'SPDProp', 'nodeMLP'].")
            cur_pod_ndim = pod_hidden_dims[i]
            cur_server_ndim = server_hidden_dims[i]
            if layer_types[i] not in ['MaxPooling', 'SPDProp']:
                cur_router_ndim = router_hidden_dims[i]
                cur_pwrspl_ndim = pwrspl_hidden_dims[i]
            else:
                assert router_hidden_dims[i] == 0, "router_hidden_dims for "+str(layer_types[i])+" layer should be 0, not "+str(router_hidden_dims[i])
                assert pwrspl_hidden_dims[i] == 0, "pwrspl_hidden_dims for "+str(layer_types[i])+" layer should be 0, not "+str(pwrspl_hidden_dims[i])
        self.layers = nn.ModuleList(self.layers)
        self.__layer_types = tuple(self.__layer_types)
        # readout layer
        self.readout_layer = ReadoutLayer(in_pod_ndim=cur_pod_ndim, in_server_ndim=cur_server_ndim, 
                                        pod_hidden_dims=pod_readout_dims, server_hidden_dims=server_readout_dims, 
                                        activation_name=activation_name)

    def forward(self, bg, PPG, ASRG):
        bg_no_spd = bg.edge_type_subgraph([etype for etype in bg.etypes if etype not in ['spd_ss', 'next_execution_ps', 'next_execution_sp']])
        bg_next = bg.edge_type_subgraph([etype for etype in bg.etypes if etype not in ['spd_ss', 'execution_ps', 'execution_sp']])
        # ASRG = dgl.batch([g['physical_connection_ss'] for g in dgl.unbatch(bg)])
        # PPG = dgl.batch([g['communication'] for g in dgl.unbatch(bg)])
        if 'SPDProp' in self.__layer_types:
            ASRG_SPD = bg['spd_ss']
            g_exec_ps = bg['execution_ps']
            # ASRG_SPD = dgl.batch([g['spd_ss'] for g in dgl.unbatch(bg)])
            # g_exec_ps = dgl.batch([g['execution_ps'] for g in dgl.unbatch(bg)])
        with bg.local_scope():
            out_dict = bg.ndata['n_in']
            for i in range(len(self.layers)):
                if self.__layer_types[i] == 'GraphConv':
                    out_dict = self.layers[i](bg_no_spd, out_dict, None)
                elif self.__layer_types[i] == 'GraphConvFin':
                    out_dict = self.layers[i](bg_no_spd, out_dict, bg.ndata['n_in'])
                elif self.__layer_types[i] == 'GraphConvCross':
                    out_dict = self.layers[i](bg_next, out_dict, None)
                elif self.__layer_types[i] == 'GraphConvCrossFin':
                    out_dict = self.layers[i](bg_next, out_dict, bg.ndata['n_in'])
                elif self.__layer_types[i] == 'SPDProp':
                    out_dict = self.layers[i](PPG, ASRG_SPD, g_exec_ps, out_dict, bg.ndata['n_in'])
                elif self.__layer_types[i] == 'nodeMLP':
                    out_dict = self.layers[i](out_dict)
                else:
                    out_dict = self.layers[i](PPG, ASRG, out_dict)
            return self.readout_layer(out_dict)


class GraphConvNodeUpdateLayer(nn.Module):
    def __init__(self, pod_nfeats, server_nfeats, router_nfeats, pwrspl_nfeats, in_pod_ndim, in_server_ndim, 
                in_router_ndim, in_pwrspl_ndim, out_pod_ndim, out_server_ndim, out_router_ndim, out_pwrspl_ndim,
                cross_message_passing, default_message_passing, activation_name, gc_norm, include_input_update=True, bias=False):
        super().__init__()
        # heteroGraphConv layer
        hgc_dict = {
            'communication': dglnn.GraphConv(in_feats=in_pod_ndim, out_feats=out_pod_ndim, norm=gc_norm, 
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'physical_connection_ss': dglnn.GraphConv(in_feats=in_server_ndim, out_feats=out_server_ndim, norm=gc_norm, 
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'physical_connection_rr': dglnn.GraphConv(in_feats=in_router_ndim, out_feats=out_router_ndim, norm=gc_norm,
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'physical_connection_sr': dglnn.GraphConv(in_feats=in_server_ndim, out_feats=out_router_ndim, norm=gc_norm,
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'physical_connection_rs': dglnn.GraphConv(in_feats=in_router_ndim, out_feats=out_server_ndim, norm=gc_norm,
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'power_delivery_pr': dglnn.GraphConv(in_feats=in_pwrspl_ndim, out_feats=out_router_ndim, norm=gc_norm,
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'power_delivery_ps': dglnn.GraphConv(in_feats=in_pwrspl_ndim, out_feats=out_server_ndim, norm=gc_norm,
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'power_delivery_rp': dglnn.GraphConv(in_feats=in_router_ndim, out_feats=out_pwrspl_ndim, norm=gc_norm,
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'power_delivery_sp': dglnn.GraphConv(in_feats=in_server_ndim, out_feats=out_pwrspl_ndim, norm=gc_norm,
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'execution_ps': dglnn.GraphConv(in_feats=in_pod_ndim, out_feats=out_server_ndim, norm=gc_norm, 
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'execution_sp': dglnn.GraphConv(in_feats=in_server_ndim, out_feats=out_pod_ndim, norm=gc_norm, 
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'prev_execution_ps': dglnn.GraphConv(in_feats=in_pod_ndim, out_feats=out_server_ndim, norm=gc_norm, 
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
            'prev_execution_sp': dglnn.GraphConv(in_feats=in_server_ndim, out_feats=out_pod_ndim, norm=gc_norm, 
                                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True),
        }
        if cross_message_passing:
            hgc_dict['next_execution_ps'] = dglnn.GraphConv(in_feats=in_pod_ndim, out_feats=out_server_ndim, norm=gc_norm, 
                                                weight=True, bias=bias, activation=None, allow_zero_in_degree=True)
            hgc_dict['next_execution_sp'] = dglnn.GraphConv(in_feats=in_server_ndim, out_feats=out_pod_ndim, norm=gc_norm, 
                                                weight=True, bias=bias, activation=None, allow_zero_in_degree=True)
        if default_message_passing:
            hgc_dict['comp_ps'] = dglnn.GraphConv(in_feats=in_pod_ndim, out_feats=out_server_ndim, norm=gc_norm, 
                                                weight=True, bias=bias, activation=None, allow_zero_in_degree=True)
            hgc_dict['comp_sp'] = dglnn.GraphConv(in_feats=in_server_ndim, out_feats=out_pod_ndim, norm=gc_norm, 
                                                weight=True, bias=bias, activation=None, allow_zero_in_degree=True)
        self.hgc_layer = dglnn.HeteroGraphConv(hgc_dict, aggregate='sum')
        # message and udpate layers for pod nodes
        self.include_input_update = include_input_update
        self.pod_msg_layer = nn.Linear(in_pod_ndim+out_pod_ndim, out_pod_ndim, bias=bias)
        self.server_msg_layer = nn.Linear(in_server_ndim+out_server_ndim, out_server_ndim, bias=bias)
        self.router_msg_layer = nn.Linear(in_router_ndim+out_router_ndim, out_router_ndim, bias=bias)
        self.pwrspl_msg_layer = nn.Linear(in_pwrspl_ndim+out_pwrspl_ndim, out_pwrspl_ndim, bias=bias)
        if self.include_input_update:
            self.pod_update_layer = nn.Linear(pod_nfeats+out_pod_ndim, out_pod_ndim, bias=bias)
            self.server_update_layer = nn.Linear(server_nfeats+out_server_ndim, out_server_ndim, bias=bias)
            self.router_update_layer = nn.Linear(router_nfeats+out_router_ndim, out_router_ndim, bias=bias)
            self.pwrspl_update_layer = nn.Linear(pwrspl_nfeats+out_pwrspl_ndim, out_pwrspl_ndim, bias=bias)
        # activation layer
        self.activation = get_activation_func(activation_name)

    def forward(self, bg, in_dict, feats_dict):
        hgc_out = self.hgc_layer(bg, in_dict)
        pod_out = self.pod_msg_layer(torch.hstack([in_dict['pod'], hgc_out['pod']]))
        server_out = self.server_msg_layer(torch.hstack([in_dict['server'], hgc_out['server']]))
        router_out = self.router_msg_layer(torch.hstack([in_dict['router'], hgc_out['router']]))
        pwrspl_out = self.pwrspl_msg_layer(torch.hstack([in_dict['pwrspl'], hgc_out['pwrspl']]))
        if self.include_input_update:
            pod_out = self.pod_update_layer(torch.hstack([pod_out, feats_dict['pod']]))
            server_out = self.server_update_layer(torch.hstack([server_out, feats_dict['server']]))
            router_out = self.router_update_layer(torch.hstack([router_out, feats_dict['router']]))
            pwrspl_out = self.pwrspl_update_layer(torch.hstack([pwrspl_out, feats_dict['pwrspl']]))
        if self.activation != None:
            pod_out = self.activation(pod_out)
            server_out = self.activation(server_out)
            router_out = self.activation(router_out)
            pwrspl_out = self.activation(pwrspl_out)
        return {'pod': pod_out, 'server': server_out, 'router': router_out, 'pwrspl': pwrspl_out}


class HeteroMaxPoolingLayer(nn.Module):
    '''
    Heterogeneous MaxPooling and Linear layer. Does not have activation layer after Linear layer. 
        Only processes 'pod' and 'server' nodes' embeddings, does not modify 'router' or 'pwrspl' nodes' embeddings.
    '''
    def __init__(self, in_pod_ndim, in_server_ndim, out_pod_ndim, out_server_ndim, activation_name, bias=False):
        super().__init__()
        self.pooling_layer = dgl.nn.MaxPooling()
        self.pod_update_layer = nn.Linear(2*in_pod_ndim + in_server_ndim, out_pod_ndim, bias=bias)
        self.server_update_layer = nn.Linear(in_pod_ndim + 2*in_server_ndim, out_server_ndim, bias=bias)
        self.activation = get_activation_func(activation_name)

    def forward(self, PPG, ASRG, in_dict):
        pod_pooling = self.pooling_layer(PPG, in_dict['pod'])
        server_pooling = self.pooling_layer(ASRG, in_dict['server'])
        poolings = torch.hstack([pod_pooling, server_pooling])
        pod_out = self.pod_update_layer(torch.hstack([in_dict['pod'], dgl.broadcast_nodes(PPG, poolings, ntype='pod')]))
        server_out = self.server_update_layer(torch.hstack([in_dict['server'], dgl.broadcast_nodes(ASRG, poolings, ntype='server')]))
        if self.activation != None:
            pod_out = self.activation(pod_out)
            server_out = self.activation(server_out)
        return {'pod': pod_out, 'server': server_out, 'router': in_dict['router'], 'pwrspl': in_dict['pwrspl']}


class SPDPropLayer(nn.Module):
    '''
    Shortest path distance message propagation layer. 
        Mainly changes server node features, pod features are changed only when in_pod_ndim != out_pod_ndim.
        Only processes 'pod' and 'server' nodes' embeddings, does not modify 'router' or 'pwrspl' nodes' embeddings.
    '''
    def __init__(self, pod_nfeats, server_nfeats, in_pod_ndim, in_server_ndim, pod_hidden_ndim, server_hidden_ndim,
                    out_pod_ndim, out_server_ndim, activation_name, gc_norm, bias=False):
        super().__init__()
        self.pod_conv = dglnn.GraphConv(
                            in_feats=pod_nfeats, out_feats=pod_hidden_ndim, norm=gc_norm, 
                            weight=True, bias=bias, activation=None, allow_zero_in_degree=True)
        self.pod_to_server_conv = dglnn.HeteroGraphConv(
            {'execution_ps': dglnn.GraphConv(
                                in_feats=pod_hidden_ndim, out_feats=server_hidden_ndim, norm=gc_norm,
                                weight=True, bias=bias, activation=None, allow_zero_in_degree=True)},
            aggregate='sum')
        self.pod_update_layer = nn.Linear(in_pod_ndim, out_pod_ndim, bias=bias) if in_pod_ndim != out_pod_ndim else None
        self.server_update_layer = nn.Linear(in_server_ndim+server_hidden_ndim, out_server_ndim, bias=bias)
        self.activation = get_activation_func(activation_name)

    def forward(self, PPG, ASRG_SPD, g_exec_ps, in_dict, feats_dict):
        # pod to pod message passing
        pod_feats, server_feats = feats_dict['pod'], feats_dict['server']
        pod_feats = self.pod_conv(PPG, pod_feats)
        # pod to server message passing
        all_feats = {'pod': pod_feats, 'server': server_feats}
        all_feats = self.pod_to_server_conv(g_exec_ps, all_feats)
        # server to serer message passing
        server_feats = all_feats['server']
        with ASRG_SPD.local_scope():
            ASRG_SPD.ndata['s_in'] = server_feats
            ASRG_SPD.apply_edges(fn.u_mul_e('s_in', 'SPD', 'u_mul_e'))
            ASRG_SPD.update_all(message_func=fn.copy_e('u_mul_e', 'u_mul_e_cp'), reduce_func=fn.sum('u_mul_e_cp', 's_out'))
            server_hidden = ASRG_SPD.ndata['s_out']
        # update node embeddings
        pod_in, server_in = in_dict['pod'], in_dict['server']
        pod_out = self.pod_update_layer(pod_in) if self.pod_update_layer != None else pod_in
        server_out = self.server_update_layer(torch.hstack([server_in, server_hidden]))
        return {'pod': self.activation(pod_out), 'server': self.activation(server_out), 
                'router': in_dict['router'], 'pwrspl': in_dict['pwrspl']}


class NodeMLPLayer(nn.Module):
    '''
    Node-wise MLP layer. each Linear layer's hidden dims = 'hidden_dims' = MLP layer output dim != input dims.
        Assigning a non-positive value for ntype_nlayers means this ntype's embeddings won't be modified by this layer.
    '''
    def __init__(self, in_pod_ndim, in_server_ndim, in_router_ndim, in_pwrspl_ndim,
                pod_hidden_dims, server_hidden_dims, router_hidden_dims, pwrspl_hidden_dims,
                pod_nlayers, server_nlayers, router_nlayers, pwrspl_nlayers, activation_name, bias=False):
        super().__init__()
        # pod
        if pod_nlayers > 0:
            pod_layers = [nn.Linear(in_pod_ndim, pod_hidden_dims, bias=bias), get_activation_func(activation_name)]
            for i in range(1, pod_nlayers):
                pod_layers.append(nn.Linear(pod_hidden_dims, pod_hidden_dims, bias=bias))
                pod_layers.append(get_activation_func(activation_name))
            self.pod_layers = nn.Sequential(*pod_layers)
        else:
            self.pod_layers = None
        # server
        if server_nlayers > 0:
            server_layers = [nn.Linear(in_server_ndim, server_hidden_dims, bias=bias), get_activation_func(activation_name)]
            for i in range(1, server_nlayers):
                server_layers.append(nn.Linear(server_hidden_dims, server_hidden_dims, bias=bias))
                server_layers.append(get_activation_func(activation_name))
            self.server_layers = nn.Sequential(*server_layers)
        else:
            self.server_layers = None
        # router
        if router_nlayers > 0:
            router_layers = [nn.Linear(in_router_ndim, router_hidden_dims, bias=bias), get_activation_func(activation_name)]
            for i in range(1, router_nlayers):
                router_layers.append(nn.Linear(router_hidden_dims, router_hidden_dims, bias=bias))
                router_layers.append(get_activation_func(activation_name))
            self.router_layers = nn.Sequential(*router_layers)
        else:
            self.router_layers = None
        # pwrspl
        if pwrspl_nlayers > 0:
            pwrspl_layers = [nn.Linear(in_pwrspl_ndim, pwrspl_hidden_dims, bias=bias), get_activation_func(activation_name)]
            for i in range(1, pwrspl_nlayers):
                pwrspl_layers.append(nn.Linear(pwrspl_hidden_dims, pwrspl_hidden_dims, bias=bias))
                pwrspl_layers.append(get_activation_func(activation_name))
            self.pwrspl_layers = nn.Sequential(*pwrspl_layers)
        else:
            self.pwrspl_layers = None
    
    def forward(self, in_dict):
        pod_in, server_in, router_in, pwrspl_in = in_dict['pod'], in_dict['server'], in_dict['router'], in_dict['pwrspl']
        pod_out = self.pod_layers(pod_in) if self.pod_layers != None else pod_in
        server_out = self.server_layers(server_in) if self.server_layers != None else server_in
        router_out = self.router_layers(router_in) if self.router_layers != None else router_in
        pwrspl_out = self.pwrspl_layers(pwrspl_in) if self.pwrspl_layers != None else pwrspl_in
        return {'pod': pod_out, 'server': server_out, 'router': router_out, 'pwrspl': pwrspl_out}


class ReadoutLayer(nn.Module):
    '''
    Readout layer for per-node output scalars, bias is always enabled. Only reads out 'pod' and 'server' nodes' embeddings.
    '''
    def __init__(self, in_pod_ndim, in_server_ndim, pod_hidden_dims, server_hidden_dims, activation_name):
        super().__init__()
        # linear layers for pod nodes
        cur_pod_ndim = in_pod_ndim
        self.pod_layers = []
        for i in range(len(pod_hidden_dims)):
            self.pod_layers.append(nn.Linear(cur_pod_ndim, pod_hidden_dims[i]))
            cur_pod_ndim = pod_hidden_dims[i]
        self.pod_layers.append(nn.Linear(cur_pod_ndim, 1))
        self.pod_layers = nn.ModuleList(self.pod_layers)
        # lienar layers for server nodes
        cur_server_ndim = in_server_ndim
        self.server_layers = []
        for j in range(len(server_hidden_dims)):
            self.server_layers.append(nn.Linear(cur_server_ndim, server_hidden_dims[j]))
            cur_server_ndim = server_hidden_dims[j]
        self.server_layers.append(nn.Linear(cur_server_ndim, 1))
        self.server_layers = nn.ModuleList(self.server_layers)
        self.activation = get_activation_func(activation_name)
        assert self.activation != None

    def forward(self, in_dict):
        pod_feats, server_feats = in_dict['pod'], in_dict['server']
        for i in range(len(self.pod_layers)):
            pod_feats = self.pod_layers[i](pod_feats)
            if i < len(self.pod_layers) - 1:
                pod_feats = self.activation(pod_feats)
        for j in range(len(self.server_layers)):
            server_feats = self.server_layers[j](server_feats)
            if j < len(self.server_layers) - 1:
                server_feats = self.activation(server_feats)
        return {'pod': pod_feats, 'server': server_feats}


###########################################################################################################
# ------------------------------------------- helper funcs ------------------------------------------------

def get_activation_func(activation_name):
    if activation_name == 'relu':
        return nn.ReLU()
    elif activation_name == 'leakyrelu':
        return nn.LeakyReLU()
    elif activation_name == 'none':
        return None
    else:
        raise ValueError("activation_name should be ['relu', 'leakyrelu', 'none'], but is: "+str(activation_func))