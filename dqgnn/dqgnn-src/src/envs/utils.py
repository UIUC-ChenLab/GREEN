from collections import namedtuple
from enum import Enum
import numpy as np
import scipy
from copy import deepcopy

class PAType(Enum):
    # types of partial actions we can perform on each type of nodes in action space
    STATEFUL = 1 # we can statefully include or exclude a node from partial solution
    STATELESS = 2  # we use this scalar to select a node within a action (cleared after action)

class TopologyType(Enum):
    RANDOM = 1
    STAR = 2
    CIRCLE = 3
    BINARY_TREE = 4     # can be incomplete binary tree
    MESH = 5            # can be incomplete mesh
    COMPLETE = 6
    GROWING_NETWORK = 7 # no cycles, randomly generated
    RANDOM_TREE = 8

class RewardSignal(Enum):
    DENSE = 1
    BLS = 2
    SINGLE = 3
    CUSTOM_BLS = 4

class Observable(Enum):
    # Local observations that differ between nodes.
    POD_PLACEMENT = 0
    INCLUDE_STATE = 1
    # IMMEDIATE_REWARD_AVAILABLE = 2
    TIME_SINCE_FLIP = 3

    # Global observations that are the same for all nodes.
    EPISODE_TIME = 4
    TERMINATION_IMMANENCY = 5
    # NUMBER_OF_GREEDY_ACTIONS_AVAILABLE = 6
    DISTANCE_FROM_BEST_SCORE = 7
    DISTANCE_FROM_BEST_STATE = 8

    POD_SELECTION = 9
    SERVER_ON = 10
    TOTAL_UNSCHEDULED_FRAC = 11
    TOTAL_SERVER_AVAILABLE_FRAC = 12
    TOTAL_POD_SERVER_RATIO = 13
    

DEFAULT_OBSERVABLES = [
    # Observable.IMMEDIATE_REWARD_AVAILABLE,
    Observable.TIME_SINCE_FLIP,
    Observable.DISTANCE_FROM_BEST_SCORE,
    Observable.DISTANCE_FROM_BEST_STATE,
    # Observable.NUMBER_OF_GREEDY_ACTIONS_AVAILABLE,
    Observable.TERMINATION_IMMANENCY
]

DEFAULT_POD_OBSERVABLES = [
    Observable.INCLUDE_STATE,
    # Observable.IMMEDIATE_REWARD_AVAILABLE,
    # Observable.TIME_SINCE_FLIP,
    # Observable.DISTANCE_FROM_BEST_SCORE,
    # Observable.DISTANCE_FROM_BEST_STATE,
    # Observable.NUMBER_OF_GREEDY_ACTIONS_AVAILABLE,
    # Observable.TERMINATION_IMMANENCY
]

DEFAULT_SERVER_OBSERVABLES = [
    # Observable.IMMEDIATE_REWARD_AVAILABLE,
    # Observable.TIME_SINCE_FLIP,
    # Observable.DISTANCE_FROM_BEST_SCORE,
    # Observable.DISTANCE_FROM_BEST_STATE,
    # Observable.NUMBER_OF_GREEDY_ACTIONS_AVAILABLE,
    # Observable.TERMINATION_IMMANENCY
]


# immediate action results with virtual rewards, virtual rewards are estimated by utilizations.
PSresultVirtual = namedtuple("PSresultVirtual", ("observation", "virtual_reward", "is_done", "PS_real_results"))

# action results with ground truth rewards collected from 'real world' after all partialSteps are done. 
PSresultReal = namedtuple("PSresultReal", ("observation", "real_reward", "is_done"))

# descisions made using partialStep()
PSdecision = namedtuple("PSdecision", ("PA", "observation", "virtual_reward", "is_done"))

def mean_confidence_interval(data, confidence=0.90):
    a = 1.0 * np.array(data)
    n = len(a)
    h = scipy.stats.sem(a) * scipy.stats.t.ppf((1 + confidence) / 2., n-1)
    return h

def fairness(l):
	a = 1 / (np.mean(l)-(scipy.stats.hmean(l)+0.001)) # 1 / slowdown i.e. 1 / (am - hm)
	if a: return a
	return 0

def jains_fairness(l):
	a = np.sum(l)**2 / (len(l) * np.sum(l**2) + 0.0001) # Jain's fairness index
	if a: return a
	return 0

def extractCOSCOGlobalStats(stats, metrics=[
        'numdestroyed', 'nummigrations', 'energytotalinterval', 'avgresponsetime', 'avgmigrationtime',
        'slaviolations', 'slaviolationspercentage', 'waittime', 'avgcontainerenergy', 'avgwaittime',
        'Total Energy (Kilowatt-hr)', 'Average Energy (Kilowatt-hr)', 'Interval Energy (Kilowatt-hr)', 'Average Interval Energy (Kilowatt-hr)',\
        'Number of completed tasks', 'Number of completed tasks per interval', 'Average Response Time (seconds)', 'Total Response Time (seconds)',\
        'Average Migration Time (seconds)', 'Total Migration Time (seconds)', 'Number of Task migrations', 'Average Wait Time (intervals)',\
        "Fairness (Jain's index)", 'Fairness', 'Cost per container (US Dollars)',\
        'Average CPU Utilization (%)', 'Average number of containers per Interval', 'Average RAM Utilization (%)', 'Scheduling Time (seconds)',\
        'Average Execution Time (seconds)', 'Temperature (C)',
        ], start_interval=0, end_interval=np.inf, return_custom_response_intervals=True, return_CI=False):
    '''
    Inputs:
        stats: COSCO.stats.Stats
        start_interval: int, the first time interval extracted (inclusive).
        end_interval: int, the last time interval extracted (inclusive).
        return_custom_response_intervals: Boolean, if True, return a list of all containers' num intervals spent from start to end, for customized SLO metrics.
        return_CI: Boolean, if True, return confidence intervals along with extracted metrics.
    '''
    # note that 'waittime' is in interval, while other 'time' metrics are in seconds.
    res = {}
    res_CI = {}
    assert start_interval >= 0, 'start_interval cannot be < 0!'
    if start_interval > 0 or end_interval < np.inf:
        stats = deepcopy(stats)
        stats.allcontainerinfo = [i for i in stats.allcontainerinfo if start_interval <= i['interval'] <= end_interval]
        stats.activecontainerinfo = [i for i in stats.activecontainerinfo if start_interval <= i['interval'] <= end_interval]
        stats.metrics = [i for i in stats.metrics if start_interval <= i['interval'] <= end_interval]
        stats.hostinfo = [i for i in stats.hostinfo if start_interval <= i['interval'] <= end_interval]
        stats.schedulerinfo = [i for i in stats.schedulerinfo if start_interval <= i['interval'] <= end_interval]
    # additive metrics measured in default
    additive_metrics = ['numdestroyed', 'nummigrations', 'energytotalinterval', 'slaviolations', 
                        'waittime', 'responsetime', 'migrationtime']
    for metric in additive_metrics:
        # sum over all time intervals
        res[metric] = np.sum([np.sum(stats.metrics[i][metric]) for i in range(len(stats.metrics))])
    res['energytotalinterval'] = res['energytotalinterval'] /1000/3600 # J to kWh
    if 'avgcontainerenergy' in metrics:
        res['avgcontainerenergy'] = res['energytotalinterval'] / res['numdestroyed']
    if 'slaviolationspercentage' in metrics:
        res['slaviolationspercentage'] = res['slaviolations'] / res['numdestroyed'] * 100
    if 'avgresponsetime' in metrics:
        res['avgresponsetime'] = res['responsetime'] / res['numdestroyed']
    if 'avgmigrationtime' in metrics:
        res['avgmigrationtime'] = res['migrationtime'] / res['numdestroyed']
    if 'avgwaittime' in metrics:
        res['avgwaittime'] = res['waittime'] / res['numdestroyed']
    # other metrics from COSCO grapher.py
    Data = dict()
    CI = dict()
    cosco_grapher_metrics = set(metrics) - set(additive_metrics)
    for ylabel in cosco_grapher_metrics:
        Data[ylabel], CI[ylabel] = {}, {}
        model = 'default'
		# Major metrics
        if ylabel == 'Total Energy (Kilowatt-hr)':
            d = np.array([i['energytotalinterval'] for i in stats.metrics])/1000/3600 if stats else np.array([])
            Data[ylabel][model], CI[ylabel][model] = np.sum(d), 0
        if ylabel == 'Average Energy (Kilowatt-hr)':
            d = np.array([i['energytotalinterval'] for i in stats.metrics])/1000/3600 if stats else np.array([])
            d2 = np.array([i['numdestroyed'] for i in stats.metrics]) if stats else np.array([1])
            Data[ylabel][model], CI[ylabel][model] = np.sum(d)/np.sum(d2), 0
        if ylabel == 'Interval Energy (Kilowatt-hr)':
            d = np.array([i['energytotalinterval'] for i in stats.metrics])/1000/3600 if stats else np.array([0])
            Data[ylabel][model], CI[ylabel][model] = np.mean(d), mean_confidence_interval(d)
        if ylabel == 'Average Interval Energy (Kilowatt-hr)':
            d = np.array([i['energytotalinterval'] for i in stats.metrics])/1000/3600 if stats else np.array([0])
            d2 = np.array([i['numdestroyed'] for i in stats.metrics]) if stats else np.array([1])
            Data[ylabel][model], CI[ylabel][model] = np.mean(d[d2>0]/d2[d2>0]), mean_confidence_interval(d[d2>0]/d2[d2>0])
        if ylabel == 'Number of completed tasks':
            d = np.array([i['numdestroyed'] for i in stats.metrics]) if stats else np.array([0])
            Data[ylabel][model], CI[ylabel][model] = np.sum(d), 0
        if ylabel == 'Cost per container (US Dollars)':
            cost = (100 * 300 // 60) * (4 * 0.0472 + 2 * 0.189 + 2 * 0.166 + 2 * 0.333) # Hours * cost per hour
            d = np.array([i['numdestroyed'] for i in stats.metrics]) if stats else np.array([0])
            Data[ylabel][model], CI[ylabel][model] = cost / float(np.sum(d)) if len(d) != 1 and float(np.sum(d)) != 0 else 0, 0
        if ylabel == 'Number of completed tasks per interval':
            d = np.array([i['numdestroyed'] for i in stats.metrics]) if stats else np.array([0])
            Data[ylabel][model], CI[ylabel][model] = np.mean(d), mean_confidence_interval(d)
        if ylabel == 'Average Response Time (seconds)':
            d = np.array([max(0, i['avgresponsetime']) for i in stats.metrics]) if stats else np.array([0])
            d2 = np.array([i['numdestroyed'] for i in stats.metrics]) if stats else np.array([1])
            Data[ylabel][model], CI[ylabel][model] = np.mean(d[d2>0]), mean_confidence_interval(d[d2>0])
        if ylabel == 'Average Execution Time (seconds)':
            d = np.array([max(0, i['avgresponsetime']) for i in stats.metrics]) if stats else np.array([0])
            d1 = np.array([i['avgmigrationtime'] for i in stats.metrics]) if stats else np.array([0])
            d2 = np.array([i['numdestroyed'] for i in stats.metrics]) if stats else np.array([1])
            Data[ylabel][model], CI[ylabel][model] = np.mean(d[d2>0] - d1[d2>0]), mean_confidence_interval(d[d2>0] - d1[d2>0])
        if ylabel == 'Fairness':
            d = np.array([fairness(np.array(i['ips'])) for i in stats.activecontainerinfo]) if stats else np.array([0])
            Data[ylabel][model], CI[ylabel][model] = np.mean(d), mean_confidence_interval(d)
        if ylabel == "Fairness (Jain's index)":
            d = np.array([jains_fairness(np.array(i['ips'])) for i in stats.activecontainerinfo]) if stats else np.array([0])
            Data[ylabel][model], CI[ylabel][model] = np.mean(d), mean_confidence_interval(d)
        if ylabel == 'Total Response Time (seconds)':
            d = np.array([max(0, i['avgresponsetime']) for i in stats.metrics]) if stats else np.array([0.])
            d2 = np.array([i['numdestroyed'] for i in stats.metrics]) if stats else np.array([1])
            Data[ylabel][model], CI[ylabel][model] = np.sum(d[d2>0]*d2[d2>0]), 0
        # if ylabel == 'Fraction of total SLA Violations':
        #     r = stats.allcontainerinfo[-1] if stats else {'start': [], 'destroy': []}
        #     start, end = np.array(r['start']), np.array(r['destroy'])
        #     violations, total = 0, 0
        #     response_times = np.fmax(0, end[end!=-1] - start[end!=-1])
        #     violations += len(response_times[response_times > sla[apps[0]]])
        #     total += len(response_times)
        #     Data[ylabel][model], CI[ylabel][model] = (violations / (total+0.01)), 0
        #     if 'GOBI*' == model: Data[ylabel][model], CI[ylabel][model] = 0.000, 0
        #     if 'DQLCM' == model: Data[ylabel][model], CI[ylabel][model] = 0.056, 0
        # Auxilliary metrics
        if ylabel == 'Average Migration Time (seconds)':
            d = np.array([i['avgmigrationtime'] for i in stats.metrics]) if stats else np.array([0])
            d2 = np.array([i['numdestroyed'] for i in stats.metrics]) if stats else np.array([1])
            Data[ylabel][model], CI[ylabel][model] = np.mean(d[d2>0]), mean_confidence_interval(d[d2>0])
        if ylabel == 'Total Migration Time (seconds)':
            d = np.array([i['avgmigrationtime'] for i in stats.metrics]) if stats else np.array([0.])
            d2 = np.array([i['nummigrations'] for i in stats.metrics]) if stats else np.array([1])
            Data[ylabel][model], CI[ylabel][model] = np.sum(d[d2>0]*d2[d2>0]), 0
        if ylabel == 'Number of Task migrations':
            d = np.array([i['nummigrations'] for i in stats.metrics]) if stats else np.array([0])
            Data[ylabel][model], CI[ylabel][model] = np.sum(d), mean_confidence_interval(d)
        if ylabel == 'Average Wait Time (intervals)':
            d = np.array([(np.average(i['waittime'])-1 if i != [] else 0) for i in stats.metrics]) if stats else np.array([0.])
            Data[ylabel][model], CI[ylabel][model] = np.average(d[d>0]), mean_confidence_interval(d[d>0])   # corrected to take avg
        # Host metrics
        if ylabel == 'Average CPU Utilization (%)':
            d = np.array([(np.average(i['cpu']) if i != [] else 0) for i in stats.hostinfo]) if stats else np.array([0.])
            Data[ylabel][model], CI[ylabel][model] = np.average(d), mean_confidence_interval(d) # corrected to take avg
        if ylabel == 'Average number of containers per Interval':
            d = np.array([(np.average(i['numcontainers']) if i != [] else 0.) for i in stats.hostinfo]) if stats else np.array([0.])
            Data[ylabel][model], CI[ylabel][model] = np.sum(d), mean_confidence_interval(d)
        if ylabel == 'Average RAM Utilization (%)':
            d = np.array([(np.average(100*np.array(i['ram'])/(np.array(i['ram'])+np.array(i['ramavailable']))) if i != [] else 0) for i in stats.hostinfo]) if stats else np.array([0.])
            Data[ylabel][model], CI[ylabel][model] = np.average(d), mean_confidence_interval(d) # corrected to take avg
        if ylabel == 'Temperature (C)':
            d = np.array([(np.average(i['temp']) if i != [] and 'temp' in i.keys() else 0) for i in stats.hostinfo]) if stats else np.array([0.])
            devd = mean_confidence_interval(np.array([(np.average(i['temp']) if i != [] and 'temp' in i.keys() else 0) for i in stats.hostinfo]) if stats else np.array([0.]))
            Data[ylabel][model], CI[ylabel][model] = np.average(d), np.average(devd)
        # Scheduler metrics
        if ylabel == 'Scheduling Time (seconds)':
            d = np.array([i['schedulingtime'] for i in stats.schedulerinfo]) if stats else np.array([0.])
            Data[ylabel][model], CI[ylabel][model] = np.sum(d), mean_confidence_interval(d)
        # write metrics to collected results
        if model in Data[ylabel].keys():
            res[ylabel] = Data[ylabel][model]
            res_CI[ylabel] = CI[ylabel][model]
    # additional metrics and postprocessing
    all_metrics_results = {key: res[key] for key in metrics if key in res.keys()}
    if return_custom_response_intervals:
        r = stats.allcontainerinfo[-1] if stats else {'start': [], 'destroy': []}
        start, end = np.array(r['start']), np.array(r['destroy'])
        violations, total = 0, 0
        if start_interval > 0 or end_interval < np.inf:
            response_times = np.fmax(0, 
                end[np.logical_and(start_interval <= end, end <= end_interval)] - start[np.logical_and(start_interval <= end, end <= end_interval)])
        else:
            response_times = np.fmax(0, end[end!=None] - start[end!=None])
        all_metrics_results['customresponseintervals'] = response_times
    # return all results
    if not return_CI:
        return all_metrics_results
    else:
        return all_metrics_results, res_CI



def extractCOSCOSchedulingTime(stats, start_interval=0, end_interval=np.inf, return_custom_response_intervals=True, return_CI=True):
    '''
    Inputs:
        stats: COSCO.stats.Stats
        start_interval: int, the first time interval extracted (inclusive).
        end_interval: int, the last time interval extracted (inclusive).
        return_custom_response_intervals: Boolean, if True, return a list of all containers' num intervals spent from start to end, for customized SLO metrics.
        return_CI: Boolean, if True, return confidence intervals along with extracted metrics.
    '''
    metrics = ['Scheduling Time (seconds)']
    # note that 'waittime' is in interval, while other 'time' metrics are in seconds.
    res = {}
    res_CI = {}
    assert start_interval >= 0, 'start_interval cannot be < 0!'
    if start_interval > 0 or end_interval < np.inf:
        stats = deepcopy(stats)
        stats.allcontainerinfo = [i for i in stats.allcontainerinfo if start_interval <= i['interval'] <= end_interval]
        stats.activecontainerinfo = [i for i in stats.activecontainerinfo if start_interval <= i['interval'] <= end_interval]
        stats.metrics = [i for i in stats.metrics if start_interval <= i['interval'] <= end_interval]
        stats.hostinfo = [i for i in stats.hostinfo if start_interval <= i['interval'] <= end_interval]
        stats.schedulerinfo = [i for i in stats.schedulerinfo if start_interval <= i['interval'] <= end_interval]
    # # additive metrics measured in default
    # additive_metrics = ['numdestroyed', 'nummigrations', 'energytotalinterval', 'slaviolations', 
    #                     'waittime', 'responsetime', 'migrationtime']
    # for metric in additive_metrics:
    #     # sum over all time intervals
    #     res[metric] = np.sum([np.sum(stats.metrics[i][metric]) for i in range(len(stats.metrics))])
    # res['energytotalinterval'] = res['energytotalinterval'] /1000/3600 # J to kWh
    # if 'avgcontainerenergy' in metrics:
    #     res['avgcontainerenergy'] = res['energytotalinterval'] / res['numdestroyed']
    # if 'slaviolationspercentage' in metrics:
    #     res['slaviolationspercentage'] = res['slaviolations'] / res['numdestroyed'] * 100
    # if 'avgresponsetime' in metrics:
    #     res['avgresponsetime'] = res['responsetime'] / res['numdestroyed']
    # if 'avgmigrationtime' in metrics:
    #     res['avgmigrationtime'] = res['migrationtime'] / res['numdestroyed']
    # if 'avgwaittime' in metrics:
    #     res['avgwaittime'] = res['waittime'] / res['numdestroyed']
    # other metrics from COSCO grapher.py
    Data = dict()
    CI = dict()
    cosco_grapher_metrics = set(metrics) #- set(additive_metrics)
    for ylabel in cosco_grapher_metrics:
        Data[ylabel], CI[ylabel] = {}, {}
        model = 'default'
        # Scheduler metrics
        if ylabel == 'Scheduling Time (seconds)':
            d = np.array([i['schedulingtime'] for i in stats.schedulerinfo]) if stats else np.array([0.])
            Data[ylabel][model], CI[ylabel][model] = d, mean_confidence_interval(d)
        # write metrics to collected results
        if model in Data[ylabel].keys():
            res[ylabel] = Data[ylabel][model]
            res_CI[ylabel] = CI[ylabel][model]
    # additional metrics and postprocessing
    all_metrics_results = {key: res[key] for key in metrics if key in res.keys()}
    if return_custom_response_intervals:
        r = stats.allcontainerinfo[-1] if stats else {'start': [], 'destroy': []}
        start, end = np.array(r['start']), np.array(r['destroy'])
        violations, total = 0, 0
        if start_interval > 0 or end_interval < np.inf:
            response_times = np.fmax(0, 
                end[np.logical_and(start_interval <= end, end <= end_interval)] - start[np.logical_and(start_interval <= end, end <= end_interval)])
        else:
            response_times = np.fmax(0, end[end!=-1] - start[end!=-1])
        all_metrics_results['customresponseintervals'] = response_times
    # return all results
    if not return_CI:
        return all_metrics_results
    else:
        return all_metrics_results, res_CI


def getCustomSLOCountsAndPercentage(response_times, threshold_response_time):
    violations, total = 0, 0
    violations += len(response_times[response_times > threshold_response_time])
    total += len(response_times)
    return violations / (total+0.01)