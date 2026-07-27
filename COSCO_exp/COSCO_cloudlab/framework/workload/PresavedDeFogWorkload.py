from .Workload import *
from framework.database.Database import *
import random
import os, json
from copy import deepcopy


CONTAINERS_INFO = {
    "moa" : {
        "name": "moa",
        "image": "jvpoidaq/cosco-cl-moa:v1",
        "required_resources": {"ncpus": 16, "DRAM(GB)": 8, "storage(GB)": 10},
        "num_containers_per_job": 2,
        "launch_cmd": 'bash -c "python -u /root/main_moa_alpacaeval2.py  --instructions 5 --num_threads_1 16 --num_threads_2 16"',
        # "launch_cmd": 'bash -c "python -u /root/main_moa_alpacaeval2.py" --ip_addr_1 10.0.1.141 --ip_addr_2 10.0.1.142'
        "sla_seconds": TODO,    # Configure SLO metrics based on your testbed
    },
    "ollama" : {
        "name": "ollama",
        "image": "jvpoidaq/cosco-cl-ollama:v1",
        "required_resources": {"ncpus": 8, "DRAM(GB)": 6, "storage(GB)": 6},
        "num_containers_per_job": 1,
        "launch_cmd": 'bash -c "python -u /root/main_ollama.py --instructions 24 --num_threads 8"',
        "sla_seconds": TODO,    # Configure SLO metrics based on your testbed
    },
    "yolo" : {
        "name": "yolo",
        "image": "jvpoidaq/cosco-cl-yolo:v2",
        "required_resources": {"ncpus": 4, "DRAM(GB)": 4, "storage(GB)": 5},
        "num_containers_per_job": 1,
        "launch_cmd": 'bash -c "/darknet/execute_yolo.sh 1"',
        "sla_seconds": TODO,    # Configure SLO metrics based on your testbed
    },
    "pocketsphinx" : {
        "name": "pocketsphinx",
        "image": "jvpoidaq/cosco-cl-pocketsphinx:v2",
        "required_resources": {"ncpus": 1, "DRAM(GB)": 2, "storage(GB)": 4},
        "num_containers_per_job": 1,
        "launch_cmd": 'bash -c "/root/execute_pocketsphinx.sh 20"',
        "sla_seconds": TODO,    # Configure SLO metrics based on your testbed
    },
    "aeneas" : {
        "name": "aeneas",
        "image": "jvpoidaq/cosco-cl-aeneas:v2",
        "required_resources": {"ncpus": 1, "DRAM(GB)": 2, "storage(GB)": 2},
        "num_containers_per_job": 1,
        "launch_cmd": 'bash -c "/root/execute_aeneas.sh 300"',
        "sla_seconds": TODO,    # Configure SLO metrics based on your testbed
    },
}


# Configure workload probabilities (all workload probabilities should sum up to 1.0)
CONTAINER_PROB_WEIGHTS = {
    "moa": TODO,                
    "ollama": TODO,
    "yolo": TODO,
    "pocketsphinx": TODO,
    "aeneas": TODO
}

class PresavedDFW(Workload):
    def __init__(self, meanNumContainers, sigmaNumContainers, database, numTotalIntervals, workloadFilePath, intervalSeconds=60,
            forceRegenerate=False):
        super().__init__()
        self.meanNumContainers = meanNumContainers
        self.sigmaNumContainers = sigmaNumContainers
        self.intervalSeconds = intervalSeconds
        self.numTotalIntervals = numTotalIntervals
        self.workloadFilePath = workloadFilePath
        self.db = database
        # generate workloads for all intervals if needed
        self.load_all_workloads_from_file(self.workloadFilePath)
        if len(self.all_workloads) == 0 or forceRegenerate:
            print('Workload in pre-generation mode, please run generateAndSaveWorkloadAllIntervals() to generate workloads...')
        else:
            assert numTotalIntervals <= len(self.all_workloads), print(
                "numTotalIntervals:", numTotalIntervals, "is larger than loaded all workloads:", len(self.all_workloads))
        self.all_workloads = self.all_workloads[:numTotalIntervals]
        self.creation_id = 0
        
    def _load_json(self, filepath):
        with open(filepath, 'r') as f:
            return json.load(f)

    def _write_json(self, filepath, data):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
    
    def load_all_workloads_from_file(self, workload_filepath):
        try:
            presaved_info = self._load_json(workload_filepath)
        except:
            self.all_workloads = []
            return
        assert self.meanNumContainers == presaved_info["meanNumContainers"], print(
            "meanNumContainers different from workloadFile:", self.meanNumContainers, "vs", presaved_info["meanNumContainers"])
        assert self.sigmaNumContainers == presaved_info["sigmaNumContainers"], print(
            "sigmaNumContainers different from workloadFile:", self.sigmaNumContainers, "vs", presaved_info["sigmaNumContainers"])
        assert self.intervalSeconds == presaved_info["intervalSeconds"], print(
            "intervalSeconds different from workloadFile:", self.intervalSeconds, "vs", presaved_info["intervalSeconds"])
        self.all_workloads = presaved_info["all_workloads"]
        self.meanSLAOffset = presaved_info["meanSLAOffset"]
        self.sigmaSLA      = presaved_info["sigmaSLA"]

    def generateAndSaveWorkloadAllIntervals(self, numTotalIntervals=None, 
            meanNumContainers=None, sigmaNumContainers=None, intervalSeconds=None, meanSLAOffset=0, sigmaSLA=3):
        if numTotalIntervals == None: numTotalIntervals = self.numTotalIntervals
        if meanNumContainers == None: meanNumContainers = self.meanNumContainers
        if sigmaNumContainers == None: sigmaNumContainers = self.sigmaNumContainers
        if intervalSeconds == None: intervalSeconds = self.intervalSeconds
        all_container_types = sorted(CONTAINER_PROB_WEIGHTS.keys())
        all_container_prob_weights = [CONTAINER_PROB_WEIGHTS[c] for c in all_container_types]
        all_container_infos = [CONTAINERS_INFO[c] for c in all_container_types]
        _creation_id = 0
        all_workloads = []	# list of list of ContainerMetadata
        for interval in range(numTotalIntervals):
            workloadlist = []
            for i in range(max(1,int(random.gauss(meanNumContainers, sigmaNumContainers)))):
                application_info = random.choices(all_container_infos, weights=all_container_prob_weights)[0]
                for i_c in range(application_info["num_containers_per_job"]):
                    SLA = max(1, round(application_info['sla_seconds']/intervalSeconds)) + max(0, round(random.gauss(meanSLAOffset, sigmaSLA)))
                    _app_info = deepcopy(application_info)
                    _app_info["job_container_index"] = i_c
                    workloadlist.append( {"CreationID":_creation_id, "interval":interval, "SLA":SLA, "application_info":_app_info} )
                    _creation_id += 1
            all_workloads.append(workloadlist)
        presave_info = {
            "meanNumContainers": meanNumContainers,
            "sigmaNumContainers": sigmaNumContainers,
            "intervalSeconds": intervalSeconds,
            "meanSLAOffset": meanSLAOffset,
            "sigmaSLA": sigmaSLA,
            "all_workloads": all_workloads
        }
        self._write_json(filepath=self.workloadFilePath, data=presave_info)
        if meanNumContainers != self.meanNumContainers: self.meanNumContainers = meanNumContainers
        if sigmaNumContainers != self.sigmaNumContainers: self.sigmaNumContainers = sigmaNumContainers
        if intervalSeconds != self.intervalSeconds: self.intervalSeconds = intervalSeconds
        if numTotalIntervals != self.numTotalIntervals: self.numTotalIntervals = numTotalIntervals
        self.all_workloads = all_workloads


    def generateNewContainers(self, interval):
        assert interval < len(self.all_workloads), print(
            "interval", interval, ">= pre-generated number of intervals:", len(self.all_workloads))
        workloadlist = []
        for i in range(len(self.all_workloads[interval])):
            CreationID = self.all_workloads[interval][i]["CreationID"]
            SLA = self.all_workloads[interval][i]["SLA"]
            # application = self.all_workloads[interval][i]["application_info"]['image']
            application = self.all_workloads[interval][i]["application_info"]
            workloadlist.append((CreationID, interval, SLA, application))
            self.creation_id += 1
        self.createdContainers += workloadlist
        self.deployedContainers += [False] * len(workloadlist)
        return self.getUndeployedContainers()