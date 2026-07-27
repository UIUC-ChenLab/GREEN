from .Workload import *
from simulator.container.IPSModels.IPSMBitbrain import *
from simulator.container.RAMModels.RMBitbrain import *
from simulator.container.DiskModels.DMBitbrain import *
from random import gauss, randint
from os import path, makedirs, listdir, remove
import wget
from zipfile import ZipFile
import shutil
import pandas as pd
import warnings
warnings.simplefilter("ignore")

import pickle
from collections import namedtuple
ContainerMetadata = namedtuple(
    'ContainerMetadata', ('creationID', 'interval', 'trace_dataset_idx', 'sla', 'disk_size')
)

# Intel Pentium III gives 2054 MIPS at 600 MHz
# Source: https://archive.vn/20130205075133/http://www.tomshardware.com/charts/cpu-charts-2004/Sandra-CPU-Dhrystone,449.html
ips_multiplier = 2054.0 / (2 * 600)


def get_preloaded_traces(dataset_path):
	if not path.exists(dataset_path):
		makedirs(dataset_path)
		print('Downloading Bitbrain Dataset')
		url = 'http://gwa.ewi.tudelft.nl/fileadmin/pds/trace-archives/grid-workloads-archive/datasets/gwa-t-12/rnd.zip'
		url_alternate = 'https://www.dropbox.com/s/xk047xqcq9ue5hc/rnd.zip?dl=1'
		try: filename = wget.download(url)
		except: filename = wget.download(url_alternate)
		zf = ZipFile(filename, 'r'); zf.extractall(dataset_path); zf.close()
		for f in listdir(dataset_path+'rnd/2013-9/'): shutil.move(dataset_path+'rnd/2013-9/'+f, dataset_path+'rnd/')
		shutil.rmtree(dataset_path+'rnd/2013-7'); shutil.rmtree(dataset_path+'rnd/2013-8')
		shutil.rmtree(dataset_path+'rnd/2013-9'); remove(filename)
	return [pd.read_csv(dataset_path+'rnd/'+str(i)+'.csv', sep=';\t') for i in range(1, 501)]


class PresavedBWGD2(Workload):
	def __init__(self, numTotalIntervals, workloadFilePath, forceRegenerate=False,
					dataset_path='simulator/workload/datasets/bitbrain/', preloaded_traces=None,
					memory_efficient=False):
		super().__init__()
		self.memory_efficient = memory_efficient
		if not path.exists(dataset_path):
			makedirs(dataset_path)
			print('Downloading Bitbrain Dataset')
			url = 'http://gwa.ewi.tudelft.nl/fileadmin/pds/trace-archives/grid-workloads-archive/datasets/gwa-t-12/rnd.zip'
			url_alternate = 'https://www.dropbox.com/s/xk047xqcq9ue5hc/rnd.zip?dl=1'
			try: filename = wget.download(url)
			except: filename = wget.download(url_alternate)
			zf = ZipFile(filename, 'r'); zf.extractall(dataset_path); zf.close()
			for f in listdir(dataset_path+'rnd/2013-9/'): shutil.move(dataset_path+'rnd/2013-9/'+f, dataset_path+'rnd/')
			shutil.rmtree(dataset_path+'rnd/2013-7'); shutil.rmtree(dataset_path+'rnd/2013-8')
			shutil.rmtree(dataset_path+'rnd/2013-9'); remove(filename)
		self.dataset_path = dataset_path
		self.disk_sizes = [1, 2, 3]
		self.preloaded_traces = preloaded_traces
		# generate workloads for all intervals if needed
		self.interval_generated = [False for _ in range(numTotalIntervals)]
		self.all_workloads = []
		if workloadFilePath==None or (not path.isfile(workloadFilePath)) or forceRegenerate == True:
			self.possible_indices = []
			for i in range(1, 501):
				if self.preloaded_traces == None:
					df = pd.read_csv(self.dataset_path+'rnd/'+str(i)+'.csv', sep=';\t')
				else:
					df = self.preloaded_traces[i-1]
				if (ips_multiplier*df['CPU usage [MHZ]']).to_list()[10] < 3000 and (ips_multiplier*df['CPU usage [MHZ]']).to_list()[10] > 500:
					self.possible_indices.append(i-1)
			print('Workload in pre-generation mode, please run generateAndSaveWorkloadAllIntervals() to generate workloads...')
		else:
			self.all_workloads = self.load_all_workloads_from_file(workloadFilePath)
			if numTotalIntervals > len(self.all_workloads):
				raise RuntimeError("numTotalIntervals: "+str(numTotalIntervals)+" is larger than loaded all workloads: "+str(len(self.all_workloads)))
			else:
				self.all_workloads = self.all_workloads[:numTotalIntervals]


	def _save_object(self, obj_to_save, filepath):
		with open(filepath, 'wb') as f:
			pickle.dump(obj_to_save, f)


	def _load_object(self, filepath):
		with open(filepath, 'rb') as f:
			all_workloads = pickle.load(f)
		return all_workloads

		
	def generateAndSaveWorkloadAllIntervals(self, num_total_intervals, 
							meanNumContainers, sigmaNumContainers, workload_filepath, meanSLA=20, sigmaSLA=3):
		self.creation_id = 0
		all_workloads = []	# list of list of ContainerMetadata
		for interval in range(num_total_intervals):
			workloadlist = []
			for i in range(max(1,int(gauss(meanNumContainers, sigmaNumContainers)))):
				CreationID = self.creation_id
				index = self.possible_indices[randint(0,len(self.possible_indices)-1)]
				sla = gauss(meanSLA, sigmaSLA)
				disk_size  = self.disk_sizes[index % len(self.disk_sizes)]
				container_metadata = ContainerMetadata(creationID=CreationID, interval=interval, trace_dataset_idx=index, sla=sla, disk_size=disk_size)
				workloadlist.append(container_metadata)
				self.creation_id += 1
			all_workloads.append(workloadlist)
		self._save_object(all_workloads, workload_filepath)
		self.creation_id = 0
		self.all_workloads = all_workloads


	def load_all_workloads_from_file(self, workload_filepath):
		return self._load_object(workload_filepath)


	def generateNewContainers(self, interval):
		assert interval < len(self.all_workloads), "interval "+str(interval)+" >= pre-generated number of intervals: "+str(len(self.all_workloads))
		if self.interval_generated[interval] == False:
			container_metadata_list = self.all_workloads[interval]
			workloadlist = []
			for i in range(len(container_metadata_list)):
				# load container metadata
				CreationID = container_metadata_list[i].creationID
				assert container_metadata_list[i].interval == interval
				index = container_metadata_list[i].trace_dataset_idx
				sla = container_metadata_list[i].sla
				disk_size  = container_metadata_list[i].disk_size
				# generate workload from loaded metadata
				if self.preloaded_traces == None:
					df = pd.read_csv(self.dataset_path+'rnd/'+str(index)+'.csv', sep=';\t')
				else:
					df = self.preloaded_traces[index]
				DiskModel = DMBitbrain(disk_size, (df['Disk read throughput [KB/s]']/4000).to_list(), (df['Disk write throughput [KB/s]']/12000).to_list())
				IPSModel = IPSMBitbrain((ips_multiplier*df['CPU usage [MHZ]']).to_list(), (ips_multiplier*df['CPU capacity provisioned [MHZ]']).to_list()[0], int(1.2*sla), interval + sla)
				RAMModel = RMBitbrain((df['Memory usage [KB]']/4000).to_list(), (df['Network received throughput [KB/s]']/1000).to_list(), (df['Network transmitted throughput [KB/s]']/1000).to_list())
				workloadlist.append((CreationID, interval, IPSModel, RAMModel, DiskModel))
				self.creation_id += 1
			self.createdContainers += workloadlist
			self.deployedContainers += [False] * len(workloadlist)
			self.interval_generated[interval] = True
		return self.getUndeployedContainers()