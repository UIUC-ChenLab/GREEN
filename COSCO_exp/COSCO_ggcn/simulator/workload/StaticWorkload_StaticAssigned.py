from .Workload import *
from simulator.container.IPSModels.IPSMConstant import *
from simulator.container.RAMModels.RMConstant import *
from simulator.container.DiskModels.DMConstant import *

class SWSA(Workload):
	def __init__(self, presaved_all_multipliers):
		'''
		The Multipliers are the factors for constant resource demands for each workload (container).
		For example:
			ipsMultipliers = [np.random.randint(1,5) for _ in num_workloads_in_this_interval]
			ramMultipliers = [np.random.randint(1,5) for _ in num_workloads_in_this_interval]
			diskMultipliers= [np.random.randint(0,1) for _ in num_workloads_in_this_interval]
		And then, presaved_all_multipliers = [[ipsMultipliers_0, ramMultipliers_0, diskMultipliers_0],
										 	  [ipsMultipliers_1, ramMultipliers_1, diskMultipliers_1],
										 	  ...]	
		'''
		super().__init__()
		self.presaved_all_multipliers = presaved_all_multipliers
		for i in range(len(self.presaved_all_multipliers)):
			cur_len = len(self.presaved_all_multipliers[i])
			assert cur_len == 3, "presaved_all_multipliers["+str(i)+"] has length("+str(cur_len)+") != 3"
		self.interval_generated = [False for _ in range(len(self.presaved_all_multipliers))]


	def generateNewContainers(self, interval):
		assert interval < len(self.presaved_all_multipliers), "interval "+str(interval) + \
			" >= pre-generated number of intervals: " + str(len(self.presaved_all_multipliers))
		if self.interval_generated[interval] == False:
			workloadlist = []
			ipsMultipliers, ramMultipliers, diskMultipliers = self.presaved_all_multipliers[interval]
			assert len(ipsMultipliers) == len(ramMultipliers) == len(diskMultipliers)
			num_workloads = len(ipsMultipliers)
			for i in range(num_workloads):
				CreationID = self.creation_id
				ipsMultiplier = ipsMultipliers[i]
				IPSModel = IPSMConstant(1000*ipsMultiplier, 1500*ipsMultiplier, 4*ipsMultiplier, interval + 3*ipsMultiplier)
				ramMultiplier = ramMultipliers[i]
				RAMModel = RMConstant(100*ramMultiplier, 50*ramMultiplier, 20*ramMultiplier)
				diskMultiplier = diskMultipliers[i]
				DiskModel = DMConstant(300*diskMultiplier, 10*diskMultiplier, 12*diskMultiplier)
				workloadlist.append((CreationID, interval, IPSModel, RAMModel, DiskModel))
				self.creation_id += 1
			self.createdContainers += workloadlist
			self.deployedContainers += [False] * len(workloadlist)
			self.interval_generated[interval] = True
		return self.getUndeployedContainers()