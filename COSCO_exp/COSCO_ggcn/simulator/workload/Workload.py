import numpy as np

class Workload():
	def __init__(self):
		self.creation_id = 0
		self.createdContainers = []
		self.deployedContainers = []
		self.memory_efficient = False

	def getUndeployedContainers(self):
		undeployed = []
		for i,deployed in enumerate(self.deployedContainers):
			if not deployed:
				undeployed.append(self.createdContainers[i])
		return undeployed

	def updateDeployedContainers(self, creationIDs):
		for cid in creationIDs:
			assert not self.deployedContainers[cid]
			self.deployedContainers[cid] = True
			if self.memory_efficient:
				self.createdContainers[cid] = None
