
class Container():
	# IPS = ips requirement
	# RAM = ram requirement in MB
	# Size = container size in MB
	def __init__(self, ID, creationID, creationInterval, IPSModel, RAMModel, DiskModel, NeighborCIDs, Environment, HostID = -1):
		self.id = ID
		self.creationID = creationID
		self.ipsmodel = IPSModel
		self.ipsmodel.allocContainer(self)
		self.sla = self.ipsmodel.SLA
		self.rammodel = RAMModel
		self.rammodel.allocContainer(self)
		self.diskmodel = DiskModel
		self.diskmodel.allocContainer(self)
		self.hostid = HostID
		self.neighborCreationIDs = NeighborCIDs
		self.env = Environment
		self.createAt = creationInterval
		self.startAt = self.env.interval
		self.totalExecTime = 0
		self.totalMigrationTime = 0
		self.active = True
		self.destroyAt = -1
		self.lastContainerSize = 0
		self.initGangSchedulingFail = False

	def getBaseIPS(self):
		return self.ipsmodel.getIPS()

	def getApparentIPS(self):
		# if self.hostid == -1: return self.ipsmodel.getMaxIPS()
		if self.hostid == -1: return 0
		host = self.getHost()
		hostPowerState = host.getPowerState()
		if hostPowerState not in ["on", "waking_from_suspend"]:
			return self.getBaseIPS()
		hostBaseIPS = self.getHost().getBaseIPS()
		hostIPSCap = self.getHost().ipsCap
		canUseIPS = (hostIPSCap - hostBaseIPS) / len(self.env.getContainersOfHost(self.hostid))
		if canUseIPS < 0:
			return 0
		return min(self.ipsmodel.getMaxIPS(), self.getBaseIPS() + canUseIPS)

	def getRAM(self):
		rsize, rread, rwrite = self.rammodel.ram()
		self.lastContainerSize = rsize
		return rsize, rread, rwrite

	def getDisk(self):
		return self.diskmodel.disk()

	def getContainerSize(self):
		if self.lastContainerSize == 0: self.getRAM()
		return self.lastContainerSize

	def getHostID(self):
		return self.hostid

	def getMostRecentHostID(self):
		'''
		If this container haven't been destroyed, return its current host ID, 
			otherwise return its last host ID before it's destroyed.
		'''
		if self.destroyAt != -1:
			return self.last_hostid
		else:
			return self.hostid

	def getHost(self):
		return self.env.getHostByID(self.hostid)

	def getNeighborContainerList(self):
		nclist = []
		for cid in self.neighborCreationIDs:
			nclist.append(self.env.getContainerByCID(cid))
		return nclist

	def allocate(self, hostID, allocBw):
		# Migrate if allocated to a different host
		# Migration time is sum of network latency 
		# and time to transfer container based on 
		# network bandwidth and container size.
		assert hostID != -1
		lastMigrationTime = 0
		if self.hostid != hostID:
			lastMigrationTime += self.getContainerSize() / allocBw
			lastMigrationTime += abs(self.env.hostlist[self.hostid].latency - self.env.hostlist[hostID].latency)
		self.hostid = hostID
		return lastMigrationTime

	def execute(self, lastMigrationTime):
		# Migration time is the time to migrate to new host
		# Thus, execution of task takes place for interval
		# time - migration time with apparent ips
		assert self.hostid != -1
		self.totalMigrationTime += lastMigrationTime
		execTime = self.env.intervaltime - lastMigrationTime
		host = self.getHost()
		hostPowerState = host.getPowerState()
		if hostPowerState == "waking_from_suspend":
			execTime = execTime - host.wakeFromSuspendSeconds
		# get container apparentIPS
		if hostPowerState in ["on", "waking_from_suspend"]:
			apparentIPS = self.getApparentIPS()
		else:
			apparentIPS = 0
		requiredExecTime = (self.ipsmodel.totalInstructions - self.ipsmodel.completedInstructions) / apparentIPS if apparentIPS else 0
		self.totalExecTime += min(execTime, requiredExecTime)
		self.ipsmodel.completedInstructions += apparentIPS * min(execTime, requiredExecTime)

	def allocateAndExecute(self, hostID, allocBw):
		self.execute(self.allocate(hostID, allocBw))

	def destroy(self):
		self.destroyAt = self.env.interval
		self.last_hostid = self.hostid
		self.hostid = -1
		self.active = False
		# resolve out-of-memory issues by removing resource need lists 
		self.ipsmodel.ips_list = []
		self.rammodel.size_list = []
		self.rammodel.read_list = []
		self.rammodel.write_list = []
		if hasattr(self.diskmodel, 'size_list'):
			self.diskmodel.size_list = []
		self.diskmodel.read_list = []
		self.diskmodel.write_list = []



