from simulator.host.Host import *
from simulator.container.Container import *

class Simulator():
	# Total power in watt
	# Total Router Bw
	# Interval Time in seconds
	def __init__(self, TotalPower, RouterBw, Scheduler, ContainerLimit, IntervalTime, hostinit, enableHostSuspend=False):
		self.totalpower = TotalPower
		self.totalbw = RouterBw
		self.hostlimit = len(hostinit)
		self.scheduler = Scheduler
		self.scheduler.setEnvironment(self)
		self.containerlimit = ContainerLimit
		self.hostlist = []
		self.containerlist = []
		self.intervaltime = IntervalTime
		self.interval = 0
		self.inactiveContainers = []
		self.stats = None
		self.enableHostSuspend=enableHostSuspend	# set host configurations before adding Hosts
		self.addHostlistInit(hostinit)

	def addHostInit(self, IPS, RAM, Disk, Bw, Latency, Powermodel):
		assert len(self.hostlist) < self.hostlimit
		host = Host(len(self.hostlist), IPS, RAM, Disk, Bw, Latency, Powermodel, self, enableSuspend=self.enableHostSuspend)
		self.hostlist.append(host)

	def addHostlistInit(self, hostList):
		assert len(hostList) == self.hostlimit
		for IPS, RAM, Disk, Bw, Latency, Powermodel in hostList:
			self.addHostInit(IPS, RAM, Disk, Bw, Latency, Powermodel)

	def addContainerInit(self, CreationID, CreationInterval, IPSModel, RAMModel, DiskModel, NeighborCIDs=()):
		container = Container(len(self.containerlist), CreationID, CreationInterval, IPSModel, RAMModel, DiskModel, NeighborCIDs, self, HostID = -1)
		self.containerlist.append(container)
		return container

	def addContainerListInit(self, containerInfoList):
		deployed = containerInfoList[:min(len(containerInfoList), self.containerlimit-self.getNumActiveContainers())]
		deployedContainers = []
		if len(deployed) > 0 and len(deployed[0]) == 6:	# container neighbor aware
			for CreationID, CreationInterval, IPSModel, RAMModel, DiskModel, NeighborCIDs in deployed:
				dep = self.addContainerInit(CreationID, CreationInterval, IPSModel, RAMModel, DiskModel, NeighborCIDs)
				deployedContainers.append(dep)
		else:					# container neighbor unaware
			for CreationID, CreationInterval, IPSModel, RAMModel, DiskModel in deployed:
				dep = self.addContainerInit(CreationID, CreationInterval, IPSModel, RAMModel, DiskModel)
				deployedContainers.append(dep)
		self.containerlist += [None] * (self.containerlimit - len(self.containerlist))
		return [container.id for container in deployedContainers]

	def addContainer(self, CreationID, CreationInterval, IPSModel, RAMModel, DiskModel, NeighborCIDs=()):
		# containerAlreadyAdded = False
		# alreadyAddedContainerID = None
		# firstAvailableID = None
		# for i,c in enumerate(self.containerlist):
		# 	if c != None and c.creationID == CreationID:
		# 		containerAlreadyAdded = True
		# 		alreadyAddedContainerID = i
		# 		raise RuntimeError("A container with creationID "+str(creationID)+" is added twice.")
		# 	elif c == None or not c.active and firstAvailableID == None:
		# 		firstAvailableID = i
		# if not containerAlreadyAdded and firstAvailableID != None:
		# 	container = Container(firstAvailableID, CreationID, CreationInterval, IPSModel, RAMModel, DiskModel, self, HostID = -1)
		# 	self.containerlist[firstAvailableID] = container
		# 	return container
		# else:
		# 	raise RuntimeError("Failed to create container with creationID "+CreationID+" since container list is already full.")
		for i,c in enumerate(self.containerlist):
			if c == None or not c.active:
				container = Container(i, CreationID, CreationInterval, IPSModel, RAMModel, DiskModel, NeighborCIDs, self, HostID = -1)
				self.containerlist[i] = container
				return container
			
	def addContainerList(self, containerInfoList):
		deployed = containerInfoList[:min(len(containerInfoList), self.containerlimit-self.getNumActiveContainers())]
		deployedContainers = []
		if len(deployed) > 0 and len(deployed[0]) == 6:	# container neighbor aware
			for CreationID, CreationInterval, IPSModel, RAMModel, DiskModel, NeighborCIDs in deployed:
				dep = self.addContainer(CreationID, CreationInterval, IPSModel, RAMModel, DiskModel, NeighborCIDs)
				deployedContainers.append(dep)
		else:					# container neighbor unaware
			for CreationID, CreationInterval, IPSModel, RAMModel, DiskModel in deployed:
				dep = self.addContainer(CreationID, CreationInterval, IPSModel, RAMModel, DiskModel)
				deployedContainers.append(dep)
		return [container.id for container in deployedContainers]

	def getContainersOfHost(self, hostID):
		containers = []
		for container in self.containerlist:
			if container and container.hostid == hostID:
				containers.append(container.id)
		return containers

	def getContainerByID(self, containerID):
		return self.containerlist[containerID]

	def getContainerByCID(self, creationID):
		for c in self.containerlist + self.inactiveContainers:
			if c and c.creationID == creationID:
				return c

	def getHostByID(self, hostID):
		return self.hostlist[hostID]

	def getCreationIDs(self, migrations, containerIDs):
		creationIDs = []
		for decision in migrations:
			if decision[0] in containerIDs: creationIDs.append(self.containerlist[decision[0]].creationID)
		return creationIDs

	def getPlacementPossible(self, containerID, hostID):
		container = self.containerlist[containerID]
		host = self.hostlist[hostID]
		ipsreq = container.getBaseIPS()
		ramsizereq, ramreadreq, ramwritereq = container.getRAM()
		disksizereq, diskreadreq, diskwritereq = container.getDisk()
		ipsavailable = host.getIPSAvailable()
		ramsizeav, ramreadav, ramwriteav = host.getRAMAvailable()
		disksizeav, diskreadav, diskwriteav = host.getDiskAvailable()
		return (ipsreq <= ipsavailable and \
				ramsizereq <= ramsizeav and \
				# ramreadreq <= ramreadav and \
				# ramwritereq <= ramwriteav and \
				disksizereq <= disksizeav \
				# diskreadreq <= diskreadav and \
				# diskwritereq <= diskwriteav
				)

	def addContainersInit(self, containerInfoListInit):
		self.interval += 1
		for hostID in range(len(self.hostlist)):
			self.hostlist[hostID].updatePowerState()
		deployed = self.addContainerListInit(containerInfoListInit)
		return deployed

	def allocateInit(self, decision):
		migrations = []
		routerBwToEach = self.totalbw / len(decision)
		decision_container_list = [] # (container_id, host_id, container)
		for (cid, hid) in decision:
			container = self.getContainerByID(cid)
			assert container.getHostID() == -1
			if not self.getPlacementPossible(cid, hid):
				# gang scheduling check
				if len(container.neighborCreationIDs) > 0:
					container.initGangSchedulingFail = True
					neighbor_containers = container.getNeighborContainerList()
					for nc in neighbor_containers:
						if nc:
							nc.initGangSchedulingFail = True
			else:
				decision_container_list.append( [cid, hid, container] )
		for cid, hid, container in decision_container_list:
			if not container.initGangSchedulingFail:
				numberAllocToHost = len(self.scheduler.getMigrationToHost(hid, decision))
				allocbw = min(self.getHostByID(hid).bwCap.downlink / numberAllocToHost, routerBwToEach)
				if container and container.getHostID() != hid:
					migrations.append((cid, hid))
				container.allocateAndExecute(hid, allocbw)
			# destroy pointer to this unallocated container as book-keeping is done by workload model
			else: 
				self.containerlist[cid] = None
		return migrations

	def destroyCompletedContainers(self):
		destroyed = []
		for i,container in enumerate(self.containerlist):
			if container and container.getBaseIPS() == 0:
				container.destroy()
				self.containerlist[i] = None
				self.inactiveContainers.append(container)
				destroyed.append(container)
		return destroyed

	def getNumActiveContainers(self):
		num = 0 
		for container in self.containerlist:
			if container and container.active: num += 1
		return num

	def getSelectableContainers(self):
		selectable = []
		for container in self.containerlist:
			if container and container.active and container.getHostID() != -1:
				selectable.append(container.id)
		return selectable

	def addContainers(self, newContainerList):
		self.interval += 1
		for hostID in range(len(self.hostlist)):
			self.hostlist[hostID].updatePowerState()
		destroyed = self.destroyCompletedContainers()
		deployed = self.addContainerList(newContainerList)
		return deployed, destroyed

	def getActiveContainerList(self):
		return [c.getHostID() if c and c.active else -1 for c in self.containerlist]

	def getContainersInHosts(self):
		return [len(self.getContainersOfHost(host)) for host in range(self.hostlimit)]

	def simulationStep(self, decision):
		routerBwToEach = self.totalbw / len(decision) if len(decision) > 0 else self.totalbw
		migrations = []
		containerIDsAllocated = []
		containerMigrationTimes = []
		# try decision scheduling and placement
		for (cid, hid) in decision:
			container = self.getContainerByID(cid)
			currentHostID = self.getContainerByID(cid).getHostID()
			currentHost = self.getHostByID(currentHostID)
			targetHost = self.getHostByID(hid)
			migrateFromNum = len(self.scheduler.getMigrationFromHost(currentHostID, decision))
			migrateToNum = len(self.scheduler.getMigrationToHost(hid, decision))
			allocbw = min(targetHost.bwCap.downlink / migrateToNum, currentHost.bwCap.uplink / migrateFromNum, routerBwToEach)
			placement_possible = self.getPlacementPossible(cid, hid)
			if hid != self.containerlist[cid].hostid and placement_possible:
				migrations.append((cid, hid))
				containerMigrationTimes.append(container.allocate(hid, allocbw))
				containerIDsAllocated.append(cid)
		# check for init gang scheduling failures
		for i,container in enumerate(self.containerlist):
			if container and container.active and len(container.neighborCreationIDs) > 0: 
				if container.hostid == -1 and container.ipsmodel.completedInstructions == 0:
					container.initGangSchedulingFail = True
					container.hostid = -1
				neighbor_containers = container.getNeighborContainerList()
				for nc in neighbor_containers:
					if nc == None:	# neighbor not in containerlist (and cannot be scheduled) because containerlist is overfull
						container.initGangSchedulingFail = True
						container.hostid = -1
						break
					elif nc.initGangSchedulingFail:
						container.initGangSchedulingFail = True
						container.hostid = -1
						break
				if container.initGangSchedulingFail:
					for nc in neighbor_containers:
						if nc:
							nc.initGangSchedulingFail = True
							nc.hostid = -1
							assert nc.ipsmodel.completedInstructions == 0
		# execute for one interval
		init_failed_container_ids = set()
		for i,container in enumerate(self.containerlist):
			if container:
				# gang scheduling check
				if container.initGangSchedulingFail:
					assert container.hostid == -1 and container.active and container.ipsmodel.completedInstructions == 0
					self.containerlist[i] = None
					init_failed_container_ids.add(i)
				# execute scheduled and allocated container
				else:
					if container.hostid != -1:
						if i not in containerIDsAllocated:
							container.execute(0)
						else:
							container.execute(containerMigrationTimes[containerIDsAllocated.index(i)])
					# destroy pointer to unallocated containers as book-keeping is done by workload model
					elif container.active and container.ipsmodel.completedInstructions == 0:
						self.containerlist[i] = None
						init_failed_container_ids.add(i)
		# return final migrations
		migrations = [(cid, hid) for (cid, hid) in migrations if cid not in init_failed_container_ids]
		return migrations