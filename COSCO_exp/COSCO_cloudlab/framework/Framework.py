from framework.node.Node import *
from framework.task.Task import *
from framework.server.controller import *
from time import time, sleep
from pdb import set_trace as bp
import multiprocessing
from joblib import Parallel, delayed
import docker, ipaddress

num_cores = multiprocessing.cpu_count()
dockerURL = 'unix://var/run/docker.sock'

class Framework():
	# Total power in watt
	# Total Router Bw
	# Interval Time in seconds
	def __init__(self, Scheduler, ContainerLimit, IntervalTime, hostinit, database, env, logger, TotalPower=1000, RouterBw=10000, DockerOverlayNetwork="olnet1"):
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
		self.db = database
		self.inactiveContainers = []
		self.logger = logger
		self.stats = None
		self.environment = env
		self.dockerClient = docker.DockerClient(base_url=dockerURL)
		# self.dockerAPIclient = docker.APIClient(base_url=dockerURL)
		self.overlayNetwork  = self.dockerClient.networks.list(names=DockerOverlayNetwork)[0]
		# ref: https://www.reddit.com/r/docker/comments/84k6qb/why_does_docker_block_first_8_addresses_in/
		self.nextContainerIP = ipaddress.IPv4Address(self.overlayNetwork.attrs["IPAM"]["Config"][0]["Gateway"]) + 8 + 256
		self.controller = RequestHandler(self.db, self)
		self.addHostlistInit(hostinit)
		self.globalStartTime = time()
		self.intervalAllocTimings = []
	
	def addHostInit(self, IP, IPS, RAM, Disk, Bw, Powermodel, Metadata):
		assert len(self.hostlist) < self.hostlimit
		host = Node(len(self.hostlist),IP,IPS, RAM, Disk, Bw, Powermodel, Metadata, self)
		self.hostlist.append(host)

	def addHostlistInit(self, hostList):
		assert len(hostList) == self.hostlimit
		for IP, IPS, RAM, Disk, Bw, Powermodel, Metadata in hostList:
			self.addHostInit(IP, IPS, RAM, Disk, Bw, Powermodel, Metadata)

	def addContainerInit(self, CreationID, CreationInterval, SLA, Application, NetworkInfo={}):
		container = Task(len(self.containerlist), CreationID, CreationInterval, SLA, Application, self, HostID=None, NetworkInfo=NetworkInfo)
		self.containerlist.append(container)
		return container

	def addContainerListInit(self, containerInfoList):
		deployed = containerInfoList[:min(len(containerInfoList), self.containerlimit-self.getNumActiveContainers())]
		deployedContainers = []
		# add containers from low to high CreationIDs
		for CreationID, CreationInterval, SLA, Application in sorted(deployed, key=lambda x: x[0]):
			_network_info = {}
			if Application["num_containers_per_job"] > 1:
				_container_ip_addr = self.nextContainerIP + Application["job_container_index"]
				assert _container_ip_addr in ipaddress.ip_network(self.overlayNetwork.attrs["IPAM"]["Config"][0]["Subnet"]), print(
					"container IP:", _container_ip_addr, "not in target network subnet:", 
					ipaddress.ip_network(self.overlayNetwork.attrs["IPAM"]["Config"][0]["Subnet"]) )
				_network_info = {self.overlayNetwork.attrs["Name"] : str(_container_ip_addr)}
			dep = self.addContainerInit(CreationID, CreationInterval, SLA, Application, NetworkInfo=_network_info)
			deployedContainers.append(dep)
			if Application["num_containers_per_job"] > 1 and Application["job_container_index"] == Application["num_containers_per_job"]-1:
				# last container in a job processed, (containers already sorted by CreationID), increment next container IP
				self.nextContainerIP += Application["num_containers_per_job"]
		self.containerlist += [None] * (self.containerlimit - len(self.containerlist))
		return [container.id for container in deployedContainers]

	def addContainer(self, CreationID, CreationInterval, SLA, Application, NetworkInfo={}):
		for i,c in enumerate(self.containerlist):
			if c == None or not c.active:
				container = Task(i, CreationID, CreationInterval, SLA, Application, self, HostID=None, NetworkInfo=NetworkInfo)
				self.containerlist[i] = container
				return container

	def addContainerList(self, containerInfoList):
		deployed = containerInfoList[:min(len(containerInfoList), self.containerlimit-self.getNumActiveContainers())]
		deployedContainers = []
		for CreationID, CreationInterval, SLA, Application in sorted(deployed, key=lambda x: x[0]):
			_network_info = {}
			if Application["num_containers_per_job"] > 1:
				_container_ip_addr = self.nextContainerIP + Application["job_container_index"]
				assert _container_ip_addr in ipaddress.ip_network(self.overlayNetwork.attrs["IPAM"]["Config"][0]["Subnet"]), print(
					"container IP:", _container_ip_addr, "not in target network subnet:", 
					ipaddress.ip_network(self.overlayNetwork.attrs["IPAM"]["Config"][0]["Subnet"]) )
				_network_info = {self.overlayNetwork.attrs["Name"] : str(_container_ip_addr)}
			dep = self.addContainer(CreationID, CreationInterval, SLA, Application, NetworkInfo=_network_info)
			deployedContainers.append(dep)
			if Application["num_containers_per_job"] > 1 and Application["job_container_index"] == Application["num_containers_per_job"]-1:
				# last container in a job processed, (containers already sorted by CreationID), increment next container IP
				self.nextContainerIP += Application["num_containers_per_job"]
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
		ramsizereq, _, _ = container.getRAM()
		disksizereq, _, _ = container.getDisk()
		ipsavailable = host.getIPSAvailable()
		ramsizeav, ramreadav, ramwriteav = host.getRAMAvailable()
		disksizeav, diskreadav, diskwriteav = host.getDiskAvailable()
		cpu_used, ram_used, disk_used = host.getResourcesUsed()
		#debug
		# print("host.getResourcesUsed()", host.getResourcesUsed())
		# print('container.application["required_resources"]["ncpus"]', container.application["required_resources"]["ncpus"])
		# print("host.metadata['ncpus']", host.metadata['ncpus'])
		#debug
		return (
				ipsreq <= ipsavailable and \
				ramsizereq <= ramsizeav and \
				disksizereq <= disksizeav and \
				(container.application["required_resources"]["ncpus"] + cpu_used) <= host.metadata['ncpus']*1.4)

	def updateIthUtilizationMetrics(self, i):
		self.hostlist[i].updateUtilizationMetrics()

	def updateAllHostUtilizationMetrics(self):
		Parallel(n_jobs=num_cores, backend='threading')(delayed(self.updateIthUtilizationMetrics)(i) for i in range(len(self.hostlist)))

	def addContainersInit(self, containerInfoListInit):
		self.interval += 1
		deployed = self.addContainerListInit(containerInfoListInit)
		return deployed

	def allocateInit(self, decision):
		start = time()
		migrations = []
		for (cid, hid) in decision:
			container = self.getContainerByID(cid)
			assert container.getHostID() == None and hid != None
			if self.getPlacementPossible(cid, hid):
				migrations.append((cid, hid))
				container.allocateAndExecute(hid)
			# destroy pointer to this unallocated container as book-keeping is done by workload model
			else: 
				self.containerlist[cid] = None
		self.intervalAllocTimings.append(time() - start)
		self.logger.debug("First allocation: "+str(decision))
		self.logger.debug('Interval allocation time for interval '+str(self.interval)+' is '+str(self.intervalAllocTimings[-1]))
		print('Interval allocation time for interval '+str(self.interval)+' is '+str(self.intervalAllocTimings[-1]))
		self.visualSleep(self.intervaltime - self.intervalAllocTimings[-1])
		# for host in self.hostlist:
		# 	host.updateUtilizationMetrics()
		self.updateAllHostUtilizationMetrics()
		return migrations

	def destroyCompletedContainers(self):
		destroyed = []
		for i, container in enumerate(self.containerlist):
			if container and not container.active:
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
		selected = []
		containers = self.db.select("SELECT * FROM CreatedContainers;")
		for container in self.containerlist:
			if container and container.active and container.getHostID() != None:
				selectable.append(container.id)
		print(selectable)
		return selectable

	def addContainers(self, newContainerList):
		self.interval += 1
		destroyed = self.destroyCompletedContainers()
		deployed = self.addContainerList(newContainerList)
		return deployed, destroyed

	def getActiveContainerList(self):
		return [c.getHostID() if c and c.active else None for c in self.containerlist]

	def getContainersInHosts(self):
		return [len(self.getContainersOfHost(host)) for host in range(self.hostlimit)]

	def parallelizedFunc(self, i):
		cid, hid = i
		container = self.getContainerByID(cid)
		if self.containerlist[cid].hostid != None:
			#debug
			pass # disable container migration
			# container.allocateAndrestore(hid)
			#debug
		else:
			container.allocateAndExecute(hid)
		return container

	def visualSleep(self, t):
		total = str(int(t//60))+" min, "+str(t%60)+" sec"
		for i in range(int(t)):
			print("\r>> Interval timer "+str(i//60)+" min, "+str(i%60)+" sec of "+total, end=' ')
			sleep(1)
		sleep(t % 1)
		print()

	def simulationStep(self, decision, allow_migration=True):
		start = time()
		migrations = []
		containerIDsAllocated = []
		# bp()
		print("Decision:", decision)
		for (cid, hid) in decision:
			container = self.getContainerByID(cid)
			currentHostID = self.getContainerByID(cid).getHostID()
			currentHost = None
			if currentHostID != None:
				currentHost = self.getHostByID(currentHostID)
			targetHost = self.getHostByID(hid)
			if self.containerlist[cid].hostid == None and hid != self.containerlist[cid].hostid and self.getPlacementPossible(cid, hid):
				# disable container migration
				containerIDsAllocated.append(cid)
				migrations.append((cid, hid))
		Parallel(n_jobs=num_cores, backend='threading')(delayed(self.parallelizedFunc)(i) for i in migrations)
		for (cid, hid) in decision:
			if self.containerlist[cid] and self.containerlist[cid].hostid == None: self.containerlist[cid] = None
		self.intervalAllocTimings.append(time() - start)
		self.logger.debug("Decision: "+str(decision))
		self.logger.debug('Interval allocation time for interval '+str(self.interval)+' is '+str(self.intervalAllocTimings[-1]))
		print('Interval allocation time for interval '+str(self.interval)+' is '+str(self.intervalAllocTimings[-1]))
		self.visualSleep(max(0, self.intervaltime - self.intervalAllocTimings[-1]))
		# for host in self.hostlist:
		# 	host.updateUtilizationMetrics()
		self.updateAllHostUtilizationMetrics()
		print("Migration:", migrations)
		return migrations
