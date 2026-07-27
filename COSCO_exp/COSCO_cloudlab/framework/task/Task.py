from metrics.Disk import *
from metrics.RAM import *
from metrics.Bandwidth import *
from dateutil import parser
from datetime import datetime
import ipaddress
from copy import deepcopy

class Task():
	# IPS = ips requirement
	# RAM = ram requirement in MB
	# Size = container size in MB
	def __init__(self, ID, creationID, creationInterval, sla, application, Framework, HostID=None, NetworkInfo={}):
		self.id = ID
		self.creationID = creationID
		# Initial utilization metrics
		self.ips = 0
		self.ram = RAM(0, 0, 0)
		self.bw = Bandwidth(0, 0)
		self.disk = Disk(0, 0, 0)
		self.sla = sla
		self.hostid = HostID
		self.json_body = {}
		self.env = Framework
		self.createAt = creationInterval
		self.startAt = self.env.interval
		self.lastReadBytes = 0
		self.lastWriteBytes = 0
		self.totalExecTime = 0
		self.totalMigrationTime = 0
		self.active = True
		self.destroyAt = None
		self.application = application
		self.networkInfo = NetworkInfo		 # dict of {container_network_name: container_ip_str}
		# set inter-container job properties
		self.connectedCIDs = []
		self.jobContainerAllIPs = []
		if self.application["num_containers_per_job"] > 1:
			self.connectedCIDs = self._get_connectedCreationIDs(creationID=creationID, application=application)
			self.jobContainerAllIPs = self._get_allIPs(creationID=self.creationID, networkInfo=self.networkInfo, connectedCIDs=self.connectedCIDs)
		self.launchInfo = self._get_launchInfo(application=self.application, networkInfo=self.networkInfo, jobContainerAllIPs=self.jobContainerAllIPs)
		self.execError = ""
		self.containerDBInsert()
		self.containerCreateUTC = datetime.utcnow()


	def _get_connectedCreationIDs(self, creationID, application):
		# creationIDs of other containers/tasks in the same job
		connectedCreationIDs = []
		job_container_index = application["job_container_index"]
		for i in range(application["num_containers_per_job"]):
			if i != job_container_index:
				connectedCreationIDs.append(creationID + i-job_container_index)
		return connectedCreationIDs

	def _get_allIPs(self, creationID, networkInfo, connectedCIDs):
		# return a list of string of IP addresses of all containers in this job
		connectedIPs = []
		all_creationIDs = deepcopy(connectedCIDs)
		all_creationIDs.append(creationID)
		network_name = list(networkInfo.keys())[0]
		_IPaddr = ipaddress.IPv4Address(networkInfo[network_name])
		for cid in sorted(all_creationIDs):
			connectedIPs.append(str( _IPaddr + (int(cid) - creationID) ))
		return connectedIPs

	def _get_launchInfo(self, application, networkInfo, jobContainerAllIPs):
		launch_cmd = application['launch_cmd']
		network_name, ip_str = "", ""
		if application["num_containers_per_job"] > 1:
			# process llama moa jobs, convert cmd with ip options like "--ip_addr_1", "--ip_addr_2", etc.
			ip_cmd_str = " "
			for i in range(len(jobContainerAllIPs)):
				ip_cmd_str = ip_cmd_str + "--ip_addr_" + str(i+1) + " " + jobContainerAllIPs[i] + " "
			launch_cmd = launch_cmd[:launch_cmd.rfind('"')] + ip_cmd_str + launch_cmd[launch_cmd.rfind('"'):]
			network_name = list(networkInfo.keys())[0]
			ip_str = str(ipaddress.IPv4Address(networkInfo[network_name]))
		return {"launch_cmd": launch_cmd, "network_name": network_name, "ip_str": ip_str}

	def containerDBInsert(self):
		# launch_cmd = self.application['launch_cmd']
		# network_name, ip_str = "", ""
		# if self.application["num_containers_per_job"] > 1:
		# 	# process llama moa jobs, convert cmd with ip options like "--ip_addr_1", "--ip_addr_2", etc.
		# 	ip_cmd_str = " "
		# 	for i in range(len(self.jobContainerAllIPs)):
		# 		ip_cmd_str = ip_cmd_str + "--ip_addr_" + str(i+1) + " " + self.jobContainerAllIPs[i] + " "
		# 	launch_cmd = launch_cmd[:launch_cmd.rfind('"')] + ip_cmd_str + launch_cmd[launch_cmd.rfind('"'):]
		# 	network_name = list(self.networkInfo.keys())[0]
		# 	ip_str = str(ipaddress.IPv4Address(self.networkInfo[network_name]))
		self.json_body = {
							"measurement": "CreatedContainers",
							"tags": {
										"container_id": self.id,
										"container_creation_id": self.creationID,
										
									},
							"creation_interval": self.createAt,
							"start_interval": self.startAt,
							"fields":
									{
										"Host_id": self.hostid,
										"name": str(self.creationID)+"_"+str(self.id),
										"image": self.application['image'],
										"Active": self.active,
										"totalExecTime": self.totalExecTime,
										"startAt": self.startAt,
										"createAt": self.createAt,
										"destroyAt": self.destroyAt,
										"IPS": self.ips,
										"SLA": self.sla,
										"RAM_size": self.ram.size,
										"RAM_read": self.ram.read,
										"RAM_write": self.ram.write,
										"DISK_size": self.disk.size,
										"DISK_read": self.disk.read,
										"DISK_write": self.disk.write,
										"required_ncpus" : str(self.application['required_resources']['ncpus']),
										"required_RAM_GB": str(self.application['required_resources']['DRAM(GB)']),
										"required_storage_GB" : str(self.application['required_resources']['storage(GB)']),
										"launch_cmd" : self.launchInfo["launch_cmd"],
										"sla_seconds": str(self.application['sla_seconds']),
										"network_name": self.launchInfo["network_name"],
										"IP_str" : self.launchInfo["ip_str"]
									}
						}
		self.env.db.insert([self.json_body])

	def getBaseIPS(self):
		return self.ips

	def getApparentIPS(self):
		return self.ips

	def getRAM(self):
		return self.ram.size, self.ram.read, self.ram.write

	def getDisk(self):
		return self.disk.size, self.disk.read, self.disk.write

	def getContainerSize(self):
		return self.ram.size

	def getHostID(self):
		return self.hostid

	def getMostRecentHostID(self):
		'''
		If this container haven't been destroyed, return its current host ID, 
			otherwise return its last host ID before it's destroyed.
		'''
		if self.destroyAt != None:
			return self.last_hostid
		else:
			return self.hostid

	def getHost(self):
		return self.env.getHostByID(self.hostid)

	def allocateAndExecute(self, hostID):
		# self.env.logger.debug("Allocating container "+self.json_body['fields']['name']+" to host "+self.env.getHostByID(hostID).ip)
		self.hostid = hostID
		self.json_body["fields"]["Host_id"] = hostID
		_, lastMigrationTime = self.env.controller.create(self.json_body, self.env.getHostByID(self.hostid).ip)
		self.totalMigrationTime += lastMigrationTime
		execTime = self.env.intervaltime - lastMigrationTime
		self.totalExecTime += execTime

	def allocateAndrestore(self, hostID):
		# self.env.logger.debug("Migrating container "+self.json_body['fields']['name']+" from host "+self.getHost().ip+
		# 	" to host "+self.env.getHostByID(hostID).ip)
		cur_host_ip = self.getHost().ip
		self.hostid = hostID
		tar_host_ip = self.getHost().ip
		self.json_body["fields"]["Host_id"] = hostID
		_, checkpointTime = self.env.controller.checkpoint(self.creationID, self.id, cur_host_ip)
		_, migrationTime = self.env.controller.migrate(self.creationID, self.id, cur_host_ip, tar_host_ip)
		restore_app_info = {
			"image"             : self.application["image"],
			"required_resources": self.application["required_resources"],
			"launch_cmd"        : self.launchInfo["launch_cmd"],
			"network_name"      : self.launchInfo["network_name"],
			"IP_str"            : self.launchInfo["ip_str"] 
		}
		_, restoreTime = self.env.controller.restore(self.creationID, self.id, restore_app_info, tar_host_ip)
		lastMigrationTime = checkpointTime + migrationTime + restoreTime
		self.totalMigrationTime += lastMigrationTime
		execTime = self.env.intervaltime - lastMigrationTime
		self.totalExecTime += execTime
		
	def destroy(self):
		assert not self.active
		rc = self.env.controller.destroy(self.json_body, self.getHost().ip)
		# query = "DELETE FROM CreatedContainers WHERE creation_id="+"'"+str(self.creationID)+"'"+";"
		# self.env.db.delete_measurement(query)
		self.json_body["tags"]["active"] = False
		self.json_body["fields"]["Host_id"] = None
		self.destroyAt = self.env.interval
		self.last_hostid = self.hostid
		self.hostid = None

	def updateUtilizationMetrics(self, data):
		if self.getHostID() == None:
			self.ips = 0.0
			self.ram.read = 0.0
			self.ram.write = 0.0
			self.disk.read = 0.0
			self.disk.write = 0.0
		else:
			self.ips = data['cpu'] * self.getHost().ipsCap / 100
			self.ram.size = data['memory'] * self.getHost().ramCap.size / 100
			if self.lastReadBytes != 0:
				self.ram.read = (data['read_bytes'] - self.lastReadBytes) / (1024 * 1024 * self.env.intervaltime)
				self.ram.write = (data['write_bytes'] - self.lastWriteBytes) / (1024 * 1024 * self.env.intervaltime)
				self.disk.read = (data['read_bytes'] - self.lastReadBytes) / (1024 * 1024 * self.env.intervaltime)
				self.disk.write = (data['write_bytes'] - self.lastWriteBytes) / (1024 * 1024 * self.env.intervaltime)
		self.lastReadBytes = data['read_bytes']	
		self.lastWriteBytes = data['write_bytes']
		self.disk.size = float(data['disk'][:-1]) if data['disk'][-1] == 'M' else 1024 * float(data['disk'][:-1])
		self.bw.downlink = data['bw_down']
		self.bw.uplink = data['bw_up']
		self.active = data['running']
		if not self.active:
			finished_at = parser.parse(data['finished_at']).replace(tzinfo=None)
			now = datetime.utcnow()
			# self.totalExecTime -= abs((now - finished_at).total_seconds())
			#debug
			self.totalExecTime = (finished_at - self.containerCreateUTC).total_seconds()
			assert self.totalExecTime > 0, print("after now-finished_at calibration, totalExecTime of container (CID):", 
				self.creationID, "is", self.totalExecTime, "\ndata:", data, "now:", now, "finished_at:", finished_at)
			#debug 
			self.execError = data['error']