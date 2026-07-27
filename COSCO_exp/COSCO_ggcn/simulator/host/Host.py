from simulator.host.Disk import *
from simulator.host.RAM import *
from simulator.host.Bandwidth import *
import numpy as np

VALID_POWER_STATES = [
	'on', 
	'suspended',
	'suspending',
	'waking_from_suspend'
]
VALID_DESIRED_POWER_STATES = [
	'on',
	'suspended'
]

class Host():
	# IPS = Million Instructions per second capacity 
	# RAM = Ram in MB capacity
	# Disk = Disk characteristics capacity
	# Bw = Bandwidth characteristics capacity
	def __init__(self, ID, IPS, RAM, Disk, Bw, Latency, Powermodel, Environment, checkCaps=False, 
			enableSuspend=False, wakeFromSuspendSeconds=10, onToSuspendSeconds=0, 
			wakeFromSuspendCPUPerc=100, onToSuspendCPUPerc=0, suspendedWatts=28.1):
		self.id = ID
		self.ipsCap = IPS
		self.ramCap = RAM
		self.diskCap = Disk
		self.bwCap = Bw
		self.latency = Latency
		self.powermodel = Powermodel
		self.powermodel.allocHost(self)
		self.powermodel.host = self
		self.env = Environment
		self.checkCaps = checkCaps
		# powerState-related settings
		self.__powerState = 'on'
		self.enableSuspend = enableSuspend
		if self.enableSuspend:
			self.__powerState = 'suspended'
		self.lastSetPowerStateInterval = self.env.interval
		self.wakeFromSuspendSeconds, self.onToSuspendSeconds = wakeFromSuspendSeconds, onToSuspendSeconds
		self.wakeFromSuspendCPUPerc, self.onToSuspendCPUPerc = wakeFromSuspendCPUPerc, onToSuspendCPUPerc
		self.suspendedWatts = suspendedWatts	# power consumption at suspended state

	def getPower(self):
		if self.__powerState == 'on':
			return self.powermodel.power()
		elif self.__powerState == 'suspended':
			return self.suspendedWatts
		elif self.__powerState == 'suspending':
			return self.getSuspendingPower()
		elif self.__powerState == 'waking_from_suspend':
			return self.getWakingPower()
		else:
			raise RuntimeError('Power state: '+self.__powerState+' is not implemented!')

	def getTemp(self):
		return self.powermodel.temperature()

	def getPowerFromIPS(self, ips):
		# only used for power estimation, for simulated power usage please call self.getPower().
		return self.powermodel.powerFromCPU(min(100, 100 * (ips / self.ipsCap)))

	def getCPU(self):
		if self.__powerState not in ['on', 'waking_from_suspend']:
			return 0
		ips = self.getApparentIPS()
		return 100 * (ips / self.ipsCap)

	def getBaseIPS(self):
		if self.__powerState not in ['on', 'waking_from_suspend']:
			return 0
		# Get base ips count as sum of min ips of all containers
		ips = 0
		containers = self.env.getContainersOfHost(self.id)
		for containerID in containers:
			ips += self.env.getContainerByID(containerID).getBaseIPS()
		if self.checkCaps:
			try:
				assert ips <= self.ipsCap or np.isclose(ips, self.ipsCap)
			except:
				print('host error detected in getBaseIPS: ips:', ips, ', ipsCap:', self.ipsCap)
		return ips

	def getApparentIPS(self):
		if self.__powerState not in ['on', 'waking_from_suspend']:
			return 0
		# Give containers remaining IPS for faster execution
		ips = 0
		containers = self.env.getContainersOfHost(self.id)
		for containerID in containers:
			ips += self.env.getContainerByID(containerID).getApparentIPS()
		if self.checkCaps:
			assert ips <= self.ipsCap or np.isclose(ips, self.ipsCap), print('host error detected in getApparentIPS: ips:', ips, ', ipsCap:', self.ipsCap)
		return int(ips)

	def getIPSAvailable(self):
		# IPS available is ipsCap - baseIPS
		# When containers allocated, existing ips can be allocated to
		# the containers
		return self.ipsCap - self.getBaseIPS()

	def getCurrentRAM(self):
		if self.__powerState not in ['on', 'waking_from_suspend']:
			return 0, 0, 0
		size, read, write = 0, 0, 0
		containers = self.env.getContainersOfHost(self.id)
		for containerID in containers:
			s, r, w = self.env.getContainerByID(containerID).getRAM()
			size += s; read += r; write += w
		if self.checkCaps:
			assert size <= self.ramCap.size or np.isclose(size, self.ramCap.size), print('host error detected in getCurrentRAM: size:', size, ', cap size:', self.ramCap.size)
			assert read <= self.ramCap.read or np.isclose(read, self.ramCap.read), print('host error detected in getCurrentRAM: read:', read, ', cap read:', self.ramCap.read)
			assert write <= self.ramCap.write or np.isclose(write, self.ramCap.write), print('host error detected in getCurrentRAM: write:', write, ', cap write:', self.ramCap.write)
		return size, read, write

	def getRAMAvailable(self):
		size, read, write = self.getCurrentRAM()
		return self.ramCap.size - size, self.ramCap.read - read, self.ramCap.write - write

	def getCurrentDisk(self):
		if self.__powerState not in ['on', 'waking_from_suspend']:
			return 0, 0, 0
		size, read, write = 0, 0, 0
		containers = self.env.getContainersOfHost(self.id)
		for containerID in containers:
			s, r, w = self.env.getContainerByID(containerID).getDisk()
			size += s; read += r; write += w
		if self.checkCaps:
			assert size <= self.diskCap.size or np.isclose(size, self.diskCap.size), print('host error detected in getCurrentDisk: size:', size, ', cap size:', self.diskCap.size)
			assert read <= self.diskCap.read or np.isclose(read, self.diskCap.read), print('host error detected in getCurrentDisk: read:', read, ', cap read:', self.diskCap.read)
			assert write <= self.diskCap.write or np.isclose(write, self.diskCap.write), print('host error detected in getCurrentDisk: write:', write, ', cap write:', self.diskCap.write)
		return size, read, write

	def getDiskAvailable(self):
		size, read, write = self.getCurrentDisk()
		return self.diskCap.size - size, self.diskCap.read - read, self.diskCap.write - write

	def setPowerState(self, desiredPowerState):
		# return True on successful powerState update, if not successful return False.
		assert self.enableSuspend == True, 'Host power state control (suspend) is not enabled!'
		if desiredPowerState not in VALID_DESIRED_POWER_STATES:
			raise RuntimeError('Power state '+desiredPowerState+' is not in '+str(VALID_DESIRED_POWER_STATES))
		if desiredPowerState in ['suspending', 'waking_from_suspend']:
			# cannot update powerState during suspending or waking_from_suspend,
			# need to wait until host turns to suspended state or on state.
			return False
		elif desiredPowerState == 'on' and self.__powerState == 'suspended':
			self.__powerState = 'waking_from_suspend'
			self.lastSetPowerStateInterval = self.env.interval
			return True
		elif desiredPowerState == 'suspended' and self.__powerState == 'on':
			self.__powerState = 'suspending'
			self.lastSetPowerStateInterval = self.env.interval
			containerIDs = self.env.getContainersOfHost(self.id)
			for containerID in containerIDs:
				self.env.getContainerByID(containerID).hostid = -1
			return True
		else:
			assert desiredPowerState == self.__powerState, print(desiredPowerState, self.__powerState, self.env.interval, self.lastSetPowerStateInterval)
			return True

	def getPowerState(self):
		return self.__powerState

	def updatePowerState(self):
		# need to update power state whenever the environment interval increments
		if not self.enableSuspend:
			return
		if self.__powerState not in VALID_DESIRED_POWER_STATES and self.lastSetPowerStateInterval < self.env.interval:
			if self.__powerState == 'suspending':
				self.__powerState = 'suspended'
			elif self.__powerState == 'waking_from_suspend':
				self.__powerState = 'on'
			else:
				raise RuntimeError('Power State cannot be updated from '+str(self.__powerState))
			
	def getSuspendingPower(self):
		assert self.onToSuspendSeconds >= 0
		assert self.onToSuspendSeconds <= self.env.intervaltime
		time_frac_suspending = self.onToSuspendSeconds / self.env.intervaltime
		time_frac_suspended = (self.env.intervaltime - self.onToSuspendSeconds) / self.env.intervaltime
		power_suspending = self.powermodel.powerFromCPU(self.onToSuspendCPUPerc) * time_frac_suspending
		power_suspended = self.suspendedWatts * time_frac_suspended
		return power_suspending + power_suspended
	
	def getWakingPower(self):
		assert self.wakeFromSuspendSeconds >= 0
		assert self.wakeFromSuspendSeconds <= self.env.intervaltime
		time_frac_waking = self.wakeFromSuspendSeconds / self.env.intervaltime
		time_frac_waked = (self.env.intervaltime - self.wakeFromSuspendSeconds) / self.env.intervaltime
		power_waking = self.powermodel.powerFromCPU(self.wakeFromSuspendCPUPerc) * time_frac_waking
		power_waked = self.powermodel.power() *time_frac_waked
		return power_waking + power_waked
	

