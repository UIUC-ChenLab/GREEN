import numpy as np
from simulator.host.Disk import *
from simulator.host.RAM import *
from simulator.host.Bandwidth import *
from metrics.powermodels.PMRaspberryPi import *
from metrics.powermodels.PMB2s import *
from metrics.powermodels.PMB4ms import *
from metrics.powermodels.PMB8ms import *
from metrics.powermodels.PMXeon_X5570 import *
from metrics.powermodels.PMclr320 import *
from metrics.powermodels.PMclc6220 import *

class CloudlabFog():
	def __init__(self, num_hosts):
		self.num_hosts = num_hosts
		self.edge_hosts = round(num_hosts * 0.6)
		self.types = {
			'r320':
				{
					'IPS': 16111*1.89/2,	# Ratio with B8ms from https://www.topcpu.net/en/cpu-c/intel-xeon-e5-2450-vs-intel-xeon-e5-2609
					'RAMSize': 15931,
					'RAMRead': 38.4*1024,
					'RAMWrite': 38.4*1024,
					'DiskSize': 63944,
					'DiskRead': 11.64,
					'DiskWrite': 1.164,
					'BwUp': 10000,
					'BwDown': 10000,
					'Power': 'PMclr320'
				},
			'c6220':
				{
					'IPS': 16111*1.89*1.14, # Ratio with r320 from https://www.topcpu.net/en/gpu-c/intel-xeon-e5-2450-vs-intel-xeon-e5-2650-v2
					'RAMSize': 64341,
					'RAMRead': 59.7*2*1024,
					'RAMWrite': 59.7*2*1024,
					'DiskSize': 63944,
					'DiskRead': 11.64,
					'DiskWrite': 1.164,
					'BwUp': 10000,
					'BwDown': 10000,
					'Power': 'PMclc6220'
				}
 		}

	def generateHosts(self):
		hosts = []
		types = ['r320', 'r320', 'r320', 'r320', 'r320', 'r320', 'c6220', 'c6220', 'c6220', 'c6220'] * 20	# at most 200 servers
		for i in range(self.num_hosts):
			typeID = types[i]
			IPS = self.types[typeID]['IPS']
			Ram = RAM(self.types[typeID]['RAMSize'], self.types[typeID]['RAMRead']*5, self.types[typeID]['RAMWrite']*5)
			Disk_ = Disk(self.types[typeID]['DiskSize'], self.types[typeID]['DiskRead']*5, self.types[typeID]['DiskWrite']*10)
			Bw = Bandwidth(self.types[typeID]['BwUp'], self.types[typeID]['BwDown'])
			Power = eval(self.types[typeID]['Power']+'()')
			Latency = 0.003 if i < self.edge_hosts else 0.076
			hosts.append((IPS, Ram, Disk_, Bw, Latency, Power))
		return hosts