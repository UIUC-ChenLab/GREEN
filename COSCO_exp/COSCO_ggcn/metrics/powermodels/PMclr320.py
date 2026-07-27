from .PM import *
import math

# The power model taken from Huawei Technologies Co., Ltd RH2285 V2, only one of two CPU sockets is included.
# The data is accessed from https://www.spec.org/power_ssj2008/results/res2012q2/power_ssj2008-20120515-00466.html

class PMclr320(PM):
	def __init__(self):
		super().__init__()
		self.powerlist = [26.7, 37.8, 42.3, 46.8, 51.5, 55.5, 63.5, 72.5, 83.5, 100.5, 115.5]

	# cpu consumption in 100
	def power(self):
		cpu = self.host.getCPU()
		index = math.floor(cpu / 10)
		left = self.powerlist[index]
		right = self.powerlist[index + 1 if cpu%10 != 0 else index]
		alpha = (cpu / 10) - index
		return alpha * right + (1 - alpha) * left
