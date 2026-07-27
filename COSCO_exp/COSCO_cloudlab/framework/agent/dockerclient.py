import logging
import json
import pdb
import sys
import docker
import requests
import configparser
import docker 
import codes
import json
import os, time

# Reference: https://docker-py.readthedocs.io/en/stable/api.html

class DockerClient():
    
    def __init__(self, dockerURL):
        self.dclient = docker.DockerClient(base_url=dockerURL)
        self.dclient1 = docker.APIClient(base_url=dockerURL)
       
    def create(self, config):
        start_time = time.time()
        rc = codes.SUCCESS
        name, image = config["name"], config["image"]
        command = config["command"]
        required_ncpus = config["required_ncpus"]
        network_name = config["network_name"]
        ip_str = config["IP_str"]
        try:
            if network_name != "":
                containerid = self.dclient.containers.run(image=image, 
                    command=command, 
                    nano_cpus=int(required_ncpus)*10**9,
                    network=network_name,
                    networking_config={network_name: self.dclient1.create_endpoint_config(ipv4_address=ip_str)},
                    tty=True, detach=True, name=name)
            else:
                containerid = self.dclient.containers.run(image=image, 
                    command=command, 
                    nano_cpus=int(required_ncpus)*10**9,
                    tty=True, detach=True, name=name)
        except requests.exceptions.ConnectionError as err:
            rc = codes.FAILED
        return rc, json.dumps({"rc": rc})

    def start(self, name):
        rc = codes.SUCCESS
        try:
            self.dclient1.start(name)
        except docker.errors.NotFound as err:
            rc = codes.NOT_FOUND
        except requests.exceptions.ConnectionError as err:
            rc = codes.FAILED
        return rc, json.dumps({"rc": rc})
   
    def stop(self, name):
        rc = codes.SUCCESS
        try:
            self.dclient1.stop(container=containerId)
        except docker.errors.NotFound as err:
            rc = codes.NOT_FOUND
        except requests.exceptions.ConnectionError as err:
            rc = codes.FAILED
        return rc, json.dumps({"rc": rc})
    
    # TODO: return finish time UTC
    def delete(self, name):
        rc = codes.SUCCESS
        try:
            self.dclient1.stop(name)
            self.dclient1.remove_container(name)
        except docker.errors.NotFound as err:
            rc = codes.NOT_FOUND
        except requests.exceptions.ConnectionError as err:
            rc = codes.FAILED
        return rc, json.dumps({"rc": rc})
    
    def listContainers(self):
        containerList = []
        rc = codes.SUCCESS
        try:
            containerList = self.dclient.containers.list()
        except docker.errors.NotFound as err:
            rc = codes.NOT_FOUND
            logging.error(err) 
        except requests.exceptions.ConnectionError as e:
            rc = codes.FAILED
            logging.error(e)
        else: 
            return rc, containerList

    def inspectContainer(self, containerId):
        containerInfo = dict()
        rc = codes.SUCCESS
        try:
            containerInfo = self.dclient1.inspect_container(containerId)
        except docker.errors.NotFound as err:
            rc = codes.NOT_FOUND
            logging.error(err) 
        except requests.exceptions.ConnectionError as e:
            rc = codes.FAILED
            logging.error(e)
        return rc, json.dumps(containerInfo)
    
    def stats(self, containerId):
        rc = codes.SUCCESS
        try:
            data = self.dclient1.stats(container=containerId,decode=None,stream=False)
            # data["progressLog"] = self.dclient.containers.get(containerId).logs().decode("utf-8")
        except docker.errors.NotFound as err:
            rc = codes.NOT_FOUND
        except requests.exceptions.ConnectionError as err:
            rc = codes.FAILED
        return rc, data
    

                                 
