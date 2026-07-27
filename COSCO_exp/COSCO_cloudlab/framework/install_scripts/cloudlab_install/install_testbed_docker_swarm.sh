#!/bin/sh

INSTALL_SCRIPTS_PATH="/proj/jw-green-k8s-PG0/Documents/eehc_3/COSCO_exp/COSCO_cloudlab/framework/install_scripts"

# install and configure htop on all nodes
sudo apt install -y htop
mkdir -p /root/.config/htop/
cp $INSTALL_SCRIPTS_PATH/cloudlab_install/htoprc $HOME/.config/htop/htoprc
parallel-ssh -h ./all_worker_ips -i "apt update && apt install htop -y"
parallel-ssh -h ./all_worker_ips -i "mkdir -p /root/.config/htop/"
parallel-scp -h ./all_worker_ips -l root -o $HOME/Documents/parallelssh/tmpoutputs -e $HOME/Documents/parallelssh/tmperrors $INSTALL_SCRIPTS_PATH/cloudlab_install/htoprc $HOME/.config/htop/htoprc


# configure docker swarm
docker swarm init --advertise-addr 10.10.1.1:2377
parallel-ssh -h ./all_worker_ips -i "docker swarm join --token `docker swarm join-token worker -q` 10.10.1.1:2377"
docker network create -d overlay olnet1 --attachable --subnet 10.0.0.0/16 --ip-range 10.0.0.0/16 --gateway 10.0.0.1

# parallel-ssh -h ./all_worker_ips -i "apt install linux-tools-5.15.0-160-generic -y"