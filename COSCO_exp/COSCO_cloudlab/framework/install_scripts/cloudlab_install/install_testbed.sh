#!/bin/sh

INSTALL_SCRIPTS_PATH="/proj/jw-green-k8s-PG0/Documents/eehc_3/COSCO_exp/COSCO_cloudlab/framework/install_scripts"

# copy ssh key for master to worker login
cp -rf /proj/jw-green-k8s-PG0/Documents/cloudlab-master-scripts/ssh/id_rsa $INSTALL_SCRIPTS_PATH/ssh_keys/id_rsa
cp -rf /proj/jw-green-k8s-PG0/Documents/cloudlab-master-scripts/ssh/id_rsa.pub $INSTALL_SCRIPTS_PATH/ssh_keys/id_rsa.pub
chmod 600 $INSTALL_SCRIPTS_PATH/ssh_keys/id_rsa
chmod 600 $INSTALL_SCRIPTS_PATH/ssh_keys/id_rsa.pub

# install influxdb v1 (ref: https://medium.com/yavar/install-and-setup-influxdb-on-ubuntu-20-04-22-04-3d6e090ec70c)
wget -q https://repos.influxdata.com/influxdata-archive_compat.key
echo '393e8779c89ac8d958f81f942f9ad7fb82a25e133faddaf92e15b16e6ac9ce4c influxdata-archive_compat.key' | sha256sum -c && cat influxdata-archive_compat.key | gpg --dearmor | sudo tee /etc/apt/trusted.gpg.d/influxdata-archive_compat.gpg > /dev/null
echo 'deb [signed-by=/etc/apt/trusted.gpg.d/influxdata-archive_compat.gpg] https://repos.influxdata.com/debian stable main' | sudo tee /etc/apt/sources.list.d/influxdata.list
sudo apt update
# sudo systemctl unmask influxdb
sudo apt install influxdb -y

# install ansible
sudo apt install ansible -y
sudo mkdir /etc/ansible

# install docker
# Add Docker's official GPG key:
sudo apt-get update
sudo apt-get install ca-certificates curl -y
sudo install -m 0755 -d /etc/apt/keyrings -y
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

# Add the repository to Apt sources:
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin -y
sudo docker run hello-world

# install parallel-ssh
sudo apt-get install pssh -y

# install utils for latex on master node
sudo apt install -y texlive-latex-extra texlive-fonts-recommended dvipng cm-super

# parallel-ssh -h ./all_worker_ips -i "apt update && apt install htop -y"
# parallel-ssh -h ./all_worker_ips -i `echo "uname -a"`
# parallel-ssh -h ./all_worker_ips -i `echo "uptime"`
# parallel-ssh -h ./all_worker_ips -i `echo "ps -A -o pcpu | tail -n+2 | paste -sd+ | bc"`


sudo apt install parallel -y
# parallel -k -a ./all_worker_ips ssh {} `echo "hostname; ps -A -o pcpu | tail -n+2 | paste -sd+ | bc"`
# watch 'parallel -k -a ./all_worker_ips ssh {} `echo "ps -A -o pcpu | tail -n+2 | paste -sd+ | bc"`'