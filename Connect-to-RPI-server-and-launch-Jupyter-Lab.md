### Connect using SSH
To connect to the server using ssh:
```
ssh your_rcs@tf02.cs.rpi.edu
```

### Setup the environment for the first time
When you use the server the first time, you would need to install conda, clone the repo and install the environment. 
```
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

clone the fin-llm repo and create the environment from environment.yml,
```
conda env create -f environment.yml
conda activate finenv
jupyter lab
```

### Using Jupyter lab
If you are using the server after setup are done before, activate the environment and launch jupyter lab
```
conda activate finenv
jupyter lab
```

In a new local terminal session, put in this to start the tunnel, the port number might not be 8888, it should be the one shown after jupyter lab output.
```
ssh -L 8888:localhost:8888 your_rcs@tf02.cs.rpi.edu
```

Click on the link to open jupyter lab. In the jupyter lab terminal, also activate the environment.


