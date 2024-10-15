Install conda: 
```
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

the follow the steps and type yes if needed.


clone the fin-llm repo and create the environment from environment.yml,
```
conda env create -f environment.yml
conda activate finenv
jupyter lab
```

In a new terminal session, put in this to start the tunnel, the port number might not be 8888, it should be the one shown after jupyter lab output.
```
ssh -L 8888:localhost:8888 your_rcs@tf02.cs.rpi.edu
```

Click on the link to open jupyter lab. In the jupyter lab terminal, also activate the environment.

```
conda activate finenv
```

