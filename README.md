### To set up conda environment follow the steps

```
conda create -n rl python=3.11 -y
conda activate rl
pip install "gymnasium[atari]" ale-py autorom[accept-rom-license] swig "gymnasium[box2d]"
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
```
### Code Structure

### Policy Gradient
- ```pg_agent.py```: Has the main implementation of the policy gradient class for both environments
- ```pg_trainer.py```: Training scripts for various experiments (all)
- ```folders```: The plots for various experiment scenarios

### Deep Q Network
- ```mountain_car.py```: Has the main implementation of MLP for MountainCar-v0
- ```pong.py```: Has the main implementation  for ConvNet Pong-v0
- ```folders```: The plots for various experiment scenarios
- ```explore.ipynb```: Exploration of the various environments qn 1.a and 2.a


You can read report [here](report.pdf)