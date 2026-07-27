import os

EPOCHS = 11
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), '..', 'checkpoints')

POPULATION_SIZE = 100
Coeff_Energy = 0.8
Coeff_Latency = 0.2

UCB_K = 5

N_TIMESEPS = 2
