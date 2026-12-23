# NeuralNetwork_DubinsCar
Use PyTorch to learn a non-linear dynamics using fully connected neural networks and then control it to fulfill a certain objective

Dubins Car Dynamics with PyTorch

A small machine learning for control systems project that trains a feedforward neural network to predict the next state of a Dubins car. The script compares a multi-step neural network rollout with the analytical dynamics.

## Files
File | Purpose 

main_DubinsCar.py | Generates data, trains and evaluates the model, and plots trajectories

dynamics.py | Implements the analytical discrete-time car dynamics

dataset.py | Samples states and controls and computes next-state targets

neural_network.py | Defines the feedforward prediction model

regions.py | Defines rectangular state and control regions

plotting.py | Provides environment and trajectory plots


## Model and evaluation

The state is `(x, y, theta)` and the control is `(v, omega)`. The analytical model uses a time step of 0.1 and wraps heading to `[0, 2π)`. The training loss combines squared position errors with a wrapped angular error.

The current split uses 70% for training and 30% for testing, with no validation samples, which can be manually adjusted in the script.

