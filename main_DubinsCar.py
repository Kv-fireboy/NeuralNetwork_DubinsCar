import math
import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt

from regions import HyperRectangle
from plotting import plot_environment, plot_position_trajectories

from dynamics import DubinsCar
from dataset import Dataset
from neural_network import NeuralNetworkDynamics

torch.manual_seed(0)

# State support x_t [-3, 3]x[-3, -3]x[0, 2pi], and a control support u_t = (v_t, omega_t) [-1, 1]x[-0.4, 0.4]
safe_set = HyperRectangle(torch.tensor([-3.0, -3.0, 0.0]), torch.tensor([3.0, 3.0, 2 * math.pi]))
control_support = HyperRectangle(torch.tensor([-1.0, -0.4]), torch.tensor([1.0, 0.4]))

# Generate dataset
N = 10000
oracle = DubinsCar(tau=0.1)
dataset = Dataset(dynamics=oracle, state_support=safe_set, control_support=control_support, dataset_size=N)

X = dataset.data.extended_input # (N, 5)
y = dataset.data.output # (N, 3)

# Split X and y into train and test data
N_train = int(0.7 * N)
N_test = int(0.3*N)
N_validation = int(0.0*N)

# Randomly assign each observation to exactly one split
indices = torch.randperm(N)
train_indices = indices[:N_train]       # 0-100 training data
test_indices = indices[N_train:N_train+N_test]  # 100-120 test data
validation_indices = indices[N_train+N_test:]

X_train, y_train = X[train_indices], y[train_indices]
X_test, y_test = X[test_indices], y[test_indices]
X_val, y_val = X[validation_indices], y[validation_indices]

# Build Neutral Network
net = NeuralNetworkDynamics()
print(sum(p.numel() for p in net.parameters()))  # should print 4739

# Loss function
# loss_func = nn.MSELoss()    # MSE loss function best for regression, as it is mapping each state&control input to the next state
def loss_func(pred, target):    # Heading [0, 2pi] is input, 0 and 2pi is same direction, but MSE would treat them as far apart, so have to code own loss function
    position_error = (pred[..., :2] - target[..., :2]).square() # Square like RMS s.t. no negative values
    angle_delta = pred[..., 2] - target[..., 2]
    angle_error = torch.atan2(torch.sin(angle_delta), torch.cos(angle_delta)).square()
    return torch.cat((position_error, angle_error.unsqueeze(-1)), dim=-1).mean()    # unsqueeze

# Optimizer for gradietn descent
optimizer = optim.Adam(net.parameters(), lr=0.0001)     # low learning rate chosen, because jumped a lot at high epoch numbers

net.train() # Set network to training mode

def train_loop(X_train, y_train, X_val, y_val, net, loss_func, optimizer, epochs=2500, batch_size=256):
    training_losses_list = []
    validation_losses_list = []
    n_samples = X_train.shape[0]                # amount of training points

    for epoch in range(epochs):
        net.train()                             # set network to training mode
        indices = torch.randperm(n_samples)     # random ordering of the sample indices for each epoch, such that network doesnt see data in same order each time

        for start in range(0, n_samples, batch_size):           # trains only on (batch_size) number of samples per time, total samples is n_samples
            batch_indices = indices[start:start + batch_size]   # steps through the shuffled indices (batch_size) at a time. If n_samples isn't divisible by (batch_size), the last batch is just smaller
            predictions = net(X_train[batch_indices])                 # 1. forward pass
            loss = loss_func(predictions, y_train[batch_indices])     # 2. measure the error

            optimizer.zero_grad()                               # 3. clear old gradients
            loss.backward()                                     # 4. backpropagation
            optimizer.step()                                    # 5. update the weights

        net.eval()                                      # set to evaluation mode
        with torch.no_grad():                           # don't change weights
            training_loss = loss_func(net(X_train), y_train).item()    # .item() turn 1-element tensor into float, get thing out of tensor
        training_losses_list.append(training_loss)                       # append losses to list

        with torch.no_grad():
            validation_loss = loss_func(net(X_val), y_val).item()
        validation_losses_list.append(validation_loss)        

    net.train()
    plt.figure(figsize=(7, 4))
    plt.semilogy(range(1, epochs + 1), training_losses_list)
    plt.semilogy(range(1, epochs + 1), validation_losses_list)
    plt.xlabel("Epoch")
    plt.ylabel("Training loss (MSE)")
    plt.title("Training loss over epochs")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    return training_loss

train_losses = train_loop(X_train, y_train, X_val, y_val, net, loss_func, optimizer)

# Test model to see loss on testing set
net.eval() # Set model to evaluation mode
with torch.no_grad(): # Only build forward graph => faster
    y_test_pred = net(X_test)

loss_test = loss_func(y_test_pred, y_test)      # Difference between predicted and actual y_test
print('Loss on testing set:', loss_test.item())

# Visualise predictions from the NN
x0 = torch.tensor([-2.5, -2.5, 0.0])    # starting state (x, y, θ): the bottom-left corner of the safe set
u_sequence = torch.tensor([[0.1, 0.5], [0.3, 0.7], [0.5, 0.9], [0.7, 1.1], [0.9, 1.1], [1.1, 1.1], [1.3, 0.9], [1.5, 0.7], [1.5, 0.5], [1.5, 0.5], [1.5, 0.5], [1.5, 0.5], [1.5, 0.5],
                           [1.3, 0.1], [1.1, -0.3], [0.9, -0.5], [0.7, -0.7], [0.5, -1.0], [0.5, -1.0], [0.5, -1.0]])   # Dubins settings speed, turn rate, 20 control inputs

# Store each trajectory, starting with the shared initial state. 2 separate state trackers and 2 trajectory lists
traj_nn = [x0.clone()]
traj_oracle = [x0.clone()]
x_nn = x0.clone()
x_oracle = x0.clone()

# Run without calculating gradients or updating the network.
net.eval()
with torch.no_grad():
    for u in u_sequence:
        nn_input = torch.cat((x_nn, u))         # The network takes the current state and control as one 5D input
        x_nn = net(nn_input)
        x_nn = x_nn.clone()                     # Keep the predicted heading in the same range as the oracle
        x_nn[2] = torch.remainder(x_nn[2], 2 * math.pi)

        # True path (oracle) from oracle - dynamics.py
        x_oracle = oracle.forward(x_oracle, u)  # Advance the reference trajectory by 1 using the true dynamics
        traj_nn.append(x_nn.clone())            # Save both states so the starting point and every next state are plotted
        traj_oracle.append(x_oracle.clone())

# Compare the car positions predicted by the NN and the oracle.
plot_position_trajectories(torch.stack(traj_nn), torch.stack(traj_oracle))