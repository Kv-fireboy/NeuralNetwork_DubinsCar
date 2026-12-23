import torch.nn as nn

class NeuralNetworkDynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(5, 32),           # 5 input: 3 state values (x_pos, y_pos, heading theta) + 2 control values (velocity, steering omega)
            nn.ReLU(),                  # ReLu activation function
            nn.Linear(32, 64),          # Each layer 32 hidden neurons
            nn.ReLU(),
            nn.Linear(64, 128),          
            nn.ReLU(),
            nn.Linear(128, 256),          
            nn.ReLU(),
            nn.Linear(256, 3),           # target is next state -> 3 output values
        )

    def forward(self, inputs):          # Dense feedforward (plain MPL), because shallow network for small problem
        return self.linear_relu_stack(inputs)


