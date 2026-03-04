import torch
import torch.nn as nn

class CNN1D(nn.Module):
    def __init__(self, input_channels=2, num_classes=3):
        super(CNN1D, self).__init__()

        self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=5)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=5)

        self.fc1 = nn.Linear(64 * 238, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x