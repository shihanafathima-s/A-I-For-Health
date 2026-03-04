import torch
import torch.nn as nn

class ConvLSTM(nn.Module):
    def __init__(self, input_length, num_classes):
        super(ConvLSTM, self).__init__()

        # CNN Feature Extractor
        self.conv1 = nn.Conv1d(2, 32, kernel_size=5)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)

        # Calculate LSTM input size
        dummy = torch.zeros(1, 2, input_length)
        dummy = self.pool(self.relu(self.conv1(dummy)))
        lstm_input_size = dummy.shape[1]

        # LSTM Layer
        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=64,
            num_layers=1,
            batch_first=True
        )

        # Fully Connected Layer
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        # x shape: (batch, 2, signal_length)

        x = self.pool(self.relu(self.conv1(x)))

        # Change shape for LSTM
        x = x.permute(0, 2, 1)

        # LSTM
        x, _ = self.lstm(x)

        # Take last time step
        x = x[:, -1, :]

        # Classification
        x = self.fc(x)

        return x