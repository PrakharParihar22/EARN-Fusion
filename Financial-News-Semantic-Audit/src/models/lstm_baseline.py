import torch
import torch.nn as nn


class LSTMBaseline(nn.Module):
    def __init__(
        self,
        input_size=16,
        hidden_size=128,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        # Last LSTM layer hidden state
        last_hidden = hidden[-1]

        logits = self.classifier(last_hidden)

        return logits.squeeze(1)