import torch
import torch.nn as nn


class DeepFusionModel(nn.Module):

    def __init__(
        self,
        market_input_size=16,
        market_hidden_size=64,
        text_input_size=768,
        dropout=0.30
    ):

        super().__init__()

        # =====================================
        # MARKET BRANCH
        # =====================================

        self.market_lstm = nn.LSTM(
            input_size=market_input_size,
            hidden_size=market_hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.market_projection = nn.Sequential(

            nn.Linear(
                market_hidden_size,
                64
            ),

            nn.ReLU(),

            nn.LayerNorm(64),

            nn.Dropout(dropout)
        )


        # =====================================
        # TEXT BRANCH
        # =====================================

        self.text_projection = nn.Sequential(

            nn.Linear(
                text_input_size,
                128
            ),

            nn.ReLU(),

            nn.LayerNorm(128),

            nn.Dropout(dropout),

            nn.Linear(
                128,
                64
            ),

            nn.ReLU(),

            nn.LayerNorm(64)
        )


        # =====================================
        # FUSION
        # =====================================

        self.fusion = nn.Sequential(

            nn.Linear(
                64 + 64,
                64
            ),

            nn.ReLU(),

            nn.LayerNorm(64),

            nn.Dropout(dropout),

            nn.Linear(
                64,
                32
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                32,
                1
            )
        )


    def forward(
        self,
        market_input,
        text_input
    ):

        # =====================================
        # MARKET ENCODING
        # =====================================

        _, (hidden, _) = self.market_lstm(
            market_input
        )

        market_vector = hidden[-1]

        market_vector = (
            self.market_projection(
                market_vector
            )
        )


        # =====================================
        # TEXT ENCODING
        # =====================================

        text_vector = (
            self.text_projection(
                text_input
            )
        )


        # =====================================
        # DEEP FUSION
        # =====================================

        fused = torch.cat(
            [
                market_vector,
                text_vector
            ],
            dim=1
        )

        logits = self.fusion(
            fused
        )

        return logits.squeeze(1)