import torch
from torch import nn

# Try to import mamba-ssm (CUDA optimized, 2-3x faster) first
# If it fails, fall back to MiniMamba (pure PyTorch, slower but compatible)
try:
    from mamba_ssm import Mamba
    USING_MAMBA_SSM = True
    print("✓ Using mamba-ssm (CUDA optimized, 2-3x faster)")
except ImportError:
    from minimamba import S6
    from minimamba.config import MambaConfig
    USING_MAMBA_SSM = False
    print("✓ Using MiniMamba (pure PyTorch fallback)")

class MambaDecoder(nn.Module):
    '''
    Defines the Mamba-based decoder for brain-to-text decoding

    This class combines day-specific input layers, stacked Mamba blocks, and an output classification layer.
    Supports both mamba-ssm (CUDA optimized) and MiniMamba (pure PyTorch) implementations.
    '''
    def __init__(self,
                 neural_dim,
                 d_model,
                 n_days,
                 n_classes,
                 n_layers=5,
                 d_state=16,
                 d_conv=4,
                 expand=2,
                 input_dropout=0.0,
                 patch_size=0,
                 patch_stride=0,
                 ):
        '''
        Args:
            neural_dim (int): Number of channels in a single timestep (e.g., 512)
            d_model (int): Model dimension (hidden size), equivalent to n_units in GRU (e.g., 768)
            n_days (int): Number of recording sessions/days in the dataset
            n_classes (int): Number of output classes (phonemes)
            n_layers (int): Number of stacked Mamba blocks
            d_state (int): SSM state expansion factor (typically 16 for Mamba-1)
            d_conv (int): Local convolution width (typically 4)
            expand (int): Block expansion factor (typically 2)
            input_dropout (float): Dropout rate for day-specific input layers
            patch_size (int): Number of timesteps to concatenate in input patching (0 to disable)
            patch_stride (int): Stride for input patching
        '''
        super(MambaDecoder, self).__init__()

        self.neural_dim = neural_dim
        self.d_model = d_model
        self.n_classes = n_classes
        self.n_layers = n_layers
        self.n_days = n_days
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand

        self.input_dropout = input_dropout
        self.patch_size = patch_size
        self.patch_stride = patch_stride

        # Day-specific input layers (same as GRU model)
        self.day_layer_activation = nn.Softsign()

        # Initialize day-specific weights as identity matrices
        self.day_weights = nn.ParameterList(
            [nn.Parameter(torch.eye(self.neural_dim)) for _ in range(self.n_days)]
        )
        self.day_biases = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, self.neural_dim)) for _ in range(self.n_days)]
        )

        self.day_layer_dropout = nn.Dropout(input_dropout)

        # Calculate input size after patching
        self.input_size = self.neural_dim
        if self.patch_size > 0:
            self.input_size *= self.patch_size

        # Project from input size to d_model if they differ
        if self.input_size != self.d_model:
            self.input_projection = nn.Linear(self.input_size, self.d_model)
            nn.init.xavier_uniform_(self.input_projection.weight)
        else:
            self.input_projection = None

        # Create Mamba layers (supports both mamba-ssm and MiniMamba)
        if USING_MAMBA_SSM:
            # Use mamba-ssm (CUDA optimized, 2-3x faster)
            self.mamba_layers = nn.ModuleList([
                Mamba(
                    d_model=self.d_model,
                    d_state=self.d_state,
                    d_conv=self.d_conv,
                    expand=self.expand,
                )
                for _ in range(self.n_layers)
            ])
        else:
            # Use MiniMamba (pure PyTorch fallback)
            mamba_config = MambaConfig(
                d_model=self.d_model,
                n_layer=self.n_layers,
                d_state=self.d_state,
                expand=self.expand,
                d_conv=self.d_conv,
            )
            self.mamba_layers = nn.ModuleList([
                S6(config=mamba_config, layer_idx=i)
                for i in range(self.n_layers)
            ])

        # Layer normalization after each Mamba block (following standard practice)
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(self.d_model)
            for _ in range(self.n_layers)
        ])

        # Output classification head
        self.out = nn.Linear(self.d_model, self.n_classes)
        nn.init.xavier_uniform_(self.out.weight)

        backend = "mamba-ssm (CUDA)" if USING_MAMBA_SSM else "MiniMamba (pure PyTorch)"
        print(f"✓ MambaDecoder initialized with {backend}")
        print(f"  - d_model={d_model}, n_layers={n_layers}, d_state={d_state}")
        print(f"  - d_conv={d_conv}, expand={expand}")

    def forward(self, x, day_idx, states=None, return_state=False):
        '''
        Forward pass through the Mamba decoder

        Args:
            x (tensor): Batch of neural data of shape (batch_size, seq_len, neural_dim)
            day_idx (tensor): List of day indices for each example in the batch
            states (None): Placeholder for compatibility with GRU interface (not used in Mamba)
            return_state (bool): Placeholder for compatibility with GRU interface

        Returns:
            logits (tensor): Output logits of shape (batch_size, seq_len, n_classes)
            (optionally) states: Returns None for compatibility
        '''

        # Apply day-specific transformations
        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)

        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)

        # Apply dropout to day-specific layer output
        if self.input_dropout > 0:
            x = self.day_layer_dropout(x)

        # (Optional) Perform input patching/concatenation
        if self.patch_size > 0:
            x = x.unsqueeze(1)                      # [batch, 1, timesteps, feature_dim]
            x = x.permute(0, 3, 1, 2)               # [batch, feature_dim, 1, timesteps]

            # Extract patches using unfold (sliding window)
            x_unfold = x.unfold(3, self.patch_size, self.patch_stride)  # [batch, feature_dim, 1, num_patches, patch_size]

            # Remove dummy height dimension and rearrange
            x_unfold = x_unfold.squeeze(2)           # [batch, feature_dim, num_patches, patch_size]
            x_unfold = x_unfold.permute(0, 2, 3, 1)  # [batch, num_patches, patch_size, feature_dim]

            # Flatten last two dimensions (patch_size and features)
            x = x_unfold.reshape(x_unfold.size(0), x_unfold.size(1), -1)  # [batch, num_patches, patch_size * feature_dim]

        # Project to d_model if needed
        if self.input_projection is not None:
            x = self.input_projection(x)

        # Pass through stacked Mamba blocks with residual connections and layer norm
        for mamba_layer, layer_norm in zip(self.mamba_layers, self.layer_norms):
            # Mamba block with residual connection
            residual = x
            x = mamba_layer(x)  # S6 layer expects (batch, seq_len, d_model)
            x = layer_norm(x + residual)

        # Output classification
        logits = self.out(x)

        if return_state:
            return logits, None
        else:
            return logits
