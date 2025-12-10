"""
Improved Mamba decoder variants for brain-to-text decoding.

Two variants:
1. MambaDecoderWithInitState - Adds learnable initial state via prefix tokens
2. BidirectionalMambaDecoder - Bidirectional processing for better context

Both variants maintain CUDA kernel compatibility by keeping the core Mamba
forward pass unchanged.
"""

import torch
from torch import nn

try:
    from mamba_ssm import Mamba
    USING_MAMBA_SSM = True
    print("Using mamba-ssm (CUDA optimized)")
except ImportError:
    from minimamba import S6
    from minimamba.config import MambaConfig
    USING_MAMBA_SSM = False
    print("Using MiniMamba (pure PyTorch fallback)")


class MambaDecoderWithInitState(nn.Module):
    """
    Mamba decoder with learnable initial state.

    Implements learnable initial state by prepending learnable "prefix" tokens
    to the input sequence. This allows the SSM to start from a learned state
    rather than zero, similar to GRU's learnable h0.

    The prefix tokens are processed by the Mamba layers, establishing the
    internal SSM state before the actual input sequence is processed.
    After processing, the prefix positions are removed from the output.

    This approach maintains full CUDA kernel compatibility since we don't
    modify the Mamba forward pass - we just change the input.
    """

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
                 n_prefix_tokens=4,  # Number of learnable prefix tokens
                 ):
        super(MambaDecoderWithInitState, self).__init__()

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
        self.n_prefix_tokens = n_prefix_tokens

        # Day-specific input layers
        self.day_layer_activation = nn.Softsign()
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

        # Input projection
        if self.input_size != self.d_model:
            self.input_projection = nn.Linear(self.input_size, self.d_model)
            nn.init.xavier_uniform_(self.input_projection.weight)
        else:
            self.input_projection = None

        # Learnable prefix tokens (similar to GRU's h0)
        # Shape: [1, n_prefix_tokens, d_model]
        self.prefix_tokens = nn.Parameter(
            torch.zeros(1, n_prefix_tokens, d_model)
        )
        nn.init.xavier_uniform_(self.prefix_tokens)

        # Create Mamba layers
        if USING_MAMBA_SSM:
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

        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(self.d_model)
            for _ in range(self.n_layers)
        ])

        # Output head
        self.out = nn.Linear(self.d_model, self.n_classes)
        nn.init.xavier_uniform_(self.out.weight)

        print(f"MambaDecoderWithInitState initialized")
        print(f"  - d_model={d_model}, n_layers={n_layers}, d_state={d_state}")
        print(f"  - n_prefix_tokens={n_prefix_tokens} (learnable initial state)")

    def forward(self, x, day_idx, states=None, return_state=False):
        batch_size = x.shape[0]

        # Apply day-specific transformations
        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)

        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)

        if self.input_dropout > 0:
            x = self.day_layer_dropout(x)

        # Input patching
        if self.patch_size > 0:
            x = x.unsqueeze(1)
            x = x.permute(0, 3, 1, 2)
            x_unfold = x.unfold(3, self.patch_size, self.patch_stride)
            x_unfold = x_unfold.squeeze(2)
            x_unfold = x_unfold.permute(0, 2, 3, 1)
            x = x_unfold.reshape(x_unfold.size(0), x_unfold.size(1), -1)

        # Project to d_model
        if self.input_projection is not None:
            x = self.input_projection(x)

        # Prepend learnable prefix tokens
        # This establishes initial SSM state through the prefix processing
        prefix = self.prefix_tokens.expand(batch_size, -1, -1)
        x = torch.cat([prefix, x], dim=1)  # [batch, n_prefix + seq_len, d_model]

        # Pass through Mamba blocks
        for mamba_layer, layer_norm in zip(self.mamba_layers, self.layer_norms):
            residual = x
            x = mamba_layer(x)
            x = layer_norm(x + residual)

        # Remove prefix tokens from output
        x = x[:, self.n_prefix_tokens:, :]

        # Output classification
        logits = self.out(x)

        if return_state:
            return logits, None
        return logits


class BidirectionalMambaDecoder(nn.Module):
    """
    Bidirectional Mamba decoder for brain-to-text decoding.

    Uses two separate Mamba stacks:
    - Forward stack: processes sequence left-to-right
    - Backward stack: processes sequence right-to-left

    The outputs are combined via concatenation and projection.

    This allows the model to use both past and future context for each
    prediction, which can significantly improve sequence decoding accuracy.

    Both stacks use the fused CUDA kernels - the backward stack simply
    processes a flipped version of the input.
    """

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
        super(BidirectionalMambaDecoder, self).__init__()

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

        # Day-specific input layers (shared between directions)
        self.day_layer_activation = nn.Softsign()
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

        # Input projection
        if self.input_size != self.d_model:
            self.input_projection = nn.Linear(self.input_size, self.d_model)
            nn.init.xavier_uniform_(self.input_projection.weight)
        else:
            self.input_projection = None

        # Forward Mamba stack
        if USING_MAMBA_SSM:
            self.forward_mamba_layers = nn.ModuleList([
                Mamba(
                    d_model=self.d_model,
                    d_state=self.d_state,
                    d_conv=self.d_conv,
                    expand=self.expand,
                )
                for _ in range(self.n_layers)
            ])
            self.backward_mamba_layers = nn.ModuleList([
                Mamba(
                    d_model=self.d_model,
                    d_state=self.d_state,
                    d_conv=self.d_conv,
                    expand=self.expand,
                )
                for _ in range(self.n_layers)
            ])
        else:
            mamba_config = MambaConfig(
                d_model=self.d_model,
                n_layer=self.n_layers,
                d_state=self.d_state,
                expand=self.expand,
                d_conv=self.d_conv,
            )
            self.forward_mamba_layers = nn.ModuleList([
                S6(config=mamba_config, layer_idx=i)
                for i in range(self.n_layers)
            ])
            self.backward_mamba_layers = nn.ModuleList([
                S6(config=mamba_config, layer_idx=i)
                for i in range(self.n_layers)
            ])

        # Layer normalization for each direction
        self.forward_layer_norms = nn.ModuleList([
            nn.LayerNorm(self.d_model)
            for _ in range(self.n_layers)
        ])
        self.backward_layer_norms = nn.ModuleList([
            nn.LayerNorm(self.d_model)
            for _ in range(self.n_layers)
        ])

        # Combine forward and backward outputs
        self.combine_projection = nn.Linear(self.d_model * 2, self.d_model)
        # Initialize to give equal weight to forward and backward streams
        # This ensures both directions contribute equally at the start
        self._init_combine_projection_balanced()

        # Output head
        self.out = nn.Linear(self.d_model, self.n_classes)
        nn.init.xavier_uniform_(self.out.weight)

        print(f"BidirectionalMambaDecoder initialized")
        print(f"  - d_model={d_model}, n_layers={n_layers}, d_state={d_state}")
        print(f"  - Equal gradient flow initialization for forward/backward streams")
        print(f"  - Total params: ~2x standard Mamba (separate forward/backward stacks)")

    def _init_combine_projection_balanced(self):
        """
        Initialize combine_projection to ensure equal gradient flow through
        forward and backward paths.

        The key insight: if we initialize with identity-like weights for both
        halves (scaled by 0.5), the output will average both streams and
        gradients will flow equally to both directions.
        """
        with torch.no_grad():
            # Initialize forward half (first d_model columns) with scaled identity
            # Initialize backward half (last d_model columns) with scaled identity
            # This ensures output = 0.5 * forward + 0.5 * backward initially
            nn.init.zeros_(self.combine_projection.weight)

            # Set diagonal-like pattern for both halves
            # Weight shape is [d_model, 2*d_model]
            d = self.d_model
            for i in range(d):
                self.combine_projection.weight[i, i] = 0.5          # Forward path
                self.combine_projection.weight[i, d + i] = 0.5      # Backward path

            # Zero bias
            if self.combine_projection.bias is not None:
                nn.init.zeros_(self.combine_projection.bias)

    def forward(self, x, day_idx, states=None, return_state=False):
        # Apply day-specific transformations
        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)

        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)

        if self.input_dropout > 0:
            x = self.day_layer_dropout(x)

        # Input patching
        if self.patch_size > 0:
            x = x.unsqueeze(1)
            x = x.permute(0, 3, 1, 2)
            x_unfold = x.unfold(3, self.patch_size, self.patch_stride)
            x_unfold = x_unfold.squeeze(2)
            x_unfold = x_unfold.permute(0, 2, 3, 1)
            x = x_unfold.reshape(x_unfold.size(0), x_unfold.size(1), -1)

        # Project to d_model
        if self.input_projection is not None:
            x = self.input_projection(x)

        # Forward direction
        x_fwd = x
        for mamba_layer, layer_norm in zip(self.forward_mamba_layers, self.forward_layer_norms):
            residual = x_fwd
            x_fwd = mamba_layer(x_fwd)
            x_fwd = layer_norm(x_fwd + residual)

        # Backward direction (flip, process, flip back)
        x_bwd = x.flip(dims=[1])  # Reverse sequence
        for mamba_layer, layer_norm in zip(self.backward_mamba_layers, self.backward_layer_norms):
            residual = x_bwd
            x_bwd = mamba_layer(x_bwd)
            x_bwd = layer_norm(x_bwd + residual)
        x_bwd = x_bwd.flip(dims=[1])  # Flip back to original order

        # Combine forward and backward
        x_combined = torch.cat([x_fwd, x_bwd], dim=-1)  # [batch, seq, d_model*2]
        x = self.combine_projection(x_combined)  # [batch, seq, d_model]

        # Output classification
        logits = self.out(x)

        if return_state:
            return logits, None
        return logits


class BidirectionalMambaWithInitState(nn.Module):
    """
    Combined: Bidirectional Mamba with learnable initial state.

    This combines both improvements:
    - Learnable prefix tokens for initial state
    - Bidirectional processing for full context

    Should provide the best of both worlds but at ~2x parameter cost.
    """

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
                 n_prefix_tokens=4,
                 ):
        super(BidirectionalMambaWithInitState, self).__init__()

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
        self.n_prefix_tokens = n_prefix_tokens

        # Day-specific input layers
        self.day_layer_activation = nn.Softsign()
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

        # Input projection
        if self.input_size != self.d_model:
            self.input_projection = nn.Linear(self.input_size, self.d_model)
            nn.init.xavier_uniform_(self.input_projection.weight)
        else:
            self.input_projection = None

        # Learnable prefix tokens (for forward direction)
        self.forward_prefix = nn.Parameter(torch.zeros(1, n_prefix_tokens, d_model))
        nn.init.xavier_uniform_(self.forward_prefix)

        # Learnable suffix tokens (for backward direction - becomes prefix when flipped)
        self.backward_prefix = nn.Parameter(torch.zeros(1, n_prefix_tokens, d_model))
        nn.init.xavier_uniform_(self.backward_prefix)

        # Forward Mamba stack
        if USING_MAMBA_SSM:
            self.forward_mamba_layers = nn.ModuleList([
                Mamba(
                    d_model=self.d_model,
                    d_state=self.d_state,
                    d_conv=self.d_conv,
                    expand=self.expand,
                )
                for _ in range(self.n_layers)
            ])
            self.backward_mamba_layers = nn.ModuleList([
                Mamba(
                    d_model=self.d_model,
                    d_state=self.d_state,
                    d_conv=self.d_conv,
                    expand=self.expand,
                )
                for _ in range(self.n_layers)
            ])
        else:
            mamba_config = MambaConfig(
                d_model=self.d_model,
                n_layer=self.n_layers,
                d_state=self.d_state,
                expand=self.expand,
                d_conv=self.d_conv,
            )
            self.forward_mamba_layers = nn.ModuleList([
                S6(config=mamba_config, layer_idx=i)
                for i in range(self.n_layers)
            ])
            self.backward_mamba_layers = nn.ModuleList([
                S6(config=mamba_config, layer_idx=i)
                for i in range(self.n_layers)
            ])

        # Layer normalization
        self.forward_layer_norms = nn.ModuleList([
            nn.LayerNorm(self.d_model) for _ in range(self.n_layers)
        ])
        self.backward_layer_norms = nn.ModuleList([
            nn.LayerNorm(self.d_model) for _ in range(self.n_layers)
        ])

        # Combine forward and backward
        self.combine_projection = nn.Linear(self.d_model * 2, self.d_model)
        # Initialize to give equal weight to forward and backward streams
        self._init_combine_projection_balanced()

        # Output head
        self.out = nn.Linear(self.d_model, self.n_classes)
        nn.init.xavier_uniform_(self.out.weight)

        print(f"BidirectionalMambaWithInitState initialized")
        print(f"  - d_model={d_model}, n_layers={n_layers}, d_state={d_state}")
        print(f"  - n_prefix_tokens={n_prefix_tokens} per direction")
        print(f"  - Equal gradient flow initialization for forward/backward streams")

    def _init_combine_projection_balanced(self):
        """
        Initialize combine_projection to ensure equal gradient flow through
        forward and backward paths.
        """
        with torch.no_grad():
            nn.init.zeros_(self.combine_projection.weight)
            d = self.d_model
            for i in range(d):
                self.combine_projection.weight[i, i] = 0.5          # Forward path
                self.combine_projection.weight[i, d + i] = 0.5      # Backward path
            if self.combine_projection.bias is not None:
                nn.init.zeros_(self.combine_projection.bias)

    def forward(self, x, day_idx, states=None, return_state=False):
        batch_size = x.shape[0]

        # Apply day-specific transformations
        day_weights = torch.stack([self.day_weights[i] for i in day_idx], dim=0)
        day_biases = torch.cat([self.day_biases[i] for i in day_idx], dim=0).unsqueeze(1)

        x = torch.einsum("btd,bdk->btk", x, day_weights) + day_biases
        x = self.day_layer_activation(x)

        if self.input_dropout > 0:
            x = self.day_layer_dropout(x)

        # Input patching
        if self.patch_size > 0:
            x = x.unsqueeze(1)
            x = x.permute(0, 3, 1, 2)
            x_unfold = x.unfold(3, self.patch_size, self.patch_stride)
            x_unfold = x_unfold.squeeze(2)
            x_unfold = x_unfold.permute(0, 2, 3, 1)
            x = x_unfold.reshape(x_unfold.size(0), x_unfold.size(1), -1)

        seq_len = x.shape[1]

        # Project to d_model
        if self.input_projection is not None:
            x = self.input_projection(x)

        # Forward direction with prefix
        fwd_prefix = self.forward_prefix.expand(batch_size, -1, -1)
        x_fwd = torch.cat([fwd_prefix, x], dim=1)

        for mamba_layer, layer_norm in zip(self.forward_mamba_layers, self.forward_layer_norms):
            residual = x_fwd
            x_fwd = mamba_layer(x_fwd)
            x_fwd = layer_norm(x_fwd + residual)

        x_fwd = x_fwd[:, self.n_prefix_tokens:, :]  # Remove prefix

        # Backward direction with prefix (suffix in original order)
        bwd_prefix = self.backward_prefix.expand(batch_size, -1, -1)
        x_bwd = torch.cat([x, bwd_prefix], dim=1)  # Append suffix
        x_bwd = x_bwd.flip(dims=[1])  # Flip so suffix becomes prefix

        for mamba_layer, layer_norm in zip(self.backward_mamba_layers, self.backward_layer_norms):
            residual = x_bwd
            x_bwd = mamba_layer(x_bwd)
            x_bwd = layer_norm(x_bwd + residual)

        x_bwd = x_bwd[:, self.n_prefix_tokens:, :]  # Remove prefix (was suffix)
        x_bwd = x_bwd.flip(dims=[1])  # Flip back

        # Combine
        x_combined = torch.cat([x_fwd, x_bwd], dim=-1)
        x = self.combine_projection(x_combined)

        # Output
        logits = self.out(x)

        if return_state:
            return logits, None
        return logits
