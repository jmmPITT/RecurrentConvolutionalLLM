import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import torch as T
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.enabled = False

class ConvEncoder16x16(nn.Module):
    def __init__(self, n_c=512):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,   64, kernel_size=5, stride=2, padding=1),
            nn.GroupNorm(8, 64),           # 8 groups of 8 channels each
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=1),
            nn.GroupNorm(16, 128),         # 16 groups × 8 ch
            nn.ReLU(inplace=True),

            nn.Conv2d(128,256, kernel_size=5, stride=2, padding=1),
            nn.GroupNorm(32, 256),         # 32 groups × 8 ch
            nn.ReLU(inplace=True),

            nn.Conv2d(256,512, kernel_size=5, stride=2, padding=1),
            nn.GroupNorm(32, 512),         # 32 groups × 16 ch
            nn.ReLU(inplace=True),
        )

        self.pool    = nn.AdaptiveAvgPool2d((16, 16))
        self.project = nn.Conv2d(512, n_c, kernel_size=1)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.project(x)
        return x

class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling block with dilation rates 1, 2, and 4.
    """
    def __init__(self, ch: int):
        super().__init__()
        self.atrous1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, dilation=1)
        self.atrous2 = nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2)
        self.atrous3 = nn.Conv2d(ch, ch, kernel_size=3, padding=4, dilation=4)
        self.project = nn.Conv2d(3 * ch, ch, kernel_size=1)
        self.act     = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a1 = self.act(self.atrous1(x))
        a2 = self.act(self.atrous2(x))
        a3 = self.act(self.atrous3(x))
        out = torch.cat([a1, a2, a3], dim=1)       # [B, 3*ch, H, W]
        return self.act(self.project(out))         # [B, ch, H, W]


class Expander(nn.Module):
    def __init__(self, in_ch=1, mid_ch=64, out_ch=1):
        super().__init__()
        # your two learned ↑2 steps
        self.deconv1 = nn.ConvTranspose2d(in_ch,  mid_ch, kernel_size=4, stride=2, padding=1)
        # self.deconv2 = nn.ConvTranspose2d(mid_ch, mid_ch, kernel_size=4, stride=2, padding=1)

        # # learnable down-projection:  
        # #  - kernel_size=(5,3), stride=(4,2), padding=(1,1)  
        # #    maps  [B,mid_ch,3840,3840] → [B,mid_ch,960,1920]
        # self.down_proj = nn.Conv2d(
        #     mid_ch, mid_ch,
        #     kernel_size=(5,3),
        #     stride=(4,2),
        #     padding=(1,1),
        # )

        # # # small conv to refine
        # self.refine = nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1)

        # # self.aspp       = ASPP(mid_ch)
        # self.final_proj = nn.Conv2d(mid_ch, out_ch, kernel_size=1)

    def forward(self, x):
        # x = F.gelu(self.deconv1(x))
        # x = F.gelu(self.deconv2(x))
        # # # learned drop from 3840→960×1920
        # x = F.gelu(self.down_proj(x))
        # x = self.refine(x) 
        # x = self.final_proj(x)
        # if nh=1080,nw=1920 but height is 960, do a small fractional lerp
        if (1080, 1920) != x.shape[-2:]:
            x = F.interpolate(x, size=(1080, 1920),
                              mode='bilinear',
                              align_corners=False)

        # x = F.relu(self.refine(x), inplace=True)
        # x = self.aspp(x)
        return x


class TransformerBlockM0(nn.Module):
    """
    Transformer block that processes input state with self-attention mechanism.
    Incorporates hidden states from LSTMs for additional context.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlockM0, self).__init__()
        self.input_dims = input_dims  # Using reduced dimension from CNN (256)
        self.patch_length = patch_length  # Number of patches (reduced from 256)
        self.d_model = self.input_dims  # Model dimension
        self.num_heads = num_heads  # Increased number of attention heads (works well with 256 dim)
        self.dff = dff  # Feed-forward network dimension
        self.dropout = dropout  # Dropout rate

        # Calculate key dimension (must be divisible by num_heads)
        self.d_k = self.d_model // self.num_heads

        # Query, key, and value projections for attention
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)

        # # Context projections for hidden states
        # self.W_C1q = nn.Linear(self.dff, self.d_k * self.num_heads)
        # self.W_C1k = nn.Linear(self.dff, self.d_k * self.num_heads)
        # self.W_C1v = nn.Linear(self.dff, self.d_k * self.num_heads)

        # Layer normalization for attention components
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        # self.normQH = nn.LayerNorm(self.d_model)
        # self.normKH = nn.LayerNorm(self.d_model)
        # self.normVH = nn.LayerNorm(self.d_model)

        # Feed-forward network layers
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)

        # Normalization and dropout for feed-forward path
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state):
        """
        Forward pass through the transformer block.

        Args:
            state: Input state tensor
            H: Hidden state from LSTM

        Returns:
            Z5: Processed state tensor
        """
        # Reshape input state
        # print('ayo',state.shape)

        state = state.view(-1, self.patch_length, self.input_dims)
        # print('ayo',state.shape)
        # Reshape hidden state for context
        batch_size = state.shape[0]

        # Attention mechanism
        # Construct query, key, and value with both input state and hidden state context
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k)

        # Reshape for multi-head attention
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]  # [batch_size, num_heads, seq_len, d_k]

        # Compute attention and get values
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)

        # Residual connection and dropout
        Z1 = state + self.dropout1(attn_values)

        # Feed-forward network with residual connection
        Z2_norm = self.norm1(Z1)
        Z3 = F.gelu(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ

        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculate scaled dot-product attention.

        Args:
            q: Query tensor
            k: Key tensor
            v: Value tensor

        Returns:
            attention_output: Output after applying attention to values
            attention_weights: The attention weights
        """
        # Compute attention scores with scaling
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))

        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)

        # Compute attention output
        attention_output = torch.matmul(attention_weights, v)

        return attention_output, attention_weights


class TransformerBlockM1(nn.Module):
    """
    Transformer block that processes input state with self-attention mechanism.
    Incorporates hidden states from LSTMs for additional context.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlockM1, self).__init__()
        self.input_dims = input_dims  # Using reduced dimension from CNN (256)
        self.patch_length = patch_length  # Number of patches (reduced from 256)
        self.d_model = self.input_dims  # Model dimension
        self.num_heads = num_heads  # Increased number of attention heads (works well with 256 dim)
        self.dff = dff  # Feed-forward network dimension
        self.dropout = dropout  # Dropout rate

        # Calculate key dimension (must be divisible by num_heads)
        self.d_k = self.d_model // self.num_heads

        # Query, key, and value projections for attention
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)

        # Context projections for hidden states
        self.W_C1q = nn.Linear(self.dff, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff, self.d_k * self.num_heads)

        # Layer normalization for attention components
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)

        # Feed-forward network layers
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)

        # Normalization and dropout for feed-forward path
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state, C):
        """
        Forward pass through the transformer block.

        Args:
            state: Input state tensor
            H: Hidden state from LSTM

        Returns:
            Z5: Processed state tensor
        """
        # Reshape input state
        # print('ayo',state.shape)

        state = state.view(-1, self.patch_length, self.input_dims)
        # print('ayo',state.shape)
        # Reshape hidden state for context
        batch_size = state.shape[0]

        # Attention mechanism
        # Construct query, key, and value with both input state and hidden state context
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
            self.W_C1q(C)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
            self.W_C1k(C)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
            self.W_C1v(C)).view(batch_size, -1, self.num_heads, self.d_k)

        # Reshape for multi-head attention
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]  # [batch_size, num_heads, seq_len, d_k]

        # Compute attention and get values
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)

        # Residual connection and dropout
        Z1 = state + self.dropout1(attn_values)

        # Feed-forward network with residual connection
        Z2_norm = self.norm1(Z1)
        Z3 = F.gelu(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ

        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculate scaled dot-product attention.

        Args:
            q: Query tensor
            k: Key tensor
            v: Value tensor

        Returns:
            attention_output: Output after applying attention to values
            attention_weights: The attention weights
        """
        # Compute attention scores with scaling
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))

        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)

        # Compute attention output
        attention_output = torch.matmul(attention_weights, v)

        return attention_output, attention_weights


class TransformerBlockM2(nn.Module):
    """
    Transformer block that processes input state with self-attention mechanism.
    Incorporates hidden states from LSTMs for additional context.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlockM2, self).__init__()
        self.input_dims = input_dims  # Using reduced dimension from CNN (256)
        self.patch_length = patch_length  # Number of patches (reduced from 256)
        self.d_model = self.input_dims  # Model dimension
        self.num_heads = num_heads  # Increased number of attention heads (works well with 256 dim)
        self.dff = dff  # Feed-forward network dimension
        self.dropout = dropout  # Dropout rate

        # Calculate key dimension (must be divisible by num_heads)
        self.d_k = self.d_model // self.num_heads

        # Query, key, and value projections for attention
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)

        # Context projections for hidden states
        self.W_C1q = nn.Linear(self.dff * 2, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff * 2, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff * 2, self.d_k * self.num_heads)

        # Layer normalization for attention components
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)

        # Feed-forward network layers
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)

        # Normalization and dropout for feed-forward path
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state, C1, C2):
        """
        Forward pass through the transformer block.

        Args:
            state: Input state tensor
            H: Hidden state from LSTM

        Returns:
            Z5: Processed state tensor
        """
        # Reshape input state
        # print('ayo',state.shape)

        state = state.view(-1, self.patch_length, self.input_dims)
        # print('ayo',state.shape)
        # Reshape hidden state for context
        batch_size = state.shape[0]

        C1 = C1.view(-1, self.patch_length, self.dff)
        C2 = C2.view(-1, self.patch_length, self.dff)
        C = torch.cat((C1, C2), dim=-1)
        # Attention mechanism
        # Construct query, key, and value with both input state and hidden state context
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
            self.W_C1q(C)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
            self.W_C1k(C)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
            self.W_C1v(C)).view(batch_size, -1, self.num_heads, self.d_k)

        # Reshape for multi-head attention
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]  # [batch_size, num_heads, seq_len, d_k]

        # Compute attention and get values
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)

        # Residual connection and dropout
        Z1 = state + self.dropout1(attn_values)

        # Feed-forward network with residual connection
        Z2_norm = self.norm1(Z1)
        Z3 = F.gelu(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ

        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculate scaled dot-product attention.

        Args:
            q: Query tensor
            k: Key tensor
            v: Value tensor

        Returns:
            attention_output: Output after applying attention to values
            attention_weights: The attention weights
        """
        # Compute attention scores with scaling
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))

        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)

        # Compute attention output
        attention_output = torch.matmul(attention_weights, v)

        return attention_output, attention_weights


class TransformerBlockM3(nn.Module):
    """
    Transformer block that processes input state with self-attention mechanism.
    Incorporates hidden states from LSTMs for additional context.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlockM3, self).__init__()
        self.input_dims = input_dims  # Using reduced dimension from CNN (256)
        self.patch_length = patch_length  # Number of patches (reduced from 256)
        self.d_model = self.input_dims  # Model dimension
        self.num_heads = num_heads  # Increased number of attention heads (works well with 256 dim)
        self.dff = dff  # Feed-forward network dimension
        self.dropout = dropout  # Dropout rate

        # Calculate key dimension (must be divisible by num_heads)
        self.d_k = self.d_model // self.num_heads

        # Query, key, and value projections for attention
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)

        # Context projections for hidden states
        self.W_C1q = nn.Linear(self.dff * 3, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff * 3, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff * 3, self.d_k * self.num_heads)

        # Layer normalization for attention components
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)

        # Feed-forward network layers
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)

        # Normalization and dropout for feed-forward path
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state, C1, C2, C3):
        """
        Forward pass through the transformer block.

        Args:
            state: Input state tensor
            H: Hidden state from LSTM

        Returns:
            Z5: Processed state tensor
        """
        # Reshape input state
        # print('ayo',state.shape)

        state = state.view(-1, self.patch_length, self.input_dims)
        # print('ayo',state.shape)
        # Reshape hidden state for context
        batch_size = state.shape[0]

        C1 = C1.view(-1, self.patch_length, self.dff)
        C2 = C2.view(-1, self.patch_length, self.dff)
        C3 = C3.view(-1, self.patch_length, self.dff)
        C = torch.cat((C1, C2, C3), dim=-1)
        # Attention mechanism
        # Construct query, key, and value with both input state and hidden state context
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
            self.W_C1q(C)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
            self.W_C1k(C)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
            self.W_C1v(C)).view(batch_size, -1, self.num_heads, self.d_k)

        # Reshape for multi-head attention
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]  # [batch_size, num_heads, seq_len, d_k]

        # Compute attention and get values
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)

        # Residual connection and dropout
        Z1 = state + self.dropout1(attn_values)

        # Feed-forward network with residual connection
        Z2_norm = self.norm1(Z1)
        Z3 = F.gelu(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ

        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculate scaled dot-product attention.

        Args:
            q: Query tensor
            k: Key tensor
            v: Value tensor

        Returns:
            attention_output: Output after applying attention to values
            attention_weights: The attention weights
        """
        # Compute attention scores with scaling
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))

        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)

        # Compute attention output
        attention_output = torch.matmul(attention_weights, v)

        return attention_output, attention_weights


class CustomLSTMCell0(nn.Module):
    def __init__(self, patch_size=12 * 16, d_model=64, dff=256, noise_std=0.005):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.dff = dff
        self.noise_std = noise_std

        # LSTM gates on hidden state
        self.WI1 = nn.Linear(dff, dff)
        self.WI2 = nn.Linear(dff, dff)
        self.WF1 = nn.Linear(dff, dff)
        self.WF2 = nn.Linear(dff, dff)
        self.WO1 = nn.Linear(dff, dff)
        self.WO2 = nn.Linear(dff, dff)
        self.WZ1 = nn.Linear(dff, dff)
        self.WZ2 = nn.Linear(dff, dff)

        # LSTM gates on input
        self.RI1 = nn.Linear(d_model, dff)
        self.RI2 = nn.Linear(d_model, dff)
        self.RF1 = nn.Linear(d_model, dff)
        self.RF2 = nn.Linear(d_model, dff)
        self.RO1 = nn.Linear(dff, dff)
        self.RO2 = nn.Linear(dff, dff)
        self.RZ1 = nn.Linear(d_model, dff)
        self.RZ2 = nn.Linear(d_model, dff)

        self.TM1 = TransformerBlockM0(input_dims=dff, patch_length=patch_size, dff=dff, dropout=0.1, num_heads=64)
        self.normC1 = nn.LayerNorm(dff)
        self.normC2 = nn.LayerNorm(dff)

        # New VAE projection heads

    def _lstm_step(self, Zi, Ci):
        """Internal function to compute a single LSTM step, used for checkpointing"""
        # reshape
        Zi = Zi.view(-1, self.patch_size, self.d_model)
        Ci = Ci.view(-1, self.patch_size, self.dff)

        # add noise
        noise_C1 = torch.randn_like(Ci) * self.noise_std
        noise_C2 = torch.randn_like(Ci) * self.noise_std
        noise_Z1 = torch.randn_like(Zi) * self.noise_std
        noise_Z2 = torch.randn_like(Zi) * self.noise_std
        C_noisy1 = Ci + noise_C1
        C_noisy2 = Ci + noise_C2
        Z_noisy1 = Zi + noise_Z1
        Z_noisy2 = Zi + noise_Z2

        # gate pre-activations
        I_tilde = self.WI1(C_noisy1) + self.RI1(Z_noisy1) + self.WI2(C_noisy2) + self.RI2(Z_noisy2)
        F_tilde = self.WF1(C_noisy1) + self.RF1(Z_noisy1) + self.WF2(C_noisy2) + self.RF2(Z_noisy2)
        Z_tilde = self.WZ1(C_noisy1) + self.RZ1(Z_noisy1) + self.WZ2(C_noisy2) + self.RZ2(Z_noisy2)

        # numerically stable gating
        I_tilde = F.relu(I_tilde)
        F_tilde = F.relu(F_tilde)
        I_t = T.exp(-I_tilde)
        F_t = T.exp(-F_tilde)

        # activations
        Z_t = Z_tilde

        # cell update
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        # C_t = C_t/(torch.max(torch.abs(C_t),dim=1,keepdim=True)[0]+1e-8)
        # print('C_t', torch.max(C_t))
        C_t_, A = self.TM1(C_t)

        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20, max=20))

        C_t = self.normC2(O_t * C_t + (1 - O_t) * C_t_)

        # print('C_t', C_t.argmax(dim=-1))logits = C_t.detach()

        # (B, N, D) → probabilities
        # p = torch.softmax(C_t, dim=-1)

        # entropy_{b,n} = -Σ_d p * log p   (still (B, N))
        # entropy_bn = -(p * torch.log(p + 1e-8)).sum(dim=-1)

        # optional aggregation
        # global_entropy    = entropy_bn.mean()             # scalar

        return C_t, A

    def forward(self, Zi, Ci):
        # Use checkpointing for LSTM computation to save memory
        return self._lstm_step(Zi, Ci)
        # if self.training:
        #     return checkpoint.checkpoint(
        #         self._lstm_step,
        #         Zi, Ci, Hi, Mi, Ni,
        #         preserve_rng_state=True,
        #         use_reentrant=False
        #     )
        # else:
        #     # During inference, don't use checkpointing to avoid overhead
        #     return self._lstm_step(Zi, Ci, Hi, Mi, Ni)


class CustomLSTMCell1(nn.Module):
    def __init__(self, patch_size=12 * 16, d_model=64, dff=256, noise_std=0.005):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.dff = dff
        self.noise_std = noise_std

        # LSTM gates on hidden state
        self.WI1 = nn.Linear(dff, dff)
        self.WI2 = nn.Linear(dff, dff)
        self.WF1 = nn.Linear(dff, dff)
        self.WF2 = nn.Linear(dff, dff)
        self.WO1 = nn.Linear(dff, dff)
        self.WO2 = nn.Linear(dff, dff)
        self.WZ1 = nn.Linear(dff, dff)
        self.WZ2 = nn.Linear(dff, dff)

        # LSTM gates on input
        self.RI1 = nn.Linear(d_model, dff)
        self.RI2 = nn.Linear(d_model, dff)
        self.RF1 = nn.Linear(d_model, dff)
        self.RF2 = nn.Linear(d_model, dff)
        self.RO1 = nn.Linear(dff, dff)
        self.RO2 = nn.Linear(dff, dff)
        self.RZ1 = nn.Linear(d_model, dff)
        self.RZ2 = nn.Linear(d_model, dff)

        self.TM1 = TransformerBlockM1(input_dims=dff, patch_length=patch_size, dff=dff, dropout=0.1, num_heads=32)
        self.normC1 = nn.LayerNorm(dff)
        self.normC2 = nn.LayerNorm(dff)

        # New VAE projection heads

    def _lstm_step(self, Zi, Ci, C_):
        """Internal function to compute a single LSTM step, used for checkpointing"""
        # reshape
        Zi = Zi.view(-1, self.patch_size, self.d_model)
        Ci = Ci.view(-1, self.patch_size, self.dff)

        # add noise
        noise_C1 = torch.randn_like(Ci) * self.noise_std
        noise_C2 = torch.randn_like(Ci) * self.noise_std
        noise_Z1 = torch.randn_like(Zi) * self.noise_std
        noise_Z2 = torch.randn_like(Zi) * self.noise_std
        C_noisy1 = Ci + noise_C1
        C_noisy2 = Ci + noise_C2
        Z_noisy1 = Zi + noise_Z1
        Z_noisy2 = Zi + noise_Z2

        # gate pre-activations
        I_tilde = self.WI1(C_noisy1) + self.RI1(Z_noisy1) + self.WI2(C_noisy2) + self.RI2(Z_noisy2)
        F_tilde = self.WF1(C_noisy1) + self.RF1(Z_noisy1) + self.WF2(C_noisy2) + self.RF2(Z_noisy2)
        Z_tilde = self.WZ1(C_noisy1) + self.RZ1(Z_noisy1) + self.WZ2(C_noisy2) + self.RZ2(Z_noisy2)

        # numerically stable gating
        I_tilde = F.relu(I_tilde)
        F_tilde = F.relu(F_tilde)
        I_t = T.exp(-I_tilde)
        F_t = T.exp(-F_tilde)

        # activations
        Z_t = Z_tilde

        # cell update
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        # C_t = C_t/(torch.max(torch.abs(C_t),dim=1,keepdim=True)[0]+1e-8)
        # print('C_t', torch.max(C_t))
        C_t_, A = self.TM1(C_t, C_)

        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20, max=20))

        C_t = self.normC2(O_t * C_t + (1 - O_t) * C_t_)

        # print('C_t', C_t.argmax(dim=-1))logits = C_t.detach()

        # (B, N, D) → probabilities
        # p = torch.softmax(C_t, dim=-1)

        # entropy_{b,n} = -Σ_d p * log p   (still (B, N))
        # entropy_bn = -(p * torch.log(p + 1e-8)).sum(dim=-1)

        # optional aggregation
        # global_entropy    = entropy_bn.mean()             # scalar

        return C_t, A

    def forward(self, Zi, Ci, C_):
        # Use checkpointing for LSTM computation to save memory
        return self._lstm_step(Zi, Ci, C_)
        # if self.training:
        #     return checkpoint.checkpoint(
        #         self._lstm_step,
        #         Zi, Ci, Hi, Mi, Ni,
        #         preserve_rng_state=True,
        #         use_reentrant=False
        #     )
        # else:
        #     # During inference, don't use checkpointing to avoid overhead
        #     return self._lstm_step(Zi, Ci, Hi, Mi, Ni)


class CustomLSTMCell2(nn.Module):
    def __init__(self, patch_size=12 * 16, d_model=64, dff=256, noise_std=0.005):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.dff = dff
        self.noise_std = noise_std

        # LSTM gates on hidden state
        self.WI1 = nn.Linear(dff, dff)
        self.WI2 = nn.Linear(dff, dff)
        self.WF1 = nn.Linear(dff, dff)
        self.WF2 = nn.Linear(dff, dff)
        self.WO1 = nn.Linear(dff, dff)
        self.WO2 = nn.Linear(dff, dff)
        self.WZ1 = nn.Linear(dff, dff)
        self.WZ2 = nn.Linear(dff, dff)

        # LSTM gates on input
        self.RI1 = nn.Linear(d_model, dff)
        self.RI2 = nn.Linear(d_model, dff)
        self.RF1 = nn.Linear(d_model, dff)
        self.RF2 = nn.Linear(d_model, dff)
        self.RO1 = nn.Linear(dff, dff)
        self.RO2 = nn.Linear(dff, dff)
        self.RZ1 = nn.Linear(d_model, dff)
        self.RZ2 = nn.Linear(d_model, dff)

        self.TM1 = TransformerBlockM2(input_dims=dff, patch_length=patch_size, dff=dff, dropout=0.1, num_heads=16)
        self.normC1 = nn.LayerNorm(dff)
        self.normC2 = nn.LayerNorm(dff)

        # New VAE projection heads

    def _lstm_step(self, Zi, Ci, C1_, C2_):
        """Internal function to compute a single LSTM step, used for checkpointing"""
        # reshape
        Zi = Zi.view(-1, self.patch_size, self.d_model)
        Ci = Ci.view(-1, self.patch_size, self.dff)

        # add noise
        noise_C1 = torch.randn_like(Ci) * self.noise_std
        noise_C2 = torch.randn_like(Ci) * self.noise_std
        noise_Z1 = torch.randn_like(Zi) * self.noise_std
        noise_Z2 = torch.randn_like(Zi) * self.noise_std
        C_noisy1 = Ci + noise_C1
        C_noisy2 = Ci + noise_C2
        Z_noisy1 = Zi + noise_Z1
        Z_noisy2 = Zi + noise_Z2

        # gate pre-activations
        I_tilde = self.WI1(C_noisy1) + self.RI1(Z_noisy1) + self.WI2(C_noisy2) + self.RI2(Z_noisy2)
        F_tilde = self.WF1(C_noisy1) + self.RF1(Z_noisy1) + self.WF2(C_noisy2) + self.RF2(Z_noisy2)
        Z_tilde = self.WZ1(C_noisy1) + self.RZ1(Z_noisy1) + self.WZ2(C_noisy2) + self.RZ2(Z_noisy2)

        # numerically stable gating
        I_tilde = F.relu(I_tilde)
        F_tilde = F.relu(F_tilde)
        I_t = T.exp(-I_tilde)
        F_t = T.exp(-F_tilde)

        # activations
        Z_t = Z_tilde
        
        # cell update
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        # C_t = C_t/(torch.max(torch.abs(C_t),dim=1,keepdim=True)[0]+1e-8)
        # print('C_t', torch.max(C_t))
        C_t_, A = self.TM1(C_t, C1_, C2_)

        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20, max=20))

        C_t = self.normC2(O_t * C_t + (1 - O_t) * C_t_)

        # print('C_t', C_t.argmax(dim=-1))logits = C_t.detach()

        # (B, N, D) → probabilities
        # p = torch.softmax(C_t, dim=-1)

        # entropy_{b,n} = -Σ_d p * log p   (still (B, N))
        # entropy_bn = -(p * torch.log(p + 1e-8)).sum(dim=-1)

        # optional aggregation
        # global_entropy    = entropy_bn.mean()             # scalar

        return C_t, A

    def forward(self, Zi, Ci, C1_, C2_):
        # Use checkpointing for LSTM computation to save memory
        return self._lstm_step(Zi, Ci, C1_, C2_)
        # if self.training:
        #     return checkpoint.checkpoint(
        #         self._lstm_step,
        #         Zi, Ci, Hi, Mi, Ni,
        #         preserve_rng_state=True,
        #         use_reentrant=False
        #     )
        # else:
        #     # During inference, don't use checkpointing to avoid overhead
        #     return self._lstm_step(Zi, Ci, Hi, Mi, Ni)


class CustomLSTMCell3(nn.Module):
    def __init__(self, patch_size=12 * 16, d_model=64, dff=256, noise_std=0.005):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.dff = dff
        self.noise_std = noise_std

        # LSTM gates on hidden state
        self.WI1 = nn.Linear(dff, dff)
        self.WI2 = nn.Linear(dff, dff)
        self.WF1 = nn.Linear(dff, dff)
        self.WF2 = nn.Linear(dff, dff)
        self.WO1 = nn.Linear(dff, dff)
        self.WO2 = nn.Linear(dff, dff)
        self.WZ1 = nn.Linear(dff, dff)
        self.WZ2 = nn.Linear(dff, dff)

        # LSTM gates on input
        self.RI1 = nn.Linear(d_model, dff)
        self.RI2 = nn.Linear(d_model, dff)
        self.RF1 = nn.Linear(d_model, dff)
        self.RF2 = nn.Linear(d_model, dff)
        self.RO1 = nn.Linear(dff, dff)
        self.RO2 = nn.Linear(dff, dff)
        self.RZ1 = nn.Linear(d_model, dff)
        self.RZ2 = nn.Linear(d_model, dff)

        self.TM1 = TransformerBlockM3(input_dims=dff, patch_length=patch_size, dff=dff, dropout=0.1, num_heads=16)
        self.normC1 = nn.LayerNorm(dff)
        self.normC2 = nn.LayerNorm(dff)

        # New VAE projection heads

    def _lstm_step(self, Zi, Ci, C1_, C2_, C3_):
        """Internal function to compute a single LSTM step, used for checkpointing"""
        # reshape
        Zi = Zi.view(-1, self.patch_size, self.d_model)
        Ci = Ci.view(-1, self.patch_size, self.dff)

        # add noise
        noise_C1 = torch.randn_like(Ci) * self.noise_std
        noise_C2 = torch.randn_like(Ci) * self.noise_std
        noise_Z1 = torch.randn_like(Zi) * self.noise_std
        noise_Z2 = torch.randn_like(Zi) * self.noise_std
        C_noisy1 = Ci + noise_C1
        C_noisy2 = Ci + noise_C2
        Z_noisy1 = Zi + noise_Z1
        Z_noisy2 = Zi + noise_Z2

        # gate pre-activations
        I_tilde = self.WI1(C_noisy1) + self.RI1(Z_noisy1) + self.WI2(C_noisy2) + self.RI2(Z_noisy2)
        F_tilde = self.WF1(C_noisy1) + self.RF1(Z_noisy1) + self.WF2(C_noisy2) + self.RF2(Z_noisy2)
        Z_tilde = self.WZ1(C_noisy1) + self.RZ1(Z_noisy1) + self.WZ2(C_noisy2) + self.RZ2(Z_noisy2)

        # numerically stable gating
        I_tilde = F.relu(I_tilde)
        F_tilde = F.relu(F_tilde)
        I_t = T.exp(-I_tilde)
        F_t = T.exp(-F_tilde)

        # activations
        Z_t = Z_tilde

        # cell update
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        # C_t = C_t/(torch.max(torch.abs(C_t),dim=1,keepdim=True)[0]+1e-8)
        # print('C_t', torch.max(C_t))
        C_t_, A = self.TM1(C_t, C1_, C2_, C3_)

        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20, max=20))

        C_t = self.normC2(O_t * C_t + (1 - O_t) * C_t_)

        # print('C_t', C_t.argmax(dim=-1))logits = C_t.detach()

        # (B, N, D) → probabilities
        # p = torch.softmax(C_t, dim=-1)

        # entropy_{b,n} = -Σ_d p * log p   (still (B, N))
        # entropy_bn = -(p * torch.log(p + 1e-8)).sum(dim=-1)

        # optional aggregation
        # global_entropy    = entropy_bn.mean()             # scalar

        return C_t, A

    def forward(self, Zi, Ci, C1_, C2_, C3_):
        # Use checkpointing for LSTM computation to save memory
        return self._lstm_step(Zi, Ci, C1_, C2_, C3_)
        # if self.training:
        #     return checkpoint.checkpoint(
        #         self._lstm_step,
        #         Zi, Ci, Hi, Mi, Ni,
        #         preserve_rng_state=True,
        #         use_reentrant=False
        #     )
        # else:
        #     # During inference, don't use checkpointing to avoid overhead
        #     return self._lstm_step(Zi, Ci, Hi, Mi, Ni)


class TransformerBlock(nn.Module):
    """
    Transformer block that processes input state with self-attention mechanism.
    Incorporates hidden states from LSTMs for additional context.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlock, self).__init__()
        self.input_dims = input_dims  # Using reduced dimension from CNN (256)
        self.patch_length = patch_length  # Number of patches (reduced from 256)
        self.d_model = self.input_dims  # Model dimension
        self.num_heads = num_heads  # Increased number of attention heads (works well with 256 dim)
        self.dff = dff  # Feed-forward network dimension
        self.dropout = dropout  # Dropout rate

        # Calculate key dimension (must be divisible by num_heads)
        self.d_k = self.d_model // self.num_heads

        # Query, key, and value projections for attention
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)

        # Context projections for hidden states
        self.W_C1q = nn.Linear(self.dff * 4, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff * 4, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff * 4, self.d_k * self.num_heads)

        # Layer normalization for attention components
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)

        # Feed-forward network layers
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)

        # Normalization and dropout for feed-forward path
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state, C1, C2, C3, C4):
        """
        Forward pass through the transformer block.

        Args:
            state: Input state tensor
            H: Hidden state from LSTM

        Returns:
            Z5: Processed state tensor
        """
        # Reshape input state
        state = state.view(-1, self.patch_length, self.input_dims)
        # state = state.view(-1, self.patch_length, self.input_dims)
        C1 = C1.view(-1, self.patch_length, self.dff)
        C2 = C2.view(-1, self.patch_length, self.dff)
        C3 = C3.view(-1, self.patch_length, self.dff)
        C4 = C4.view(-1, self.patch_length, self.dff)
        # concatenate along the last axis to get (B, patch_length, 2*dff)
        C_cat = torch.cat([C1, C2, C3, C4], dim=-1)
        batch_size = state.shape[0]

        # Compute queries, keys, and values
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
            self.W_C1q(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
            self.W_C1k(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
            self.W_C1v(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)

        # Reshape hidden state for context
        # print('H',H.shape)
        # H = H.view(-1, self.patch_length, self.dff)
        batch_size = state.shape[0]

        # Attention mechanism
        # # Construct query, key, and value with both input state and hidden state context
        # q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
        #         self.W_C1q(H)).view(batch_size, -1, self.num_heads, self.d_k)
        # k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
        #     self.W_C1k(H)).view(batch_size, -1, self.num_heads, self.d_k)
        # v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
        #     self.W_C1v(H)).view(batch_size, -1, self.num_heads, self.d_k)

        # Reshape for multi-head attention
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]  # [batch_size, num_heads, seq_len, d_k]

        # Compute attention and get values
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)

        # Residual connection and dropout
        Z1 = state + self.dropout1(attn_values)

        # Feed-forward network with residual connection
        Z2_norm = self.norm1(Z1)
        Z3 = F.gelu(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ

        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculate scaled dot-product attention.

        Args:
            q: Query tensor
            k: Key tensor
            v: Value tensor

        Returns:
            attention_output: Output after applying attention to values
            attention_weights: The attention weights
        """
        # Compute attention scores with scaling
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))

        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)

        # Compute attention output
        attention_output = torch.matmul(attention_weights, v)

        return attention_output, attention_weights

class TransformerBlockSCBG(nn.Module):
    """
    Transformer block that processes input state with self-attention mechanism.
    Incorporates hidden states from LSTMs for additional context.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlockSCBG, self).__init__()
        self.input_dims = input_dims  # Using reduced dimension from CNN (256)
        self.patch_length = patch_length  # Number of patches (reduced from 256)
        self.d_model = self.input_dims  # Model dimension
        self.num_heads = num_heads  # Increased number of attention heads (works well with 256 dim)
        self.dff = dff  # Feed-forward network dimension
        self.dropout = dropout  # Dropout rate

        # Calculate key dimension (must be divisible by num_heads)
        self.d_k = self.d_model // self.num_heads

        # Query, key, and value projections for attention
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)

        # Context projections for hidden states
        self.W_C1q = nn.Linear(self.dff * 5, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff * 5, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff * 5, self.d_k * self.num_heads)

        # Layer normalization for attention components
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)

        # Feed-forward network layers
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)

        # Normalization and dropout for feed-forward path
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)

        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state, C1, C2, C3, C4, C5):
        """
        Forward pass through the transformer block.

        Args:
            state: Input state tensor
            H: Hidden state from LSTM

        Returns:
            Z5: Processed state tensor
        """
        # Reshape input state
        state = state.view(-1, self.patch_length, self.input_dims)
        # state = state.view(-1, self.patch_length, self.input_dims)
        C1 = C1.view(-1, self.patch_length, self.dff)
        C2 = C2.view(-1, self.patch_length, self.dff)
        C3 = C3.view(-1, self.patch_length, self.dff)
        C4 = C4.view(-1, self.patch_length, self.dff)
        C5 = C5.view(-1, self.patch_length, self.dff)
        # C6 = C6.view(-1, self.patch_length, self.dff)
        # C7 = C7.view(-1, self.patch_length, self.dff)
        # C8 = C8.view(-1, self.patch_length, self.dff)
        # concatenate along the last axis to get (B, patch_length, 2*dff)
        C_cat = torch.cat([C1, C2, C3, C4, C5], dim=-1)
        batch_size = state.shape[0]

        # Compute queries, keys, and values
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
            self.W_C1q(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
            self.W_C1k(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
            self.W_C1v(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)

        # Reshape hidden state for context
        # print('H',H.shape)
        # H = H.view(-1, self.patch_length, self.dff)
        batch_size = state.shape[0]

        # Reshape for multi-head attention
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]  # [batch_size, num_heads, seq_len, d_k]

        # Compute attention and get values
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)

        # Residual connection and dropout
        Z1 = state + self.dropout1(attn_values)

        # Feed-forward network with residual connection
        Z2_norm = self.norm1(Z1)
        Z3 = F.gelu(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ

        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculate scaled dot-product attention.

        Args:
            q: Query tensor
            k: Key tensor
            v: Value tensor

        Returns:
            attention_output: Output after applying attention to values
            attention_weights: The attention weights
        """
        # Compute attention scores with scaling
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))

        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)

        # Compute attention output
        attention_output = torch.matmul(attention_weights, v)

        return attention_output, attention_weights


class TransformerNetwork(nn.Module):
    """
    Vision Transformer classifier for raw image patches.
    This version accepts raw image patches and processes them directly.
    """
    def __init__(self, in_channels=3, num_heads=8,  patch_size=30, num_patches_h=36, num_patches_w=64, dropout=0.1, dff=64):
        """
        Initialize the Vision Transformer classifier.
        
        Args:
            in_channels: Number of input channels (3 for RGB images)
            hidden_dim: Hidden dimension of the transformer
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            mlp_dim: Dimension of the MLP in the transformer
            patch_size: Size of each image patch (e.g., 20x20 pixels)
            num_patches_h: Number of patches in height dimension (12)
            num_patches_w: Number of patches in width dimension (16)
            num_classes: Number of output classes (101 for Food101)
            dropout: Dropout probability
            dff: Feed-forward dimension for LSTM
        """
        super().__init__()
        
        self.patch_size = 32
        self.num_patches_h = 64
        self.num_patches_w = 64
        self.num_patches = num_patches_h * num_patches_w
        self.num_patch_one = 16 * 16
        self.num_patch_two = 8*8
        self.num_patch_three = 4*4
        self.num_patch_four = 2*2
        
        self.dff = dff
        self.patch_dropout = 0.0
        self.training = True
        # self.input_dims = 3*self.patch_size*self.patch_size
        self.input_dims_dec = self.patch_size*self.patch_size
        
        self.dffEncoder = 1024
        self.dff1 = 256
        self.dff2 = 512
        self.dff3 = 1024
        self.dff4 = 2048
        
        self.image_encoder = ConvEncoder16x16(n_c=self.dffEncoder)

        # Position embedding
        self.token_embeddings_number = 226365
        self.token_embeddings_dim = 1024
        self.embeddings_tokens = nn.Parameter(torch.randn(self.token_embeddings_number, self.token_embeddings_dim))
        self.enc_embedding = nn.Parameter(torch.zeros(1, self.num_patch_one, self.dffEncoder))

        ### Encoder ###
        # Transformer encoder (assumed to be a nn.Module)
        self.TFE1 = TransformerBlock(
            input_dims=self.dffEncoder,
            patch_length=self.num_patch_one,
            dff=self.dff1,
            dropout=dropout,
            num_heads=16
        )

        self.lstmE1 = CustomLSTMCell3(
            patch_size=self.num_patch_one,
            d_model=self.dffEncoder,
            dff=self.dff1
        )


        self.conv_ZE12 = nn.Conv2d(
            in_channels=self.dffEncoder,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
            bias=False
        )
        self.norm_ZE12 = nn.LayerNorm(self.dff2)  # or LayerNorm, your preference
        self.act_ZE12 = nn.ReLU(inplace=True)

        # self.norm_ZE23 = nn.LayerNorm(4*self.dff2)
        # self.patch_reduce_ZE23 = nn.Linear(4*self.dff2, self.dff3)
        self.conv_ZE23 = nn.Conv2d(
            in_channels=self.dff2,
            out_channels=self.dff3,
            kernel_size=3,
            stride=2,
            padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
            bias=False
        )
        self.norm_ZE23 = nn.LayerNorm(self.dff3)  # or LayerNorm, your preference
        self.act_ZE23 = nn.ReLU(inplace=True)

        self.conv_ZE34 = nn.Conv2d(
            in_channels=self.dff3,
            out_channels=self.dff4,
            kernel_size=3,
            stride=2,
            padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
            bias=False
        )
        self.norm_ZE34 = nn.LayerNorm(self.dff4)  # or LayerNorm, your preference
        self.act_ZE34 = nn.ReLU(inplace=True)

        self.conv_E12 = nn.Conv2d(
            in_channels=self.dff1,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
            bias=False
        )
        self.norm_E12 = nn.LayerNorm(self.dff2)  # or LayerNorm, your preference
        self.act_E12 = nn.ReLU(inplace=True)

        self.conv_E21 = nn.ConvTranspose2d(
            in_channels=self.dff2,
            out_channels=self.dff1,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E21 = nn.LayerNorm(self.dff1)  # or LayerNorm, your preference
        self.act_E21 = nn.ReLU(inplace=True)

        self.lstmE2 = CustomLSTMCell2(
            patch_size=self.num_patch_two,
            d_model=self.dff2,
            dff=self.dff2
        )

        self.conv_E23 = nn.Conv2d(
            in_channels=self.dff2,
            out_channels=self.dff3,
            kernel_size=3,
            stride=2,
            padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
            bias=False
        )
        self.norm_E23 = nn.LayerNorm(self.dff3)  # or LayerNorm, your preference
        self.act_E23 = nn.ReLU(inplace=True)

        self.conv_E32 = nn.ConvTranspose2d(
            in_channels=self.dff3,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        
        self.norm_E32 = nn.LayerNorm(self.dff2)  # or LayerNorm, your preference
        self.act_E32 = nn.ReLU(inplace=True)

        self.conv_E31 = nn.ConvTranspose2d(
            in_channels=self.dff2,
            out_channels=self.dff1,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E31 = nn.LayerNorm(self.dff1)  # or LayerNorm, your preference
        self.act_E31 = nn.ReLU(inplace=True)

        self.lstmE3 = CustomLSTMCell1(
            patch_size=self.num_patch_three,
            d_model=self.dff3,
            dff=self.dff3
        )

        self.conv_E34 = nn.Conv2d(
            in_channels=self.dff3,
            out_channels=self.dff4,
            kernel_size=3,
            stride=2,
            padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
            bias=False
        )
        self.norm_E34 = nn.LayerNorm(self.dff4)  # or LayerNorm, your preference
        self.act_E34 = nn.ReLU(inplace=True)

        self.conv_E43 = nn.ConvTranspose2d(
            in_channels=self.dff4,
            out_channels=self.dff3,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E43 = nn.LayerNorm(self.dff3)  # or LayerNorm, your preference
        self.act_E43 = nn.ReLU(inplace=True)

        self.conv_E42 = nn.ConvTranspose2d(
            in_channels=self.dff3,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E42 = nn.LayerNorm(self.dff2)  # or LayerNorm, your preference
        self.act_E42 = nn.ReLU(inplace=True)

        self.conv_E41 = nn.ConvTranspose2d(
            in_channels=self.dff2,
            out_channels=self.dff1,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E41 = nn.LayerNorm(self.dff1)  # or LayerNorm, your preference
        self.act_E41 = nn.ReLU(inplace=True)

        self.lstmE4 = CustomLSTMCell0(
            patch_size=self.num_patch_four,
            d_model=self.dff4,
            dff=self.dff4
        )





        
        ### Generator ###
        self.gen_embedding = nn.Parameter(torch.zeros(1, self.num_patch_one, self.input_dims_dec))

        # Transformer encoder (assumed to be a nn.Module)
        self.TFG1 = TransformerBlockSCBG(
            input_dims=self.input_dims_dec,
            patch_length=self.num_patch_one,
            dff=self.dff1,
            dropout=dropout,
            num_heads=32
        )

        # self.TFG2 = TransformerBlockSCBG(
        #     input_dims=self.input_dims_dec,
        #     patch_length=self.num_patch_one,
        #     dff=self.dff1,
        #     dropout=dropout,
        #     num_heads=8
        # )

        # self.TFG3 = TransformerBlockSCBG(
        #     input_dims=self.input_dims_dec,
        #     patch_length=self.num_patch_one,
        #     dff=self.dff1,
        #     dropout=dropout,
        #     num_heads=8
        # )

        # self.TFG4 = TransformerBlockSCBG(
        #     input_dims=self.input_dims_dec,
        #     patch_length=self.num_patch_one,
        #     dff=self.dff1,
        #     dropout=dropout,
        #     num_heads=8
        # )
        
        
        self.lstmSCBG1 = CustomLSTMCell0(
            patch_size=self.num_patch_one,
            d_model=self.input_dims_dec,
            dff=self.dff1,
        )

        # self.lstmSCBG2 = CustomLSTMCell0(
        #     patch_size=self.num_patch_one,
        #     d_model=self.input_dims_dec,
        #     dff=self.dff1
        # )

        # self.lstmSCBG3 = CustomLSTMCell0(
        #     patch_size=self.num_patch_one,
        #     d_model=self.input_dims_dec,
        #     dff=self.dff1
        # )

        # self.lstmSCBG4 = CustomLSTMCell0(
        #     patch_size=self.num_patch_one,
        #     d_model=self.input_dims_dec,
        #     dff=self.dff1
        # )
        # # self.norm_ZG12 = nn.LayerNorm(4*self.input_dims)
        # # self.patch_reduce_ZG12 = nn.Linear(4*self.input_dims, self.dff2)
        # self.conv_ZG12 = nn.Conv2d(
        #     in_channels=self.input_dims_dec,
        #     out_channels=self.dff2,
        #     kernel_size=3,
        #     stride=2,
        #     padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
        #     bias=False
        # )
        # self.norm_ZG12 = nn.LayerNorm(self.dff2)  # or LayerNorm, your preference
        # self.act_ZG12 = nn.ReLU(inplace=True)

        # # self.norm_ZG23 = nn.LayerNorm(4*self.dff2)
        # # self.patch_reduce_ZG23 = nn.Linear(4*self.dff2, self.dff3)
        # self.conv_ZG23 = nn.Conv2d(
        #     in_channels=self.dff2,
        #     out_channels=self.dff3,
        #     kernel_size=3,
        #     stride=2,
        #     padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
        #     bias=False
        # )
        # self.norm_ZG23 = nn.LayerNorm(self.dff3)  # or LayerNorm, your preference
        # self.act_ZG23 = nn.ReLU(inplace=True)

        # # self.norm_ZG34 = nn.LayerNorm(4*self.dff3)
        # # self.patch_reduce_ZG34 = nn.Linear(4*self.dff3, self.dff4)
        # self.conv_ZG34 = nn.Conv2d(
        #     in_channels=self.dff3,
        #     out_channels=self.dff4,
        #     kernel_size=3,
        #     stride=2,
        #     padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
        #     bias=False
        # )
        # self.norm_ZG34 = nn.LayerNorm(self.dff4)  # or LayerNorm, your preference
        # self.act_ZG34 = nn.ReLU(inplace=True)

        # self.lstmG1 = CustomLSTMCell3(
        #     patch_size=self.num_patch_one,
        #     d_model=self.input_dims_dec,
        #     dff=self.dff1
        # )

        # # self.norm_G12 = nn.LayerNorm(4*self.dff1)
        # # self.patch_reduce_G12 = nn.Linear(4*self.dff1, self.dff2)
        self.conv_G12 = nn.Conv2d(
            in_channels=self.dff1,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
            bias=False
        )
        self.norm_G12 = nn.LayerNorm(self.dff2)  # or LayerNorm, your preference
        self.act_G12 = nn.ReLU(inplace=True)

        # # self.norm_G21 = nn.LayerNorm(128)
        # # self.patch_expand_G21 = nn.Linear( 128, self.dff1)
        self.conv_G21 = nn.ConvTranspose2d(
            in_channels=self.dff2,
            out_channels=self.dff1,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_G21 = nn.LayerNorm(self.dff1)  # or LayerNorm, your preference
        self.act_G21 = nn.ReLU(inplace=True)

        # self.lstmG2 = CustomLSTMCell2(
        #     patch_size=self.num_patch_two,
        #     d_model=self.dff2,
        #     dff=self.dff2
        # )

        # self.norm_G23 = nn.LayerNorm(4*self.dff2)
        # self.patch_reduce_G23 = nn.Linear(4*self.dff2, self.dff3)
        self.conv_G23 = nn.Conv2d(
            in_channels=self.dff2,
            out_channels=self.dff3,
            kernel_size=3,
            stride=2,
            padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
            bias=False
        )
        self.norm_G23 = nn.LayerNorm(self.dff3)  # or LayerNorm, your preference
        self.act_G23 = nn.ReLU(inplace=True)

        # self.norm_G32 = nn.LayerNorm(256)
        # self.patch_expand_G32 = nn.Linear(256, self.dff2)

        self.conv_G32 = nn.ConvTranspose2d(
            in_channels=self.dff3,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_G32 = nn.LayerNorm(self.dff2)  # or LayerNorm, your preference
        self.act_G32 = nn.ReLU(inplace=True)

        # # self.norm_G31 = nn.LayerNorm(64)
        # # self.patch_expand_G31 = nn.Linear(64, self.dff1)
        self.conv_G31 = nn.ConvTranspose2d(
            in_channels=self.dff2,
            out_channels=self.dff1,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_G31 = nn.LayerNorm(self.dff1)  # or LayerNorm, your preference
        self.act_G31 = nn.ReLU(inplace=True)

        # self.lstmG3 = CustomLSTMCell1(
        #     patch_size=self.num_patch_three,
        #     d_model=self.dff3,
        #     dff=self.dff3
        # )

        # self.norm_G34 = nn.LayerNorm(4*self.dff3)
        # self.patch_reduce_G34 = nn.Linear(4*self.dff3, self.dff4)
        self.conv_G34 = nn.Conv2d(
            in_channels=self.dff3,
            out_channels=self.dff4,
            kernel_size=3,
            stride=2,
            padding=1,  # to keep output = floor((16+2*1−3)/2+1) = 8
            bias=False
        )
        self.norm_G34 = nn.LayerNorm(self.dff4)  # or LayerNorm, your preference
        self.act_G34 = nn.ReLU(inplace=True)

        # self.norm_G43 = nn.LayerNorm(1024)
        # self.patch_expand_G43 = nn.Linear(1024, self.dff3)
        self.conv_G43 = nn.ConvTranspose2d(
            in_channels=self.dff4,
            out_channels=self.dff3,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_G43 = nn.LayerNorm(self.dff3)  # or LayerNorm, your preference
        self.act_G43 = nn.ReLU(inplace=True)

        # self.norm_G42 = nn.LayerNorm(256)
        # self.patch_expand_G42 = nn.Linear(256, self.dff2)
        self.conv_G42 = nn.ConvTranspose2d(
            in_channels=self.dff3,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_G42 = nn.LayerNorm(self.dff2)  # or LayerNorm, your preference
        self.act_G42 = nn.ReLU(inplace=True)

        # self.norm_G41 = nn.LayerNorm(64)
        # self.patch_expand_G41 = nn.Linear(64, self.dff1)

        self.conv_G41 = nn.ConvTranspose2d(
            in_channels=self.dff2,
            out_channels=self.dff1,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_G41 = nn.LayerNorm(self.dff1)  # or LayerNorm, your preference
        self.act_G41 = nn.ReLU(inplace=True)

        

        # self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        # self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=2, dilation=2)
        # self.conv4 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        # self.conv5 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        # self.conv6 = nn.Conv2d(32, 3, kernel_size=3, padding=1)

        # # ---- squeeze‑and‑excite ----
        # self.avgpool = nn.AdaptiveAvgPool2d(1)  # (B,128,1,1)
        # self.se_fc1 = nn.Conv2d(128, 128 // 16, 1)  # reduce to 8 channels
        # self.se_fc2 = nn.Conv2d(128 // 16, 128, 1)  # expand back to 128

        # # shared activation
        # self.act_out = nn.ReLU(inplace=True)
        self.normZ = nn.LayerNorm(self.input_dims_dec)  # or LayerNorm, your preference

        self.expander = Expander(in_ch=1, out_ch=1)
        

        self._init_weights()
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    def _init_weights(self):
        """Initialize the weights for the model."""
        # Initialize position embedding
        nn.init.normal_(self.enc_embedding, std=0.02)
        nn.init.normal_(self.gen_embedding, std=0.02)
        
        # Initialize class token
        # nn.init.normal_(self.cls_token, std=0.02)
        
        # Initialize linear layers
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


    def _patch_expand(self, C, batch, HpatchIN, WpatchIN, HpatchOUT, WpatchOUT, conv, norm, act):
        """
        Upsample from nin → nout patches.
        x: [B, nin, D]
        returns: [B, nout, D]
        """

        # break
        # print('C in', C.shape)

        Cb = C.view(batch, HpatchIN, WpatchIN, -1)
        B, H, W, D = Cb.shape

        # → [B, D, H, W]
        x = Cb.permute(0, 3, 1, 2).contiguous()
        x = conv(x)
        # x = norm(x)
        # x = act(x)

        # Cb = Cb.view(batch, hblks*wblks, bh*bw*D)
        # apply your reduce layer → [B, hblks*wblks, D_out]
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(batch, HpatchOUT * WpatchOUT, -1)
        x = norm(x)
        x = act(x)
        # print('x out', x.shape)

        # back to [B,nout,D]
        return x.view(batch, HpatchOUT * WpatchOUT, -1)

    def _patch_reduce(self, C, batch, HpatchIN, WpatchIN, HpatchOUT, WpatchOUT, conv, norm, act):
        """
        Block-reduce from (hblks×bh)×(wblks×bw) patches down to hblks*wblks = nout.
        C: [B, hblks*bh*wblks*bw, D]
        returns: [B, nout, D_out]
        """
        D = C.size(-1)
        # carve into blocks
        # print('C size', C.shape)

        # break
        Cb = C.view(batch, HpatchIN, WpatchIN, -1)
        B, H, W, D = Cb.shape

        # → [B, D, H, W]
        x = Cb.permute(0, 3, 1, 2).contiguous()
        x = conv(x)
        # x = norm(x)
        # x = act(x)

        # Cb = Cb.view(batch, hblks*wblks, bh*bw*D)
        # apply your reduce layer → [B, hblks*wblks, D_out]
        x = x.permute(0, 2, 3, 1).contiguous()
        # print('x out', x.shape)
        x = x.view(batch, HpatchOUT * WpatchOUT, -1)
        x = norm(x)
        x = act(x)

        return x.view(batch, HpatchOUT * WpatchOUT, -1)

    def forward(self, xp, C1, C2, C3, C4, CBG1):
        """
        Forward pass through the Vision Transformer.

        Args:
            x: Tensor of shape [batch_size, num_patches_h, num_patches_w, 3, patch_h, patch_w]
            where patch_h and patch_w are typically 20x20 pixels

        Returns:
            logits: Classification logits [batch_size, num_classes]
            C1: Cell state (for analysis)
        """
        batch_size = xp.shape[0]
        # print('xp',xp.shape)
        xp = xp.long()
        state = self.embeddings_tokens[xp]
        # print(state.shape)
        # xp = xp.view(batch_size, self.num_patches_h * self.num_patches_w, 3*self.patch_size*self.patch_size)

        # 3) init recurrent states
        # C1 = torch.zeros(batch_size, self.num_patches, self.dff,
        #                 device=xp.device, requires_grad=True)


        num_repeats = 1
        num_reasons = 5
        batch_size = xp.shape[0]

        state = state.view(batch_size, self.num_patches_h * self.num_patches_w, 1*self.patch_size*self.patch_size)
        state = state.view(batch_size, self.num_patches_h, self.num_patches_w, self.patch_size, self.patch_size, 1)  # your existing reshaping
        state = state.permute(0, 1, 3, 2, 4, 5).contiguous()
        state = state.view(batch_size, self.num_patches_h *self.patch_size, self.num_patches_w *self.patch_size, 1)
        state = state.permute(0, 3, 1, 2).contiguous()
        
        # print("state check")
        
        state = self.image_encoder(state)
        # print('state',state.shape)
        state = state.view(-1, self.dffEncoder, self.num_patch_one)
        state = state.permute(0, 2, 1).contiguous()

        state = state.view(-1, self.num_patch_one, self.dffEncoder) + self.enc_embedding

        # print("C2 shape fucker", C2.shape)
        C2UP = self._patch_expand(C2, batch_size,
                                  8, 8,  # e.g. 4,3
                                  16, 16,  # e.g. 4,4
                                  self.conv_E21,
                                  self.norm_E21, self.act_E21)
        # print("HI")
        C32UP = self._patch_expand(C3, batch_size,
                                   4, 4,  # e.g. 4,3
                                   8, 8,  # e.g. 4,4
                                   self.conv_E32,
                                   self.norm_E32, self.act_E32)

        # print('C32UP.shape', C32UP.shape)
        # C32UP_ = self.norm_E32(C32UP)

        C31UP = self._patch_expand(C32UP, batch_size,
                                   8, 8,  # e.g. 4,3
                                   16, 16,  # e.g. 4,4
                                   self.conv_E31,
                                   self.norm_E31, self.act_E31)

        C43UP = self._patch_expand(C4, batch_size,
                                   2, 2,  # e.g. 4,3
                                   4, 4,  # e.g. 4,4
                                   self.conv_E43,
                                   self.norm_E43, self.act_E43)

        C42UP = self._patch_expand(C43UP, batch_size,
                                   4, 4,  # e.g. 4,3
                                   8, 8,  # e.g. 4,4
                                   self.conv_E42,
                                   self.norm_E42, self.act_E42)

        C41UP = self._patch_expand(C42UP, batch_size,
                                   8, 8,  # e.g. 4,3
                                   16, 16,  # e.g. 4,4
                                   self.conv_E41,
                                   self.norm_E41, self.act_E41)

        # C3 = C3 + C3UP
        # print(state.shape, C1.shape, C2UP.shape, C31UP.shape, C41UP.shape)
        Z, A0 = self.TFE1(state, C1, C2UP, C31UP, C41UP)

        ### Create Z-Down Skips ###
        Z2 = self._patch_reduce(state, batch_size,
                                16, 16,  # e.g. 4,3
                                8, 8,  # e.g. 4,4
                                self.conv_ZE12,
                                self.norm_ZE12, self.act_ZE12)

        Z3 = self._patch_reduce(Z2, batch_size,
                                8, 8,  # e.g. 4,3
                                4, 4,  # e.g. 4,4
                                self.conv_ZE23,
                                self.norm_ZE23, self.act_ZE23)

        Z4 = self._patch_reduce(Z3, batch_size,
                                4, 4,  # e.g. 4,3
                                2, 2,  # e.g. 4,4
                                self.conv_ZE34,
                                self.norm_ZE34, self.act_ZE34)

        C1, A1 = self.lstmE1(Z, C1, C2UP, C31UP, C41UP)

        # now reduce C1→C2
        C1_blocks = self._patch_reduce(C1, batch_size,
                                       16, 16,  # e.g. 4,3
                                       8, 8,  # e.g. 4,4
                                       self.conv_E12,
                                       self.norm_E12, self.act_E12)
        # print("I made it here")
        C2, A2 = self.lstmE2(C1_blocks + Z2, C2, C32UP, C42UP)

        # then reduce C2→C3
        C2_blocks = self._patch_reduce(C2, batch_size,
                                       8, 8,  # hblks=2,bh=2
                                       4, 4,  # wblks=2,bw=2
                                       self.conv_E23,
                                       self.norm_E23, self.act_E23)

        C3, A3 = self.lstmE3(C2_blocks + Z3, C3, C43UP)

        # then reduce C2→C3
        C3_blocks = self._patch_reduce(C3, batch_size,
                                       4, 4,  # hblks=2,bh=2
                                       2, 2,  # wblks=2,bw=2
                                       self.conv_E34,
                                       self.norm_E34, self.act_E34)

        # print('C3_blocks', C3_blocks.shape)

        C4, A4 = self.lstmE4(C3_blocks + Z4, C4)

        

        
        # 7) Reconstruction
        Z_list = []
        Z = self.gen_embedding.expand(batch_size, -1, -1)
        # Z = torch.randn_like(Z)
        # C_prev_list.append(C_cat0)
        C1_ = C1.clone()
        C2_ = C2.clone()
        C3_ = C3.clone()
        C4_ = C4.clone()


        ### Create Z-Down Skips ###
        """
        This function contains the logic for a SINGLE iteration of the generator's
        refinement loop. It is designed to be called by torch.checkpoint.
        Its inputs and outputs match the state of the loop precisely.
        """
        # batch_size = 3
        # print('C2_',C2_.shape)
        C2UP = self._patch_expand(C2_, batch_size,
                                  8, 8,  # e.g. 4,3
                                  16, 16,  # e.g. 4,4
                                  self.conv_G21,
                                  self.norm_G21, self.act_G21)

        C32UP = self._patch_expand(C3_, batch_size,
                                   4, 4,  # e.g. 4,3
                                   8, 8,  # e.g. 4,4
                                   self.conv_G32,
                                   self.norm_G32, self.act_G32)

        # print('C32UP.shape', C32UP.shape)

        # C32UP_ = self.norm_G32(C32UP)
        # print('C3', C3.shape)

        C31UP = self._patch_expand(C32UP, batch_size,
                                   8, 8,  # e.g. 4,3
                                   16, 16,  # e.g. 4,4
                                   self.conv_G31,
                                   self.norm_G31, self.act_G31)

        C43UP = self._patch_expand(C4_, batch_size,
                                   2, 2,  # e.g. 4,3
                                   4, 4,  # e.g. 4,4
                                   self.conv_G43,
                                   self.norm_G43, self.act_G43)

        C42UP = self._patch_expand(C43UP, batch_size,
                                   4, 4,  # e.g. 4,3
                                   8, 8,  # e.g. 4,4
                                   self.conv_G42,
                                   self.norm_G42, self.act_G42)

        C41UP = self._patch_expand(C42UP, batch_size,
                                   8, 8,  # e.g. 4,3
                                   16, 16,  # e.g. 4,4
                                   self.conv_G41,
                                   self.norm_G41, self.act_G41)

        ### Create Z-Down Skips ###
        # Z2 = self._patch_reduce(Z, batch_size,
        #                         32, 32,  # e.g. 4,3
        #                         16, 16,  # e.g. 4,4
        #                         self.conv_ZG12,
        #                         self.norm_ZG12, self.act_ZG12)

        # Z3 = self._patch_reduce(Z2, batch_size,
        #                         16, 16,  # e.g. 4,3
        #                         8, 8,  # e.g. 4,4
        #                         self.conv_ZG23,
        #                         self.norm_ZG23, self.act_ZG23)

        # Z4 = self._patch_reduce(Z3, batch_size,
        #                         8, 8,  # e.g. 4,3
        #                         4, 4,  # e.g. 4,4
        #                         self.conv_ZG34,
        #                         self.norm_ZG34, self.act_ZG34)

        
        for _ in range(num_reasons):

            
            
            # print(C1_.shape)
            
            # print(C2UP.shape)
            # print(C31UP.shape)
            # print(C41UP.shape)
            # Z = torch.stack([C1_, C2UP, C31UP, C41UP], dim=-1)
            Z, _ = self.TFG1(Z, C1_, C2UP, C31UP, C41UP, CBG1)
            CBG1, _ = self.lstmSCBG1(Z, CBG1)
            # Z, _ = self.TFG2(Z, C1_, C2UP, C31UP, C41UP, CBG1, CBG2, CBG3, CBG4)
            # CBG2, _ = self.lstmSCBG2(Z, CBG2)
            # Z, _ = self.TFG3(Z, C1_, C2UP, C31UP, C41UP, CBG1, CBG2, CBG3, CBG4)
            # CBG3, _ = self.lstmSCBG3(Z, CBG3)
            # Z, _ = self.TFG4(Z, C1_, C2UP, C31UP, C41UP, CBG1, CBG2, CBG3, CBG4)
            # CBG4, _ = self.lstmSCBG4(Z, CBG4)
            

        # Z = self.normZ(Z)
        # print('Z',Z.shape)
        Z = Z.view(batch_size, -1)  # your existing reshaping
        # Z = Z.permute(0, 1, 3, 2, 4, 5).contiguous()
        # Z = Z.view(batch_size, 32*30, 32*30, 1)

        # x = Z.permute(0, 3, 1, 2).contiguous()  # → (batch, 3, 240, 320)
        

        out = Z[:,0:226365]
        # out = self.expander(x) 
        
        return out, C1, C2, C3, C4, CBG1 

