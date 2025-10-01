import os
import torch
import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import torch.nn.utils.rnn as rnn_utils
import torch.utils.checkpoint as checkpoint
import math

class TransformerBlockM0(nn.Module):
    """
    Transformer block that processes input state with self-attention mechanism.
    Incorporates hidden states from LSTMs for additional context.
    """
    def __init__(self, input_dims=64, patch_length=12*16+1, dff=256, dropout=0.01, num_heads=2):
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
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model*4)
        self.linear2 = nn.Linear(self.d_model*4, self.d_model)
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

        return Z5, dZ, state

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
    def __init__(self, input_dims=64, patch_length=12*16+1, dff=256, dropout=0.01, num_heads=2):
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
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model*4)
        self.linear2 = nn.Linear(self.d_model*4, self.d_model)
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

        return Z5, dZ, state
    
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
    def __init__(self, input_dims=64, patch_length=12*16+1, dff=256, dropout=0.01, num_heads=2):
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
        self.W_C1q = nn.Linear(self.dff*2, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff*2, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff*2, self.d_k * self.num_heads)

        # Layer normalization for attention components
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)

        # Feed-forward network layers
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model*4)
        self.linear2 = nn.Linear(self.d_model*4, self.d_model)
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

        return Z5, dZ, state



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
    def __init__(self, patch_size=12*16, d_model=64, dff=256, noise_std=0.05):
        super().__init__()
        self.patch_size = patch_size
        self.d_model    = d_model
        self.dff        = dff
        self.noise_std  = noise_std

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

        self.TM1 = TransformerBlockM0( input_dims=dff, patch_length=patch_size, dff=dff, dropout=0.1, num_heads=64)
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
        Z_t = torch.tanh(Z_tilde)

        # cell update
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        # C_t = C_t/(torch.max(torch.abs(C_t),dim=1,keepdim=True)[0]+1e-8)
        # print('C_t', torch.max(C_t))
        C_t_ = self.TM1(C_t)[0]


        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20,max=20))

        C_t = self.normC2(O_t*C_t + (1-O_t)*C_t_)


        # print('C_t', C_t.argmax(dim=-1))logits = C_t.detach()

        # (B, N, D) → probabilities
        # p = torch.softmax(C_t, dim=-1)

        # entropy_{b,n} = -Σ_d p * log p   (still (B, N))
        # entropy_bn = -(p * torch.log(p + 1e-8)).sum(dim=-1)

        # optional aggregation
        # global_entropy    = entropy_bn.mean()             # scalar


        return C_t
    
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
    def __init__(self, patch_size=12*16, d_model=64, dff=256, noise_std=0.05):
        super().__init__()
        self.patch_size = patch_size
        self.d_model    = d_model
        self.dff        = dff
        self.noise_std  = noise_std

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

        self.TM1 = TransformerBlockM1( input_dims=dff, patch_length=patch_size, dff=dff, dropout=0.1, num_heads=32)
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
        Z_t = torch.tanh(Z_tilde)

        # cell update
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        # C_t = C_t/(torch.max(torch.abs(C_t),dim=1,keepdim=True)[0]+1e-8)
        # print('C_t', torch.max(C_t))
        C_t_ = self.TM1(C_t, C_)[0]


        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20,max=20))

        C_t = self.normC2(O_t*C_t + (1-O_t)*C_t_)


        # print('C_t', C_t.argmax(dim=-1))logits = C_t.detach()

        # (B, N, D) → probabilities
        # p = torch.softmax(C_t, dim=-1)

        # entropy_{b,n} = -Σ_d p * log p   (still (B, N))
        # entropy_bn = -(p * torch.log(p + 1e-8)).sum(dim=-1)

        # optional aggregation
        # global_entropy    = entropy_bn.mean()             # scalar


        return C_t
    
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
    def __init__(self, patch_size=12*16, d_model=64, dff=256, noise_std=0.05):
        super().__init__()
        self.patch_size = patch_size
        self.d_model    = d_model
        self.dff        = dff
        self.noise_std  = noise_std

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

        self.TM1 = TransformerBlockM2( input_dims=dff, patch_length=patch_size, dff=dff, dropout=0.1, num_heads=16)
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
        Z_t = torch.tanh(Z_tilde)

        # cell update
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        # C_t = C_t/(torch.max(torch.abs(C_t),dim=1,keepdim=True)[0]+1e-8)
        # print('C_t', torch.max(C_t))
        C_t_ = self.TM1(C_t, C1_, C2_)[0]


        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20,max=20))

        C_t = self.normC2(O_t*C_t + (1-O_t)*C_t_)


        # print('C_t', C_t.argmax(dim=-1))logits = C_t.detach()

        # (B, N, D) → probabilities
        # p = torch.softmax(C_t, dim=-1)

        # entropy_{b,n} = -Σ_d p * log p   (still (B, N))
        # entropy_bn = -(p * torch.log(p + 1e-8)).sum(dim=-1)

        # optional aggregation
        # global_entropy    = entropy_bn.mean()             # scalar


        return C_t
    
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



class TransformerBlock(nn.Module):
    """
    Transformer block that processes input state with self-attention mechanism.
    Incorporates hidden states from LSTMs for additional context.
    """
    def __init__(self, input_dims=64, patch_length=12*16+1, dff=256, dropout=0.01, num_heads=2):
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
        self.W_C1q = nn.Linear(self.dff*3, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff*3, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff*3, self.d_k * self.num_heads)

        # Layer normalization for attention components
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)

        # Feed-forward network layers
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model*4)
        self.linear2 = nn.Linear(self.d_model*4, self.d_model)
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
        state = state.view(-1, self.patch_length, self.input_dims)
        # state = state.view(-1, self.patch_length, self.input_dims)
        C1 = C1.view(-1, self.patch_length, self.dff)
        C2 = C2.view(-1, self.patch_length, self.dff)
        C3 = C3.view(-1, self.patch_length, self.dff)
        # concatenate along the last axis to get (B, patch_length, 2*dff)
        C_cat = torch.cat([C1, C2, C3], dim=-1)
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

        return Z5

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
    def __init__(self, beta, input_dims=32, hidden_dim=128, fc1_dims=64, fc2_dims=32, n_actions=4,
                 name='transformer', chkpt_dir='td3_MAT'):
        super(TransformerNetwork, self).__init__()
        # self.input_dims = (15 * 20 * 3)
        self.hidden_dim = hidden_dim
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.cls_token_number = 0
        # self.seq_length = 31
        self.n_actions = n_actions
        self.name = name
        self.checkpoint_dir = 'tmp/transformer_model_Long10H.pth'
        self.checkpoint_file = name + '_td3'
        # self.d_model = self.input_dims
        self.num_heads = 1
        self.dff = 256
        self.dropout = 0.01
        self.token_embeddings_number = 226365
        self.token_embeddings_dim = 1400
        self.patch_length = 256
        dropout = 0.05
        
        self.dff1 = 64
        self.dff2 = 256
        self.dff3 = 1024

        self.num_patch_one = self.patch_length
        self.num_patch_two = 64
        self.num_patch_three = 16
        
        
        self.embeddings_tokens = nn.Parameter(torch.randn(self.token_embeddings_number, self.token_embeddings_dim))
        self.embeddings_encoder = nn.Parameter(torch.randn(self.patch_length+self.cls_token_number, self.token_embeddings_dim))
        self.embeddings_decoder = nn.Parameter(torch.randn(self.patch_length+self.cls_token_number, self.token_embeddings_dim))

        ### Encoder ###
        self.TFE1 = TransformerBlock(
            input_dims=self.token_embeddings_dim,
            patch_length=self.num_patch_one,
            dff=self.dff1,
            dropout=dropout,
            num_heads=10
        )

        self.lstmE1 = CustomLSTMCell2(
            patch_size=self.num_patch_one,
            d_model=self.token_embeddings_dim,
            dff=self.dff1
        )
        
        self.norm_ZE12 = nn.LayerNorm(4*self.token_embeddings_dim)
        self.patch_reduce_ZE12 = nn.Linear(4*self.token_embeddings_dim, self.dff2)

        self.norm_ZE23 = nn.LayerNorm(4*self.dff2)
        self.patch_reduce_ZE23 = nn.Linear(4*self.dff2, self.dff3)


        
        self.norm_E12 = nn.LayerNorm(4*self.dff1)
        self.patch_reduce_E12 = nn.Linear(4*self.dff1, self.dff2)

        
        self.norm_E21 = nn.LayerNorm(self.dff2)
        self.patch_expand_E21 = nn.Linear( self.dff2, 4*self.dff1)

        self.lstmE2 = CustomLSTMCell1(
            patch_size=self.num_patch_two,
            d_model=self.dff2,
            dff=self.dff2
        )
        
        self.norm_E23 = nn.LayerNorm(4*self.dff2)
        self.patch_reduce_E23 = nn.Linear(4*self.dff2, self.dff3)

        self.norm_E32 = nn.LayerNorm(self.dff3)
        self.patch_expand_E32 = nn.Linear(self.dff3, 4*self.dff2)

        
        self.norm_E31 = nn.LayerNorm(self.dff2)
        self.patch_expand_E31 = nn.Linear(self.dff2, 4*self.dff1)

        self.lstmE3 = CustomLSTMCell0(
            patch_size=self.num_patch_three,
            d_model=self.dff3,
            dff=self.dff3
        )




        
        ### Encoder ###
        self.TFD1 = TransformerBlock(
            input_dims=self.token_embeddings_dim,
            patch_length=self.num_patch_one,
            dff=self.dff1,
            dropout=dropout,
            num_heads=10
        )

        self.lstmD1 = CustomLSTMCell2(
            patch_size=self.num_patch_one,
            d_model=self.token_embeddings_dim,
            dff=self.dff1
        )
        
        self.norm_ZD12 = nn.LayerNorm(4*self.token_embeddings_dim)
        self.patch_reduce_ZD12 = nn.Linear(4*self.token_embeddings_dim, self.dff2)

        self.norm_ZD23 = nn.LayerNorm(4*self.dff2)
        self.patch_reduce_ZD23 = nn.Linear(4*self.dff2, self.dff3)


        
        self.norm_D12 = nn.LayerNorm(4*self.dff1)
        self.patch_reduce_D12 = nn.Linear(4*self.dff1, self.dff2)

        
        self.norm_D21 = nn.LayerNorm(self.dff2)
        self.patch_expand_D21 = nn.Linear( self.dff2, 4*self.dff1)

        self.lstmD2 = CustomLSTMCell1(
            patch_size=self.num_patch_two,
            d_model=self.dff2,
            dff=self.dff2
        )
        
        self.norm_D23 = nn.LayerNorm(4*self.dff2)
        self.patch_reduce_D23 = nn.Linear(4*self.dff2, self.dff3)

        self.norm_D32 = nn.LayerNorm(self.dff3)
        self.patch_expand_D32 = nn.Linear(self.dff3, 4*self.dff2)

        
        self.norm_D31 = nn.LayerNorm(self.dff2)
        self.patch_expand_D31 = nn.Linear(self.dff2, 4*self.dff1)

        self.lstmD3 = CustomLSTMCell0(
            patch_size=self.num_patch_three,
            d_model=self.dff3,
            dff=self.dff3
        )





        # self.optimizer = optim.Adam(self.parameters(), lr=beta, betas=(0.9, 0.99), eps=1e-8, weight_decay=1e-6)
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')

        self.to(self.device)
        
    def _patch_expand(self, x, batch, nin, nout, layer, norm):
        """
        Upsample from nin → nout patches.
        x: [B, nin, D]
        returns: [B, nout, D]
        """
        # [B,nin,D] → [B,D,nin]
        # print('x.shape first', x.shape)
        x = x.view(batch, nin, -1)
        # apply your expand (e.g. Conv1d or Linear) → [B, D, nout]
        # print('x.shape', x.shape)
        x = norm(x)
        x = F.gelu(layer(x))
        # print('x.shape', x.shape)
        
        # back to [B,nout,D]
        return x.view(batch, nout, -1)
    

    def _patch_reduce(self, C, batch, hblks, bh, wblks, bw, layer, nout, norm):
        """
        Block-reduce from (hblks×bh)×(wblks×bw) patches down to hblks*wblks = nout.
        C: [B, hblks*bh*wblks*bw, D]
        returns: [B, nout, D_out]
        """
        # print("C inside", C.shape)

        D = C.size(-1)
        # carve into blocks
        Cb = C.view(batch, hblks, bh, wblks, bw, D)
        # bring patches-dim next to channel-dim for your reduce conv
        Cb = Cb.permute(0,1,3,2,4,5).contiguous()
        # flatten blocks & local patches: [B, hblks*wblks, bh*bw*D]
        Cb = Cb.view(batch, hblks*wblks, bh*bw*D)
        # apply your reduce layer → [B, hblks*wblks, D_out]
        Cb = norm(Cb)
        Cb = F.gelu(layer(Cb))
        # back to [B, nout, D_out]
        return Cb.view(batch, nout, -1)
        

    def _encoder_step1(self, Zin, C1, C2, C3):
        """First step of encoder with checkpointing"""

        


        # ### Retrieve Tokens
        # state_ints = state_ints.view(-1, self.patch_length, 1)
        # # 1. squeeze out that last “1”‐dimension so you get shape [B, patch_length]
        # idx = state_ints.squeeze(-1)  # → [B, patch_length]

        # # 2. index into your nn.Parameter tensor
        # #    this will yield a [B, patch_length, D] tensor of embeddings
        # state_embeds = self.embeddings_tokens[idx]

        # batch_size = state_embeds.shape[0]

        # # Expand CLS tokens to match the batch size
        # # self.embeddings_cls original shape: (cls_token_number, token_embeddings_dim)
        # # expanded shape: (batch_size, cls_token_number, token_embeddings_dim)
        # cls_tokens_expanded = self.embeddings_cls.unsqueeze(0).expand(batch_size, -1, -1)

        # # Concatenating along dim=1 (the sequence dimension)
        # state_with_cls = torch.cat((cls_tokens_expanded, state_embeds), dim=1)
        

        # state_with_cls = state_with_cls.view(-1, self.patch_length+self.cls_token_number, self.token_embeddings_dim) + self.embeddings_encoder
        # batch_size = state_with_cls.shape[0]
        # C1 = C.clone()
        # C2 = C.clone()
        # C3 = C.clone()
        # Z = Zin.clone()
        batch_size = Zin.shape[0]

        for _ in range(1):
            
            # 2) add pos embedding once
            x = Zin + self.embeddings_encoder    
            
            C2UP = self._patch_expand(C2, batch_size,
                          self.num_patch_two, self.num_patch_one,
                          self.patch_expand_E21, self.norm_E21)
            
            C32UP = self._patch_expand(C3, batch_size,
                          16, 64,
                          self.patch_expand_E32, self.norm_E32)
            
            # print('C32UP.shape', C32UP.shape)
            # C32UP_ = self.norm_E32(C32UP)
    
            C31UP = self._patch_expand(C32UP, batch_size,
                          64, 256,
                          self.patch_expand_E31, self.norm_E31)
    
            # C3 = C3 + C3UP
    
            Z = self.TFE1(x, C1, C2UP, C31UP)
    
    
            ### Create Z-Down Skips ###
            # print("x outside", x.shape)
            Z2 = self._patch_reduce(x, batch_size,
                                    8, 2,    # e.g. 4,3
                                    8, 2,    # e.g. 4,4
                                    self.patch_reduce_ZE12,
                                    self.num_patch_two, self.norm_ZE12)
            
            Z3 = self._patch_reduce(Z2, batch_size,
                                    4, 2,    # e.g. 4,3
                                    4, 2,    # e.g. 4,4
                                    self.patch_reduce_ZE23,
                                    self.num_patch_three, self.norm_ZE23)
            
            
            C1 = self.lstmE1(Z, C1, C2UP, C31UP)
    
            # now reduce C1→C2
            C1_blocks = self._patch_reduce(C1, batch_size,
                                    8, 2,    # e.g. 4,3
                                    8, 2,    # e.g. 4,4
                                    self.patch_reduce_E12,
                                    self.num_patch_two, self.norm_E12)
            
            C2 = self.lstmE2(C1_blocks+Z2, C2, C32UP)
    
            # then reduce C2→C3
            C2_blocks = self._patch_reduce(C2, batch_size,
                        4, 2,    # hblks=2,bh=2
                        4, 2,    # wblks=2,bw=2
                        self.patch_reduce_E23,
                        self.num_patch_three, self.norm_E23)
            
            C3 = self.lstmE3(C2_blocks+Z3, C3)
            
        

            

        return Z, C1, C2, C3
    
    def _decoder_step1(self, Z, C1, C2, C3):
        """First step of encoder with checkpointing"""
        # During inference, don't use checkpointing
        Z = torch.zeros_like(Z, requires_grad=True)
        
        Z = Z.view(-1, self.patch_length+self.cls_token_number, self.token_embeddings_dim) + self.embeddings_decoder
        batch_size = Z.shape[0]

        # C1 = C.clone()
        # C2 = C.clone()
        # C3 = C.clone()
        # Zin = Z.clone()
        Z_list = []
        C1_ = C1.clone()
        C2_ = C2.clone()
        C3_ = C3.clone()

        C2UP = self._patch_expand(C2_, batch_size,
                          self.num_patch_two, self.num_patch_one,
                          self.patch_expand_D21, self.norm_D21)
            
        C32UP = self._patch_expand(C3_, batch_size,
                      16, 64,
                      self.patch_expand_D32, self.norm_D32)
        
        # print('C32UP.shape', C32UP.shape)
        # C32UP_ = self.norm_E32(C32UP)

        C31UP = self._patch_expand(C32UP, batch_size,
                      64, 256,
                      self.patch_expand_D31, self.norm_D31)

        
        for _ in range(9):

            ### Create Z-Down Skips ###
            # print("Z outside", Z.shape)
            Z2 = self._patch_reduce(Z, batch_size,
                                    8, 2,    # e.g. 4,3
                                    8, 2,    # e.g. 4,4
                                    self.patch_reduce_ZD12,
                                    self.num_patch_two, self.norm_ZD12)
            
            Z3 = self._patch_reduce(Z2, batch_size,
                                    4, 2,    # e.g. 4,3
                                    4, 2,    # e.g. 4,4
                                    self.patch_reduce_ZD23,
                                    self.num_patch_three, self.norm_ZD23)
            
            
            C1_ = self.lstmD1(Z, C1_, C2UP, C31UP)
    
            # now reduce C1→C2
            C1_blocks = self._patch_reduce(C1_, batch_size,
                                    8, 2,    # e.g. 4,3
                                    8, 2,    # e.g. 4,4
                                    self.patch_reduce_D12,
                                    self.num_patch_two, self.norm_D12)
            
            C2_ = self.lstmD2(C1_blocks+Z2, C2_, C32UP)
    
            # then reduce C2→C3
            C2_blocks = self._patch_reduce(C2_, batch_size,
                        4, 2,    # hblks=2,bh=2
                        4, 2,    # wblks=2,bw=2
                        self.patch_reduce_D23,
                        self.num_patch_three, self.norm_D23)
            
            C3_ = self.lstmD3(C2_blocks+Z3, C3_)


            C2UP = self._patch_expand(C2_, batch_size,
                          self.num_patch_two, self.num_patch_one,
                          self.patch_expand_D21, self.norm_D21)
            
            C32UP = self._patch_expand(C3_, batch_size,
                          16, 64,
                          self.patch_expand_D32, self.norm_D32)
            
            # print('C32UP.shape', C32UP.shape)
            # C32UP_ = self.norm_E32(C32UP)
    
            C31UP = self._patch_expand(C32UP, batch_size,
                          64, 256,
                          self.patch_expand_D31, self.norm_D31)

            
            Z = self.TFD1(Z, C1_, C2UP, C31UP)

            

        return Z

    def _generator_step1(self, Z):
        # print(Z.shape)
        batch_size = Z.shape[0]
        
        # C = C.view(-1, self.patch_length+self.cls_token_number, self.dff*9)
        # Z = self.W_C_reduce(C)
        logits = Z[:, :, :].view(batch_size, (self.patch_length + self.cls_token_number)*self.token_embeddings_dim)
        # print('WTF',logits.shape)
        # Prediction Logits
        # batch_size = Zout.shape[0]
        # z1 = self.WZP1(Zout)
        # z2 = self.WZP2(Zout)
        # z3 = self.WZP3(Zout)
        # z1_exp = z1.view(batch_size, 61, 1, 1)   # → (B, 61, 1, 1)
        # z2_exp = z2.view(batch_size, 1, 61, 1)   # → (B, 1, 61, 1)
        # z3_exp = z3.view(batch_size, 1, 1, 61)   # → (B, 1, 1, 61)
        
        # 2) Multiply pointwise to get a rank‐1 tensor of shape (B, 61, 61, 61):
        # outer = z1_exp * z2_exp * z3_exp
        #    outer[b, i, j, k] = z1[b, i] * z2[b, j] * z3[b, k]
        
        # 3) Flatten the last three dims into one:
        # logits = outer.view(batch_size, 61 * 61 * 61)  # → (B, 226981)
        
        # Now `logits` has shape (batch_size, 226981).  If you only ever “use” the
        # first 226365 entries, you could do:
        logits = logits[:, :226365].view(batch_size, 226365)
        #
        return logits



    def encoder(self, state, C1, C2, C3, t):
        # Use checkpointing for each transformer block to save memory
        batch_size = state.shape[0]

        # First transformer block with checkpointing
        Z, C1, C2, C3 = checkpoint.checkpoint(
            self._encoder_step1,
            state, C1, C2, C3,
            preserve_rng_state=True,
            use_reentrant=True
        )


        return Z,C1, C2, C3


    def decoder(self, state, C1, C2, C3, t):
            # Use checkpointing for each transformer block to save memory
            batch_size = state.shape[0]

            # First transformer block with checkpointing
            Z = checkpoint.checkpoint(
                self._decoder_step1,
                state, C1, C2, C3,
                preserve_rng_state=True,
                use_reentrant=True
            )


            return Z

    def generator(self, Z):
            # Use checkpointing for each transformer block to save memory
            batch_size = Z.shape[0]

            # First transformer block with checkpointing
            Zout = checkpoint.checkpoint(
                self._generator_step1,
                Z,
                preserve_rng_state=True,
                use_reentrant=True
            )


            return Zout
    
    
    def forward(self, state, C1, C2, C3, t):
        ### Retrieve Tokens
        # print('state shape', state.shape)
        state_ints = state.view(-1, self.patch_length, 1)
        # 1. squeeze out that last “1”‐dimension so you get shape [B, patch_length]
        idx = state_ints.squeeze(-1)  # → [B, patch_length]

        # 2. index into your nn.Parameter tensor
        #    this will yield a [B, patch_length, D] tensor of embeddings
        state_embeds = self.embeddings_tokens[idx]

        batch_size = state_embeds.shape[0]
        # print(batch_size)
        # Expand CLS tokens to match the batch size
        # self.embeddings_cls original shape: (cls_token_number, token_embeddings_dim)
        # expanded shape: (batch_size, cls_token_number, token_embeddings_dim)
        # cls_tokens_expanded = self.embeddings_cls.unsqueeze(0).expand(batch_size, -1, -1)

        # Concatenating along dim=1 (the sequence dimension)
        # state_with_cls = torch.cat((cls_tokens_expanded, state_embeds), dim=1)
        

        # state_with_cls = state_with_cls.view(-1, self.patch_length+self.cls_token_number, self.token_embeddings_dim) + self.embeddings_encoder
        
        Z = state_embeds
        
        _, C1, C2, C3 = self.encoder(Z, C1, C2, C3, t)

        # Zout = Z_enc.clone()
        # Cout = C_cat.clone()
        Zout =  Z*0.0 + self.embeddings_decoder
        # print('FUCK YOU!!!!!!',Zout.shape)
        Z = self.decoder(Zout, C1, C2, C3, t)
        # Clist = torch.cat(Clist, dim=1)

        # Zout = Zout[:, 0:self.cls_token_number, :].view(-1, 8*self.token_embeddings_dim)
        # # Prediction Logits
        Zout = self.generator(Z)
        
        return C1, C2, C3, Zout













