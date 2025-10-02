import torch
import torch.nn as nn
import torch.nn.functional as F
import torch as T

class TransformerBlockM0(nn.Module):
    """
    A standard transformer block that performs self-attention on the input state.

    This block does not incorporate any external context or recurrent states.

    Args:
        input_dims (int): The embedding dimension of the input.
        patch_length (int): The sequence length of the input.
        dff (int): The dimension of the feed-forward network.
        dropout (float): The dropout rate.
        num_heads (int): The number of attention heads.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlockM0, self).__init__()
        self.input_dims = input_dims
        self.patch_length = patch_length
        self.d_model = self.input_dims
        self.num_heads = num_heads
        self.dff = dff
        self.dropout = dropout
        self.d_k = self.d_model // self.num_heads
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)
        self.activation = nn.GELU(approximate='tanh')
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state):
        """
        Forward pass for the TransformerBlockM0.

        Args:
            state (torch.Tensor): The input tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the processed state and attention weights.
        """
        state = state.view(-1, self.patch_length, self.input_dims)
        batch_size = state.shape[0]
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k)
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        Z1 = state + self.dropout1(attn_values)
        Z2_norm = self.norm1(Z1)
        Z3 = self.activation(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ
        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculates the scaled dot-product attention.

        Args:
            q (torch.Tensor): The query tensor.
            k (torch.Tensor): The key tensor.
            v (torch.Tensor): The value tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the attention output and attention weights.
        """
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, v)
        return attention_output, attention_weights


class TransformerBlockM1(nn.Module):
    """
    A transformer block that incorporates a single recurrent state (C) for context.

    Args:
        input_dims (int): The embedding dimension of the input.
        patch_length (int): The sequence length of the input.
        dff (int): The dimension of the feed-forward network and recurrent state.
        dropout (float): The dropout rate.
        num_heads (int): The number of attention heads.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlockM1, self).__init__()
        self.input_dims = input_dims
        self.patch_length = patch_length
        self.d_model = self.input_dims
        self.num_heads = num_heads
        self.dff = dff
        self.dropout = dropout
        self.d_k = self.d_model // self.num_heads
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_C1q = nn.Linear(self.dff, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff, self.d_k * self.num_heads)
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)
        self.activation = nn.GELU(approximate='tanh')
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state, C):
        """
        Forward pass for the TransformerBlockM1.

        Args:
            state (torch.Tensor): The input tensor.
            C (torch.Tensor): The recurrent state tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the processed state and attention weights.
        """
        state = state.view(-1, self.patch_length, self.input_dims)
        batch_size = state.shape[0]
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
            self.W_C1q(C)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
            self.W_C1k(C)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
            self.W_C1v(C)).view(batch_size, -1, self.num_heads, self.d_k)
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        Z1 = state + self.dropout1(attn_values)
        Z2_norm = self.norm1(Z1)
        Z3 = self.activation(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ
        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculates the scaled dot-product attention.

        Args:
            q (torch.Tensor): The query tensor.
            k (torch.Tensor): The key tensor.
            v (torch.Tensor): The value tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the attention output and attention weights.
        """
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, v)
        return attention_output, attention_weights


class TransformerBlockM2(nn.Module):
    """
    A transformer block that incorporates two recurrent states (C1, C2) for context.

    Args:
        input_dims (int): The embedding dimension of the input.
        patch_length (int): The sequence length of the input.
        dff (int): The dimension of the feed-forward network and recurrent states.
        dropout (float): The dropout rate.
        num_heads (int): The number of attention heads.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlockM2, self).__init__()
        self.input_dims = input_dims
        self.patch_length = patch_length
        self.d_model = self.input_dims
        self.num_heads = num_heads
        self.dff = dff
        self.dropout = dropout
        self.d_k = self.d_model // self.num_heads
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_C1q = nn.Linear(self.dff * 2, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff * 2, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff * 2, self.d_k * self.num_heads)
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)
        self.activation = nn.GELU(approximate='tanh')
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state, C1, C2):
        """
        Forward pass for the TransformerBlockM2.

        Args:
            state (torch.Tensor): The input tensor.
            C1 (torch.Tensor): The first recurrent state tensor.
            C2 (torch.Tensor): The second recurrent state tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the processed state and attention weights.
        """
        state = state.view(-1, self.patch_length, self.input_dims)
        batch_size = state.shape[0]
        C1 = C1.view(-1, self.patch_length, self.dff)
        C2 = C2.view(-1, self.patch_length, self.dff)
        C = torch.cat((C1, C2), dim=-1)
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
            self.W_C1q(C)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
            self.W_C1k(C)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
            self.W_C1v(C)).view(batch_size, -1, self.num_heads, self.d_k)
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        Z1 = state + self.dropout1(attn_values)
        Z2_norm = self.norm1(Z1)
        Z3 = self.activation(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ
        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculates the scaled dot-product attention.

        Args:
            q (torch.Tensor): The query tensor.
            k (torch.Tensor): The key tensor.
            v (torch.Tensor): The value tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the attention output and attention weights.
        """
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, v)
        return attention_output, attention_weights


class TransformerBlockM3(nn.Module):
    """
    A transformer block that incorporates three recurrent states (C1, C2, C3) for context.

    Args:
        input_dims (int): The embedding dimension of the input.
        patch_length (int): The sequence length of the input.
        dff (int): The dimension of the feed-forward network and recurrent states.
        dropout (float): The dropout rate.
        num_heads (int): The number of attention heads.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlockM3, self).__init__()
        self.input_dims = input_dims
        self.patch_length = patch_length
        self.d_model = self.input_dims
        self.num_heads = num_heads
        self.dff = dff
        self.dropout = dropout
        self.d_k = self.d_model // self.num_heads
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_C1q = nn.Linear(self.dff * 3, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff * 3, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff * 3, self.d_k * self.num_heads)
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)
        self.activation = nn.GELU(approximate='tanh')
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state, C1, C2, C3):
        """
        Forward pass for the TransformerBlockM3.

        Args:
            state (torch.Tensor): The input tensor.
            C1 (torch.Tensor): The first recurrent state tensor.
            C2 (torch.Tensor): The second recurrent state tensor.
            C3 (torch.Tensor): The third recurrent state tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the processed state and attention weights.
        """
        state = state.view(-1, self.patch_length, self.input_dims)
        batch_size = state.shape[0]
        C1 = C1.view(-1, self.patch_length, self.dff)
        C2 = C2.view(-1, self.patch_length, self.dff)
        C3 = C3.view(-1, self.patch_length, self.dff)
        C = torch.cat((C1, C2, C3), dim=-1)
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
            self.W_C1q(C)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
            self.W_C1k(C)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
            self.W_C1v(C)).view(batch_size, -1, self.num_heads, self.d_k)
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        Z1 = state + self.dropout1(attn_values)
        Z2_norm = self.norm1(Z1)
        Z3 = self.activation(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ
        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculates the scaled dot-product attention.

        Args:
            q (torch.Tensor): The query tensor.
            k (torch.Tensor): The key tensor.
            v (torch.Tensor): The value tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the attention output and attention weights.
        """
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, v)
        return attention_output, attention_weights


class TransformerBlock(nn.Module):
    """
    A transformer block that incorporates four recurrent states (C1, C2, C3, C4) for context.

    Args:
        input_dims (int): The embedding dimension of the input.
        patch_length (int): The sequence length of the input.
        dff (int): The dimension of the feed-forward network and recurrent states.
        dropout (float): The dropout rate.
        num_heads (int): The number of attention heads.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlock, self).__init__()
        self.input_dims = input_dims
        self.patch_length = patch_length
        self.d_model = self.input_dims
        self.num_heads = num_heads
        self.dff = dff
        self.dropout = dropout
        self.d_k = self.d_model // self.num_heads
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_C1q = nn.Linear(self.dff * 4, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff * 4, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff * 4, self.d_k * self.num_heads)
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)
        self.activation = nn.GELU(approximate='tanh')
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state, C1, C2, C3, C4):
        """
        Forward pass for the TransformerBlock.

        Args:
            state (torch.Tensor): The input tensor.
            C1 (torch.Tensor): The first recurrent state tensor.
            C2 (torch.Tensor): The second recurrent state tensor.
            C3 (torch.Tensor): The third recurrent state tensor.
            C4 (torch.Tensor): The fourth recurrent state tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the processed state and attention weights.
        """
        state = state.view(-1, self.patch_length, self.input_dims)
        C1 = C1.view(-1, self.patch_length, self.dff)
        C2 = C2.view(-1, self.patch_length, self.dff)
        C3 = C3.view(-1, self.patch_length, self.dff)
        C4 = C4.view(-1, self.patch_length, self.dff)
        C_cat = torch.cat([C1, C2, C3, C4], dim=-1)
        batch_size = state.shape[0]
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
            self.W_C1q(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
            self.W_C1k(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
            self.W_C1v(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        Z1 = state + self.dropout1(attn_values)
        Z2_norm = self.norm1(Z1)
        Z3 = self.activation(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ
        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculates the scaled dot-product attention.

        Args:
            q (torch.Tensor): The query tensor.
            k (torch.Tensor): The key tensor.
            v (torch.Tensor): The value tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the attention output and attention weights.
        """
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, v)
        return attention_output, attention_weights


class TransformerBlockSCBG(nn.Module):
    """
    A transformer block that incorporates five recurrent states (C1, C2, C3, C4, C5) for context.

    Args:
        input_dims (int): The embedding dimension of the input.
        patch_length (int): The sequence length of the input.
        dff (int): The dimension of the feed-forward network and recurrent states.
        dropout (float): The dropout rate.
        num_heads (int): The number of attention heads.
    """

    def __init__(self, input_dims=64, patch_length=12 * 16 + 1, dff=256, dropout=0.01, num_heads=2):
        super(TransformerBlockSCBG, self).__init__()
        self.input_dims = input_dims
        self.patch_length = patch_length
        self.d_model = self.input_dims
        self.num_heads = num_heads
        self.dff = dff
        self.dropout = dropout
        self.d_k = self.d_model // self.num_heads
        self.W_q = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_k = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_v = nn.Linear(self.d_model, self.d_k * self.num_heads)
        self.W_C1q = nn.Linear(self.dff * 5, self.d_k * self.num_heads)
        self.W_C1k = nn.Linear(self.dff * 5, self.d_k * self.num_heads)
        self.W_C1v = nn.Linear(self.dff * 5, self.d_k * self.num_heads)
        self.normQE = nn.LayerNorm(self.d_model)
        self.normKE = nn.LayerNorm(self.d_model)
        self.normVE = nn.LayerNorm(self.d_model)
        self.normQH = nn.LayerNorm(self.d_model)
        self.normKH = nn.LayerNorm(self.d_model)
        self.normVH = nn.LayerNorm(self.d_model)
        self.linear1 = nn.Linear(self.num_heads * self.d_k, self.d_model * 4)
        self.linear2 = nn.Linear(self.d_model * 4, self.d_model)
        self.dropout1 = nn.Dropout(self.dropout)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.dropout2 = nn.Dropout(self.dropout)
        self.activation = nn.GELU(approximate='tanh')
        self.device = T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state, C1, C2, C3, C4, C5):
        """
        Forward pass for the TransformerBlockSCBG.

        Args:
            state (torch.Tensor): The input tensor.
            C1 (torch.Tensor): The first recurrent state tensor.
            C2 (torch.Tensor): The second recurrent state tensor.
            C3 (torch.Tensor): The third recurrent state tensor.
            C4 (torch.Tensor): The fourth recurrent state tensor.
            C5 (torch.Tensor): The fifth recurrent state tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the processed state and attention weights.
        """
        state = state.view(-1, self.patch_length, self.input_dims)
        C1 = C1.view(-1, self.patch_length, self.dff)
        C2 = C2.view(-1, self.patch_length, self.dff)
        C3 = C3.view(-1, self.patch_length, self.dff)
        C4 = C4.view(-1, self.patch_length, self.dff)
        C5 = C5.view(-1, self.patch_length, self.dff)
        C_cat = torch.cat([C1, C2, C3, C4, C5], dim=-1)
        batch_size = state.shape[0]
        q = self.normQE(self.W_q(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normQH(
            self.W_C1q(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)
        k = self.normKE(self.W_k(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normKH(
            self.W_C1k(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)
        v = self.normVE(self.W_v(state)).view(batch_size, -1, self.num_heads, self.d_k) * self.normVH(
            self.W_C1v(C_cat)).view(batch_size, -1, self.num_heads, self.d_k)
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
        attn_values, attn_weights = self.calculate_attention(q, k, v)
        attn_values = attn_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        Z1 = state + self.dropout1(attn_values)
        Z2_norm = self.norm1(Z1)
        Z3 = self.activation(self.linear1(Z2_norm))
        Z4 = self.linear2(Z3)
        dZ = self.dropout1(attn_values) + self.dropout2(Z4)
        Z5 = state + dZ
        return Z5, attn_weights

    def calculate_attention(self, q, k, v):
        """
        Calculates the scaled dot-product attention.

        Args:
            q (torch.Tensor): The query tensor.
            k (torch.Tensor): The key tensor.
            v (torch.Tensor): The value tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the attention output and attention weights.
        """
        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.d_k, dtype=torch.float32))
        attention_weights = F.softmax(scores, dim=-1)
        attention_output = torch.matmul(attention_weights, v)
        return attention_output, attention_weights