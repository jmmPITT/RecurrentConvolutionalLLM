import torch
import torch.nn as nn
import torch.nn.functional as F
import torch as T
import random
from src.model.layers import ConvEncoder16x16, CustomLSTMCell0, CustomLSTMCell1, CustomLSTMCell2, CustomLSTMCell3, Expander
from src.model.attention import TransformerBlock, TransformerBlockSCBG

# torch.backends.cudnn.enabled = False


class TransformerNetwork(nn.Module):
    """
    A transformer-based language model with a novel architecture that uses recurrent states
    and a feedback mechanism to process and generate text.

    Args:
        in_channels (int): Number of input channels for the convolutional encoder.
        num_heads (int): Number of attention heads in the transformer blocks.
        patch_size (int): The size of the patches to be extracted from the input.
        num_patches_h (int): The number of patches in the height dimension.
        num_patches_w (int): The number of patches in the width dimension.
        dropout (float): The dropout rate.
        dff (int): The dimension of the feed-forward network in the transformer blocks.
    """
    def __init__(self, in_channels=3, num_heads=8,  patch_size=30, num_patches_h=36, num_patches_w=64, dropout=0.1, dff=64):
        super().__init__()

        # --- Model Dimensions and Parameters ---
        self.patch_size = 32
        self.num_patches_h = 64
        self.num_patches_w = 64
        self.num_patches = self.num_patches_h * self.num_patches_w
        self.num_patch_one = 16 * 16
        self.num_patch_two = 8*8
        self.num_patch_three = 4*4
        self.num_patch_four = 2*2
        self.dff = dff
        self.patch_dropout = 0.0
        self.training = True
        self.input_dims_dec = self.patch_size*self.patch_size
        self.dffEncoder = 1024
        self.dff1 = 256
        self.dff2 = 512
        self.dff3 = 1024
        self.dff4 = 2048

        # --- Input Encoder ---
        self.image_encoder = ConvEncoder16x16(n_c=self.dffEncoder)

        # --- Embeddings ---
        self.token_embeddings_number = 226365
        self.token_embeddings_dim = 1024
        self.embeddings_tokens = nn.Parameter(torch.randn(self.token_embeddings_number, self.token_embeddings_dim))
        self.enc_embedding = nn.Parameter(torch.zeros(1, self.num_patch_one, self.dffEncoder))

        # --- Encoder Blocks ---
        # Transformer encoder
        self.TFE1 = TransformerBlock(
            input_dims=self.dffEncoder,
            patch_length=self.num_patch_one,
            dff=self.dff1,
            dropout=dropout,
            num_heads=16
        )
        # LSTM cells for hierarchical recurrent states
        self.lstmE1 = CustomLSTMCell3(
            patch_size=self.num_patch_one,
            d_model=self.dffEncoder,
            dff=self.dff1
        )

        # --- Downsampling/Upsampling Layers for Encoder ---
        # Convolutional layers for downsampling the input state for skip connections
        self.conv_ZE12 = nn.Conv2d(
            in_channels=self.dffEncoder,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False
        )
        self.norm_ZE12 = nn.LayerNorm(self.dff2)
        self.act_ZE12 = nn.GELU(approximate='tanh')

        self.conv_ZE23 = nn.Conv2d(
            in_channels=self.dff2,
            out_channels=self.dff3,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False
        )
        self.norm_ZE23 = nn.LayerNorm(self.dff3)
        self.act_ZE23 = nn.GELU(approximate='tanh')

        self.conv_ZE34 = nn.Conv2d(
            in_channels=self.dff3,
            out_channels=self.dff4,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False
        )
        self.norm_ZE34 = nn.LayerNorm(self.dff4)
        self.act_ZE34 = nn.GELU(approximate='tanh')

        self.conv_E12 = nn.Conv2d(
            in_channels=self.dff1,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False
        )
        self.norm_E12 = nn.LayerNorm(self.dff2)
        self.act_E12 = nn.GELU(approximate='tanh')

        self.conv_E21 = nn.ConvTranspose2d(
            in_channels=self.dff2,
            out_channels=self.dff1,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E21 = nn.LayerNorm(self.dff1)
        self.act_E21 = nn.GELU(approximate='tanh')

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
            padding=1,
            bias=False
        )
        self.norm_E23 = nn.LayerNorm(self.dff3)
        self.act_E23 = nn.GELU(approximate='tanh')

        self.conv_E32 = nn.ConvTranspose2d(
            in_channels=self.dff3,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E32 = nn.LayerNorm(self.dff2)
        self.act_E32 = nn.GELU(approximate='tanh')

        self.conv_E31 = nn.ConvTranspose2d(
            in_channels=self.dff2,
            out_channels=self.dff1,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E31 = nn.LayerNorm(self.dff1)
        self.act_E31 = nn.GELU(approximate='tanh')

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
            padding=1,
            bias=False
        )
        self.norm_E34 = nn.LayerNorm(self.dff4)
        self.act_E34 = nn.GELU(approximate='tanh')

        self.conv_E43 = nn.ConvTranspose2d(
            in_channels=self.dff4,
            out_channels=self.dff3,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E43 = nn.LayerNorm(self.dff3)
        self.act_E43 = nn.GELU(approximate='tanh')

        self.conv_E42 = nn.ConvTranspose2d(
            in_channels=self.dff3,
            out_channels=self.dff2,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E42 = nn.LayerNorm(self.dff2)
        self.act_E42 = nn.GELU(approximate='tanh')

        self.conv_E41 = nn.ConvTranspose2d(
            in_channels=self.dff2,
            out_channels=self.dff1,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False
        )
        self.norm_E41 = nn.LayerNorm(self.dff1)
        self.act_E41 = nn.GELU(approximate='tanh')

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

        self.lstmSCBG1 = CustomLSTMCell0(
            patch_size=self.num_patch_one,
            d_model=self.input_dims_dec,
            dff=self.dff1,
        )
        self._init_weights()
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    def _init_weights(self):
        """Initialize the weights for the model."""
        # Initialize position embedding
        nn.init.normal_(self.enc_embedding, std=0.02)
        nn.init.normal_(self.gen_embedding, std=0.02)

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
        Cb = C.view(batch, HpatchIN, WpatchIN, -1)
        B, H, W, D = Cb.shape

        # → [B, D, H, W]
        x = Cb.permute(0, 3, 1, 2).contiguous()
        x = conv(x)

        # → [B, nout, D]
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(batch, HpatchOUT * WpatchOUT, -1)
        x = norm(x)
        x = act(x)
        return x.view(batch, HpatchOUT * WpatchOUT, -1)

    def _patch_reduce(self, C, batch, HpatchIN, WpatchIN, HpatchOUT, WpatchOUT, conv, norm, act):
        """
        Block-reduce from (hblks×bh)×(wblks×bw) patches down to hblks*wblks = nout.
        C: [B, hblks*bh*wblks*bw, D]
        returns: [B, nout, D_out]
        """
        D = C.size(-1)
        Cb = C.view(batch, HpatchIN, WpatchIN, -1)
        B, H, W, D = Cb.shape

        # → [B, D, H, W]
        x = Cb.permute(0, 3, 1, 2).contiguous()
        x = conv(x)

        # → [B, nout, D_out]
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(batch, HpatchOUT * WpatchOUT, -1)
        x = norm(x)
        x = act(x)
        return x.view(batch, HpatchOUT * WpatchOUT, -1)

    def forward(self, xp, C1, C2, C3, C4, CBG1):
        """
        Forward pass for the TransformerNetwork.

        Args:
            xp (torch.Tensor): The input tensor of token IDs.
            C1, C2, C3, C4 (torch.Tensor): The recurrent state tensors.
            CBG1 (torch.Tensor): The recurrent state tensor for the generator.

        Returns:
            Tuple[torch.Tensor, ...]: A tuple containing the output logits and the updated recurrent states.
        """
        batch_size = xp.shape[0]
        xp = xp.long()
        state = self.embeddings_tokens[xp]
        num_reasons = 5

        # --- Encoder Path ---
        # 1. Reshape and encode the input
        state = state.view(batch_size, self.num_patches_h * self.num_patches_w, 1*self.patch_size*self.patch_size)
        state = state.view(batch_size, self.num_patches_h, self.num_patches_w, self.patch_size, self.patch_size, 1)
        state = state.permute(0, 1, 3, 2, 4, 5).contiguous()
        state = state.view(batch_size, self.num_patches_h *self.patch_size, self.num_patches_w *self.patch_size, 1)
        state = state.permute(0, 3, 1, 2).contiguous()
        state = self.image_encoder(state)
        state = state.view(-1, self.dffEncoder, self.num_patch_one)
        state = state.permute(0, 2, 1).contiguous()
        state = state.view(-1, self.num_patch_one, self.dffEncoder) + self.enc_embedding

        # 2. Expand recurrent states for feedback
        C2UP = self._patch_expand(C2, batch_size, 8, 8, 16, 16, self.conv_E21, self.norm_E21, self.act_E21)
        C32UP = self._patch_expand(C3, batch_size, 4, 4, 8, 8, self.conv_E32, self.norm_E32, self.act_E32)
        C31UP = self._patch_expand(C32UP, batch_size, 8, 8, 16, 16, self.conv_E31, self.norm_E31, self.act_E31)
        C43UP = self._patch_expand(C4, batch_size, 2, 2, 4, 4, self.conv_E43, self.norm_E43, self.act_E43)
        C42UP = self._patch_expand(C43UP, batch_size, 4, 4, 8, 8, self.conv_E42, self.norm_E42, self.act_E42)
        C41UP = self._patch_expand(C42UP, batch_size, 8, 8, 16, 16, self.conv_E41, self.norm_E41, self.act_E41)

        # 3. Process through the first transformer block
        Z, A0 = self.TFE1(state, C1, C2UP, C31UP, C41UP)

        # 4. Create skip connections
        Z2 = self._patch_reduce(state, batch_size, 16, 16, 8, 8, self.conv_ZE12, self.norm_ZE12, self.act_ZE12)
        Z3 = self._patch_reduce(Z2, batch_size, 8, 8, 4, 4, self.conv_ZE23, self.norm_ZE23, self.act_ZE23)
        Z4 = self._patch_reduce(Z3, batch_size, 4, 4, 2, 2, self.conv_ZE34, self.norm_ZE34, self.act_ZE34)

        # 5. Update hierarchical recurrent states
        C1, A1 = self.lstmE1(Z, C1, C2UP, C31UP, C41UP)
        C1_blocks = self._patch_reduce(C1, batch_size, 16, 16, 8, 8, self.conv_E12, self.norm_E12, self.act_E12)
        C2, A2 = self.lstmE2(C1_blocks + Z2, C2, C32UP, C42UP)
        C2_blocks = self._patch_reduce(C2, batch_size, 8, 8, 4, 4, self.conv_E23, self.norm_E23, self.act_E23)
        C3, A3 = self.lstmE3(C2_blocks + Z3, C3, C43UP)
        C3_blocks = self._patch_reduce(C3, batch_size, 4, 4, 2, 2, self.conv_E34, self.norm_E34, self.act_E34)
        C4, A4 = self.lstmE4(C3_blocks + Z4, C4)

        # --- Generator Path ---
        # 6. Initialize generator state
        Z = self.gen_embedding.expand(batch_size, -1, -1)
        C1_ = C1.clone()
        C2_ = C2.clone()
        C3_ = C3.clone()
        C4_ = C4.clone()

        # 7. Iteratively refine the generator state
        for _ in range(num_reasons):
            Z, _ = self.TFG1(Z, C1_, C2UP, C31UP, C41UP, CBG1)
            CBG1, _ = self.lstmSCBG1(Z, CBG1)

        # 8. Project to vocabulary size
        Z = Z.view(batch_size, -1)
        out = Z[:,0:226365]

        return out, C1, C2, C3, C4, CBG1
