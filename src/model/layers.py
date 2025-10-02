import torch
import torch.nn as nn
import torch.nn.functional as F
import torch as T
import random
from .attention import TransformerBlockM0, TransformerBlockM1, TransformerBlockM2, TransformerBlockM3

class ConvEncoder16x16(nn.Module):
    """
    A convolutional encoder that processes an input tensor into a 16x16 feature map.

    Args:
        n_c (int): The number of output channels.
    """
    def __init__(self, n_c=512):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,   64, kernel_size=5, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(approximate='tanh'),

            nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=1),
            nn.GroupNorm(16, 128),
            nn.GELU(approximate='tanh'),

            nn.Conv2d(128,256, kernel_size=5, stride=2, padding=1),
            nn.GroupNorm(32, 256),
            nn.GELU(approximate='tanh'),

            nn.Conv2d(256,512, kernel_size=5, stride=2, padding=1),
            nn.GroupNorm(32, 512),
            nn.GELU(approximate='tanh'),
        )
        self.pool    = nn.AdaptiveAvgPool2d((16, 16))
        self.project = nn.Conv2d(512, n_c, kernel_size=1)

    def forward(self, x):
        """
        Forward pass for the ConvEncoder16x16.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The encoded 16x16 feature map.
        """
        x = self.features(x)
        x = self.pool(x)
        x = self.project(x)
        return x

class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling (ASPP) block.

    This block applies atrous convolutions with different dilation rates to capture multi-scale context.

    Args:
        ch (int): The number of input and output channels.
    """
    def __init__(self, ch: int):
        super().__init__()
        self.atrous1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, dilation=1)
        self.atrous2 = nn.Conv2d(ch, ch, kernel_size=3, padding=2, dilation=2)
        self.atrous3 = nn.Conv2d(ch, ch, kernel_size=3, padding=4, dilation=4)
        self.project = nn.Conv2d(3 * ch, ch, kernel_size=1)
        self.act     = nn.GELU(approximate='tanh')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the ASPP block.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor with multi-scale context.
        """
        a1 = self.act(self.atrous1(x))
        a2 = self.act(self.atrous2(x))
        a3 = self.act(self.atrous3(x))
        out = torch.cat([a1, a2, a3], dim=1)
        return self.act(self.project(out))

class Expander(nn.Module):
    """
    An expander module that upsamples the input tensor using a transposed convolution.
    """
    def __init__(self, in_ch=1, mid_ch=64, out_ch=1):
        super().__init__()
        self.deconv1 = nn.ConvTranspose2d(in_ch,  mid_ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        """
        Forward pass for the Expander module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The upsampled tensor.
        """
        if (1080, 1920) != x.shape[-2:]:
            x = F.interpolate(x, size=(1080, 1920),
                              mode='bilinear',
                              align_corners=False)
        return x

class CustomLSTMCell0(nn.Module):
    """
    A custom LSTM cell that uses a TransformerBlockM0 for recurrent state updates.

    Args:
        patch_size (int): The sequence length of the input.
        d_model (int): The embedding dimension of the input.
        dff (int): The dimension of the feed-forward network and recurrent state.
        noise_std (float): The standard deviation of the noise added to the states.
    """
    def __init__(self, patch_size=12 * 16, d_model=64, dff=256, noise_std=0.005):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.dff = dff
        self.noise_std = noise_std
        self.WI1 = nn.Linear(dff, dff)
        self.WI2 = nn.Linear(dff, dff)
        self.WF1 = nn.Linear(dff, dff)
        self.WF2 = nn.Linear(dff, dff)
        self.WO1 = nn.Linear(dff, dff)
        self.WO2 = nn.Linear(dff, dff)
        self.WZ1 = nn.Linear(dff, dff)
        self.WZ2 = nn.Linear(dff, dff)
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
        self.activation = nn.GELU(approximate='tanh')

    def _lstm_step(self, Zi, Ci):
        Zi = Zi.view(-1, self.patch_size, self.d_model)
        Ci = Ci.view(-1, self.patch_size, self.dff)
        noise_C1 = torch.randn_like(Ci) * self.noise_std
        noise_C2 = torch.randn_like(Ci) * self.noise_std
        noise_Z1 = torch.randn_like(Zi) * self.noise_std
        noise_Z2 = torch.randn_like(Zi) * self.noise_std
        C_noisy1 = Ci + noise_C1
        C_noisy2 = Ci + noise_C2
        Z_noisy1 = Zi + noise_Z1
        Z_noisy2 = Zi + noise_Z2
        I_tilde = self.WI1(C_noisy1) + self.RI1(Z_noisy1) + self.WI2(C_noisy2) + self.RI2(Z_noisy2)
        F_tilde = self.WF1(C_noisy1) + self.RF1(Z_noisy1) + self.WF2(C_noisy2) + self.RF2(Z_noisy2)
        Z_tilde = self.WZ1(C_noisy1) + self.RZ1(Z_noisy1) + self.WZ2(C_noisy2) + self.RZ2(Z_noisy2)
        I_tilde = self.activation(I_tilde)
        F_tilde = self.activation(F_tilde)
        I_t = T.exp(-I_tilde)
        F_t = T.exp(-F_tilde)
        Z_t = Z_tilde
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        C_t_, A = self.TM1(C_t)
        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20, max=20))
        C_t = self.normC2(O_t * C_t + (1 - O_t) * C_t_)
        return C_t, A

    def forward(self, Zi, Ci):
        return self._lstm_step(Zi, Ci)

class CustomLSTMCell1(nn.Module):
    """
    A custom LSTM cell that uses a TransformerBlockM1 for recurrent state updates.

    Args:
        patch_size (int): The sequence length of the input.
        d_model (int): The embedding dimension of the input.
        dff (int): The dimension of the feed-forward network and recurrent state.
        noise_std (float): The standard deviation of the noise added to the states.
    """
    def __init__(self, patch_size=12 * 16, d_model=64, dff=256, noise_std=0.005):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.dff = dff
        self.noise_std = noise_std
        self.WI1 = nn.Linear(dff, dff)
        self.WI2 = nn.Linear(dff, dff)
        self.WF1 = nn.Linear(dff, dff)
        self.WF2 = nn.Linear(dff, dff)
        self.WO1 = nn.Linear(dff, dff)
        self.WO2 = nn.Linear(dff, dff)
        self.WZ1 = nn.Linear(dff, dff)
        self.WZ2 = nn.Linear(dff, dff)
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
        self.activation = nn.GELU(approximate='tanh')

    def _lstm_step(self, Zi, Ci, C_):
        Zi = Zi.view(-1, self.patch_size, self.d_model)
        Ci = Ci.view(-1, self.patch_size, self.dff)
        noise_C1 = torch.randn_like(Ci) * self.noise_std
        noise_C2 = torch.randn_like(Ci) * self.noise_std
        noise_Z1 = torch.randn_like(Zi) * self.noise_std
        noise_Z2 = torch.randn_like(Zi) * self.noise_std
        C_noisy1 = Ci + noise_C1
        C_noisy2 = Ci + noise_C2
        Z_noisy1 = Zi + noise_Z1
        Z_noisy2 = Zi + noise_Z2
        I_tilde = self.WI1(C_noisy1) + self.RI1(Z_noisy1) + self.WI2(C_noisy2) + self.RI2(Z_noisy2)
        F_tilde = self.WF1(C_noisy1) + self.RF1(Z_noisy1) + self.WF2(C_noisy2) + self.RF2(Z_noisy2)
        Z_tilde = self.WZ1(C_noisy1) + self.RZ1(Z_noisy1) + self.WZ2(C_noisy2) + self.RZ2(Z_noisy2)
        I_tilde = self.activation(I_tilde)
        F_tilde = self.activation(F_tilde)
        I_t = T.exp(-I_tilde)
        F_t = T.exp(-F_tilde)
        Z_t = Z_tilde
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        C_t_, A = self.TM1(C_t, C_)
        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20, max=20))
        C_t = self.normC2(O_t * C_t + (1 - O_t) * C_t_)
        return C_t, A

    def forward(self, Zi, Ci, C_):
        return self._lstm_step(Zi, Ci, C_)

class CustomLSTMCell2(nn.Module):
    """
    A custom LSTM cell that uses a TransformerBlockM2 for recurrent state updates.

    Args:
        patch_size (int): The sequence length of the input.
        d_model (int): The embedding dimension of the input.
        dff (int): The dimension of the feed-forward network and recurrent state.
        noise_std (float): The standard deviation of the noise added to the states.
    """
    def __init__(self, patch_size=12 * 16, d_model=64, dff=256, noise_std=0.005):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.dff = dff
        self.noise_std = noise_std
        self.WI1 = nn.Linear(dff, dff)
        self.WI2 = nn.Linear(dff, dff)
        self.WF1 = nn.Linear(dff, dff)
        self.WF2 = nn.Linear(dff, dff)
        self.WO1 = nn.Linear(dff, dff)
        self.WO2 = nn.Linear(dff, dff)
        self.WZ1 = nn.Linear(dff, dff)
        self.WZ2 = nn.Linear(dff, dff)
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
        self.activation = nn.GELU(approximate='tanh')

    def _lstm_step(self, Zi, Ci, C1_, C2_):
        Zi = Zi.view(-1, self.patch_size, self.d_model)
        Ci = Ci.view(-1, self.patch_size, self.dff)
        noise_C1 = torch.randn_like(Ci) * self.noise_std
        noise_C2 = torch.randn_like(Ci) * self.noise_std
        noise_Z1 = torch.randn_like(Zi) * self.noise_std
        noise_Z2 = torch.randn_like(Zi) * self.noise_std
        C_noisy1 = Ci + noise_C1
        C_noisy2 = Ci + noise_C2
        Z_noisy1 = Zi + noise_Z1
        Z_noisy2 = Zi + noise_Z2
        I_tilde = self.WI1(C_noisy1) + self.RI1(Z_noisy1) + self.WI2(C_noisy2) + self.RI2(Z_noisy2)
        F_tilde = self.WF1(C_noisy1) + self.RF1(Z_noisy1) + self.WF2(C_noisy2) + self.RF2(Z_noisy2)
        Z_tilde = self.WZ1(C_noisy1) + self.RZ1(Z_noisy1) + self.WZ2(C_noisy2) + self.RZ2(Z_noisy2)
        I_tilde = self.activation(I_tilde)
        F_tilde = self.activation(F_tilde)
        I_t = T.exp(-I_tilde)
        F_t = T.exp(-F_tilde)
        Z_t = Z_tilde
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        C_t_, A = self.TM1(C_t, C1_, C2_)
        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20, max=20))
        C_t = self.normC2(O_t * C_t + (1 - O_t) * C_t_)
        return C_t, A

    def forward(self, Zi, Ci, C1_, C2_):
        return self._lstm_step(Zi, Ci, C1_, C2_)

class CustomLSTMCell3(nn.Module):
    """
    A custom LSTM cell that uses a TransformerBlockM3 for recurrent state updates.

    Args:
        patch_size (int): The sequence length of the input.
        d_model (int): The embedding dimension of the input.
        dff (int): The dimension of the feed-forward network and recurrent state.
        noise_std (float): The standard deviation of the noise added to the states.
    """
    def __init__(self, patch_size=12 * 16, d_model=64, dff=256, noise_std=0.005):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.dff = dff
        self.noise_std = noise_std
        self.WI1 = nn.Linear(dff, dff)
        self.WI2 = nn.Linear(dff, dff)
        self.WF1 = nn.Linear(dff, dff)
        self.WF2 = nn.Linear(dff, dff)
        self.WO1 = nn.Linear(dff, dff)
        self.WO2 = nn.Linear(dff, dff)
        self.WZ1 = nn.Linear(dff, dff)
        self.WZ2 = nn.Linear(dff, dff)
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
        self.activation = nn.GELU(approximate='tanh')

    def _lstm_step(self, Zi, Ci, C1_, C2_, C3_):
        Zi = Zi.view(-1, self.patch_size, self.d_model)
        Ci = Ci.view(-1, self.patch_size, self.dff)
        noise_C1 = torch.randn_like(Ci) * self.noise_std
        noise_C2 = torch.randn_like(Ci) * self.noise_std
        noise_Z1 = torch.randn_like(Zi) * self.noise_std
        noise_Z2 = torch.randn_like(Zi) * self.noise_std
        C_noisy1 = Ci + noise_C1
        C_noisy2 = Ci + noise_C2
        Z_noisy1 = Zi + noise_Z1
        Z_noisy2 = Zi + noise_Z2
        I_tilde = self.WI1(C_noisy1) + self.RI1(Z_noisy1) + self.WI2(C_noisy2) + self.RI2(Z_noisy2)
        F_tilde = self.WF1(C_noisy1) + self.RF1(Z_noisy1) + self.WF2(C_noisy2) + self.RF2(Z_noisy2)
        Z_tilde = self.WZ1(C_noisy1) + self.RZ1(Z_noisy1) + self.WZ2(C_noisy2) + self.RZ2(Z_noisy2)
        I_tilde = self.activation(I_tilde)
        F_tilde = self.activation(F_tilde)
        I_t = T.exp(-I_tilde)
        F_t = T.exp(-F_tilde)
        Z_t = Z_tilde
        C_t = self.normC1(Ci * F_t + Z_t * I_t)
        C_t_, A = self.TM1(C_t, C1_, C2_, C3_)
        noise_C1 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C2 = C_t + torch.randn_like(C_t) * self.noise_std
        noise_C1_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        noise_C2_ = C_t_ + torch.randn_like(C_t_) * self.noise_std
        O_tilde = self.WO1(noise_C1) + self.RO1(noise_C1_) + self.WO2(noise_C2) + self.RO2(noise_C2_)
        O_t = F.sigmoid(O_tilde.clamp(min=-20, max=20))
        C_t = self.normC2(O_t * C_t + (1 - O_t) * C_t_)
        return C_t, A

    def forward(self, Zi, Ci, C1_, C2_, C3_):
        return self._lstm_step(Zi, Ci, C1_, C2_, C3_)