# A Novel Transformer Architecture with Recurrent States

## Project Description

This model learns token embeddings in a grid-like fashion, by which we apply convolutional layers for processing. The convolutional layers as an initial token processing stage is a way to add semantic context to tokens before any transformer operations.

We implement a small context window, but supplement this with multiple internal states in the model. Thus, tokens processed outside the fixed context window can still be maintained in a global context window through recurrent internal states.

We use a feedback transformer to allow recurrent states to shape the learned representations over the current context window of tokens.

We utilize a decoder that does not require massive dimension expansion to match the dimensionality over possible tokens. We accomplish this by decoding from recurrent states and projecting these onto a learned embedding space utilizing transformers.

## Model Architecture

The model is a novel transformer-based architecture designed for language modeling tasks. It leverages a unique combination of convolutional layers, recurrent states, and a feedback mechanism to process and generate text. The core components of the architecture are:

1.  **Convolutional Encoder**: The model first processes the input token embeddings through a `ConvEncoder16x16` layer. This convolutional encoder adds semantic context to the tokens before they are processed by the transformer blocks.

2.  **Hierarchical Recurrent States**: The model maintains multiple internal states (C1, C2, C3, C4) at different hierarchical levels. These states are updated by custom LSTM cells (`CustomLSTMCell0`, `CustomLSTMCell1`, `CustomLSTMCell2`, `CustomLSTMCell3`) and allow the model to maintain a global context window that extends beyond the fixed context window of the input.

3.  **Feedback Transformer**: The model uses a feedback mechanism where the recurrent states are fed back into the transformer blocks. This allows the model to shape the learned representations of the current context window based on the global context stored in the recurrent states. The `TransformerBlock` and `TransformerBlockSCBG` classes implement this feedback mechanism.

4.  **Decoder**: The decoder utilizes the recurrent states to project the learned representations onto a learned embedding space, which is then used to generate the output tokens. This approach avoids the need for a massive dimension expansion to match the vocabulary size.

### Mathematical Formulations

#### Custom LSTM Cell

The custom LSTM cells in this model use a modified gating mechanism. The cell state `C_t` is updated as follows:

-   **Input Gate**:
    `I_tilde = GELU(WI1(C_noisy1) + RI1(Z_noisy1) + WI2(C_noisy2) + RI2(Z_noisy2))`
    `I_t = exp(-I_tilde)`

-   **Forget Gate**:
    `F_tilde = GELU(WF1(C_noisy1) + RF1(Z_noisy1) + WF2(C_noisy2) + RF2(Z_noisy2))`
    `F_t = exp(-F_tilde)`

-   **Cell State Update**:
    `Z_tilde = WZ1(C_noisy1) + RZ1(Z_noisy1) + WZ2(C_noisy2) + RZ2(Z_noisy2)`
    `C_t = normC1(Ci * F_t + Z_tilde * I_t)`

-   **Output Gate**:
    `C_t_ = TM1(C_t)`
    `O_tilde = WO1(noise_C1) + RO1(noise_C1_) + WO2(noise_C2) + RO2(noise_C2_)`
    `O_t = sigmoid(O_tilde)`
    `C_t = normC2(O_t * C_t + (1 - O_t) * C_t_)`

Where:
-   `C_noisy1`, `C_noisy2`, `Z_noisy1`, `Z_noisy2` are the recurrent and input states with added noise.
-   `W*` and `R*` are learnable weight matrices.
-   `TM1` is a transformer block that processes the cell state.

#### Attention Mechanism

The attention mechanism in the transformer blocks incorporates the recurrent states as follows:

-   **Query, Key, Value**:
    `q = normQE(W_q(state)) * normQH(W_C1q(C_cat))`
    `k = normKE(W_k(state)) * normKH(W_C1k(C_cat))`
    `v = normVE(W_v(state)) * normVH(W_C1v(C_cat))`

-   **Attention Scores**:
    `scores = (q @ k.transpose(-2, -1)) / sqrt(d_k)`
    `attention_weights = softmax(scores)`
    `attention_output = attention_weights @ v`

Where:
-   `state` is the input to the transformer block.
-   `C_cat` is the concatenated tensor of recurrent states.
-   `d_k` is the dimension of the key vectors.

## Getting Started

### Prerequisites

*   Python 3.x
*   PyTorch
*   NumPy
*   Datasets (from Hugging Face)

### Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    ```
2.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

### Training

To train the model, run the `main.py` script:

```bash
python main.py
```

The training script will load the wikitext-103 dataset, initialize the model, and begin the training process. Model checkpoints will be saved in the `trained_models_wt103_batched` directory.