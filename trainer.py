import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import re
import math
from datasets import load_dataset

# Try to import your model from network.py
# Ensure network.py is in the same directory or accessible in your PYTHONPATH
try:
    from network import TransformerNetwork
except ImportError:
    print("ERROR: Could not import TransformerNetwork from network.py.")
    print("Please ensure network.py is in the current directory or your PYTHONPATH.")
    print("The script will exit as the model definition is required.")
    exit()

# --- Configuration ---
VOCAB_FILE = "wikitext2_vocab.json" # Output of your process_wikitext.py
LEARNING_RATE = 1e-4
BATCH_SIZE = 1      # For token-by-token sliding window as discussed
NUM_EPOCHS = 3
PRINT_FREQ = 1000   # Log loss every N steps
CLIP_GRAD_NORM = 1.0 

# Model-specific parameters (ensure these match your TransformerNetwork's actual parameters)
MODEL_TOKEN_EMBEDDINGS_DIM = 256 # Corresponds to input_dims in TransformerNetwork for LM
MODEL_PATCH_LENGTH = 64          # Context window for input tokens (self.patch_length)
MODEL_CLS_TOKEN_NUMBER = 8       # Number of CLS tokens (self.cls_token_number)
MODEL_DFF = 512                  # LSTM hidden dim and Transformer FFN intermediate dim (self.dff)

# --- Helper Functions for Data Processing ---
# (These are similar to those in process_wikitext.py for self-containment of data handling here)

PUNCTUATION_REGEX_HELPER = re.compile(r"([,.!?;:\"'`(){}\[\]<>/@#$%^&*=+\-\|_~])")
def simple_tokenizer(text, punctuation_regex=PUNCTUATION_REGEX_HELPER):
    """Basic tokenizer: lowercase, separate punctuation, split by space."""
    text = text.lower()
    text = punctuation_regex.sub(r" \1 ", text) # Add spaces around punctuation
    text = re.sub(r"\s+", " ", text).strip()    # Normalize whitespace
    return text.split()

def load_and_numericalize_data(vocab_filepath, tokenizer_fn):
    """Loads vocab, raw dataset, then tokenizes and numericalizes it."""
    # 1. Load Vocabulary
    with open(vocab_filepath, 'r', encoding='utf-8') as f:
        vocab_data = json.load(f)
    token_to_idx = vocab_data['token_to_idx']
    # idx_to_token = vocab_data['idx_to_token'] # Not strictly needed for training loop
    
    pad_token_id = token_to_idx.get("<pad>")
    unk_token_id = token_to_idx.get("<unk>")
    if pad_token_id is None:
        raise ValueError("<pad> token not found in vocabulary.")
    if unk_token_id is None:
        raise ValueError("<unk> token not found in vocabulary.")

    # 2. Load Raw WikiText-2 Data
    print("Loading WikiText-2 dataset from Hugging Face...")
    wikitext_dataset_hf = load_dataset("wikitext", "wikitext-2-v1", trust_remote_code=True) # Added trust_remote_code
    train_texts_raw_list = [example['text'] for example in wikitext_dataset_hf['train'] if example['text'].strip()]
    
    # 3. Tokenize and Numericalize
    print("Numericalizing training corpus...")
    all_corpus_tokens = []
    for text_item in train_texts_raw_list:
        all_corpus_tokens.extend(tokenizer_fn(text_item))
    
    corpus_token_ids = [token_to_idx.get(token, unk_token_id) for token in all_corpus_tokens]
    print(f"Corpus numericalized. Total tokens: {len(corpus_token_ids)}")
    
    return corpus_token_ids, token_to_idx, pad_token_id, unk_token_id

# --- Main Training Script ---
if __name__ == "__main__":
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Prepare Data (Load vocab, load raw data, numericalize)
    corpus_token_ids_list, token_to_idx, pad_token_id, _ = \
        load_and_numericalize_data(VOCAB_FILE, simple_tokenizer)
    vocab_size = len(token_to_idx)

    # 2. Initialize Model, Optimizer, Criterion
    # The 'beta' argument in your TransformerNetwork __init__ was for its internal optimizer.
    # Pass LEARNING_RATE or a dummy value if 'beta' is no longer used in your model's __init__.
    model = TransformerNetwork(beta=LEARNING_RATE, # Or some other value if beta is unused
                               input_dims=MODEL_TOKEN_EMBEDDINGS_DIM
                              ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, 
                           betas=(0.9, 0.99), eps=1e-8, weight_decay=1e-6)
    criterion = nn.CrossEntropyLoss()

    print(f"Model imported from network.py and initialized.")
    print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # 3. Training Loop
    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        model.train()

        # Initialize recurrent state C for LSTMs at the beginning of each epoch
        current_C_state = torch.zeros(BATCH_SIZE, 
                                      MODEL_PATCH_LENGTH + MODEL_CLS_TOKEN_NUMBER, 
                                      MODEL_DFF, 
                                      device=device)

        total_loss_epoch = 0
        processed_tokens_count = 0 # Counts number of predictions made
        loss = 0
        # Initial window filled with padding token IDs
        current_input_window_ids_list = [pad_token_id] * MODEL_PATCH_LENGTH
        
        num_total_predictions = len(corpus_token_ids_list) - 1

        for i in range(num_total_predictions):
            # Update sliding window: remove oldest, append current actual token from corpus.
            # corpus_token_ids_list[i] is the last token in the *current context window*.
            current_input_window_ids_list.pop(0) 
            current_input_window_ids_list.append(corpus_token_ids_list[i])
            
            # Prepare tensors for model input
            # input_ids_tensor_batch is the `state_ints` (or equivalent) for model's _encoder_step1
            input_ids_tensor_batch = torch.tensor([current_input_window_ids_list], dtype=torch.long, device=device) 
            
            # Target is the next token immediately following this window
            target_token_id_val = corpus_token_ids_list[i+1]
            target_tensor_batch = torch.tensor([target_token_id_val], dtype=torch.long, device=device)
            
            
            # Model's forward pass: forward(self, current_patch_token_ids, C_recurrent_in, t_unused)
            new_C_state, logits_batch = model(input_ids_tensor_batch, current_C_state, t=0) # t is unused
            
            loss1 = criterion(logits_batch, target_tensor_batch)
            loss += loss1
            # loss.backward()
            
            # torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
            # optimizer.step()

            if i % 10 == 0:
                optimizer.zero_grad()

                current_C_state = new_C_state.detach() # Carry detached state for next step's recurrence
                loss.backward()
            
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                optimizer.step()
                loss = 0
            else: 
                current_C_state = new_C_state # Carry detached state for next step's recurrence

            total_loss_epoch += loss1.item()
            processed_tokens_count += BATCH_SIZE 

            if (i + 1) % PRINT_FREQ == 0:
                current_avg_loss = total_loss_epoch / processed_tokens_count
                current_perplexity = math.exp(min(current_avg_loss, 700)) # Guard for math.exp
                print(f"Epoch {epoch+1}, Step {i+1}/{num_total_predictions} | Avg Loss: {current_avg_loss:.4f} | Perplexity: {current_perplexity:.2f}")
        
        # End of epoch statistics
        final_epoch_avg_loss = total_loss_epoch / processed_tokens_count
        final_epoch_perplexity = math.exp(min(final_epoch_avg_loss, 700))
        print(f"--- End of Epoch {epoch+1} ---")
        print(f"Average Loss: {final_epoch_avg_loss:.4f} | Perplexity: {final_epoch_perplexity:.2f}")

    print("\nTraining finished.")
    
    # Optional: Save the trained model
    # model_save_path = "transformer_network_language_model.pth"
    # torch.save(model.state_dict(), model_save_path)
    # print(f"Model state dictionary saved to {model_save_path}")