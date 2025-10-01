import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import re
import math
from datasets import load_dataset
import random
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
# VOCAB_FILE = "wikitext2_vocab.json"
VOCAB_FILE = "wikitext103_vocab.json" # CHANGED - Use the new vocab file
LEARNING_RATE = 1e-5
BATCH_SIZE = 1      # For token-by-token sliding window as discussed
NUM_EPOCHS = 3
PRINT_FREQ = 1000   # Log loss every N steps
CLIP_GRAD_NORM = 500.0 
DROPOUT_C_PROB = 0.01 # Probability of dropping out an entire row in C state

# --- Generation Settings ---
GENERATE_EVERY_N_STEPS = 10000  # How often to generate sample text
DEFAULT_PROMPT_TEXT = "The field of computer science" # Example prompt
MAX_GENERATE_LENGTH = 120      # Max number of new tokens to generate after prompt
GENERATION_TEMPERATURE = 0.7 # For sampling; >1 more random, <1 more focused

# Model-specific parameters (ensure these match your TransformerNetwork's actual parameters)
MODEL_TOKEN_EMBEDDINGS_DIM = 256 # Corresponds to input_dims in TransformerNetwork for LM
MODEL_PATCH_LENGTH = 64          # Context window for input tokens (self.patch_length)
MODEL_CLS_TOKEN_NUMBER = 8       # Number of CLS tokens (self.cls_token_number)
MODEL_DFF = 512                  # LSTM hidden dim and Transformer FFN intermediate dim (self.dff)

MODEL_SAVE_PATH = "transformer_network_language_model.pth" 

# --- Helper Functions for Data Processing ---
# (This is your working version of these functions)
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
    # idx_to_token = vocab_data['idx_to_token'] # Not strictly needed for training loop (as per your working script)
    
    pad_token_id = token_to_idx.get("<pad>")
    unk_token_id = token_to_idx.get("<unk>")
    if pad_token_id is None:
        raise ValueError("<pad> token not found in vocabulary.")
    if unk_token_id is None:
        raise ValueError("<unk> token not found in vocabulary.")

    # 2. Load Raw WikiText-2 Data
    # In your load_and_numericalize_data function within the training script
    # print("Loading WikiText-2 dataset from Hugging Face...")
    # wikitext_dataset_hf = load_dataset("wikitext", "wikitext-2-v1", trust_remote_code=True) 
    print("Loading WikiText-103 dataset from Hugging Face...") # Update print statement
    wikitext_dataset_hf = load_dataset("wikitext", "wikitext-103-v1", trust_remote_code=True) # CHANGED
    train_texts_raw_list = [example['text'] for example in wikitext_dataset_hf['train'] if example['text'].strip()]
    
    # 3. Tokenize and Numericalize
    print("Numericalizing training corpus...")
    all_corpus_tokens = []
    for text_item in train_texts_raw_list:
        all_corpus_tokens.extend(tokenizer_fn(text_item))
    
    corpus_token_ids = [token_to_idx.get(token, unk_token_id) for token in all_corpus_tokens]
    print(f"Corpus numericalized. Total tokens: {len(corpus_token_ids)}")
    
    return corpus_token_ids, token_to_idx, pad_token_id, unk_token_id
# --- END of your working load_and_numericalize_data ---


# --- NEW Text Generation Function ---
def generate_and_stream_text(
    model_to_eval, 
    prompt_str, 
    gen_token_to_idx, 
    gen_idx_to_token, 
    gen_pad_token_id, 
    gen_eos_token_id, # Can be None if EOS not used for stopping
    device_to_use, 
    max_new_tokens=MAX_GENERATE_LENGTH, 
    temperature=GENERATION_TEMPERATURE,
    patch_len=MODEL_PATCH_LENGTH, 
    cls_num=MODEL_CLS_TOKEN_NUMBER, 
    dff_dim=MODEL_DFF,
    unk_token_id_for_prompt=0 # Fallback for unknown tokens in prompt
    ):

    model_to_eval.eval() # Set model to evaluation mode
    
    # Initial recurrent state C for generation (zeros)
    c_gen_state = torch.zeros(1, patch_len + cls_num, dff_dim, device=device_to_use)
    
    prompt_token_strings = simple_tokenizer(prompt_str) # Tokenize the input prompt string
    prompt_token_ids = [gen_token_to_idx.get(t, unk_token_id_for_prompt) for t in prompt_token_strings]

    # Initialize the generation window with padding
    current_gen_window_ids = [gen_pad_token_id] * patch_len
    
    print(f"Prompt: {prompt_str}")
    print("Generated: ", end='', flush=True)

    with torch.no_grad(): # No gradients needed for generation
        # "Warm up" the recurrent state C by processing the prompt tokens
        # This feeds the prompt through the model's expected sliding window input
        for token_id in prompt_token_ids:
            current_gen_window_ids.pop(0)
            current_gen_window_ids.append(token_id)
            # This input tensor represents the window ending with the current prompt token
            input_tensor = torch.tensor([current_gen_window_ids], dtype=torch.long, device=device_to_use)
            c_gen_state, _ = model_to_eval(input_tensor, c_gen_state, t=0) # Update C, ignore logits

        # Now current_gen_window_ids holds the last `patch_len` tokens (ending with the prompt)
        # And c_gen_state is "warmed-up" with the prompt.
        
        # Autoregressive generation loop
        for _ in range(max_new_tokens):
            input_tensor_for_pred = torch.tensor([current_gen_window_ids], dtype=torch.long, device=device_to_use)
            c_gen_state, logits = model_to_eval(input_tensor_for_pred, c_gen_state, t=0)
            
            logits = logits.squeeze(0) # Remove batch dim
            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_token_id = torch.multinomial(probs, 1).item()
            else: # Greedy decoding if temperature is 0 or less
                next_token_id = torch.argmax(logits, dim=-1).item()

            if gen_eos_token_id is not None and next_token_id == gen_eos_token_id:
                break 
            
            # Update window for the next prediction
            current_gen_window_ids.pop(0)
            current_gen_window_ids.append(next_token_id)
            
            # Stream the generated token
            next_token_str = gen_idx_to_token.get(next_token_id, "<unk>")
            print(f"{next_token_str} ", end='', flush=True)
    
    print("\n--- End of Generation ---")
    model_to_eval.train() # Set model back to training mode
# --- END of Text Generation Function ---


# --- Main Training Script ---
if __name__ == "__main__":
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Prepare Data (using your working function for token_to_idx, pad_token_id)
    corpus_token_ids_list, token_to_idx, pad_token_id, unk_token_id_from_load = \
        load_and_numericalize_data(VOCAB_FILE, simple_tokenizer) # This line remains UNTOUCHED
    vocab_size = len(token_to_idx)

    # **REVISED**: Load and process idx_to_token specifically for the generation function,
    #              compatible with YOUR provided wikitext2_vocab.json
    print(f"Loading {VOCAB_FILE} again for idx_to_token map for generation...")
    with open(VOCAB_FILE, 'r', encoding='utf-8') as f_vocab_gen:
        loaded_vocab_for_gen = json.load(f_vocab_gen)
    
    # Check if 'idx_to_token' exists
    if 'idx_to_token' not in loaded_vocab_for_gen:
        raise ValueError("'idx_to_token' field not found in wikitext2_vocab.json")

    # Create the correct {integer_index: "token_string"} mapping
    # from your JSON's {"token_string": integer_index} structure for "idx_to_token"
    idx_to_token_for_generation = {
        v_idx: k_token 
        for k_token, v_idx in loaded_vocab_for_gen['idx_to_token'].items()
    }
    print(f"idx_to_token map for generation processed. Example: ID 0 -> '{idx_to_token_for_generation.get(0, 'NOT FOUND')}'")

    eos_token_id_for_generation = token_to_idx.get("<eos>") # Get from the already loaded token_to_idx


    # 2. Initialize Model, Optimizer, Criterion
    model = TransformerNetwork(beta=LEARNING_RATE, 
                               input_dims=MODEL_TOKEN_EMBEDDINGS_DIM
                              ).to(device)

    # 2. Load the state dict
    # checkpoint_path = "transformer_network_language_model.pth"
    # state_dict = torch.load(checkpoint_path, map_location=device)
    # model.load_state_dict(state_dict)

    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, 
                           betas=(0.9, 0.99), eps=1e-8, weight_decay=1e-6)
    criterion = nn.CrossEntropyLoss()

    print(f"Model imported from network.py and initialized.")
    print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # 3. Training Loop (Your working version)
    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        model.train() # Ensure model is in training mode

        current_C_state = torch.zeros(BATCH_SIZE, 
                                      MODEL_PATCH_LENGTH + MODEL_CLS_TOKEN_NUMBER, 
                                      MODEL_DFF, 
                                      device=device)
        total_loss_epoch = 0
        processed_tokens_count = 0 
        accumulated_loss_for_step = 0 # Renamed from 'loss' to avoid confusion with 'loss_step'
        
        current_input_window_ids_list = [pad_token_id] * MODEL_PATCH_LENGTH
        num_total_predictions = len(corpus_token_ids_list) - 1

        for i in range(num_total_predictions):
            current_input_window_ids_list.pop(0) 
            current_input_window_ids_list.append(corpus_token_ids_list[i])
            
            input_ids_tensor_batch = torch.tensor([current_input_window_ids_list], dtype=torch.long, device=device) 
            target_token_id_val = corpus_token_ids_list[i+1]
            target_tensor_batch = torch.tensor([target_token_id_val], dtype=torch.long, device=device)
            
            # --- Apply C state dropout to the input C for this step ---
            # This C is from the *previous* iteration (or initial zeros)
            if model.training and DROPOUT_C_PROB > 0:
                # current_C_state here is the one from the previous step, already detached
                batch_size_c, seq_len_c, dff_c = current_C_state.shape
                keep_prob_c = 1.0 - DROPOUT_C_PROB
                
                # Create a mask for entire rows (token vectors in C)
                # Mask shape: (BATCH_SIZE, seq_len_for_C, 1) to broadcast across dff_c
                dropout_mask_c = torch.bernoulli(
                    torch.full((batch_size_c, seq_len_c, 1), 
                               keep_prob_c, 
                               device=device)
                ).to(current_C_state.dtype)
                
                # Apply dropout and scale the remaining elements during training
                C_state_for_model_input = (current_C_state * dropout_mask_c) / keep_prob_c

                # With probability 1e-5, zero out C_state_for_model_input
                if random.random() < 1e-5:
                    C_state_for_model_input = C_state_for_model_input * 0.0
            else:
                C_state_for_model_input = current_C_state
    
            # Model's forward pass using the (potentially dropped-out) C state
            new_C_state_from_model, logits_batch = model(input_ids_tensor_batch, C_state_for_model_input, t=0)
            
            
            loss_this_step = criterion(logits_batch, target_tensor_batch) # Renamed from loss1
            accumulated_loss_for_step += loss_this_step
            
            # Your gradient accumulation logic
            gradient_accumulation_steps = 1000 
            if (i + 1) % gradient_accumulation_steps == 0 or (i + 1) == num_total_predictions:
                optimizer.zero_grad()
                # Detach C state *before* backward if it's part of what optimizer updates,
                # or ensure model.forward doesn't keep C in graph for too long.
                # Your original code detached C *after* zero_grad and *before* backward.
                # This is important if C itself could have grads.
                # Let's stick to detaching `new_C_state` to make `current_C_state` for next iter.
                current_C_state = new_C_state_from_model.detach() 
                accumulated_loss_for_step.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                optimizer.step()
                accumulated_loss_for_step = 0 # Reset accumulated loss
            else: 
                current_C_state = new_C_state_from_model.detach() # Detach state even if not optimizing to cap BPTT for C

            ### Probabilistic dropout of C vectors ###
            

            
            total_loss_epoch += loss_this_step.item()
            processed_tokens_count += BATCH_SIZE 

            if (i + 1) % PRINT_FREQ == 0:
                current_avg_loss = total_loss_epoch / processed_tokens_count
                current_perplexity = math.exp(min(current_avg_loss, 700))
                print(f"Epoch {epoch+1}, Step {i+1}/{num_total_predictions} | Train Avg Loss: {current_avg_loss:.4f} | Perplexity: {current_perplexity:.2f}")
            
            # --- Call Text Generation Periodically ---
            if (i + 1) % GENERATE_EVERY_N_STEPS == 0:
                generate_and_stream_text(
                    model, 
                    DEFAULT_PROMPT_TEXT, 
                    token_to_idx, # From initial load
                    idx_to_token_for_generation, # Specifically loaded & processed for generation
                    pad_token_id, 
                    eos_token_id_for_generation,
                    device,
                    max_new_tokens=MAX_GENERATE_LENGTH, 
                    temperature=GENERATION_TEMPERATURE,
                    patch_len=MODEL_PATCH_LENGTH, 
                    cls_num=MODEL_CLS_TOKEN_NUMBER, 
                    dff_dim=MODEL_DFF,
                    unk_token_id_for_prompt=token_to_idx.get("<unk>") # Use unk_token_id from main load
                )
                # generate_and_stream_text already calls model.train() at its end

                print(f"Saving model state dictionary to {MODEL_SAVE_PATH}...")
                torch.save(model.state_dict(), MODEL_SAVE_PATH)

        final_epoch_avg_loss = total_loss_epoch / processed_tokens_count
        final_epoch_perplexity = math.exp(min(final_epoch_avg_loss, 700))
        print(f"--- End of Epoch {epoch+1} ---")
        print(f"Average Loss: {final_epoch_avg_loss:.4f} | Perplexity: {final_epoch_perplexity:.2f}")

    print("\nTraining finished.")
    # model_save_path = "transformer_network_language_model.pth"
    # torch.save(model.state_dict(), model_save_path)
    # print(f"Model state dictionary saved to {model_save_path}")