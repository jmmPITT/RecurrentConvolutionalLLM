import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import json
import re
import math
from datasets import load_dataset
import random
import os # For model saving path
from network2 import TransformerNetwork
from torch.utils.checkpoint import checkpoint

# Try to import your model from network.py
# try:
#     from network2 import TransformerNetwork
# except ImportError:
#     print("ERROR: Could not import TransformerNetwork from network.py.")
#     print("Please ensure network.py is in the current directory or your PYTHONPATH.")
#     print("The script will exit as the model definition is required.")
#     exit()

# --- Configuration ---
VOCAB_FILE = "wikitext103_vocab.json" # As per your script
LEARNING_RATE = 1e-5                # As per your script
BATCH_SIZE = 3                      # CHANGED as requested
NUM_EPOCHS = 3
PRINT_FREQ = 200  
CLIP_GRAD_NORM = 5000.0               # As per your script
DROPOUT_C_PROB = 0.01                # As per your script

# --- Generation Settings ---
GENERATE_EVERY_N_STEPS = 5000  
DEFAULT_PROMPT_TEXT = "The field of computer science" 
MAX_GENERATE_LENGTH = 120      
GENERATION_TEMPERATURE = 0.7 

# Model-specific parameters (from your script)
MODEL_TOKEN_EMBEDDINGS_DIM = 1024 
MODEL_PATCH_LENGTH = 4096         
MODEL_CLS_TOKEN_NUMBER = 0      
MODEL_DFF = 256                 

MODEL_SAVE_DIR = "trained_models_wt103_batched" # New save dir for clarity
MODEL_SAVE_PATH = os.path.join(MODEL_SAVE_DIR, "transformer_wt103_batched_final.pth") 

# --- Helper Functions for Data Processing ---
# (These are your working versions - UNTOUCHED from your provided script)
PUNCTUATION_REGEX_HELPER = re.compile(r"([,.!?;:\"'`(){}\[\]<>/@#$%^&*=+\-\|_~])")
def simple_tokenizer(text, punctuation_regex=PUNCTUATION_REGEX_HELPER):
    text = text.lower()
    text = punctuation_regex.sub(r" \1 ", text) 
    text = re.sub(r"\s+", " ", text).strip()   
    return text.split()

# This function definition is UNCHANGED from your script
def load_and_numericalize_data(vocab_filepath, tokenizer_fn):
    with open(vocab_filepath, 'r', encoding='utf-8') as f:
        vocab_data = json.load(f)
    token_to_idx = vocab_data['token_to_idx']
    pad_token_id = token_to_idx.get("<pad>")
    unk_token_id = token_to_idx.get("<unk>")
    if pad_token_id is None: raise ValueError("<pad> token not found in vocabulary.")
    if unk_token_id is None: raise ValueError("<unk> token not found in vocabulary.")

    print("Loading WikiText-103 dataset from Hugging Face...") 
    wikitext_dataset_hf = load_dataset("wikitext", "wikitext-103-v1", trust_remote_code=True) 
    train_texts_raw_list = [example['text'] for example in wikitext_dataset_hf['train'] if example['text'].strip()]
    
    print("Numericalizing training corpus...")
    all_corpus_tokens = []
    for text_item in train_texts_raw_list:
        all_corpus_tokens.extend(tokenizer_fn(text_item))
    
    corpus_token_ids = [token_to_idx.get(token, unk_token_id) for token in all_corpus_tokens]
    print(f"Corpus numericalized. Total tokens found: {len(corpus_token_ids)}")
    
    return corpus_token_ids, token_to_idx, pad_token_id, unk_token_id

# --- Text Generation Function (Unchanged from your provided script) ---
def generate_and_stream_text(
    model_to_eval, prompt_str, gen_token_to_idx, gen_idx_to_token, 
    gen_pad_token_id, gen_eos_token_id, device_to_use, 
    max_new_tokens=MAX_GENERATE_LENGTH, temperature=GENERATION_TEMPERATURE,
    patch_len=256, cls_num=MODEL_CLS_TOKEN_NUMBER, dff_dim=MODEL_DFF,
    unk_token_id_for_prompt=0 
    ):
    model_to_eval.eval() 
    c_gen_state = torch.zeros(1, patch_len + cls_num, dff_dim, device=device_to_use)
    
    C1 = torch.zeros(BATCH_SIZE, 256, 64,
                        device=device, requires_grad=False)
    C2 = torch.zeros(BATCH_SIZE, 64, 128,
                    device=device, requires_grad=False)
    C3 = torch.zeros(BATCH_SIZE, 16, 256,
                    device=device, requires_grad=False)
    C4 = torch.zeros(BATCH_SIZE, 4, 512,
                    device=device, requires_grad=False)
    
    prompt_token_strings = simple_tokenizer(prompt_str)
    prompt_token_ids = [gen_token_to_idx.get(t, unk_token_id_for_prompt) for t in prompt_token_strings]
    current_gen_window_ids = [gen_pad_token_id] * patch_len
    
    print(f"Prompt: {prompt_str}") # Removed leading \n for cleaner log during training
    print("Generated: ", end='', flush=True)

    with torch.no_grad():
        for token_id in prompt_token_ids:
            current_gen_window_ids.pop(0)
            current_gen_window_ids.append(token_id)
            input_tensor = torch.tensor([current_gen_window_ids], dtype=torch.long, device=device_to_use)
            C1, C2, C3, C4, _ = model_to_eval(input_tensor, C1 , C2, C3, C4, t=0)

        for _ in range(max_new_tokens):
            input_tensor_for_pred = torch.tensor([current_gen_window_ids], dtype=torch.long, device=device_to_use)
            C1, C2, C3, C4, logits = model_to_eval(input_tensor_for_pred, C1, C2, C3, C4, t=0)
            logits = logits[:,:]
            # logits = logits.squeeze(0)
            if temperature > 0:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_token_id = torch.multinomial(probs, 1).item()
            else:
                next_token_id = torch.argmax(logits, dim=-1).item()

            if gen_eos_token_id is not None and next_token_id == gen_eos_token_id:
                print(" <eos>", end='')
                break 
            current_gen_window_ids.pop(0)
            current_gen_window_ids.append(next_token_id)
            next_token_str = gen_idx_to_token.get(next_token_id, "<unk>")
            print(f"{next_token_str} ", end='', flush=True)
    
    print("\n--- End of Generation ---")
    model_to_eval.train()

def step_forward(x, C1, C2, C3, C4, CBG1):
        return model(x, C1, C2, C3, C4, CBG1)

# --- Main Training Script ---
if __name__ == "__main__":
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Prepare Data (using your load_and_numericalize_data)
    corpus_token_ids_list, token_to_idx, pad_token_id, unk_token_id_main = \
        load_and_numericalize_data(VOCAB_FILE, simple_tokenizer)
    
    # vocab_size is determined by the loaded VOCAB_FILE (wikitext103_vocab.json)
    # This will be used if your model's __init__ needs it.
    # If your network.py hardcodes token_embeddings_number, this is just for reference.
    vocab_size_from_loaded_file = len(token_to_idx) 

    # Load idx_to_token for generation (your existing, corrected logic based on your JSON)
    print(f"Loading {VOCAB_FILE} again for idx_to_token map for generation...")
    with open(VOCAB_FILE, 'r', encoding='utf-8') as f_vocab_gen:
        loaded_vocab_for_gen = json.load(f_vocab_gen)
    if 'idx_to_token' not in loaded_vocab_for_gen:
        raise ValueError(f"'idx_to_token' field not found in {VOCAB_FILE}")
    idx_to_token_for_generation = {
        v_idx: k_token 
        for k_token, v_idx in loaded_vocab_for_gen['idx_to_token'].items()
    }
    for special_token_str, special_token_id_val in token_to_idx.items():
        if special_token_str in ["<unk>", "<pad>", "<sos>", "<eos>"]:
             idx_to_token_for_generation[special_token_id_val] = special_token_str
    print(f"idx_to_token map for generation processed. Example: ID 0 -> '{idx_to_token_for_generation.get(0, 'NOT FOUND')}'")
    eos_token_id_for_generation = token_to_idx.get("<eos>")

    # --- MODIFIED: Data Clipping and Batching ---
    num_corpus_tokens_to_use = 100_000_000 
    actual_corpus_tokens = corpus_token_ids_list[:num_corpus_tokens_to_use]
    if len(actual_corpus_tokens) < num_corpus_tokens_to_use:
        print(f"Warning: Full corpus has {len(corpus_token_ids_list)} tokens, using {len(actual_corpus_tokens)} for training (less than desired {num_corpus_tokens_to_use}).")
    
    # Ensure enough data for at least one full step for all batches
    # Each step requires MODEL_PATCH_LENGTH for input and 1 for target
    min_tokens_needed_for_batching = BATCH_SIZE * (MODEL_PATCH_LENGTH + 1)
    if len(actual_corpus_tokens) < min_tokens_needed_for_batching: 
        raise ValueError(
            f"Clipped corpus ({len(actual_corpus_tokens)} tokens) too small for BATCH_SIZE={BATCH_SIZE} "
            f"and MODEL_PATCH_LENGTH={MODEL_PATCH_LENGTH}. "
            f"Need at least {min_tokens_needed_for_batching} tokens."
        )

    stream_length = len(actual_corpus_tokens) // BATCH_SIZE
    trimmed_corpus_size = BATCH_SIZE * stream_length
    corpus_tensor = torch.tensor(actual_corpus_tokens[:trimmed_corpus_size], dtype=torch.long)
    
    # Reshape data into BATCH_SIZE parallel streams
    batched_data_streams = corpus_tensor.view(BATCH_SIZE, stream_length).to(device)
    print(f"Data reshaped into {BATCH_SIZE} streams of length {stream_length} for training.")


    # 2. Initialize Model, Optimizer, Criterion
    # THIS LINE IS UNCHANGED FROM YOUR SCRIPT - it assumes network.py handles vocab size correctly.
    # If network.py hardcodes token_embeddings_number to WT2's size, this will be an issue.
    # For this to work with WT103, network.py's TransformerNetwork must be initialized
    # with the vocab_size from wikitext103_vocab.json.
    # A robust way is: model = TransformerNetwork(beta=LEARNING_RATE, input_dims=MODEL_TOKEN_EMBEDDINGS_DIM, vocab_size_from_data=vocab_size_from_loaded_file).to(device)
    # But I will use your exact line as requested.
    model = TransformerNetwork().to(device)
    checkpoint_path = "/home/jonathan/LLM/trained_models_wt103_batched/transformer_network_language_model30000.pth"
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    
    print(f"Model imported from network.py using its internal vocabulary settings.")
    if hasattr(model, 'token_embeddings_number') and model.token_embeddings_number != vocab_size_from_loaded_file:
        print(f"CRITICAL WARNING: Model's internal vocab size ({model.token_embeddings_number}) "
              f"does NOT match loaded vocab size from {VOCAB_FILE} ({vocab_size_from_loaded_file}). "
              "This will likely cause errors or incorrect behavior. Ensure network.py's "
              "TransformerNetwork is configured for the new vocabulary size.")
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, 
                           betas=(0.9, 0.99), eps=1e-8, weight_decay=1e-6)
    criterion = nn.CrossEntropyLoss()

    print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # 3. Training Loop
    if not os.path.exists(MODEL_SAVE_DIR):
        os.makedirs(MODEL_SAVE_DIR)
        print(f"Created directory for saving models: {MODEL_SAVE_DIR}")

    for epoch in range(NUM_EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{NUM_EPOCHS} ---")
        model.train()

        # MODIFIED: current_C_state is now batched
        # C = torch.zeros(BATCH_SIZE, 
        #                   MODEL_PATCH_LENGTH + MODEL_CLS_TOKEN_NUMBER, 
        #                   MODEL_DFF, 
        #                   device=device)
        C1 = torch.zeros(BATCH_SIZE, 256, 256,
                        device=device, requires_grad=True)
        C2 = torch.zeros(BATCH_SIZE, 64, 512,
                        device=device, requires_grad=True)
        C3 = torch.zeros(BATCH_SIZE, 16, 1024,
                        device=device, requires_grad=True)
        C4 = torch.zeros(BATCH_SIZE, 4, 2048,
                        device=device, requires_grad=True)
        CBG1 = torch.zeros(BATCH_SIZE, 256, 256,
                        device=device, requires_grad=True)
        CBG2 = torch.zeros(BATCH_SIZE, 256, 256,
                        device=device, requires_grad=True)
        CBG3 = torch.zeros(BATCH_SIZE, 256, 256,
                        device=device, requires_grad=True)
        CBG4 = torch.zeros(BATCH_SIZE, 256, 256,
                        device=device, requires_grad=True)
        dropout_layer = nn.Dropout(p=0.2)



        
        total_loss_epoch = 0
        processed_batch_steps_for_loss_avg = 0 
        accumulated_loss_for_step = 0 
        
        # MODIFIED: Initialize a list of windows, one for each stream in the batch
        current_input_windows_batch_list = [[pad_token_id] * MODEL_PATCH_LENGTH for _ in range(BATCH_SIZE)]
        
        # num_steps_per_stream defines how many predictions are made per stream
        num_steps_per_stream = stream_length - 1 

        i = 30000
        gradient_accumulation_steps =  torch.randint(50, 1600, (1,)).item() # As per your script
        # gradient_accumulation_steps =  50

        while i < num_steps_per_stream:
        # for i in range(num_steps_per_stream): 
            # MODIFIED: Prepare batch of input windows and targets
            batch_input_windows_for_tensor_list = [] # Use a different name to avoid confusion
            for b_idx in range(BATCH_SIZE):
                current_input_windows_batch_list[b_idx].pop(0)
                # batched_data_streams[b_idx, i] is the last token for the current window of stream b_idx
                current_input_windows_batch_list[b_idx].append(batched_data_streams[b_idx, i].item())
                batch_input_windows_for_tensor_list.append(current_input_windows_batch_list[b_idx])
            
            input_ids_tensor_batch = torch.tensor(batch_input_windows_for_tensor_list, dtype=torch.long, device=device)
            # Target tokens are the next token for each stream
            target_tensor_batch = batched_data_streams[:, i+1] # Shape: (BATCH_SIZE)
            
            if i % 256 == 0:
                logits_batch, _, _, _, C4, CBG1  = checkpoint(step_forward, input_ids_tensor_batch, C1, C2, C3, C4, CBG1)            # print(logits_batch.shape)
            elif i % 128 == 0:
                logits_batch, _, _, C3, _, CBG1  = checkpoint(step_forward, input_ids_tensor_batch, C1, C2, C3, C4, CBG1)           # print(logits_batch.shape)
            elif i % 64 == 0:
                logits_batch, _, C2, _, _, CBG1  = checkpoint(step_forward, input_ids_tensor_batch, C1, C2, C3, C4, CBG1)           # print(logits_batch.shape)
            elif i % 32 == 0:
                logits_batch, C1, _, _, _, CBG1  = checkpoint(step_forward, input_ids_tensor_batch, C1, C2, C3, C4, CBG1)           # print(logits_batch.shape)
            else:
                logits_batch, _, _, _, _, CBG1  = checkpoint(step_forward, input_ids_tensor_batch, C1, C2, C3, C4, CBG1)           # print(logits_batch.shape)
            # logits shape is (batch, 9, d_softmax)
            loss_this_step = criterion(logits_batch.view(BATCH_SIZE, -1), target_tensor_batch) # CrossEntropyLoss averages over batch
            accumulated_loss_for_step += loss_this_step


            
            if (i + 1) % gradient_accumulation_steps == 0 or (i + 1) == num_steps_per_stream:
                optimizer.zero_grad()
                accumulated_loss_for_step.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD_NORM)
                optimizer.step()
                C1 = C1.detach().requires_grad_() 
                C2 = C2.detach().requires_grad_() 
                C3 = C3.detach().requires_grad_() 
                C4 = C4.detach().requires_grad_() 
                CBG1 = CBG1.detach().requires_grad_() 
                # CBG2 = CBG2.detach().requires_grad_() 
                # CBG3 = CBG3.detach().requires_grad_() 
                # CBG4 = CBG4.detach().requires_grad_() 
                C1 = dropout_layer(C1)
                C2 = dropout_layer(C2)
                C3 = dropout_layer(C3)
                C4 = dropout_layer(C4)
                CBG1 = dropout_layer(CBG1)
                # CBG2 = dropout_layer(CBG2)
                # CBG3 = dropout_layer(CBG3)
                # CBG4 = dropout_layer(CBG4)
                # C1 = C1.detach() 

                accumulated_loss_for_step = 0 
                gradient_accumulation_steps =  torch.randint(50, 1600, (1,)).item() # As per your script
                # gradient_accumulation_steps =  50 # As per your script

            # else: 
            #     current_C_state = new_C_state_from_model.detach()

            total_loss_epoch += loss_this_step.item() 
            processed_batch_steps_for_loss_avg += 1

            if (i + 1) % PRINT_FREQ == 0:
                current_avg_loss = total_loss_epoch / processed_batch_steps_for_loss_avg
                current_perplexity = math.exp(min(current_avg_loss, 700))
                print(f"Epoch {epoch+1}, Step {i+1}/{num_steps_per_stream} | Train Avg Batch Loss: {current_avg_loss:.4f} | Perplexity: {current_perplexity:.2f}")
            
            if (i + 1) % GENERATE_EVERY_N_STEPS == 0:
                #             model_to_eval, prompt_str, gen_token_to_idx, gen_idx_to_token, 
                # gen_pad_token_id, gen_eos_token_id, device_to_use, 
                # max_new_tokens=MAX_GENERATE_LENGTH, temperature=GENERATION_TEMPERATURE,
                # patch_len=MODEL_PATCH_LENGTH, cls_num=MODEL_CLS_TOKEN_NUMBER, dff_dim=MODEL_DFF,
                # unk_token_id_for_prompt=0 
                # ):
                # generate_and_stream_text(
                #     model, DEFAULT_PROMPT_TEXT, token_to_idx, idx_to_token_for_generation, 
                #     pad_token_id, eos_token_id_for_generation, device
                #     # Other params use defaults
                # )
                # Saving model (as in your script)
                step_save_path = os.path.join(MODEL_SAVE_DIR, f"transformer_network_language_model"+str(i+1)+".pth")
                print(f"\nSaving model state dictionary to {step_save_path}...")
                torch.save(model.state_dict(), step_save_path)
                print(f"Model successfully saved to {step_save_path}")

            i += 1
        
        final_epoch_avg_loss = total_loss_epoch / processed_batch_steps_for_loss_avg if processed_batch_steps_for_loss_avg > 0 else float('inf')
        final_epoch_perplexity = math.exp(min(final_epoch_avg_loss, 700))
        print(f"--- End of Epoch {epoch+1} ---")
        print(f"Average Batch Loss: {final_epoch_avg_loss:.4f} | Perplexity: {final_epoch_perplexity:.2f}")

        epoch_save_path = os.path.join(MODEL_SAVE_DIR, f"transformer_network_language_model.pth")
        print(f"Saving model state dictionary to {epoch_save_path}...")
        torch.save(model.state_dict(), epoch_save_path)
        print(f"Model successfully saved to {epoch_save_path}")

    print("\nTraining finished.")
    print(f"Saving final model state dictionary to {MODEL_SAVE_PATH}...")
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model successfully saved to {MODEL_SAVE_PATH}")