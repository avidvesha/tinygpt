"""
train.py — Optimized TinyGPT training on Wikipedia corpus.

Improvements over original tinygpt.py:
- GPU acceleration (CUDA)
- Larger model (192 dim, 6 heads, 6 layers, 128 context)
- Proper vocab size (4000 via SentencePiece)
- Cosine LR scheduler with warmup
- Gradient clipping
- Train/val split with separate eval
- Checkpoint saving
- Top-k sampling for generation
- Progress logging with ETA
"""

import os
import sys
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import sentencepiece as spm

from transformer_blocks import Block

# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Model hyperparameters
BLOCK_SIZE = 6          # Context window (tokens) — original was 6
EMBEDDING_DIM = 32       # Embedding dimension — original was 32
N_HEADS = 2               # Number of attention heads — original was 2
N_LAYERS = 2             # Number of transformer blocks — original was 2
DROPOUT = 0             # Dropout rate — original had none

# Training hyperparameters
BATCH_SIZE = 16           # Batch size — original was 16
LEARNING_RATE = 1e-3       # Peak learning rate — original was 1e-3
WARMUP_STEPS = 200         # LR warmup steps
MAX_STEPS = 2000           # Total training steps — original was 1500
EVAL_INTERVAL = 500        # Evaluate every N steps
EVAL_ITERS = 100            # Batches to average for eval loss
LOG_INTERVAL = 100          # Print loss every N steps
GRAD_CLIP = 1.0            # Gradient clipping max norm

# Files
CORPUS_FILE = os.path.join(SCRIPT_DIR, "corpus.txt")
TOKENIZER_MODEL = os.path.join(SCRIPT_DIR, "tokenizer.model")
CHECKPOINT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")

# ══════════════════════════════════════════════════════════════════════════════
# Device setup
# ══════════════════════════════════════════════════════════════════════════════
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Torch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("WARNING: No GPU detected! Training will be very slow on CPU.")
print(f"Device: {device}")
print()

# ══════════════════════════════════════════════════════════════════════════════
# Load tokenizer and data
# ══════════════════════════════════════════════════════════════════════════════
print("Loading tokenizer...")
sp = spm.SentencePieceProcessor()
sp.load(TOKENIZER_MODEL)
vocab_size = sp.get_piece_size()
print(f"Vocab size: {vocab_size}")

print("Loading and tokenizing corpus...")
with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    text = f.read()

print(f"Corpus size: {len(text) / (1024*1024):.1f} MB ({len(text):,} characters)")

ids = sp.encode(text, out_type=int)
data = torch.tensor(ids, dtype=torch.long)
print(f"Tokenized: {len(data):,} tokens")

# Train/val split (90/10)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]
print(f"Train: {len(train_data):,} tokens | Val: {len(val_data):,} tokens")
print()

# ══════════════════════════════════════════════════════════════════════════════
# Batch generation
# ══════════════════════════════════════════════════════════════════════════════
def get_batch(split):
    """Generate a random batch of inputs (x) and targets (y)."""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([d[i:i + BLOCK_SIZE] for i in ix])
    y = torch.stack([d[i + 1:i + BLOCK_SIZE + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    """Average loss over multiple batches for train and val."""
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# ══════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════
class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, EMBEDDING_DIM)
        self.position_embedding = nn.Embedding(BLOCK_SIZE, EMBEDDING_DIM)
        self.blocks = nn.Sequential(
            *[Block(EMBEDDING_DIM, BLOCK_SIZE, N_HEADS, DROPOUT) for _ in range(N_LAYERS)]
        )
        self.ln_f = nn.LayerNorm(EMBEDDING_DIM)
        self.head = nn.Linear(EMBEDDING_DIM, vocab_size)

        # Weight tying (share embedding weights with output head)
        # This is a common technique that reduces parameters and improves performance
        # Only works when embedding_dim == head input dim, which it does here
        self.head.weight = self.token_embedding.weight

        self._init_weights()

    def _init_weights(self):
        """Xavier/Kaiming-style init for better training start."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)                          # (B, T, C)
        pos_emb = self.position_embedding(torch.arange(T, device=device))  # (T, C)
        x = tok_emb + pos_emb                                        # (B, T, C)
        x = self.blocks(x)                                            # (B, T, C)
        x = self.ln_f(x)                                              # (B, T, C)
        logits = self.head(x)                                         # (B, T, vocab)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        """Generate text with temperature scaling and top-k sampling."""
        for _ in range(max_new_tokens):
            # Crop context to block_size
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            # Top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx


# ══════════════════════════════════════════════════════════════════════════════
# Initialize model
# ══════════════════════════════════════════════════════════════════════════════
model = TinyGPT().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {n_params:,}")
print(f"Model size: ~{n_params * 4 / (1024*1024):.1f} MB (float32)")
print(f"Config: {N_LAYERS}L / {N_HEADS}H / {EMBEDDING_DIM}D / {BLOCK_SIZE}ctx / {vocab_size}vocab")
print()

# ══════════════════════════════════════════════════════════════════════════════
# Optimizer and scheduler
# ══════════════════════════════════════════════════════════════════════════════
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

def get_lr(step):
    """Cosine decay with linear warmup."""
    if step < WARMUP_STEPS:
        return LEARNING_RATE * step / WARMUP_STEPS
    decay_ratio = (step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return LEARNING_RATE * 0.1 + coeff * (LEARNING_RATE - LEARNING_RATE * 0.1)

# ══════════════════════════════════════════════════════════════════════════════
# Training loop
# ══════════════════════════════════════════════════════════════════════════════
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

print("=" * 60)
print("TRAINING START")
print("=" * 60)

best_val_loss = float('inf')
start_time = time.time()

for step in range(MAX_STEPS):
    # Update learning rate
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # Forward + backward
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()

    # Logging
    if step % LOG_INTERVAL == 0:
        elapsed = time.time() - start_time
        steps_per_sec = (step + 1) / elapsed if elapsed > 0 else 0
        eta = (MAX_STEPS - step) / steps_per_sec if steps_per_sec > 0 else 0
        print(f"Step {step:5d}/{MAX_STEPS} | loss={loss.item():.4f} | "
              f"lr={lr:.2e} | {steps_per_sec:.1f} steps/s | ETA: {eta/60:.1f}min")

    # Evaluation + checkpoint
    if step > 0 and step % EVAL_INTERVAL == 0:
        losses = estimate_loss()
        print(f"\n  -- EVAL @ step {step} --")
        print(f"  Train loss: {losses['train']:.4f}")
        print(f"  Val   loss: {losses['val']:.4f}")

        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
            torch.save({
                'step': step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'config': {
                    'vocab_size': vocab_size,
                    'block_size': BLOCK_SIZE,
                    'embedding_dim': EMBEDDING_DIM,
                    'n_heads': N_HEADS,
                    'n_layers': N_LAYERS,
                    'dropout': DROPOUT,
                }
            }, ckpt_path)
            print(f"  * New best! Saved checkpoint (val_loss={best_val_loss:.4f})")
        print()

# Final evaluation
total_time = time.time() - start_time
losses = estimate_loss()
print("=" * 60)
print(f"TRAINING COMPLETE in {total_time/60:.1f} minutes")
print(f"Final train loss: {losses['train']:.4f}")
print(f"Final val   loss: {losses['val']:.4f}")
print(f"Best  val   loss: {best_val_loss:.4f}")
print("=" * 60)

# Save final model
final_path = os.path.join(CHECKPOINT_DIR, "final_model.pt")
torch.save({
    'step': MAX_STEPS,
    'model_state_dict': model.state_dict(),
    'val_loss': losses['val'],
    'config': {
        'vocab_size': vocab_size,
        'block_size': BLOCK_SIZE,
        'embedding_dim': EMBEDDING_DIM,
        'n_heads': N_HEADS,
        'n_layers': N_LAYERS,
        'dropout': DROPOUT,
    }
}, final_path)
print(f"Final model saved to: {final_path}")

# ══════════════════════════════════════════════════════════════════════════════
# Generate sample text
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("GENERATING SAMPLE TEXT")
print("=" * 60)

prompts = [
    "Agatha",
    "Christie",
    "Hercule Poirot",
]

# Write generated text to file (avoids Windows console encoding issues)
gen_file = os.path.join(SCRIPT_DIR, "generated_samples.txt")
model.eval()
with open(gen_file, "w", encoding="utf-8") as gf:
    for prompt in prompts:
        context = torch.tensor([sp.encode(prompt)], dtype=torch.long).to(device)
        with torch.no_grad():
            out = model.generate(context, max_new_tokens=100, temperature=0.8, top_k=40)
        generated = sp.decode(out[0].tolist())
        
        # Write to file (full Unicode support)
        gf.write(f"Prompt: '{prompt}'\n")
        gf.write(f"Output: {generated[:500]}\n")
        gf.write("-" * 60 + "\n\n")
        
        # Print to console (ASCII-safe)
        try:
            print(f"\nPrompt: '{prompt}'")
            print(f"Output: {generated[:300]}")
            print("-" * 40)
        except UnicodeEncodeError:
            safe = generated[:300].encode('ascii', errors='replace').decode('ascii')
            print(f"\nPrompt: '{prompt}'")
            print(f"Output: {safe}")
            print("-" * 40)

print(f"\nFull generated samples saved to: {gen_file}")