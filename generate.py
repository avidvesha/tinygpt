"""
generate.py — Generate text from a trained TinyGPT checkpoint.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import sentencepiece as spm
from transformer_blocks import Block

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Load config from checkpoint
ckpt_path = os.path.join(SCRIPT_DIR, "checkpoints", "final_model.pt")
if not os.path.exists(ckpt_path):
    ckpt_path = os.path.join(SCRIPT_DIR, "checkpoints", "best_model.pt")

checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
config = checkpoint['config']

BLOCK_SIZE = config['block_size']
EMBEDDING_DIM = config['embedding_dim']
N_HEADS = config['n_heads']
N_LAYERS = config['n_layers']
DROPOUT = config['dropout']
vocab_size = config['vocab_size']

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load tokenizer
sp = spm.SentencePieceProcessor()
sp.load(os.path.join(SCRIPT_DIR, "tokenizer.model"))

# Build model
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
        self.head.weight = self.token_embedding.weight

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

model = TinyGPT().to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Loaded checkpoint: {ckpt_path}")
print(f"Val loss: {checkpoint['val_loss']:.4f} | Step: {checkpoint['step']}")
print(f"Config: {N_LAYERS}L/{N_HEADS}H/{EMBEDDING_DIM}D/{BLOCK_SIZE}ctx/{vocab_size}vocab")
print()

# Interactive generation
print("Type a prompt and press Enter to generate text.")
print("Commands:  /temp 0.5  (set temperature)  /len 200  (set max tokens)  /quit  (exit)")
print("-" * 50)

temperature = 0.8
max_tokens = 150

while True:
    try:
        prompt = input("\nYou> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nBye!")
        break

    if not prompt:
        continue

    # Handle commands
    if prompt.lower() == "/quit":
        print("Bye!")
        break
    if prompt.lower().startswith("/temp "):
        try:
            temperature = float(prompt.split()[1])
            print(f"  Temperature set to {temperature}")
        except (ValueError, IndexError):
            print("  Usage: /temp 0.5")
        continue
    if prompt.lower().startswith("/len "):
        try:
            max_tokens = int(prompt.split()[1])
            print(f"  Max tokens set to {max_tokens}")
        except (ValueError, IndexError):
            print("  Usage: /len 200")
        continue

    # Generate
    context = torch.tensor([sp.encode(prompt)], dtype=torch.long).to(device)
    with torch.no_grad():
        out = model.generate(context, max_new_tokens=max_tokens, temperature=temperature, top_k=40)
    generated = sp.decode(out[0].tolist())

    try:
        print(f"\n{generated}")
    except UnicodeEncodeError:
        print(f"\n{generated.encode('ascii', errors='replace').decode('ascii')}")