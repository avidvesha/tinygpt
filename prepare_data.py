"""
prepare_data.py — Prepare Wikipedia corpus for TinyGPT training.

Reads from the already-downloaded Wikipedia text files in data/,
samples ~50MB of clean text, and trains a SentencePiece tokenizer.
"""

import os
import re
import random
import sentencepiece as spm

# ── Configuration ─────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
MAX_TEXT_MB = 50           # How much text to sample (in MB)
VOCAB_SIZE = 4000          # SentencePiece vocabulary size
MODEL_PREFIX = os.path.join(SCRIPT_DIR, "tokenizer")
CORPUS_FILE = os.path.join(SCRIPT_DIR, "corpus.txt")

# ── Step 1: Read from local Wikipedia text files ──────────────────────────────
print("=" * 60)
print("STEP 1: Reading Wikipedia text files from data/ ...")
print("=" * 60)

txt_files = sorted([
    os.path.join(DATA_DIR, f)
    for f in os.listdir(DATA_DIR)
    if f.endswith(".txt")
])
print(f"Found {len(txt_files)} text files:")
for f in txt_files:
    size_mb = os.path.getsize(f) / (1024 * 1024)
    print(f"  {os.path.basename(f)}: {size_mb:.1f} MB")

# ── Step 2: Sample ~50MB of text ──────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"STEP 2: Sampling ~{MAX_TEXT_MB} MB of text...")
print("=" * 60)

max_chars = MAX_TEXT_MB * 1024 * 1024
lines = []
total_chars = 0

# Read from the first file (already 5.92 GB — more than enough)
# Read line by line to avoid loading the whole file into memory
src_file = txt_files[0]
print(f"  Reading from: {os.path.basename(src_file)}")

all_lines = []
with open(src_file, "r", encoding="utf-8", errors="ignore") as f:
    for i, line in enumerate(f):
        line = line.strip()
        if len(line) > 50:  # Skip very short lines
            all_lines.append(line)
        if i % 500_000 == 0 and i > 0:
            print(f"  ... read {i:,} lines ({len(all_lines):,} kept)")
        # Read enough lines to have a good pool to sample from
        if len(all_lines) >= 2_000_000:
            break

print(f"  Read {len(all_lines):,} lines total")

# Shuffle and take enough for ~50MB
random.seed(42)
random.shuffle(all_lines)

sampled_lines = []
sampled_chars = 0
for line in all_lines:
    if sampled_chars >= max_chars:
        break
    sampled_lines.append(line)
    sampled_chars += len(line) + 1  # +1 for newline

print(f"  Sampled {len(sampled_lines):,} lines ({sampled_chars / (1024*1024):.1f} MB)")

# ── Step 3: Clean the text ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Cleaning text...")
print("=" * 60)

def clean_text(t):
    """Basic text cleaning for Wikipedia content."""
    t = re.sub(r'\{\{[^}]*\}\}', '', t)         # Remove {{ template }} tags
    t = re.sub(r'\[\[(?:[^|\]]*\|)?', '', t)     # Remove [[ wikilinks
    t = re.sub(r'\]\]', '', t)                    # Remove closing ]]
    t = re.sub(r'<[^>]+>', '', t)                 # Remove HTML tags
    t = re.sub(r'&[a-zA-Z]+;', ' ', t)           # Remove HTML entities
    t = re.sub(r'https?://\S+', '', t)            # Remove URLs
    t = re.sub(r'\s+', ' ', t)                    # Normalize whitespace
    return t.strip()

cleaned = []
for i, line in enumerate(sampled_lines):
    c = clean_text(line)
    if len(c) > 30:
        cleaned.append(c)
    if (i + 1) % 100_000 == 0:
        print(f"  Cleaned {i + 1:,} / {len(sampled_lines):,} lines...")

full_text = "\n".join(cleaned)
print(f"  Cleaned text: {len(full_text) / (1024*1024):.1f} MB ({len(cleaned):,} lines)")

# ── Step 4: Save corpus.txt ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Saving corpus.txt...")
print("=" * 60)

with open(CORPUS_FILE, "w", encoding="utf-8") as f:
    f.write(full_text)

file_size_mb = os.path.getsize(CORPUS_FILE) / (1024 * 1024)
print(f"  Saved: {CORPUS_FILE} ({file_size_mb:.1f} MB)")

# ── Step 5: Train SentencePiece tokenizer ─────────────────────────────────────
print("\n" + "=" * 60)
print(f"STEP 5: Training SentencePiece tokenizer (vocab={VOCAB_SIZE})...")
print("=" * 60)

spm.SentencePieceTrainer.Train(
    input=CORPUS_FILE,
    model_prefix=MODEL_PREFIX,
    vocab_size=VOCAB_SIZE,
    model_type="bpe",
    character_coverage=0.9995,
    input_sentence_size=1_000_000,
    shuffle_input_sentence=True,
    pad_id=3,
    unk_id=0,
    bos_id=1,
    eos_id=2,
)

# Verify tokenizer
sp = spm.SentencePieceProcessor()
sp.load(MODEL_PREFIX + ".model")
test_text = "Machine learning is a subset of artificial intelligence."
encoded = sp.encode(test_text, out_type=str)
encoded_ids = sp.encode(test_text, out_type=int)
print(f"  Tokenizer vocab size: {sp.get_piece_size()}")
print(f"  Test: '{test_text}'")
try:
    print(f"    -> tokens: {encoded}")
except UnicodeEncodeError:
    # Windows console can't display ▁ character
    safe = [t.replace('\u2581', '_') for t in encoded]
    print(f"    -> tokens: {safe}")
print(f"    -> IDs:    {encoded_ids}")

print("\n" + "=" * 60)
print("DATA PREPARATION COMPLETE!")
print(f"  Corpus:    {CORPUS_FILE} ({file_size_mb:.1f} MB)")
print(f"  Tokenizer: {MODEL_PREFIX}.model (vocab={sp.get_piece_size()})")
print("=" * 60)