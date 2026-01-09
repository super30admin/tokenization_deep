# Week 10 — Day 3: Tokenization Deep Dive

## Goal
Implement and compare modern tokenization strategies used in LLM pipelines:
- **BPE** (Byte Pair Encoding) merges
- **WordPiece-style** greedy segmentation with an `##` continuation convention
- **SentencePiece-Unigram-like** segmentation using dynamic programming over a learned piece set

Everything runs **offline** on a small built-in corpus.

## Outcome
By the end you will be able to:
- Explain why tokenization matters for model capacity, OOV behavior, and compute
- Implement a BPE trainer and encoder
- Implement WordPiece-style encoding (greedy longest-match)
- Implement DP-based unigram segmentation given a piece vocabulary + piece scores
- Compare vocab size, average tokens/character, and failure modes

## How to Start
Open:
- `token_student_lab.ipynb`

Run top-to-bottom.

## Lab Rules
- Offline-only.
- Deterministic RNG.
- No hardcoded outputs.

## Out of Scope
- Full production tokenizers (HF tokenizers internals)
- UTF-8 byte-level BPE (we do character-level for simplicity)

## Dataset + Why
A tiny English corpus with punctuation + numbers to surface edge cases. This keeps the focus on algorithms.

---

## Sections / Tasks

### 0 — Corpus + normalization
- Normalize whitespace and unicode-ish quirks (minimal)
- Pre-tokenize into “words + punctuation”

### 1 — BPE
- Learn merges from a tokenized word list
- Encode words by applying merges

### 2 — WordPiece-style
- Build a piece vocab and do greedy longest-match
- Use `##` prefix for non-initial subwords

### 3 — Unigram-style DP segmentation
- Given a set of pieces + scores, choose best segmentation with DP
- Show how the DP differs from greedy

### 4 — Comparison
- Token counts per sentence
- OOV/UNK rate under restricted vocab
- Pros/cons summary

---

## Checkpoint Questions
1. Why do BPE/WordPiece reduce OOV vs word-level tokenization?
2. Why do subword tokenizers help with morphology and rare words?
3. Why can greedy tokenization be suboptimal?
4. What tradeoffs change when you tokenize at the byte level?

## Interview Angles / Gotchas
- Boundary markers (`</w>`) and why they matter
- Deterministic training (tie-breaking)
- Complexity: naive merge learning can be expensive

## Submission Expectations
- Completed notebook
- Implementations run end-to-end
- Short comparison write-up

## Stretch Problems
- Add byte-level preprocessing.
- Add dropout to merges (BPE-dropout idea).
- Evaluate average tokens/char vs vocab size.
