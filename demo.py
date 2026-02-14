#!/usr/bin/env python
"""
Predictive Keyboard Demo - Shows examples of predictions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from nltk.tokenize import word_tokenize

# Load model and vocabulary
print("\n" + "="*60)
print("  PREDICTIVE KEYBOARD - Demo")
print("="*60 + "\n")

checkpoint = torch.load('model_checkpoint.pth')

vocab_size = checkpoint['vocab_size']
word2idx = checkpoint['word2idx']
idx2word = checkpoint['idx2word']
sequence_length = checkpoint['sequence_length']

class PredictiveKeyboard(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128):
        super(PredictiveKeyboard, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        output, _ = self.lstm(x)
        output = self.fc(output[:, -1, :])
        return output

model = PredictiveKeyboard(vocab_size)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

def encode(seq):
    return [word2idx.get(word, 0) for word in seq]

def suggest_next_words(text_prompt, top_k=5):
    tokens = word_tokenize(text_prompt.lower())
    
    if len(tokens) < sequence_length - 1:
        return []
    
    input_seq = tokens[-(sequence_length - 1):]
    input_tensor = torch.tensor(encode(input_seq)).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1).squeeze()
        top_indices = torch.topk(probs, min(top_k, len(probs))).indices.tolist()
    
    return [idx2word.get(idx, 'UNK') for idx in top_indices]

# Demo Examples
test_prompts = [
    "sherlock holmes was",
    "i was thinking",
    "it is a great",
    "the game is",
    "my dear watson"
]

print("📝 DEMO: Testing predictions for various prompts\n")
print("-" * 60)

for prompt in test_prompts:
    suggestions = suggest_next_words(prompt)
    print(f"\n📌 Your text: \"{prompt}\"")
    print(f"💡 Top suggestions for next word:")
    if suggestions:
        for i, word in enumerate(suggestions, 1):
            print(f"   {i}. {word}")
    else:
        print("   (Not enough context)")

print("\n" + "="*60)
print("✅ How to run the interactive app:")
print("   python app.py")
print("\n   Then type your text and press Enter to get suggestions!")
print("="*60 + "\n")
