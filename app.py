#!/usr/bin/env python
"""
Interactive Predictive Keyboard Application
Allows users to type text and get next word predictions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from nltk.tokenize import word_tokenize

# Load model and vocabulary
print("Loading model and vocabulary...")
checkpoint = torch.load('model_checkpoint.pth')

vocab_size = checkpoint['vocab_size']
word2idx = checkpoint['word2idx']
idx2word = checkpoint['idx2word']
sequence_length = checkpoint['sequence_length']

# Rebuild model architecture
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
    """Convert words to indices"""
    return [word2idx.get(word, 0) for word in seq]  # 0 for unknown words

def suggest_next_words(text_prompt, top_k=5):
    """Predict top-k next words given a text prompt"""
    tokens = word_tokenize(text_prompt.lower())
    
    if len(tokens) < sequence_length - 1:
        return [f"(Need at least {sequence_length - 1} words)"]
    
    input_seq = tokens[-(sequence_length - 1):]
    input_tensor = torch.tensor(encode(input_seq)).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1).squeeze()
        top_indices = torch.topk(probs, min(top_k, len(probs))).indices.tolist()
    
    return [idx2word.get(idx, 'UNK') for idx in top_indices]

def main():
    """Main interactive loop"""
    print("\n" + "="*60)
    print("  PREDICTIVE KEYBOARD - Interactive Next Word Suggester")
    print("="*60)
    print(f"\nModel loaded successfully!")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Sequence length: {sequence_length}")
    print("\nInstructions:")
    print("  - Type text and press Enter to get suggestions")
    print("  - Type 'quit' or 'exit' to close")
    print("  - Type 'clear' to reset")
    print("-"*60 + "\n")
    
    current_text = ""
    
    while True:
        print(f"\n📝 Current text: {current_text}")
        user_input = input("➤ Type more text (or command): ").strip()
        
        if user_input.lower() in ['quit', 'exit']:
            print("\n👋 Thank you for using Predictive Keyboard!")
            break
        
        if user_input.lower() == 'clear':
            current_text = ""
            print("✓ Text cleared!")
            continue
        
        if not user_input:
            continue
        
        # Add user input to current text
        current_text += " " + user_input if current_text else user_input
        current_text = current_text.strip()
        
        # Get suggestions
        try:
            suggestions = suggest_next_words(current_text, top_k=5)
            print(f"\n💡 Next word suggestions:")
            for i, word in enumerate(suggestions, 1):
                print(f"   {i}. {word}")
            
            # Ask user to select or continue
            choice = input("\n  Select number (1-5), type more, or press Enter to continue: ").strip()
            
            if choice.isdigit() and 1 <= int(choice) <= len(suggestions):
                selected_word = suggestions[int(choice) - 1]
                current_text += " " + selected_word
                print(f"✓ Added: {selected_word}")
        
        except Exception as e:
            print(f"⚠️  Error: {e}")

if __name__ == "__main__":
    main()
