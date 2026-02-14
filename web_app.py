import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from nltk.tokenize import word_tokenize

# Set page config
st.set_page_config(
    page_title="Predictive Keyboard",
    page_icon="⌨️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        padding: 10px;
        border-radius: 5px;
    }
    .suggestion-box {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        cursor: pointer;
    }
    .header {
        text-align: center;
        color: #1f77b4;
        font-size: 36px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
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
    
    return model, vocab_size, word2idx, idx2word, sequence_length

model, vocab_size, word2idx, idx2word, sequence_length = load_model()

def encode(seq):
    return [word2idx.get(word, 0) for word in seq]

def get_suggestions(text_prompt, top_k=5):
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

# Header
st.markdown('<div class="header">⌨️ Predictive Keyboard</div>', unsafe_allow_html=True)
st.markdown("---")

# Initialize session state for text
if 'text' not in st.session_state:
    st.session_state.text = ""

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("✍️ Type Your Text")
    user_text = st.text_area(
        "Enter text here:",
        value=st.session_state.text,
        height=150,
        key="text_input",
        placeholder="Start typing... e.g., 'sherlock holmes was'"
    )
    st.session_state.text = user_text

with col2:
    st.subheader("📊 Model Info")
    st.metric("Vocabulary Size", vocab_size)
    st.metric("Sequence Length", sequence_length)
    st.info("💡 Trained on Sherlock Holmes stories")

# Predictions
st.markdown("---")
st.subheader("🎯 Next Word Predictions")

if user_text.strip():
    try:
        suggestions = get_suggestions(user_text, top_k=5)
        
        if suggestions:
            # Display as columns for better UX
            cols = st.columns(len(suggestions))
            for idx, (col, suggestion) in enumerate(zip(cols, suggestions)):
                with col:
                    if st.button(
                        f"#{idx + 1}\n{suggestion}",
                        key=f"btn_{idx}",
                        use_container_width=True
                    ):
                        st.session_state.text = user_text + " " + suggestion
                        st.rerun()
            
            # Alternative: Display as selectbox
            st.divider()
            selected = st.selectbox(
                "Or select from dropdown:",
                suggestions,
                key="dropdown_select"
            )
            
            if st.button("Add Selected Word", use_container_width=True):
                st.session_state.text = user_text + " " + selected
                st.rerun()
        else:
            st.info("💬 Need at least 3 words to get predictions. Keep typing!")
    
    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("👉 Start typing to see predictions!")

# Bottom controls
st.markdown("---")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Clear Text", use_container_width=True):
        st.session_state.text = ""
        st.rerun()

with col2:
    if st.button("Copy Text", use_container_width=True):
        st.write(f"📋 Text: `{st.session_state.text}`")

with col3:
    if st.button("Reset All", use_container_width=True):
        st.session_state.text = ""
        st.rerun()

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #888;'>
        <small>🚀 Powered by PyTorch LSTM | 📚 Trained on Sherlock Holmes</small>
    </div>
""", unsafe_allow_html=True)
