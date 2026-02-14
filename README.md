# Predictive Keyboard Model with PyTorch

A machine learning-powered predictive keyboard that suggests the next word based on context. Trained on Sherlock Holmes stories using LSTM neural networks.

## 🎯 Features

- **LSTM-based Neural Network**: Uses embedding layer + LSTM + fully connected layer
- **Interactive Web Interface**: Built with Streamlit for easy interaction
- **Real-time Predictions**: Suggests top 5 next words as you type
- **One-Click Word Addition**: Click any suggestion to add it to your text
- **Beautiful UI**: Modern, responsive interface with custom styling

## 🏗️ Project Structure

```
├── P_1.PY                          # Training script
├── app.py                          # Interactive CLI app
├── demo.py                         # Demo script showing predictions
├── web_app.py                      # Streamlit web application
├── model_checkpoint.pth            # Trained model weights
├── sherlock-holm.es_stories_plain-text_advs.txt  # Training data
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 📊 Model Details

- **Architecture**: Embedding → LSTM → Fully Connected Layer
- **Vocabulary Size**: 8,360 words
- **Sequence Length**: 4 words (predicts the next word from last 3 words)
- **Training Data**: Sherlock Holmes stories (~125,772 tokens)
- **Training Epochs**: 5
- **Optimizer**: Adam (lr=0.005)
- **Loss Function**: CrossEntropyLoss

## 🚀 Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/predictive-keyboard.git
cd predictive-keyboard
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv\Scripts\activate  # On Windows
# or
source venv/bin/activate  # On macOS/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train Model (Optional)
```bash
python P_1.PY
```

### 5. Run Streamlit Web App
```bash
streamlit run web_app.py
```

The app will be available at `http://localhost:8501`

## 📝 Usage

### Using the Web Interface (Recommended)
```bash
streamlit run web_app.py
```

1. Type text in the input area
2. Get top 5 word predictions
3. Click any suggestion to add it
4. Continue building your text

### Using the Interactive CLI
```bash
python app.py
```

### Running the Demo
```bash
python demo.py
```

## 💻 Example Predictions

| Input Text | Predictions |
|-----------|------------|
| "sherlock holmes was" | a, the, no, not, that |
| "i was thinking" | ,, ., to, that, in |
| "my dear watson" | ,, ., of, and, in |

## 🔧 Installation Requirements

- Python 3.9+
- PyTorch
- NLTK
- Streamlit
- NumPy

See `requirements.txt` for complete list.

## 🌐 Deployment on Streamlit Cloud

### Step 1: Push to GitHub
```bash
git add .
git commit -m "Initial commit: Predictive Keyboard Model"
git push origin main
```

### Step 2: Deploy on Streamlit Cloud
1. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
2. Click "New app"
3. Select your GitHub repository
4. Select the branch: `main`
5. Select the file: `web_app.py`
6. Click "Deploy"

### Step 3: Configure Secrets (if needed)
In Streamlit Cloud dashboard:
- Go to Settings → Secrets
- Add any API keys or configuration

## 📈 Performance

- **Training Time**: ~2-3 minutes (5 epochs)
- **Inference Time**: <100ms per prediction
- **Model Size**: ~2MB

## 🎓 How It Works

1. **Data Preparation**: Text is tokenized and converted to word indices
2. **Sequence Creation**: 4-word sequences are created (input: 3 words, target: 1 word)
3. **Embedding**: Words are converted to dense vectors (64-dimensional)
4. **LSTM Processing**: Sequential patterns are learned
5. **Prediction**: Output layer predicts next word probabilities
6. **Inference**: Top-k words are selected using softmax probabilities

## 🔮 Future Enhancements

- [ ] Fine-tune on more diverse text datasets
- [ ] Add multi-language support
- [ ] Increase model size for better predictions
- [ ] Add export/import model functionality
- [ ] User preference learning
- [ ] Custom training on user-provided text
- [ ] Mobile app version

## 📄 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

Created for ML Model Development Project - Semester 5

## 🤝 Contributing

Contributions are welcome! Open an issue or submit a pull request.

## 📞 Support

For issues or questions, please open a GitHub issue.

---

**Made with ❤️ using PyTorch and Streamlit**
