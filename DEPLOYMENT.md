# 🚀 Deployment Guide

This document explains how to deploy the Predictive Keyboard Model to GitHub and Streamlit Cloud.

## Step 1: Create GitHub Repository

### Option A: Using GitHub Web Interface
1. Go to [github.com](https://github.com) and log in
2. Click the **+** icon in top-right → **New repository**
3. Repository name: `predictive-keyboard` (or your choice)
4. Description: "ML-powered predictive keyboard using LSTM and PyTorch"
5. Choose **Public** (for Streamlit Cloud deployment)
6. **Do NOT initialize** with README (we already have one)
7. Click **Create repository**

### Option B: Using GitHub CLI
```bash
gh repo create predictive-keyboard --public --source=. --remote=origin --push
```

## Step 2: Push Code to GitHub

```bash
cd "C:\Users\AKSHAT\OneDrive\Desktop\ml 5sem\PROJECTS\Predictive Keyboard Model with PyTorch"

# Add remote repository (replace with your GitHub repo URL)
git remote add origin https://github.com/YOUR_USERNAME/predictive-keyboard.git

# Rename branch to main (if needed)
git branch -M main

# Push to GitHub
git push -u origin main
```

## Step 3: Deploy on Streamlit Cloud

### 3.1 Sign Up for Streamlit Cloud
1. Visit [streamlit.io/cloud](https://streamlit.io/cloud)
2. Click **Sign up**
3. Choose **Sign in with GitHub**
4. Authorize Streamlit Cloud to access your GitHub repos

### 3.2 Deploy Your App
1. Click **New app** in Streamlit Cloud dashboard
2. Select:
   - **Repository**: `YOUR_USERNAME/predictive-keyboard`
   - **Branch**: `main`
   - **Main file path**: `web_app.py`
3. Click **Deploy** ✨

### 3.3 Configure Settings (Optional)
After deployment, go to **Settings** → **Advanced settings**:
- **Python version**: 3.11
- **Client error details**: YES (for debugging)

## Step 4: Share Your App

Your app will be live at:
```
https://predictive-keyboard.streamlit.app
```

Share this link with friends and family!

---

## Troubleshooting

### Issue: "ModuleNotFoundError"
**Solution**: Ensure `requirements.txt` is in the root directory and has all dependencies

### Issue: "FileNotFoundError: model_checkpoint.pth"
**Solution**: Make sure `model_checkpoint.pth` is committed to git:
```bash
git add model_checkpoint.pth
git commit -m "Add model checkpoint"
git push
```

### Issue: App deploys but predictions don't work
**Solution**: Check Streamlit Cloud logs in the **Manage app** → **Logs** tab

### Issue: Take too long to load
**Solution**: Model loading is slow on first run. Add a loading message:
```python
@st.cache_resource(show_spinner="Loading model...")
def load_model():
    ...
```

---

## Updating Your App

After making changes locally:

```bash
# Commit changes
git add .
git commit -m "Your commit message"

# Push to GitHub
git push origin main

# Streamlit Cloud will automatically redeploy!
```

---

## Environment Variables (if needed)

If your app requires secrets (API keys, etc.):

1. Go to Streamlit Cloud dashboard
2. Select your app → **Settings**
3. Go to **Secrets**
4. Add secrets in TOML format:
```toml
db_username = "user"
db_password = "pass"
```

Access in your app:
```python
import streamlit as st
username = st.secrets["db_username"]
```

---

## Performance Tips

1. **Cache Model Loading**:
```python
@st.cache_resource
def load_model():
    # Load once, reuse after
    ...
```

2. **Limit Data Processing**:
- Process only what's needed
- Avoid large file uploads

3. **Use Sessions**:
```python
if 'counter' not in st.session_state:
    st.session_state.counter = 0
```

---

## Monitoring & Analytics

Once deployed, you can monitor:
- **App Performance**: Streamlit Cloud dashboard
- **Usage Analytics**: GitHub Insights
- **User Feedback**: GitHub Issues

---

## Additional Resources

- 📚 [Streamlit Documentation](https://docs.streamlit.io)
- 🐙 [GitHub Documentation](https://docs.github.com)
- 🚀 [Deployment Best Practices](https://docs.streamlit.io/streamlit-cloud/get-started/deploy-an-app)

---

**Congratulations! Your predictive keyboard is now live on the internet! 🎉**
