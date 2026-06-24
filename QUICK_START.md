# ⚡ Quick Start Guide

Get up and running in 5 minutes!

## 🚀 Installation (2 minutes)

```bash
# 1. Install all dependencies
pip install -r requirements.txt

# 2. Verify installation
python test_app.py
```

## 🎯 Run the Application (1 minute)

Choose one of these options:

```bash
# Option 1: Basic Chatbot (Simple & Fast)
python app.py

# Option 2: Enhanced Chatbot (With Sentiment Analysis) - RECOMMENDED
python app_enhanced.py

# Option 3: Dataset Demo (Full Features)
python dataset_example.py

# Option 4: Windows Users
start.bat
```

## 🌐 Access the UI

Open your browser and go to:
```
http://localhost:7860
```

## 📝 First Test

1. Click the **microphone icon** 🎤
2. Speak: *"Hello, how are you today?"*
3. Click **"🎯 Transcribe"** button
4. See your text appear in the chat!

## 💡 Pro Tips

- **First run**: Model downloads (~3GB) - this is normal
- **GPU users**: Automatically uses CUDA for faster processing
- **CPU users**: Works fine, just slower
- **Languages**: Supports 99+ languages automatically

## 🐛 Quick Troubleshooting

| Problem | Solution |
|---------|----------|
| Model won't download | Check internet, visit https://huggingface.co/openai/whisper-large-v3 |
| CUDA out of memory | Reduce `batch_size` to 8 or 4 in app.py |
| Import errors | Run `pip install --force-reinstall -r requirements.txt` |
| Slow processing | Use GPU or try smaller model (whisper-small) |

## 📚 More Information

- **Full Documentation**: See `README.md`
- **Detailed Guide**: See `USAGE_GUIDE.md`
- **Test Script**: Run `python test_app.py`

## 🎉 That's It!

You're ready to transcribe speech to text with AI!

**Need help?** Check `USAGE_GUIDE.md` for detailed instructions.

---

**Built with ❤️ using OpenAI Whisper Large V3**