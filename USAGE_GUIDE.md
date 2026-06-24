# 📖 Complete Usage Guide - Whisper Speech to Text Chatbot

This guide will help you use the Whisper Speech-to-Text Chatbot application effectively.

## 🎯 Quick Start

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Application

**Option A: Simple Version (Basic Transcription)**
```bash
python app.py
```

**Option B: Enhanced Version (With Sentiment Analysis)**
```bash
python app_enhanced.py
```

**Option C: Dataset Demo (With Dataset Integration)**
```bash
python dataset_example.py
```

**Option D: Windows Users**
```bash
start.bat
```

### Step 3: Open Browser
Navigate to: `http://localhost:7860`

---

## 📁 Project Files Overview

| File | Description |
|------|-------------|
| `app.py` | Basic speech-to-text chatbot with Gradio UI |
| `app_enhanced.py` | Enhanced version with sentiment analysis |
| `dataset_example.py` | Full demo with dataset integration |
| `test_app.py` | Test script to verify installation |
| `requirements.txt` | Python dependencies |
| `start.bat` | Windows startup script |
| `README.md` | Project documentation |
| `USAGE_GUIDE.md` | This file - detailed usage instructions |

---

## 🎨 Application Features

### 1. Basic Chatbot (`app.py`)
- ✅ Speech-to-text transcription using Whisper Large V3
- ✅ Record audio via microphone
- ✅ Upload audio files (WAV, MP3, FLAC, etc.)
- ✅ Chat history display
- ✅ Clear chat functionality
- ✅ Timestamp for each transcription

### 2. Enhanced Chatbot (`app_enhanced.py`)
All basic features plus:
- ✅ Sentiment analysis (Positive/Negative/Neutral)
- ✅ Confidence scores
- ✅ Chatbot-style responses
- ✅ Latest transcription display
- ✅ Status bar showing system info
- ✅ Beautiful accordion with instructions

### 3. Dataset Demo (`dataset_example.py`)
All enhanced features plus:
- ✅ Dataset loading from Hugging Face
- ✅ Dataset exploration tab
- ✅ Batch processing of multiple files
- ✅ Ground truth comparison
- ✅ Sample-by-sample analysis

---

## 🎤 How to Use the Chatbot

### Recording Audio
1. Click the **microphone icon** in the audio input box
2. Grant microphone permission when prompted
3. Speak clearly into your microphone
4. Click the **stop button** when done
5. Click **"🎯 Transcribe"** button
6. View results in the chat history

### Uploading Audio Files
1. Click the **upload icon** in the audio input box
2. Select an audio file from your computer
3. Supported formats: WAV, MP3, FLAC, M4A, OGG, etc.
4. Click **"🎯 Transcribe"** button
5. View results in the chat history

### Understanding the Output

**Chat History Format:**
```
[14:30:25] **You:** 🎤 (Audio input)
[14:30:25] **Bot:** I heard you say: "Hello world!"
😊 That sounds positive! (Confidence: 85.3%)
**Sentiment:** Positive (85.3%)
```

**Components:**
- **Timestamp**: When the transcription occurred
- **Transcription**: The text converted from your speech
- **Sentiment**: Emotional tone (if using enhanced version)
- **Confidence**: How sure the model is about the sentiment

---

## 🔧 Configuration Options

### Model Settings (in app.py)

You can customize these settings:

```python
# Model selection
model_id = "openai/whisper-large-v3"  # Options:
# - "openai/whisper-large-v3" (best quality, ~3GB)
# - "openai/whisper-medium" (good quality, ~1.5GB)
# - "openai/whisper-small" (fast, ~500MB)
# - "openai/whisper-base" (fastest, ~150MB)

# Pipeline settings
max_new_tokens=128          # Max length of transcription
chunk_length_s=30           # Process audio in 30s chunks
batch_size=16               # Batch size for processing
return_timestamps=True      # Include timestamps in output

# Device
device = "cuda:0"            # Use GPU (NVIDIA)
# device = "cpu"            # Use CPU (slower)
```

### Performance Optimization

**For Faster Processing:**
```python
# Reduce batch size if you get CUDA OOM errors
batch_size=8  # or 4

# Use smaller model
model_id = "openai/whisper-small"
```

**For Better Accuracy:**
```python
# Use larger model
model_id = "openai/whisper-large-v3"

# Increase max tokens for longer transcriptions
max_new_tokens=256
```

---

## 📊 Using the Dataset

### Loading the Dataset

The dataset `DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb` contains:
- **Speech samples** with sentiment labels
- **Multiple speakers** with different emotions
- **Ground truth transcriptions** for comparison

### Dataset Structure

```python
from datasets import load_dataset

ds = load_dataset("DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb")

# Access data
train_data = ds['train']
sample = train_data[0]

# Sample structure
{
    'audio': {
        'array': numpy array of audio samples,
        'sampling_rate': 16000,
        'path': 'path/to/audio.wav'
    },
    'text': 'ground truth transcription',
    'label': 1,  # sentiment label
    # ... other fields
}
```

### Exploring the Dataset

1. Run `python dataset_example.py`
2. Go to **"📊 Dataset Exploration"** tab
3. Enter a sample index number
4. Click **"📂 Load Sample"**
5. View:
   - Ground truth text
   - Whisper transcription
   - Dataset label
   - Detected sentiment

---

## 🧪 Testing the Installation

Run the test script to verify everything is working:

```bash
python test_app.py
```

**Expected Output:**
```
============================================================
Whisper Speech-to-Text Chatbot - Test Suite
============================================================
Testing imports...
✓ PyTorch: 2.0.0
✓ Transformers: 4.30.0
✓ Gradio: 4.0.0
✓ NumPy: 1.24.0
✓ Librosa: 0.10.0
✓ SoundFile: 0.12.0

Testing CUDA...
✓ CUDA available: NVIDIA GeForce RTX 3080

Testing Whisper model loading...
  Loading model (this may take a few minutes on first run)...
✓ Model loaded successfully!

============================================================
Test Summary:
============================================================
Imports: ✓ PASS
CUDA: ✓ PASS
Model Loading: ✓ PASS
============================================================
✓ All tests passed! Ready to run app.py
============================================================
```

---

## 🐛 Troubleshooting

### Issue: Model Download Stuck
**Solution:**
```bash
# Manually download from Hugging Face
# Visit: https://huggingface.co/openai/whisper-large-v3
# Click "Files and versions" → Download all files
# Place in: C:\Users\<YourName>\.cache\huggingface\hub\models--openai--whisper-large-v3\
```

### Issue: CUDA Out of Memory
**Solution:**
```python
# In app.py, reduce batch size:
batch_size=8  # or 4

# Or use CPU:
device = "cpu"
```

### Issue: Import Errors
**Solution:**
```bash
# Upgrade pip
python -m pip install --upgrade pip

# Reinstall requirements
pip install --force-reinstall -r requirements.txt
```

### Issue: Audio Not Processing
**Solution:**
- Check audio file format (convert to WAV if needed)
- Ensure audio is not corrupted
- Try recording directly instead of uploading
- Check microphone permissions

### Issue: Slow Transcription
**Solution:**
- Use GPU if available (CUDA)
- Use a smaller model (whisper-small or whisper-base)
- Reduce audio quality/length
- Close other GPU-intensive applications

---

## 💡 Tips for Best Results

### Audio Quality
- ✅ Use clear, high-quality audio
- ✅ Minimize background noise
- ✅ Speak at a normal pace
- ✅ Use a good microphone
- ❌ Avoid echoey environments
- ❌ Don't speak too fast or too slow

### File Formats
- **Best**: WAV (uncompressed)
- **Good**: FLAC (lossless compressed)
- **Acceptable**: MP3, M4A, OGG
- **Avoid**: Very low bitrate audio

### Language Support
Whisper Large V3 supports 99+ languages including:
- English (en)
- Spanish (es)
- French (fr)
- German (de)
- Hindi (hi)
- Chinese (zh)
- Japanese (ja)
- And many more...

The model automatically detects the language!

---

## 🚀 Advanced Usage

### Custom Model Fine-tuning
You can fine-tune Whisper on your own dataset:

```python
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# Load base model
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3")

# Fine-tune on your data
# (Requires training script and dataset)
```

### Batch Processing
Process multiple files at once:

```python
import os
from transformers import pipeline

pipe = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3")

audio_files = ["file1.wav", "file2.wav", "file3.wav"]

for file in audio_files:
    result = pipe(file)
    print(f"{file}: {result['text']}")
```

### Integration with Other Apps
Use Whisper in your own applications:

```python
from transformers import pipeline

# Create pipeline
pipe = pipeline("automatic-speech-recognition", 
                model="openai/whisper-large-v3")

# Transcribe
result = pipe("audio.wav")
text = result["text"]

# Use the text in your app
print(f"Transcribed: {text}")
```

---

## 📚 Additional Resources

### Documentation
- **Whisper Paper**: https://arxiv.org/abs/2212.04356
- **Hugging Face Docs**: https://huggingface.co/docs/transformers/model_doc/whisper
- **Gradio Docs**: https://www.gradio.app/docs

### Model Links
- **Whisper Large V3**: https://huggingface.co/openai/whisper-large-v3
- **Sentiment Model**: https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest
- **Dataset**: https://huggingface.co/datasets/DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb

### Community
- **GitHub Issues**: Report bugs and request features
- **Hugging Face Forums**: Get help from the community
- **Discord**: Join the Transformers community

---

## 🎓 Learning Path

### Beginner
1. ✅ Run `test_app.py` to verify installation
2. ✅ Run `app.py` for basic transcription
3. ✅ Try recording and uploading different audio files
4. ✅ Experiment with different audio qualities

### Intermediate
1. ✅ Run `app_enhanced.py` for sentiment analysis
2. ✅ Try different languages
3. ✅ Test with various audio lengths
4. ✅ Customize the UI in Gradio

### Advanced
1. ✅ Run `dataset_example.py` for dataset integration
2. ✅ Explore the SLUE-VoxCeleb dataset
3. ✅ Compare Whisper output with ground truth
4. ✅ Fine-tune the model on custom data
5. ✅ Build your own application using the pipeline

---

## 📝 Example Use Cases

### 1. Meeting Transcription
```python
# Transcribe meeting recordings
result = pipe("meeting_recording.wav")
with open("meeting_notes.txt", "w") as f:
    f.write(result["text"])
```

### 2. Video Subtitles
```python
# Generate subtitles for videos
video_audio = extract_audio_from_video("video.mp4")
result = pipe(video_audio)
subtitles = format_as_srt(result)
```

### 3. Voice Notes
```python
# Convert voice memos to text
result = pipe("voice_memo.wav")
send_to_notes_app(result["text"])
```

### 4. Customer Call Analysis
```python
# Transcribe and analyze customer calls
result = pipe("customer_call.wav")
sentiment = analyze_sentiment(result["text"])
```

---

## 🎉 You're Ready!

You now have a complete speech-to-text chatbot powered by OpenAI Whisper Large V3!

**Next Steps:**
1. Run `python test_app.py` to verify installation
2. Run `python app.py` to start the basic chatbot
3. Try `python app_enhanced.py` for sentiment analysis
4. Explore `python dataset_example.py` for dataset integration

**Need Help?**
- Check the Troubleshooting section above
- Review the README.md file
- Visit the Hugging Face model page

---

**Happy Transcribing! 🎙️✨**