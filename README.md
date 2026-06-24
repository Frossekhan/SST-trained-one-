# 🎙️ Whisper Speech to Text Chatbot

A powerful speech-to-text application powered by **OpenAI Whisper Large V3** model with a beautiful chatbot-like interface.

## ✨ Features

- 🎯 **High Accuracy**: Uses OpenAI's Whisper Large V3 model for state-of-the-art transcription
- 🎤 **Multiple Input Methods**: Record audio via microphone or upload audio files
- 💬 **Chatbot Interface**: Conversational UI that displays transcription history
- ⚡ **Real-time Processing**: Fast transcription with GPU acceleration support
- 🎨 **Beautiful UI**: Modern Gradio-based interface with smooth animations

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for faster processing on NVIDIA GPUs)

## 🚀 Installation

1. **Clone or download this project**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   Or install individually:
   ```bash
   pip install torch>=2.0.0 transformers>=4.30.0 gradio>=4.0.0 librosa>=0.10.0 soundfile>=0.12.0 numpy>=1.24.0
   ```

## 💻 Usage

### Option 1: Direct Python Execution
```bash
python app.py
```

### Option 2: Using the startup script (Windows)
```bash
start.bat
```

### Option 3: Using the startup script (Linux/Mac)
```bash
chmod +x start.sh
./start.sh
```

## 🎯 How to Use

1. **Launch the Application**: Run the app and wait for the model to load (first run will download the model ~3GB)
2. **Open Browser**: Navigate to `http://localhost:7860`
3. **Record Audio**: Click the microphone icon and speak
4. **Upload Audio**: Click the upload icon and select an audio file (WAV, MP3, etc.)
5. **Transcribe**: Click the "🎯 Transcribe" button
6. **View Results**: See your transcription in the chat history on the right

## 🖥️ Interface

```
┌─────────────────────────────────────────────────────────┐
│  🎙️ Whisper Speech to Text Chatbot                     │
│  Powered by OpenAI Whisper Large V3                     │
├──────────────────────┬──────────────────────────────────┤
│  📤 Input            │  💬 Conversation                 │
│                      │                                  │
│  [Audio Recorder]    │  [12:30:45] You: (Audio input)  │
│                      │  [12:30:45] Bot: Hello world...  │
│  [🎯 Transcribe]     │                                  │
│  [🗑️ Clear Chat]     │                                  │
│                      │                                  │
└──────────────────────┴──────────────────────────────────┘
```

## ⚙️ Configuration

### Model Settings
The app uses the following default settings:
- **Model**: `openai/whisper-large-v3`
- **Max Tokens**: 128
- **Chunk Length**: 30 seconds
- **Batch Size**: 16
- **Timestamps**: Enabled

### Performance Tips

1. **Use GPU**: If you have an NVIDIA GPU with CUDA, the app will automatically use it for faster processing
2. **Audio Quality**: Use clear audio with minimal background noise for best results
3. **File Formats**: Supports WAV, MP3, FLAC, and other common audio formats
4. **Audio Length**: For files longer than 30 seconds, the model automatically chunks the audio

## 🔧 Troubleshooting

### Model Download Issues
If the model fails to download:
```bash
# Manually download from Hugging Face
# Visit: https://huggingface.co/openai/whisper-large-v3
```

### CUDA Out of Memory
If you get CUDA OOM errors:
- Reduce `batch_size` in app.py (try 8 or 4)
- Use CPU mode (the app will automatically fall back)

### Audio Processing Errors
- Ensure audio files are in supported formats
- Check that audio is not corrupted
- Try converting to WAV format first

## 📊 Model Information

- **Model**: OpenAI Whisper Large V3
- **Parameters**: ~1550M
- **Languages**: 99+ languages supported
- **License**: See [OpenAI License](https://github.com/openai/whisper)

## 🛠️ Technical Details

### Architecture
- **Backend**: Python with PyTorch
- **UI Framework**: Gradio 4.0+
- **Model Loading**: Hugging Face Transformers
- **Audio Processing**: Librosa & SoundFile

### Key Components
1. **Whisper Model**: Handles speech-to-text conversion
2. **Processor**: Tokenizes and processes audio input
3. **Pipeline**: Manages the transcription workflow
4. **Gradio UI**: Provides the chatbot interface

## 📝 Notes

- First run will download the model (~3GB) - this is normal
- The model works best with clear speech and minimal noise
- Supports multiple languages automatically
- Transcription accuracy depends on audio quality

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📄 License

This project uses the OpenAI Whisper model. Please refer to OpenAI's license for model usage terms.

---

**Built with ❤️ using OpenAI Whisper Large V3**