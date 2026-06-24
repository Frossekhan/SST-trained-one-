import torch
import gradio as gr
import numpy as np
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import time
import os
from datetime import datetime

# Set ffmpeg path for audio processing
import imageio_ffmpeg
import sys

# Get ffmpeg executable path
ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
ffmpeg_dir = os.path.dirname(ffmpeg_path)

# Add to PATH so librosa/soundfile can find it
os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
os.environ["IMAGEIO_FFMPEG_EXE"] = ffmpeg_path

print(f"✓ ffmpeg configured: {ffmpeg_path}")

# Initialize the Whisper model
print("Loading Whisper Large V3 model...")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# Use smaller model to save disk space
# Options: "openai/whisper-large-v3" (~3GB), "openai/whisper-medium" (~1.5GB), "openai/whisper-small" (~500MB)
model_id = "openai/whisper-small"

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, 
    torch_dtype=torch_dtype, 
    low_cpu_mem_usage=True, 
    use_safetensors=True
)
model.to(device)

processor = AutoProcessor.from_pretrained(model_id)

pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    max_new_tokens=128,
    chunk_length_s=30,
    batch_size=16,
    return_timestamps=True,
    torch_dtype=torch_dtype,
    device=device,
)

print("✓ Whisper model loaded successfully!")

# Optional: Load sentiment analysis model
print("\nLoading sentiment analysis model...")
try:
    sentiment_model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    sentiment_tokenizer = AutoTokenizer.from_pretrained(sentiment_model_name)
    sentiment_model = AutoModelForSequenceClassification.from_pretrained(sentiment_model_name)
    sentiment_model.to(device)
    print("✓ Sentiment analysis model loaded!")
    SENTIMENT_AVAILABLE = True
except Exception as e:
    print(f"⚠ Sentiment model not loaded: {e}")
    SENTIMENT_AVAILABLE = False

# Chat history for chatbot-like interface
chat_history = []

def analyze_sentiment(text):
    """Analyze sentiment of transcribed text"""
    if not SENTIMENT_AVAILABLE:
        return None
    
    try:
        inputs = sentiment_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = sentiment_model(**inputs)
            predictions = torch.softmax(outputs.logits, dim=-1)
            scores = predictions.cpu().numpy()[0]
        
        labels = ["Negative", "Neutral", "Positive"]
        sentiment_idx = np.argmax(scores)
        sentiment = labels[sentiment_idx]
        confidence = float(scores[sentiment_idx])
        
        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "scores": {label: float(score) for label, score in zip(labels, scores)}
        }
    except Exception as e:
        print(f"Sentiment analysis error: {e}")
        return None

def get_chatbot_response(transcription, sentiment_info):
    """Generate a chatbot-like response based on transcription and sentiment"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    
    # Base response
    response = f"I heard you say: \"{transcription}\""
    
    # Add sentiment-based response
    if sentiment_info:
        sentiment = sentiment_info["sentiment"]
        confidence = sentiment_info["confidence"]
        
        if sentiment == "Positive":
            response += f"\n\n😊 That sounds positive! (Confidence: {confidence:.1%})"
        elif sentiment == "Negative":
            response += f"\n\n😔 I sense some negativity in your message. (Confidence: {confidence:.1%})"
        else:
            response += f"\n\n😐 Your message seems neutral. (Confidence: {confidence:.1%})"
    
    return response

def transcribe_audio(audio_file_path):
    """Transcribe audio file using Whisper with chatbot-like responses"""
    if audio_file_path is None:
        return "Please upload or record an audio file first.", ""
    
    try:
        start_time = time.time()
        
        # Transcribe the audio
        result = pipe(audio_file_path)
        
        end_time = time.time()
        transcription = result["text"].strip()
        
        if not transcription:
            transcription = "[No speech detected]"
        
        # Analyze sentiment
        sentiment_info = analyze_sentiment(transcription)
        
        # Generate chatbot response
        chatbot_response = get_chatbot_response(transcription, sentiment_info)
        
        # Add to chat history
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Format sentiment info for display
        sentiment_display = ""
        if sentiment_info:
            sentiment_display = f"\n**Sentiment:** {sentiment_info['sentiment']} ({sentiment_info['confidence']:.1%})"
        
        user_entry = f"[{timestamp}] **You:** 🎤 (Audio input)"
        bot_entry = f"[{timestamp}] **Bot:** {chatbot_response}{sentiment_display}"
        
        chat_history.append(user_entry)
        chat_history.append(bot_entry)
        
        # Return formatted chat history and latest transcription
        full_chat = "\n\n".join(chat_history)
        latest_transcription = f"**Transcription:** {transcription}"
        
        return full_chat, latest_transcription
    
    except Exception as e:
        error_msg = f"❌ Error during transcription: {str(e)}"
        return error_msg, ""

def clear_chat():
    """Clear the chat history"""
    global chat_history
    chat_history = []
    return "Chat cleared! Ready for new conversation. 🎙️", ""

def process_audio(audio):
    """Process audio input from Gradio"""
    if audio is None:
        return "Please upload or record an audio file.", ""
    
    try:
        # Gradio returns audio as file path (string) or tuple
        if isinstance(audio, tuple):
            # Microphone input: (sample_rate, audio_data)
            sample_rate, audio_data = audio
            temp_file = "temp_audio.wav"
            import soundfile as sf
            sf.write(temp_file, audio_data, sample_rate)
            audio_path = temp_file
        else:
            # File upload: path to file
            audio_path = audio
            temp_file = None
        
        result, transcription = transcribe_audio(audio_path)
        
        # Clean up temp file if we created it
        if temp_file and os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except:
                pass
        
        return result, transcription
    
    except Exception as e:
        error_msg = f"Error processing audio: {str(e)}"
        return error_msg, ""

# Create enhanced Gradio interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🎙️ Whisper Speech to Text Chatbot
        ### Powered by OpenAI Whisper Large V3
        ### Enhanced with Sentiment Analysis
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Audio Input")
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Record or Upload Audio",
                waveform_options=gr.WaveformOptions(
                    waveform_color="#01a5c4",
                    waveform_progress_color="#0062ff",
                )
            )
            
            with gr.Row():
                transcribe_btn = gr.Button("🎯 Transcribe", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")
            
            # Latest transcription display
            transcription_output = gr.Markdown(
                value="*Transcription will appear here...*",
                label="Latest Transcription"
            )
        
        with gr.Column(scale=2):
            gr.Markdown("### 💬 Conversation History")
            chat_output = gr.Markdown(
                value="*Welcome! Upload or record audio to start the conversation...*\n\nI'm your AI assistant powered by Whisper Large V3. I can transcribe your speech and analyze the sentiment! 🚀",
                label="Chat History"
            )
    
    # Status bar
    with gr.Row():
        status_text = gr.Markdown(
            value=f"✅ **System Ready** | Device: {device.upper()} | Model: Whisper Large V3 | Sentiment Analysis: {'Enabled ✓' if SENTIMENT_AVAILABLE else 'Disabled ⚠'}",
            label="Status"
        )
    
    # Examples section
    with gr.Accordion("📝 How to use & Features", open=False):
        gr.Markdown(
            """
            ### 🎯 Features:
            1. **Speech-to-Text**: Converts your speech to text using Whisper Large V3
            2. **Sentiment Analysis**: Analyzes the emotional tone (Positive/Negative/Neutral)
            3. **Chatbot Responses**: Provides conversational responses
            4. **Multiple Languages**: Supports 99+ languages automatically
            
            ### 📋 Steps:
            1. **Record**: Click the microphone icon and speak clearly
            2. **Upload**: Or click the upload icon to select an audio file
            3. **Transcribe**: Click "🎯 Transcribe" button
            4. **View**: See transcription, sentiment analysis, and chatbot response
            
            ### 💡 Tips:
            - Speak clearly for best results
            - Minimize background noise
            - Supports WAV, MP3, FLAC, and other formats
            - First run downloads model (~3GB)
            """
        )
    
    # Event handlers
    transcribe_btn.click(
        fn=process_audio,
        inputs=audio_input,
        outputs=[chat_output, transcription_output]
    )
    
    clear_btn.click(
        fn=clear_chat,
        inputs=None,
        outputs=[chat_output, transcription_output]
    )

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Starting Enhanced Whisper Speech-to-Text Chatbot...")
    print("="*70)
    print(f"Device: {device.upper()}")
    print(f"Model: {model_id}")
    print(f"Sentiment Analysis: {'Enabled ✓' if SENTIMENT_AVAILABLE else 'Disabled ⚠'}")
    print("="*70)
    print("\n🌐 Open your browser to: http://localhost:7860")
    print("Press Ctrl+C to stop the server\n")
    
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        favicon_path=None
    )
