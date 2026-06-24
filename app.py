import torch
import gradio as gr
import numpy as np
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import time
import os

# Initialize the Whisper model
print("Loading Whisper Large V3 model...")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model_id = "openai/whisper-large-v3"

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

print("Model loaded successfully!")

# Chat history for chatbot-like interface
chat_history = []

def transcribe_audio(audio_file_path):
    """Transcribe audio file using Whisper"""
    if audio_file_path is None:
        return "Please upload or record an audio file first."
    
    try:
        start_time = time.time()
        
        # Transcribe the audio
        result = pipe(audio_file_path)
        
        end_time = time.time()
        transcription = result["text"].strip()
        
        # Add to chat history
        timestamp = time.strftime("%H:%M:%S")
        chat_entry = f"[{timestamp}] **You:** (Audio input)\n[{timestamp}] **Bot:** {transcription}"
        chat_history.append(chat_entry)
        
        # Return formatted chat history
        return "\n\n".join(chat_history)
    
    except Exception as e:
        error_msg = f"Error during transcription: {str(e)}"
        return error_msg

def clear_chat():
    """Clear the chat history"""
    global chat_history
    chat_history = []
    return "Chat cleared! Ready for new conversation."

def process_audio(audio):
    """Process audio input from Gradio"""
    if audio is None:
        return "Please upload or record an audio file."
    
    # Gradio returns audio as tuple (sample_rate, audio_data)
    # Save it temporarily for processing
    temp_file = "temp_audio.wav"
    
    if isinstance(audio, tuple):
        sample_rate, audio_data = audio
        import soundfile as sf
        sf.write(temp_file, audio_data, sample_rate)
    else:
        temp_file = audio
    
    result = transcribe_audio(temp_file)
    
    # Clean up temp file if we created it
    if isinstance(audio, tuple) and os.path.exists(temp_file):
        os.remove(temp_file)
    
    return result

# Create Gradio interface with chatbot-like UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🎙️ Whisper Speech to Text Chatbot
        ### Powered by OpenAI Whisper Large V3
        Upload or record your audio and get instant transcriptions!
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Input")
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Record or Upload Audio",
                waveform_options=gr.WaveformOptions(
                    waveform_color="#01a5c4",
                    waveform_progress_color="#0062ff",
                    show_controls=True,
                )
            )
            
            with gr.Row():
                transcribe_btn = gr.Button("🎯 Transcribe", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")
        
        with gr.Column(scale=2):
            gr.Markdown("### 💬 Conversation")
            chat_output = gr.Markdown(
                value="*Welcome! Upload or record audio to start the conversation...*",
                label="Transcription History"
            )
    
    # Examples section
    gr.Markdown("### 📝 How to use:")
    gr.Markdown(
        """
        1. **Record**: Click the microphone icon and speak
        2. **Upload**: Click the upload icon and select an audio file
        3. **Transcribe**: Click the "Transcribe" button
        4. **View**: See your transcription in the chat history
        """
    )
    
    # Event handlers
    transcribe_btn.click(
        fn=process_audio,
        inputs=audio_input,
        outputs=chat_output
    )
    
    clear_btn.click(
        fn=clear_chat,
        inputs=None,
        outputs=chat_output
    )
    
    # Also allow Enter key on audio input
    audio_input.change(
        fn=process_audio,
        inputs=audio_input,
        outputs=chat_output
    )

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting Whisper Speech-to-Text Chatbot...")
    print("="*60)
    print(f"Device: {device}")
    print(f"Model: {model_id}")
    print("="*60 + "\n")
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )