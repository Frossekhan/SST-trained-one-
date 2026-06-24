"""
Lightweight demo version - Works without downloading large models
Perfect for testing the UI with limited disk space
"""

import gradio as gr
import numpy as np
from datetime import datetime

# Chat history for chatbot-like interface
chat_history = []

def simulate_transcription(audio):
    """Simulate transcription for demo purposes"""
    if audio is None:
        return "Please upload or record an audio file.", ""
    
    # Simulate processing time
    import time
    time.sleep(1)
    
    # Demo transcriptions
    demo_responses = [
        "Hello, how are you today?",
        "This is a test of the speech to text system.",
        "I'm learning about artificial intelligence and machine learning.",
        "The weather is beautiful today.",
        "Can you help me with my project?",
    ]
    
    import random
    transcription = random.choice(demo_responses)
    
    # Simple sentiment analysis (demo)
    positive_words = ['hello', 'beautiful', 'help', 'learning', 'great', 'good']
    negative_words = ['bad', 'terrible', 'awful', 'hate', 'worst']
    
    text_lower = transcription.lower()
    sentiment = "Neutral"
    confidence = 0.5
    
    if any(word in text_lower for word in positive_words):
        sentiment = "Positive"
        confidence = 0.85
    elif any(word in text_lower for word in negative_words):
        sentiment = "Negative"
        confidence = 0.75
    
    # Generate chatbot response
    timestamp = datetime.now().strftime("%H:%M:%S")
    
    if sentiment == "Positive":
        response = f'I heard you say: "{transcription}"\n\n😊 That sounds positive! (Confidence: {confidence:.1%})'
    elif sentiment == "Negative":
        response = f'I heard you say: "{transcription}"\n\n😔 I sense some negativity. (Confidence: {confidence:.1%})'
    else:
        response = f'I heard you say: "{transcription}"\n\n😐 Your message seems neutral. (Confidence: {confidence:.1%})'
    
    # Add to chat history
    sentiment_display = f"\n**Sentiment:** {sentiment} ({confidence:.1%})"
    
    user_entry = f"[{timestamp}] **You:** 🎤 (Audio input)"
    bot_entry = f"[{timestamp}] **Bot:** {response}{sentiment_display}"
    
    chat_history.append(user_entry)
    chat_history.append(bot_entry)
    
    # Return formatted chat history and latest transcription
    full_chat = "\n\n".join(chat_history)
    latest_transcription = f"**Transcription:** {transcription}"
    
    return full_chat, latest_transcription

def clear_chat():
    """Clear the chat history"""
    global chat_history
    chat_history = []
    return "Chat cleared! Ready for new conversation. 🎙️", ""

# Create Gradio interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🎙️ Whisper Speech to Text Chatbot - DEMO MODE
        ### ⚡ Lightweight Version (No Model Download Required)
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Audio Input")
            gr.Markdown("⚠️ **Demo Mode**: Upload audio to see the UI in action")
            
            audio_input = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Record or Upload Audio",
            )
            
            with gr.Row():
                transcribe_btn = gr.Button("🎯 Transcribe (Demo)", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")
            
            # Latest transcription display
            transcription_output = gr.Markdown(
                value="*Transcription will appear here...*",
                label="Latest Transcription"
            )
        
        with gr.Column(scale=2):
            gr.Markdown("### 💬 Conversation History")
            chat_output = gr.Markdown(
                value="*Welcome! This is a DEMO version.*\n\nUpload or record audio to see how the chatbot interface works!\n\n⚠️ **Note**: This is using simulated responses. For real transcription, you need to:\n1. Free up disk space (need ~1GB free)\n2. Run `python app_enhanced.py`",
                label="Chat History"
            )
    
    # Status bar
    with gr.Row():
        status_text = gr.Markdown(
            value="✅ **Demo Mode Active** | No model download required | For full version, free up disk space",
            label="Status"
        )
    
    # Info section
    with gr.Accordion("ℹ️ About Demo Mode", open=True):
        gr.Markdown(
            """
            ### 🎯 What is Demo Mode?
            This lightweight version shows you the **UI and functionality** without requiring:
            - ❌ 3GB model download (Whisper Large V3)
            - ❌ 500MB model download (Whisper Small)
            - ❌ Additional disk space for models
            
            ### ✅ What Works:
            - ✅ Beautiful chatbot interface
            - ✅ Audio upload/recording UI
            - ✅ Chat history with timestamps
            - ✅ Sentiment analysis display
            - ✅ Conversation flow
            
            ### 🚀 To Use Full Version:
            1. **Free up disk space** (delete unnecessary files)
            2. **Need at least 1GB free space**
            3. Run: `python app_enhanced.py`
            4. First run will download the model (~500MB for small, ~3GB for large)
            
            ### 💡 Disk Space Tips:
            - Clear browser cache
            - Delete temporary files
            - Empty recycle bin
            - Move large files to external drive
            - Uninstall unused programs
            """
        )
    
    # Event handlers
    transcribe_btn.click(
        fn=simulate_transcription,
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
    print("🎙️ Whisper Speech-to-Text Chatbot - DEMO MODE")
    print("="*70)
    print("⚠️  Running in lightweight demo mode")
    print("   No model download required")
    print("   For full version: Free up disk space and run app_enhanced.py")
    print("="*70)
    print("\n🌐 Open your browser to: http://localhost:7860")
    print("Press Ctrl+C to stop the server\n")
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        show_error=True
    )
