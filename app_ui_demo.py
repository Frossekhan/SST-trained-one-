"""
Ultra-lightweight UI demo - No file uploads, no disk space needed
Just shows the chatbot interface with simulated responses
"""

import gradio as gr
import numpy as np
from datetime import datetime
import random

# Chat history for chatbot-like interface
chat_history = []

def simulate_transcription(text_input):
    """Simulate transcription based on text input or random"""
    if not text_input:
        # Use random demo responses
        demo_responses = [
            "Hello, how are you today?",
            "This is a test of the speech to text system.",
            "I'm learning about artificial intelligence and machine learning.",
            "The weather is beautiful today.",
            "Can you help me with my project?",
        ]
        transcription = random.choice(demo_responses)
    else:
        transcription = f"You typed: {text_input}"
    
    # Simple sentiment analysis (demo)
    positive_words = ['hello', 'beautiful', 'help', 'learning', 'great', 'good', 'happy']
    negative_words = ['bad', 'terrible', 'awful', 'hate', 'worst', 'sad']
    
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

def demo_button_click():
    """Handle demo button click without file upload"""
    return simulate_transcription("")

# Create Gradio interface - NO AUDIO UPLOAD
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🎙️ Whisper Speech to Text Chatbot - UI DEMO
        ### ⚡ Pure Interface Demo (No Disk Space Required)
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Audio Input")
            gr.Markdown("⚠️ **Disk Full**: Using text-only demo mode")
            
            # Text input instead of audio
            text_input = gr.Textbox(
                placeholder="Type something to simulate speech...",
                label="Simulate Speech (Text Input)",
                lines=2
            )
            
            with gr.Row():
                transcribe_btn = gr.Button("🎯 Transcribe (Demo)", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")
            
            # Quick demo buttons
            gr.Markdown("**Quick Demo:**")
            with gr.Row():
                demo_btn1 = gr.Button("👋 Hello", size="sm")
                demo_btn2 = gr.Button("😊 Positive", size="sm")
                demo_btn3 = gr.Button("😔 Negative", size="sm")
            
            # Latest transcription display
            transcription_output = gr.Markdown(
                value="*Transcription will appear here...*",
                label="Latest Transcription"
            )
        
        with gr.Column(scale=2):
            gr.Markdown("### 💬 Conversation History")
            chat_output = gr.Markdown(
                value="*Welcome! This is a UI DEMO.*\n\nClick the buttons below to see how the chatbot interface works!\n\n⚠️ **Note**: Your disk is full. For the full version with real speech-to-text:\n1. Free up disk space (need ~1GB)\n2. Run `python app_enhanced.py`",
                label="Chat History"
            )
    
    # Status bar
    with gr.Row():
        status_text = gr.Markdown(
            value="⚠️ **Demo Mode** | Disk Full | UI Only | For full version, free up disk space",
            label="Status"
        )
    
    # Info section
    with gr.Accordion("ℹ️ About This Demo", open=True):
        gr.Markdown(
            """
            ### 🎯 What is This Demo?
            This shows the **chatbot interface** without requiring:
            - ❌ Audio file uploads (needs temp disk space)
            - ❌ Model downloads (needs 500MB-3GB)
            - ❌ Any disk space at all!
            
            ### ✅ What Works:
            - ✅ Beautiful chatbot UI
            - ✅ Chat history with timestamps
            - ✅ Sentiment analysis display
            - ✅ Conversation flow
            - ✅ Text input simulation
            
            ### 🚀 To Use Full Version:
            **You need to free up disk space first!**
            
            1. **Check disk space**: Open File Explorer → C: drive
            2. **Delete unnecessary files**:
               - Clear browser cache (Chrome: Settings → Privacy → Clear browsing data)
               - Empty Recycle Bin
               - Delete temp files (run `temp` in Windows search)
               - Move large files to external drive
            3. **Need at least 1GB free**
            4. Run: `python app_enhanced.py`
            
            ### 💡 Quick Disk Cleanup:
            ```powershell
            # Run these in PowerShell as Admin:
            # Clean temp files
            Remove-Item $env:TEMP\* -Recurse -Force -ErrorAction SilentlyContinue
            
            # Empty recycle bin
            Clear-RecycleBin -Force -ErrorAction SilentlyContinue
            ```
            """
        )
    
    # Event handlers
    transcribe_btn.click(
        fn=simulate_transcription,
        inputs=text_input,
        outputs=[chat_output, transcription_output]
    )
    
    clear_btn.click(
        fn=clear_chat,
        inputs=None,
        outputs=[chat_output, transcription_output]
    )
    
    # Quick demo buttons
    demo_btn1.click(
        fn=lambda: simulate_transcription("Hello, how are you?"),
        inputs=None,
        outputs=[chat_output, transcription_output]
    )
    
    demo_btn2.click(
        fn=lambda: simulate_transcription("This is great and beautiful!"),
        inputs=None,
        outputs=[chat_output, transcription_output]
    )
    
    demo_btn3.click(
        fn=lambda: simulate_transcription("This is terrible and bad."),
        inputs=None,
        outputs=[chat_output, transcription_output]
    )

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🎙️ Whisper Speech-to-Text Chatbot - UI DEMO")
    print("="*70)
    print("⚠️  Running in pure UI demo mode")
    print("   No disk space required")
    print("   No file uploads")
    print("   For full version: Free up disk space and run app_enhanced.py")
    print("="*70)
    print("\n🌐 Open your browser to: http://localhost:7861")
    print("Press Ctrl+C to stop the server\n")
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7862,
        share=False,
        show_error=True
    )
