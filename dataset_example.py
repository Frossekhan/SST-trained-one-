"""
Example script demonstrating how to use the DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb dataset
with Whisper Large V3 for speech-to-text and sentiment analysis.

Dataset: https://huggingface.co/datasets/DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb
"""

import torch
import gradio as gr
import numpy as np
from datasets import load_dataset
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import time
import os
from datetime import datetime

print("="*70)
print("🎙️ Whisper + Sentiment Analysis Dataset Example")
print("="*70)

# Check device
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
print(f"\n✓ Device: {device.upper()}")

# ============================================================================
# PART 1: Load the Sentiment Analysis Dataset
# ============================================================================
print("\n" + "="*70)
print("📊 Loading Dataset: DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb")
print("="*70)

try:
    # Load the dataset
    dataset = load_dataset("DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb")
    
    print(f"✓ Dataset loaded successfully!")
    print(f"  - Dataset splits: {list(dataset.keys())}")
    
    # Show dataset info
    if 'train' in dataset:
        train_data = dataset['train']
        print(f"  - Training samples: {len(train_data)}")
        print(f"  - Features: {train_data.features}")
        
        # Show a sample
        print("\n📝 Sample from dataset:")
        sample = train_data[0]
        for key, value in sample.items():
            if key == 'audio':
                print(f"  - {key}: [Audio array - shape: {value['array'].shape}, sampling_rate: {value['sampling_rate']}]")
            else:
                print(f"  - {key}: {value}")
    
except Exception as e:
    print(f"⚠ Could not load dataset: {e}")
    print("  Continuing without dataset...")
    dataset = None

# ============================================================================
# PART 2: Load Whisper Model
# ============================================================================
print("\n" + "="*70)
print("🎯 Loading Whisper Large V3 Model")
print("="*70)

model_id = "openai/whisper-large-v3"

print(f"Loading model: {model_id}")
print("(This may take a few minutes on first run - model is ~3GB)")

try:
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
    
except Exception as e:
    print(f"✗ Error loading Whisper model: {e}")
    exit(1)

# ============================================================================
# PART 3: Load Sentiment Analysis Model
# ============================================================================
print("\n" + "="*70)
print("😊 Loading Sentiment Analysis Model")
print("="*70)

try:
    sentiment_model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    print(f"Loading model: {sentiment_model_name}")
    
    sentiment_tokenizer = AutoTokenizer.from_pretrained(sentiment_model_name)
    sentiment_model = AutoModelForSequenceClassification.from_pretrained(sentiment_model_name)
    sentiment_model.to(device)
    
    print("✓ Sentiment analysis model loaded!")
    SENTIMENT_AVAILABLE = True
    
except Exception as e:
    print(f"⚠ Sentiment model not loaded: {e}")
    SENTIMENT_AVAILABLE = False

# ============================================================================
# PART 4: Define Functions
# ============================================================================

def analyze_sentiment(text):
    """Analyze sentiment of transcribed text"""
    if not SENTIMENT_AVAILABLE or not text:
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

def transcribe_and_analyze(audio_input):
    """Transcribe audio and analyze sentiment"""
    if audio_input is None:
        return "Please provide audio input.", None
    
    try:
        # Handle different audio input formats
        temp_file = "temp_dataset_audio.wav"
        
        if isinstance(audio_input, tuple):
            # Gradio audio input (sample_rate, audio_data)
            sample_rate, audio_data = audio_input
            import soundfile as sf
            sf.write(temp_file, audio_data, sample_rate)
            audio_path = temp_file
        elif isinstance(audio_input, str):
            # File path
            audio_path = audio_input
        elif isinstance(audio_input, dict) and 'array' in audio_input:
            # Dataset audio format
            import soundfile as sf
            audio_array = audio_input['array']
            sampling_rate = audio_input['sampling_rate']
            sf.write(temp_file, audio_array, sampling_rate)
            audio_path = temp_file
        else:
            return "Unsupported audio format.", None
        
        # Transcribe
        print(f"\n🎯 Transcribing: {audio_path}")
        start_time = time.time()
        
        result = pipe(audio_path)
        
        end_time = time.time()
        transcription = result["text"].strip()
        
        print(f"✓ Transcription completed in {end_time - start_time:.2f}s")
        print(f"  Text: {transcription}")
        
        # Analyze sentiment
        sentiment_info = analyze_sentiment(transcription)
        
        if sentiment_info:
            print(f"✓ Sentiment: {sentiment_info['sentiment']} ({sentiment_info['confidence']:.1%})")
        
        # Cleanup
        if os.path.exists(temp_file):
            os.remove(temp_file)
        
        return transcription, sentiment_info
        
    except Exception as e:
        if os.path.exists(temp_file):
            os.remove(temp_file)
        return f"Error: {str(e)}", None

def process_dataset_sample(index=0):
    """Process a sample from the dataset"""
    if dataset is None:
        return "Dataset not loaded.", None
    
    try:
        if 'train' not in dataset:
            return "No training data available.", None
        
        train_data = dataset['train']
        
        if index >= len(train_data):
            index = 0
        
        sample = train_data[index]
        
        print(f"\n📊 Processing dataset sample {index}/{len(train_data)}")
        
        # Get audio from sample
        if 'audio' in sample:
            audio_data = sample['audio']
            transcription, sentiment = transcribe_and_analyze(audio_data)
            
            # Get ground truth if available
            ground_truth = sample.get('text', sample.get('transcription', 'N/A'))
            label = sample.get('label', sample.get('sentiment', 'N/A'))
            
            result = f"""
### Dataset Sample #{index}

**Ground Truth Text:** {ground_truth}

**Whisper Transcription:** {transcription}

**Dataset Label:** {label}

---
"""
            if sentiment:
                result += f"**Detected Sentiment:** {sentiment['sentiment']} ({sentiment['confidence']:.1%})\n"
            
            return result, sentiment
        else:
            return "No audio data in sample.", None
            
    except Exception as e:
        return f"Error processing sample: {e}", None

# ============================================================================
# PART 5: Create Gradio Interface
# ============================================================================

print("\n" + "="*70)
print("🎨 Creating Gradio Interface")
print("="*70)

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🎙️ Whisper + Sentiment Analysis Demo
        ### Powered by OpenAI Whisper Large V3
        ### Using DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb Dataset
        """
    )
    
    with gr.Tabs():
        # Tab 1: Real-time Transcription
        with gr.Tab("🎤 Real-time Transcription"):
            gr.Markdown("### Record or upload audio for transcription with sentiment analysis")
            
            with gr.Row():
                with gr.Column(scale=1):
                    audio_input = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        label="Audio Input",
                        waveform_options=gr.WaveformOptions(
                            waveform_color="#01a5c4",
                            waveform_progress_color="#0062ff",
                            show_controls=True,
                        )
                    )
                    
                    transcribe_btn = gr.Button("🎯 Transcribe & Analyze", variant="primary", size="lg")
                
                with gr.Column(scale=2):
                    transcription_output = gr.Markdown(
                        value="*Transcription will appear here...*",
                        label="Transcription Result"
                    )
                    
                    sentiment_output = gr.Markdown(
                        value="*Sentiment analysis will appear here...*",
                        label="Sentiment Analysis"
                    )
            
            transcribe_btn.click(
                fn=transcribe_and_analyze,
                inputs=audio_input,
                outputs=[transcription_output, sentiment_output]
            )
        
        # Tab 2: Dataset Exploration
        with gr.Tab("📊 Dataset Exploration"):
            gr.Markdown("### Explore the Sentiment Analysis Dataset")
            
            if dataset is not None:
                gr.Markdown(f"**Dataset:** DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb")
                
                with gr.Row():
                    sample_index = gr.Number(
                        value=0,
                        minimum=0,
                        maximum=len(dataset.get('train', [])) - 1 if 'train' in dataset else 100,
                        step=1,
                        label="Sample Index"
                    )
                    load_sample_btn = gr.Button("📂 Load Sample", variant="primary")
                
                dataset_output = gr.Markdown(
                    value="*Click 'Load Sample' to explore the dataset...*",
                    label="Dataset Sample"
                )
                
                load_sample_btn.click(
                    fn=process_dataset_sample,
                    inputs=sample_index,
                    outputs=[dataset_output, sentiment_output]
                )
            else:
                gr.Markdown("⚠ Dataset not loaded. Please check your internet connection.")
        
        # Tab 3: Batch Processing
        with gr.Tab("🔄 Batch Processing"):
            gr.Markdown("### Process multiple audio files")
            
            gr.Markdown(
                """
                **Instructions:**
                1. Upload multiple audio files
                2. Click 'Process Batch'
                3. View results for all files
                """
            )
            
            audio_files = gr.File(
                file_count="multiple",
                file_types=["audio"],
                label="Upload Audio Files"
            )
            
            batch_output = gr.Markdown(
                value="*Batch processing results will appear here...*",
                label="Batch Results"
            )
            
            def process_batch(files):
                if not files:
                    return "No files uploaded."
                
                results = []
                for i, file in enumerate(files):
                    print(f"\nProcessing file {i+1}/{len(files)}: {file.name}")
                    transcription, sentiment = transcribe_and_analyze(file.name)
                    
                    result = f"**File {i+1}:** {os.path.basename(file.name)}\n"
                    result += f"- Transcription: {transcription}\n"
                    if sentiment:
                        result += f"- Sentiment: {sentiment['sentiment']} ({sentiment['confidence']:.1%})\n"
                    result += "\n"
                    results.append(result)
                
                return "\n".join(results)
            
            process_batch_btn = gr.Button("⚡ Process Batch", variant="primary")
            process_batch_btn.click(
                fn=process_batch,
                inputs=audio_files,
                outputs=batch_output
            )
    
    # Info section
    with gr.Accordion("ℹ️ About this Demo", open=False):
        gr.Markdown(
            f"""
            ### Models Used:
            - **Whisper Large V3**: OpenAI's state-of-the-art speech recognition model
            - **Sentiment Analysis**: CardiffNLP Twitter RoBERTa for sentiment classification
            
            ### Dataset:
            - **Name**: DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb
            - **URL**: https://huggingface.co/datasets/DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb
            - **Task**: Speech sentiment analysis
            
            ### System Info:
            - **Device**: {device.upper()}
            - **Torch Dtype**: {torch_dtype}
            - **Sentiment Analysis**: {'Enabled ✓' if SENTIMENT_AVAILABLE else 'Disabled ⚠'}
            
            ### Features:
            - Real-time speech-to-text transcription
            - Sentiment analysis (Positive/Negative/Neutral)
            - Dataset exploration and batch processing
            - Multi-language support (99+ languages)
            """
        )

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 Starting Whisper + Sentiment Analysis Demo...")
    print("="*70)
    print(f"Device: {device.upper()}")
    print(f"Model: {model_id}")
    print(f"Dataset: DynamicSuperb/Sentiment_Analysis_SLUE-VoxCeleb")
    print(f"Sentiment Analysis: {'Enabled ✓' if SENTIMENT_AVAILABLE else 'Disabled ⚠'}")
    print("="*70)
    print("\n🌐 Open your browser to: http://localhost:7860")
    print("Press Ctrl+C to stop the server\n")
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )