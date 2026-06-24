"""
Test script to verify Whisper model installation and basic functionality
"""
import sys

def test_imports():
    """Test if all required packages are installed"""
    print("Testing imports...")
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
        
        import transformers
        print(f"✓ Transformers: {transformers.__version__}")
        
        import gradio as gr
        print(f"✓ Gradio: {gr.__version__}")
        
        import numpy as np
        print(f"✓ NumPy: {np.__version__}")
        
        import librosa
        print(f"✓ Librosa: {librosa.__version__}")
        
        import soundfile as sf
        print(f"✓ SoundFile: {sf.__version__}")
        
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_cuda():
    """Test CUDA availability"""
    print("\nTesting CUDA...")
    import torch
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")
        return True
    else:
        print("⚠ CUDA not available - will use CPU (slower)")
        return False

def test_model_loading():
    """Test if Whisper model can be loaded"""
    print("\nTesting Whisper model loading...")
    try:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
        import torch
        
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        print(f"  Device: {device}")
        print("  Loading model (this may take a few minutes on first run)...")
        
        model_id = "openai/whisper-large-v3"
        
        # This will download the model if not cached
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, 
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True,
            use_safetensors=True
        )
        
        processor = AutoProcessor.from_pretrained(model_id)
        
        print("✓ Model loaded successfully!")
        return True
        
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        return False

def test_audio_processing():
    """Test audio processing with a sample"""
    print("\nTesting audio processing...")
    try:
        import numpy as np
        import soundfile as sf
        import tempfile
        import os
        
        # Create a simple test audio file (1 second of silence)
        sample_rate = 16000
        duration = 1.0
        audio_data = np.zeros(int(sample_rate * duration), dtype=np.float32)
        
        # Save to temp file
        temp_file = tempfile.mktemp(suffix=".wav")
        sf.write(temp_file, audio_data, sample_rate)
        
        print(f"✓ Created test audio file: {temp_file}")
        
        # Test with pipeline
        from transformers import pipeline
        import torch
        
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        
        pipe = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-large-v3",
            device=device,
        )
        
        result = pipe(temp_file)
        print(f"✓ Transcription test: '{result['text']}'")
        
        # Cleanup
        os.remove(temp_file)
        return True
        
    except Exception as e:
        print(f"✗ Audio processing test failed: {e}")
        return False

def main():
    print("="*60)
    print("Whisper Speech-to-Text Chatbot - Test Suite")
    print("="*60)
    
    results = []
    
    # Run tests
    results.append(("Imports", test_imports()))
    results.append(("CUDA", test_cuda()))
    
    # Only test model loading if imports passed
    if results[0][1]:
        results.append(("Model Loading", test_model_loading()))
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary:")
    print("="*60)
    
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name}: {status}")
    
    all_passed = all(result[1] for result in results)
    
    print("="*60)
    if all_passed:
        print("✓ All tests passed! Ready to run app.py")
    else:
        print("✗ Some tests failed. Please check the errors above.")
        print("\nTry running: pip install -r requirements.txt")
    print("="*60)
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())