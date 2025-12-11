"""
Script to download models to local cache for offline use.
Run this once with internet connection to cache all models.
After that, server.py will use cached models with same performance online/offline.
"""

import os
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification, AutoModelForCausalLM

# Check torch version
torch_version = torch.__version__
print(f"PyTorch version: {torch_version}")
if torch_version < "2.6.0":
    print("⚠️  WARNING: PyTorch version < 2.6.0 may cause issues with some models.")
    print("   Consider upgrading: pip install torch>=2.6.0")

print("="*60)
print("Downloading models to local cache...")
print("This may take several minutes depending on your internet speed.")
print("="*60 + "\n")

# Temporarily disable offline mode to allow downloads
os.environ['TRANSFORMERS_OFFLINE'] = '0'

# Using SMALLER models for faster download and less storage (still good accuracy)
models_to_download = [
    # English NER - Base models (smaller, faster)
    ("English NER (Base)", "ner", {"model": "dslim/bert-base-NER", "tokenizer": "dslim/bert-base-NER", "aggregation_strategy": "simple", "framework": "pt"}),
    
    # Arabic NER - Use multilingual models that support Arabic (fallback models)
    # Try xlm-roberta-base first (smaller), then large if needed
    ("Arabic NER (Multilingual Base)", "ner", {"model": "xlm-roberta-base", "aggregation_strategy": "simple", "framework": "pt"}),
    
    # Summarization - Smaller models (still good quality)
    ("English Summarizer (Base)", "summarization", {"model": "sshleifer/distilbart-cnn-12-6", "framework": "pt"}),
    # Arabic Summarizer - Try multiple models
    # Note: mT5 may have tokenizer issues, so we try default as fallback
    ("Arabic Summarizer (Default)", "summarization", {"framework": "pt"}),
    
    # Sentiment Analysis - Base models (smaller, faster)
    ("English Sentiment (Base)", "sentiment-analysis", {"framework": "pt"}),
    ("Arabic Sentiment (Base)", "sentiment-analysis", {"model": "nlptown/bert-base-multilingual-uncased-sentiment", "framework": "pt"}),
]

downloaded = []
failed = []

# Download specialized models first
for name, task, kwargs in models_to_download:
    try:
        print(f"Downloading {name}...")
        pipe = pipeline(task, **kwargs)
        print(f"✓ {name} downloaded successfully\n")
        downloaded.append(name)
        del pipe  # Free memory
    except Exception as e:
        print(f"✗ Failed to download {name}: {e}\n")
        failed.append((name, str(e)))

# Download LLM separately (it's a different type of model)
print("\n" + "="*60)
print("Downloading LLM (Large Language Model)...")
print("This is a large model (several GB) - excellent Arabic support")
print("="*60 + "\n")

llm_models_to_try = [
    ("Qwen2.5-1.5B-Instruct (Smallest - fastest download, good results)", "Qwen/Qwen2.5-1.5B-Instruct"),
    ("Qwen2.5-3B-Instruct (Better results, larger size)", "Qwen/Qwen2.5-3B-Instruct"),
    # 1.5B is smallest (~3GB) and still gives good results, 3B is better but larger (~6GB)
]

# Check if accelerate is installed
try:
    import accelerate
    has_accelerate = True
    print("✓ accelerate package found")
except ImportError:
    has_accelerate = False
    print("⚠️  accelerate not found - installing...")
    import subprocess
    try:
        subprocess.check_call(["pip", "install", "accelerate>=0.20.0"])
        has_accelerate = True
        print("✓ accelerate installed successfully")
    except:
        print("✗ Failed to install accelerate - LLM may not work properly")
        print("   Please install manually: pip install accelerate")

llm_downloaded = False
for name, model_name in llm_models_to_try:
    if llm_downloaded:
        break
    try:
        print(f"Downloading LLM: {name}...")
        print("This may take a while (model is large)...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Use device_map only if accelerate is available
        load_kwargs = {
            "dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            "trust_remote_code": True
        }
        
        if has_accelerate and torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"
        else:
            # Load to CPU or manual device assignment
            load_kwargs["device_map"] = None
        
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        
        # If no device_map, manually move to device
        if not has_accelerate or not torch.cuda.is_available():
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(device)
        
        print(f"✓ {name} downloaded successfully\n")
        downloaded.append(f"LLM: {name}")
        llm_downloaded = True
        del model, tokenizer  # Free memory
    except Exception as e:
        error_msg = str(e)
        print(f"✗ Failed to download {name}: {error_msg[:200]}...\n")
        if model_name == llm_models_to_try[-1][1]:  # Last model
            failed.append((f"LLM: {name}", error_msg[:200]))

if not llm_downloaded:
    print("⚠️  Warning: No LLM was downloaded. LLM features will be disabled.")
    print("   You can manually download Qwen2.5 models from Hugging Face.\n")

print("="*60)
print("Download Summary:")
print(f"✓ Successfully downloaded: {len(downloaded)}/{len(models_to_download) + (1 if llm_downloaded else 0)} models")
for name in downloaded:
    print(f"  ✓ {name}")

if failed:
    print(f"\n✗ Failed to download: {len(failed)} models")
    for name, error in failed:
        print(f"  ✗ {name}: {error[:100]}...")  # Truncate long errors

print("\n" + "="*60)
print("Done! Models are now cached locally.")
if llm_downloaded:
    print("✅ LLM is ready - you can use /api/llm endpoint for chat/completion")
else:
    print("⚠️  LLM not downloaded - LLM features will be disabled")
print("You can now run server.py offline with same performance.")
print("="*60)

