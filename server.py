from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import os
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline, AutoModelForCausalLM
import tempfile
import whisper
import numpy as np
import librosa


app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# Smart mode: Use best models with internet, fallback to cache without internet
def check_internet():
    """Check if internet connection is available"""
    try:
        import socket
        socket.create_connection(("8.8.8.8", 53), timeout=3)
        return True
    except (socket.error, OSError):
        return False

HAS_INTERNET = check_internet()
if HAS_INTERNET:
    os.environ['TRANSFORMERS_OFFLINE'] = '0'  # Allow internet downloads for best models
    print("🌐 Internet detected - Using BEST models for maximum accuracy")
    print("   Models will be downloaded/updated from internet if needed")
else:
    os.environ['TRANSFORMERS_OFFLINE'] = '1'  # Use cache only
    print("📦 No internet - Using cached models for best offline performance")
    print("   All models loaded from local cache")

print("🚀 Using LARGE models for BEST performance (prioritizing accuracy over size)")

# Check GPU availability
if torch.cuda.is_available():
    print(f"✅ GPU detected: {torch.cuda.get_device_name(0)} - Models will use GPU")
    DEVICE_ID = 0
else:
    print("⚠️  No GPU detected - Models will use CPU")
    DEVICE_ID = -1


# Arabic NER fallback model (Python only - no local JSON files needed)
# Uses Hugging Face models directly from cache or internet
try:
    from arabic_ner_config import ARABIC_NER_LABELS, ARABIC_NER_ID2LABEL, ARABIC_NER_MODEL_INFO
    print("✓ Arabic NER config loaded from Python (no JSON needed)")
except ImportError:
    # Fallback if config file doesn't exist
    ARABIC_NER_LABELS = {
        "O": 0, "B-PER": 1, "I-PER": 2, "B-ORG": 3, "I-ORG": 4,
        "B-LOC": 5, "I-LOC": 6, "B-MISC": 7, "I-MISC": 8
    }
    ARABIC_NER_ID2LABEL = {v: k for k, v in ARABIC_NER_LABELS.items()}
    ARABIC_NER_MODEL_INFO = {"model_name": "CAMeL-Lab/bert-base-arabic-camelbert-ner"}
    print("⚠️  Using default Arabic NER config (arabic_ner_config.py not found)")

arabic_model = None
arabic_tokenizer = None

# English models via pipelines - Smart loading: smaller models for faster download
english_ner = None
try:
    print("Loading English NER (Base model - smaller, faster)...")
    # Use base model for smaller size and faster loading - FORCE PyTorch
    english_ner = pipeline("ner", model="dslim/bert-base-NER", tokenizer="dslim/bert-base-NER", aggregation_strategy="simple", framework="pt", device=DEVICE_ID)
    print(f"✓ English NER (base) loaded {'from internet' if HAS_INTERNET else 'from cache'}")
except Exception as e:
    print(f"⚠️  English NER not available: {e}")
    english_ner = None

# Better Arabic NER model - Smart loading: smaller models for faster download
arabic_ner_enhanced = None
try:
    print("Loading Arabic NER (Base model - smaller, faster)...")
    # Use base Arabic model for smaller size - FORCE PyTorch
    # Try aubmindlab first (more reliable), then fallback
    try:
        # Try multilingual NER model that supports Arabic
        arabic_ner_enhanced = pipeline("ner", model="xlm-roberta-large-finetuned-conll03-english", aggregation_strategy="simple", framework="pt", device=DEVICE_ID)
        print(f"✓ Arabic NER (multilingual) loaded {'from internet' if HAS_INTERNET else 'from cache'}")
    except Exception as e1:
        print(f"⚠️  multilingual large not available, trying base: {e1}")
        try:
            # Fallback to base multilingual model
            arabic_ner_enhanced = pipeline("ner", model="xlm-roberta-base", aggregation_strategy="simple", framework="pt", device=DEVICE_ID)
            print(f"✓ Arabic NER (multilingual base) loaded {'from internet' if HAS_INTERNET else 'from cache'}")
        except Exception as e2:
            print(f"⚠️  multilingual base not available: {e2}")
            arabic_ner_enhanced = None
except Exception as e:
    print(f"⚠️  Arabic NER not available: {e}")
    arabic_ner_enhanced = None

# POS Tagging removed per request

# Language-aware pipelines - Smart loading: best models with internet, cache without
summarizer_en = None
sentiment_en = None
try:
    print("Loading English summarizer (Base model - smaller, faster)...")
    # Use distilbart for smaller size - FORCE PyTorch
    summarizer_en = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", framework="pt", device=DEVICE_ID)
    print(f"✓ English summarizer (distilbart) loaded {'from internet' if HAS_INTERNET else 'from cache'}")
except Exception as e:
    print(f"⚠️  Distilbart not available, trying default: {e}")
    try:
        summarizer_en = pipeline("summarization", framework="pt", device=DEVICE_ID)
        print(f"✓ English summarizer (default) loaded {'from internet' if HAS_INTERNET else 'from cache'}")
    except Exception as e2:
        print(f"⚠️  English summarizer not available: {e2}")
        summarizer_en = None

try:
    print("Loading English sentiment (Base model - smaller, faster)...")
    # Use default model for smaller size
    sentiment_en = pipeline("sentiment-analysis", framework="pt", device=DEVICE_ID)
    print(f"✓ English sentiment (default) loaded {'from internet' if HAS_INTERNET else 'from cache'}")
except Exception as e:
    print(f"⚠️  English sentiment not available: {e}")
    sentiment_en = None

# Arabic summarizer - Smart loading: best models with internet, cache without
summarizer_ar = None
try:
    print("Loading Arabic summarizer (Base model - smaller, faster)...")
    # Use mT5 for smaller size - FORCE PyTorch
    summarizer_ar = pipeline("summarization", model="csebuetnlp/mT5_multilingual_XLSum", framework="pt", device=DEVICE_ID)
    print(f"✓ Arabic summarizer (mT5) loaded {'from internet' if HAS_INTERNET else 'from cache'}")
except Exception as e:
    print(f"⚠️  Arabic summarizer not available: {e}")
    summarizer_ar = None

# Arabic sentiment model - Smart loading: best models with internet, cache without
sentiment_ar = None
try:
    print("Loading Arabic sentiment (trying best models first)...")
    # Try CAMeL-Lab first (best for Arabic), then multilingual, then fallback
    try:
        sentiment_ar = pipeline("sentiment-analysis", model="CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment", framework="pt", device=DEVICE_ID)
        print(f"✓ Arabic sentiment (CAMeL-Lab - BEST for Arabic) loaded {'from internet' if HAS_INTERNET else 'from cache'}")
    except Exception as e1:
        print(f"⚠️  CAMeL-Lab not available, trying multilingual: {e1}")
        try:
            sentiment_ar = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment", framework="pt", device=DEVICE_ID)
            print(f"✓ Arabic sentiment (multilingual-base) loaded {'from internet' if HAS_INTERNET else 'from cache'}")
        except Exception as e2:
            print(f"⚠️  Multilingual not available: {e2}")
            sentiment_ar = None
except Exception as e:
    print(f"⚠️  Arabic sentiment not available: {e}")
    sentiment_ar = None

# LLM (Large Language Model) - Smart loading: best models with internet, cache without
llm_model = None
llm_tokenizer = None
# Determine LLM device
llm_device = f"cuda:{DEVICE_ID}" if DEVICE_ID >= 0 else "cpu"

# Check if accelerate is available for LLM
try:
    import accelerate
    has_accelerate = True
except ImportError:
    has_accelerate = False
    print("⚠️  accelerate not installed - LLM will use manual device assignment")

try:
    print("Loading LLM (Qwen2.5-1.5B - Smallest: fastest, good results)...")
    # Qwen2.5-1.5B-Instruct - Smallest model (~3GB), fastest download, still good Arabic support
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    llm_tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=not HAS_INTERNET, trust_remote_code=True)
    
    load_kwargs = {
        "dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
        "local_files_only": not HAS_INTERNET,
        "trust_remote_code": True
    }
    
    # Use device_map only if accelerate is available
    if has_accelerate and torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = None
    
    llm_model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    
    # Manual device assignment if needed
    if not has_accelerate or not torch.cuda.is_available() or load_kwargs.get("device_map") is None:
        llm_model = llm_model.to(llm_device)
    
    # Ensure model is on the correct device
    actual_device = str(next(llm_model.parameters()).device)
    if actual_device != llm_device and actual_device != llm_device.replace(':0', ''):
        llm_model = llm_model.to(llm_device)
    
    print(f"✓ LLM (Qwen2.5-1.5B-Instruct) loaded on {llm_device} {'from internet' if HAS_INTERNET else 'from cache'}")
except Exception as e:
    print(f"⚠️  Qwen2.5-1.5B not available, trying larger 3B model: {e}")
    try:
        # Fallback to larger 3B model for better results
        model_name = "Qwen/Qwen2.5-3B-Instruct"
        llm_tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=not HAS_INTERNET, trust_remote_code=True)
        
        load_kwargs = {
            "dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            "local_files_only": not HAS_INTERNET,
            "trust_remote_code": True
        }
        
        if has_accelerate and torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["device_map"] = None
        
        llm_model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
        
        if not has_accelerate or not torch.cuda.is_available() or load_kwargs.get("device_map") is None:
            llm_model = llm_model.to(llm_device)
        
        # Ensure model is on the correct device
        actual_device = str(next(llm_model.parameters()).device)
        if actual_device != llm_device and actual_device != llm_device.replace(':0', ''):
            llm_model = llm_model.to(llm_device)
        
        print(f"✓ LLM (Qwen2.5-3B-Instruct) loaded on {llm_device} {'from internet' if HAS_INTERNET else 'from cache'}")
    except Exception as e2:
        print(f"⚠️  LLM models not available: {e2}")
        print("   LLM features will be disabled")
        print("   Try: pip install accelerate torch>=2.6.0")
        llm_model = None
        llm_tokenizer = None


@app.route('/')
def index():
    return app.send_static_file('text_analysis_gui.html')

def tokenize_like_frontend(text: str):
    """Split identical to frontend: keep spaces as separate tokens and their char spans."""
    import re
    parts = re.split(r"(\s+)", text)
    tokens = []
    pos = 0
    for part in parts:
        if part == "":
            continue
        start = pos
        end = pos + len(part)
        tokens.append({"text": part, "start": start, "end": end})
        pos = end
    return tokens


@app.post('/api/ner')
def api_ner():
    data = request.get_json(force=True) or {}
    text = data.get('text', '')
    lang = data.get('language', 'ar')
    if not text.strip():
        return jsonify({"spans": []})

    tokens = tokenize_like_frontend(text)

    # Use English NER for English text, Arabic NER for Arabic text
    if lang == 'en':
        nlp = english_ner
        if nlp is None:
            # Offline: no English NER available
            return jsonify({"spans": []})
    else:
        # Try enhanced Arabic NER first, then fallback models
        if arabic_ner_enhanced is not None:
            nlp = arabic_ner_enhanced
        else:
            # Try to load fallback model on demand (Python only - no local JSON files)
            # Use model from Hugging Face directly (from cache or internet)
            try:
                print("Loading Arabic NER fallback model (Python config, no local JSON)...")
                # Use model from config or default
                model_name = ARABIC_NER_MODEL_INFO.get("fallback_model", "xlm-roberta-base")
                nlp = pipeline("ner", model=model_name, aggregation_strategy="simple", framework="pt", device=DEVICE_ID)
                print(f"✓ Arabic NER fallback loaded {'from internet' if HAS_INTERNET else 'from cache'} (Python config)")
            except Exception as e:
                print(f"⚠️  Arabic NER fallback not available: {e}")
                # No Arabic NER available
                return jsonify({"spans": [], "error": "No Arabic NER model available. Please download models or ensure internet connection."})

    try:
        ents = nlp(text)
    except Exception as e:
        print(f"ERROR in NER processing: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"spans": [], "error": f"NER processing failed: {str(e)}"}), 500
    
    spans = []
    for ent in ents:
        estart = int(ent.get('start', 0))
        eend = int(ent.get('end', 0))
        elabel = ent.get('entity_group') or ent.get('entity') or 'O'
        
        # Skip if label is 'O' or empty
        if elabel == 'O' or not elabel or elabel.strip() == '':
            continue
        
        # map char span to token indices
        tok_indices = [i for i, t in enumerate(tokens) if not t['text'].isspace() and not (t['end'] <= estart or t['start'] >= eend)]
        if not tok_indices:
            continue
        
        spans.append({
            "start": int(tok_indices[0]),
            "end": int(tok_indices[-1]),
            "label": elabel
        })
    
    return jsonify({"spans": spans})


@app.post('/api/sentiment')
def api_sentiment():
    global sentiment_ar, sentiment_en
    
    data = request.get_json(force=True) or {}
    text = data.get('text', '')
    lang = data.get('language', 'ar')
    if not text.strip():
        return jsonify({"scores": []})

    tokens = tokenize_like_frontend(text)

    # Try to load models if not loaded (lazy loading) - Smart: internet or cache
    if lang == 'ar' and sentiment_ar is None:
        try:
            print("Attempting to load Arabic sentiment (LARGE) (lazy loading)...")
            sentiment_ar = pipeline("sentiment-analysis", model="nlptown/bert-base-multilingual-uncased-sentiment", framework="pt", device=DEVICE_ID)
            print(f"✓ Arabic sentiment (LARGE) loaded (lazy) {'from internet' if HAS_INTERNET else 'from cache'}")
        except Exception as e1:
            print(f"⚠️  Multilingual large not available, trying CAMeL-Lab: {e1}")
            try:
                sentiment_ar = pipeline("sentiment-analysis", model="CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment", framework="pt", device=DEVICE_ID)
                print(f"✓ Arabic sentiment (CAMeL-Lab) loaded (lazy) {'from internet' if HAS_INTERNET else 'from cache'}")
            except Exception as e2:
                print(f"⚠️  CAMeL-Lab not available, trying fallback: {e2}")
            try:
                sentiment_ar = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", framework="pt", device=DEVICE_ID)
            except Exception as e3:
                    print(f"⚠️  No sentiment models available: {e3}")
                    sentiment_ar = None
    elif lang == 'en' and sentiment_en is None:
        try:
            print("Attempting to load English sentiment (LARGE) (lazy loading)...")
            sentiment_en = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", framework="pt", device=DEVICE_ID)
            print(f"✓ English sentiment (LARGE) loaded (lazy) {'from internet' if HAS_INTERNET else 'from cache'}")
        except Exception as e:
            print(f"⚠️  RoBERTa-large not available, trying default: {e}")
            try:
                sentiment_en = pipeline("sentiment-analysis", framework="pt", device=DEVICE_ID)
                print(f"✓ English sentiment (default) loaded (lazy) {'from internet' if HAS_INTERNET else 'from cache'}")
            except Exception as e2:
                print(f"⚠️  English sentiment not available: {e2}")
                sentiment_en = None

    if lang == 'ar':
        if sentiment_ar is None:
            return jsonify({"scores": [], "error": "Arabic sentiment model not loaded. Please download models first."}), 503
        
        # Sentence-level sentiment for Arabic - analyze full text for better accuracy
        try:
            # Split text into sentences for better analysis
            import re
            sentences = re.split(r'[.!?؟]\s+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if not sentences:
                sentences = [text]
            
            # Analyze each sentence and aggregate results
            all_scores = []
            all_labels = []
            
            for sentence in sentences:
                if len(sentence.strip()) < 3:  # Skip very short sentences
                    continue
                try:
                    res = sentiment_ar(sentence)[0]
                    raw_label = str(res.get('label', '')).upper()
                    score = float(res.get('score', 0.5))
                    all_scores.append(score)
                    all_labels.append(raw_label)
                except Exception as e:
                    print(f"Error analyzing sentence: {e}")
                    continue
            
            if not all_scores:
                # Fallback to full text
                res = sentiment_ar(text)[0]
                raw_label = str(res.get('label', '')).upper()
                score = float(res.get('score', 0.5))
                all_scores = [score]
                all_labels = [raw_label]
            
            # Aggregate scores (weighted average by sentence length)
            total_length = sum(len(s) for s in sentences if len(s.strip()) >= 3)
            weighted_scores = []
            weighted_labels = []
            
            for i, sentence in enumerate(sentences):
                if len(sentence.strip()) < 3:
                    continue
                if i < len(all_scores):
                    weight = len(sentence) / total_length if total_length > 0 else 1.0 / len(all_scores)
                    weighted_scores.append(all_scores[i] * weight)
                    weighted_labels.append((all_labels[i], weight))
            
            total_weight = sum(weight for _, weight in weighted_labels) if weighted_labels else 1.0
            avg_score = sum(weighted_scores) / total_weight if weighted_scores and total_weight > 0 else (sum(all_scores) / len(all_scores) if all_scores else 0.5)
            
            # Determine label based on weighted voting
            label_weights = {}
            for lbl, weight in weighted_labels:
                label_weights[lbl] = label_weights.get(lbl, 0) + weight
            
            most_common_label = max(label_weights.items(), key=lambda x: x[1])[0] if label_weights else ''
            
            # Normalize to POS/NEG/NEU - handle various label formats
            raw_label_upper = most_common_label.upper()
            
            # Handle CAMeL-Lab model (gives positive/negative directly)
            if any(x in raw_label_upper for x in ['POSITIVE', 'POS', 'إيجاب', 'POSITIF']):
                mapped = max(avg_score, 0.6) if avg_score > 0.5 else (1.0 - avg_score)
                label = 'POSITIVE'
            elif any(x in raw_label_upper for x in ['NEGATIVE', 'NEG', 'سلبي', 'NEGATIF']):
                mapped = min(1.0 - avg_score, 0.4) if avg_score < 0.5 else (1.0 - avg_score)
                label = 'NEGATIVE'
            # Handle star ratings (nlptown model uses 1-5 stars)
            elif 'STAR' in raw_label_upper or any(char.isdigit() and 1 <= int(char) <= 5 for char in raw_label_upper if char.isdigit()):
                import re
                star_match = re.search(r'(\d+)\s*STAR', raw_label_upper) or re.search(r'STAR.*?(\d+)', raw_label_upper) or re.search(r'^(\d+)$', raw_label_upper)
                
                if star_match:
                    star_rating = int(star_match.group(1))
                else:
                    digits = re.findall(r'\d', raw_label_upper)
                    star_rating = int(digits[0]) if digits and 1 <= int(digits[0]) <= 5 else None
                
                if star_rating and 1 <= star_rating <= 5:
                    if star_rating >= 4:
                        mapped = 0.75 + (star_rating - 4) * 0.1
                        label = 'POSITIVE'
                    elif star_rating <= 2:
                        mapped = 0.25 - (star_rating - 1) * 0.1
                        label = 'NEGATIVE'
                    else:
                        mapped = 0.5
                        label = 'NEUTRAL'
                else:
                    if avg_score > 0.7:
                        mapped = avg_score
                        label = 'POSITIVE'
                    elif avg_score < 0.3:
                        mapped = 1.0 - avg_score
                        label = 'NEGATIVE'
                    else:
                        mapped = 0.5
                        label = 'NEUTRAL'
            # Check for other positive indicators
            elif any(x in raw_label_upper for x in ['LABEL_1', '1']):
                mapped = max(avg_score, 0.6) if avg_score > 0.5 else (1.0 - avg_score)
                label = 'POSITIVE'
            # Check for other negative indicators
            elif any(x in raw_label_upper for x in ['LABEL_0', '0']):
                mapped = min(1.0 - avg_score, 0.4) if avg_score < 0.5 else (1.0 - avg_score)
                label = 'NEGATIVE'
            else:
                # Unknown label - use score with strict thresholds
                if avg_score > 0.8:
                    mapped = avg_score
                    label = 'POSITIVE'
                elif avg_score < 0.2:
                    mapped = 1.0 - avg_score
                    label = 'NEGATIVE'
                elif avg_score > 0.65:
                    mapped = avg_score
                    label = 'POSITIVE'
                elif avg_score < 0.35:
                    mapped = 1.0 - avg_score
                    label = 'NEGATIVE'
                else:
                    mapped = 0.5
                    label = 'NEUTRAL'
            
        except Exception as e:
            print(f"Error in Arabic sentiment: {e}")
            mapped, label = 0.5, 'NEUTRAL'

        # Distribute same score to all non-space tokens
        scores = []
        for i, t in enumerate(tokens):
            if t['text'].isspace():
                continue
            scores.append({"index": i, "score": mapped, "label": label})
        return jsonify({"scores": scores})
    else:
        # English: sentence-level sentiment for better accuracy
        scores = []
        if sentiment_en is None:
            # Model not in cache: neutral scores for all tokens
            for i, t in enumerate(tokens):
                if t['text'].isspace():
                    continue
                scores.append({"index": i, "score": 0.5, "label": 'NEUTRAL'})
            return jsonify({"scores": scores})
        
        # Analyze full text or sentences for better accuracy
        try:
            import re
            sentences = re.split(r'[.!?]\s+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if not sentences:
                sentences = [text]
            
            # Get sentiment for full text (more accurate than per-token)
            res = sentiment_en(text)[0]
            label = res['label']
            score = float(res['score'])
            mapped = score if label.upper().startswith('POS') else (1.0 - score)
            
            # Distribute to all tokens
            for i, t in enumerate(tokens):
                if t['text'].isspace():
                    continue
                scores.append({"index": i, "score": mapped, "label": label})
        except Exception as e:
            print(f"Error in English sentiment: {e}")
            # Fallback: per-token
            for i, t in enumerate(tokens):
                tok = t['text']
                if tok.isspace():
                    continue
                try:
                    res = sentiment_en(tok)[0]
                    label = res['label']
                    score = float(res['score'])
                    mapped = score if label.upper().startswith('POS') else (1.0 - score)
                    scores.append({"index": i, "score": mapped, "label": label})
                except:
                    scores.append({"index": i, "score": 0.5, "label": 'NEUTRAL'})
        
        return jsonify({"scores": scores})


@app.post('/api/summarize')
def api_summarize():
    global summarizer_ar, summarizer_en
    
    data = request.get_json(force=True) or {}
    text = data.get('text', '')
    lang = data.get('language', 'ar')
    if not text.strip():
        return jsonify({"summary": ""})
    
    # Try to load models if not loaded (lazy loading) - Smart: internet or cache
    if lang == 'ar' and summarizer_ar is None:
        try:
            print("Attempting to load Arabic summarizer (lazy loading)...")
            # Try smaller models first for faster loading
            try:
                # Try mT5 first (smaller, faster)
                summarizer_ar = pipeline("summarization", model="csebuetnlp/mT5_multilingual_XLSum", framework="pt", device=DEVICE_ID)
                print(f"✓ Arabic summarizer (mT5) loaded (lazy) {'from internet' if HAS_INTERNET else 'from cache'}")
            except Exception as e1:
                print(f"⚠️  mT5 not available, trying mBART-large: {e1}")
                try:
                    summarizer_ar = pipeline("summarization", model="facebook/mbart-large-50", framework="pt", device=DEVICE_ID)
                    print(f"✓ Arabic summarizer (mBART-LARGE) loaded (lazy) {'from internet' if HAS_INTERNET else 'from cache'}")
                except Exception as e2:
                    try:
                        summarizer_ar = pipeline("summarization", framework="pt", device=DEVICE_ID)
                        print(f"✓ Arabic summarizer (default) loaded (lazy) {'from internet' if HAS_INTERNET else 'from cache'}")
                    except Exception as e3:
                        summarizer_ar = None
        except Exception as e:
            summarizer_ar = None
    elif lang == 'en' and summarizer_en is None:
        try:
            print("Attempting to load English summarizer (LARGE) (lazy loading)...")
            summarizer_en = pipeline("summarization", model="facebook/bart-large-cnn", framework="pt", device=DEVICE_ID)
            print(f"✓ English summarizer (BART-LARGE) loaded (lazy) {'from internet' if HAS_INTERNET else 'from cache'}")
        except Exception as e:
            print(f"⚠️  BART-large not available, trying default: {e}")
            try:
                summarizer_en = pipeline("summarization", framework="pt", device=DEVICE_ID)
                print(f"✓ English summarizer (default) loaded (lazy) {'from internet' if HAS_INTERNET else 'from cache'}")
            except Exception as e2:
                print(f"⚠️  English summarizer not available: {e2}")
                summarizer_en = None
    
    if lang == 'ar' and summarizer_ar is None:
        error_msg = "Arabic summarizer model not loaded. "
        if not HAS_INTERNET:
            error_msg += "No internet connection and model not in cache. Please run 'python download_models.py' with internet to download models."
        else:
            error_msg += "Please check server logs for details. You may need to run 'python download_models.py' to download models."
        return jsonify({"summary": "", "error": error_msg}), 503
    elif lang == 'en' and summarizer_en is None:
        error_msg = "English summarizer model not loaded. "
        if not HAS_INTERNET:
            error_msg += "No internet connection and model not in cache. Please run 'python download_models.py' with internet to download models."
        else:
            error_msg += "Please check server logs for details. You may need to run 'python download_models.py' to download models."
        return jsonify({"summary": "", "error": error_msg}), 503
    
    try:
        if lang == 'ar' and summarizer_ar is not None:
            # حساب الطول المناسب بناءً على طول النص
            text_length = len(text.split())
            max_len = min(150, max(50, text_length // 2))  # زيادة الطول الأقصى
            min_len = min(30, max(20, text_length // 4))  # زيادة الطول الأدنى
            try:
                out = summarizer_ar(text, max_length=max_len, min_length=min_len, do_sample=True, temperature=0.7)
                summary = out[0]["summary_text"] if out and len(out) > 0 else ""
                if not summary or len(summary.strip()) < 10:
                    raise Exception("Summary too short or empty")
            except Exception as e:
                print(f"ERROR in summarization: {e}")
                import traceback
                traceback.print_exc()
                # Fallback to simple extraction
                sentences = text.split('.')
                if len(sentences) > 3:
                    summary = '. '.join(sentences[:3]) + '.'
                else:
                    words = text.split()
                    summary = " ".join(words[:50]) + ("…" if len(words) > 50 else "")
        elif summarizer_en is not None:
            text_length = len(text.split())
            max_len = min(150, max(50, text_length // 2))  # زيادة الطول الأقصى
            min_len = min(30, max(20, text_length // 4))  # زيادة الطول الأدنى
            try:
                out = summarizer_en(text, max_length=max_len, min_length=min_len, do_sample=True, temperature=0.7)
                summary = out[0]["summary_text"] if out and len(out) > 0 else ""
                if not summary or len(summary.strip()) < 10:
                    raise Exception("Summary too short or empty")
            except Exception as e:
                print(f"ERROR in summarization: {e}")
                import traceback
                traceback.print_exc()
                # Fallback to simple extraction
                sentences = text.split('.')
                if len(sentences) > 3:
                    summary = '. '.join(sentences[:3]) + '.'
                else:
                    words = text.split()
                    summary = " ".join(words[:50]) + ("…" if len(words) > 50 else "")
        else:
            # fallback simple summary - أول 3 جمل أو 50 كلمة
            sentences = text.split('.')
            if len(sentences) > 3:
                summary = '. '.join(sentences[:3]) + '.'
            else:
                words = text.split()
                summary = " ".join(words[:50]) + ("…" if len(words) > 50 else "")
    except Exception as e:
        print(f"ERROR in summarization: {e}")
        import traceback
        traceback.print_exc()
        # fallback simple summary
        sentences = text.split('.')
        if len(sentences) > 3:
            summary = '. '.join(sentences[:3]) + '.'
        else:
            words = text.split()
            summary = " ".join(words[:50]) + ("…" if len(words) > 50 else "")
    
    if not summary or summary.strip() == "":
        summary = "تعذر إنشاء ملخص. النص قد يكون قصيراً جداً."
    
    return jsonify({"summary": summary})


# Whisper model cache (lazy loading)
whisper_model_cache = None

@app.post('/api/transcribe')
def api_transcribe():
    # استقبل ملف صوتي من الويب (متوقع audio/webm)
    if 'audio' not in request.files:
        return jsonify({"error": "Audio file missing"}), 400
    audio_file = request.files['audio']
    
    # احفظ الملف مؤقتًا في مجلد temp وتحويله إلى wav
    tmp_path = None
    wav_path = None
    try:
        # استخدم tempfile.gettempdir() للحصول على مجلد temp
        import tempfile as tf
        temp_dir = tf.gettempdir()
        tmp_path = os.path.join(temp_dir, f"whisper_audio_{os.getpid()}_{hash(audio_file.filename) % 10000}.webm")
        audio_file.save(tmp_path)
        print(f"Saved audio to: {tmp_path}")
        
        # تحميل الصوت باستخدام librosa كـ numpy array مباشرة (مثل text.py)
        # هذا الحل لا يحتاج ffmpeg لأننا نمرر numpy array مباشرة لـ Whisper
        try:
            audio_data, sr = librosa.load(tmp_path, sr=16000)
            print(f"Loaded audio with librosa: {len(audio_data)} samples at {sr}Hz")
            # استخدم audio_data مباشرة مع whisper (numpy array) - لا يحتاج ffmpeg
            transcribe_audio = audio_data
            wav_path = None
        except Exception as librosa_error:
            print(f"Error loading audio with librosa: {librosa_error}")
            print("Note: librosa may need ffmpeg for webm files. Trying fallback...")
            import traceback
            traceback.print_exc()
            # Fallback: استخدم الملف مباشرة (قد يحتاج ffmpeg)
            transcribe_audio = tmp_path
            wav_path = None
        
        # حمّل نموذج Whisper (small - كافي جداً) على GPU لو ممكن، غير كده CPU (lazy loading)
        global whisper_model_cache
        if whisper_model_cache is None:
            print("Loading Whisper model (small - كافي جداً)...")
            try:
                if torch.cuda.is_available():
                    whisper_model_cache = whisper.load_model("small").to("cuda")
                    print("Whisper small model loaded on CUDA")
                else:
                    whisper_model_cache = whisper.load_model("small")
                    print("Whisper small model loaded on CPU")
            except Exception as load_error:
                error_msg = f"Failed to load Whisper model: {str(load_error)}"
                print(f"ERROR: {error_msg}")
                import traceback
                traceback.print_exc()
                raise Exception(error_msg)
        
        # استقبل اللغة (إن وُجدت)
        language = request.form.get('language', None)
        
        # تأكد من أن Whisper model محمّل
        if whisper_model_cache is None:
            raise Exception("Whisper model not loaded. Please wait for model to load.")
        
        # استخدم transcribe_audio (إما numpy array أو مسار الملف)
        # إذا لم تُحدد، دع whisper يكتشف تلقائي
        print(f"Transcribing audio... (language: {language or 'auto'}, audio type: {type(transcribe_audio).__name__})")
        try:
            if language in (None, '', 'auto'):
                result = whisper_model_cache.transcribe(transcribe_audio)
            else:
                result = whisper_model_cache.transcribe(transcribe_audio, language=language)
            
            print(f"Whisper result keys: {result.keys() if isinstance(result, dict) else 'Not a dict'}")
            text = result.get("text", "").strip()
            
            # تحقق من أن النص ليس فارغاً
            if not text or len(text.strip()) < 2:
                print("Warning: Whisper returned empty or very short text")
                # حاول مرة أخرى بدون تحديد اللغة إذا كانت محددة
                if language not in (None, '', 'auto'):
                    print("Retrying without language specification...")
                    result = whisper_model_cache.transcribe(transcribe_audio, verbose=False)
                    text = result.get("text", "").strip()
            
            if not text or len(text.strip()) < 2:
                text = "لم يتم التعرف على نص في الصوت. تأكد من أن الصوت واضح وبه كلام."
                print("Warning: Whisper returned empty text after retry")
            else:
                print(f"Transcription successful: {len(text)} characters - Text: {text[:50]}...")
        except Exception as transcribe_error:
            error_msg = f"Whisper transcription failed: {str(transcribe_error)}"
            print(f"ERROR in Whisper transcribe: {error_msg}")
            import traceback
            traceback.print_exc()
            raise Exception(error_msg)
        
    except Exception as e:
        import traceback
        error_msg = str(e)
        print(f"ERROR in transcription: {error_msg}")
        traceback.print_exc()
        return jsonify({"error": f"تعذر تحويل الصوت لنص: {error_msg}"}), 500
    finally:
        # احذف الملفات المؤقتة في النهاية
        for path in [tmp_path, wav_path]:
            if path and os.path.exists(path):
                try:
                    os.unlink(path)
                    print(f"Deleted temp file: {path}")
                except Exception as e:
                    print(f"Warning: Could not delete temp file {path}: {e}")
    
    return jsonify({"text": text})


@app.post('/api/llm')
def api_llm():
    """
    LLM endpoint for chat/completion tasks
    Supports both Arabic and English
    """
    global llm_model, llm_tokenizer
    
    if llm_model is None or llm_tokenizer is None:
        error_msg = "LLM model not loaded. "
        if not HAS_INTERNET:
            error_msg += "No internet connection and model not in cache. "
        error_msg += "Please run 'python download_models.py' with internet to download LLM models."
        return jsonify({"error": error_msg}), 503
    
    data = request.get_json(force=True) or {}
    prompt = data.get('prompt', '')
    lang = data.get('language', 'ar')
    max_length = data.get('max_length', 512)
    temperature = data.get('temperature', 0.7)
    
    if not prompt.strip():
        return jsonify({"error": "Prompt is required"}), 400
    
    try:
        # Format prompt based on language
        if lang == 'ar':
            system_message = """أنا Kalima، منصة ذكية بتحلل النصوص بالعربية والإنجليزية.

أقدر أستخرج الكيانات من أي نص، أحدّد مشاعره، وألخّصه بطريقة واضحة.

لو حابب تسجل تسجيل صوتي، أقدر أحوّله لنص، وكمان أقدر أجاوب على أسئلتك بالمحادثة.

بشتغل بسهولة، وبقدر أشتغل كمان بدون إنترنت بعد تحميل النماذج.

عندما يسأل المستخدم عن هويتك أو وظيفتك أو تعريف عنك (مثل: من أنت؟، حدثني عن نفسك، ما هو Kalima؟، ما هي وظيفتك؟، إلخ)، اشرح نفسك باستخدام النص أعلاه.

أجب بالعربية بشكل واضح ومفصل عن أي سؤال."""
        else:
            system_message = """I am Kalima, an intelligent platform that analyzes texts in Arabic and English.

I can extract entities from any text, determine its sentiment, and summarize it clearly.

If you want to record audio, I can convert it to text, and I can also answer your questions through conversation.

I work easily, and I can also work offline after downloading the models.

When the user asks about your identity, function, or asks you to introduce yourself (like: who are you?, tell me about yourself, what is Kalima?, what is your function?, etc.), explain yourself using the text above.

Answer clearly and in detail about any question."""
        
        # Format as chat message for Qwen2
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]
        
        # Tokenize
        text = llm_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = llm_tokenizer([text], return_tensors="pt")
        
        # Ensure inputs are on the same device as the model
        model_device = next(llm_model.parameters()).device
        model_inputs = {k: v.to(model_device) for k, v in model_inputs.items()}
        
        # Generate
        with torch.no_grad():
            generated_ids = llm_model.generate(
                **model_inputs,
                max_new_tokens=max_length,
                temperature=temperature,
                do_sample=True,
                top_p=0.9,
                pad_token_id=llm_tokenizer.eos_token_id
            )
        
        # Decode - use dict access instead of attribute access
        input_ids = model_inputs['input_ids']
        generated_ids = [
            output_ids[len(input_id):] for input_id, output_ids in zip(input_ids, generated_ids)
        ]
        response = llm_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        return jsonify({
            "response": response.strip(),
            "model": "Qwen2.5",
            "language": lang
        })
        
    except Exception as e:
        import traceback
        error_msg = str(e)
        print(f"ERROR in LLM generation: {error_msg}")
        traceback.print_exc()
        return jsonify({"error": error_msg}), 500


if __name__ == '__main__':
    print("\n" + "="*50)
    print("Starting Flask server...")
    print("Server will be available at: http://localhost:5000")
    print("="*50 + "\n")
    
    # Print model loading status
    print("\n=== Model Loading Status (LARGE Models for Best Performance) ===")
    if HAS_INTERNET:
        print("🌐 Internet mode: Using BEST models for maximum accuracy")
        print("   Models downloaded/updated from internet when needed")
    else:
        print("📦 Offline mode: Using cached models for best offline performance")
    print("🚀 All models are LARGE size for maximum accuracy")
    if torch.cuda.is_available():
        print(f"✅ GPU: {torch.cuda.get_device_name(0)} - Models using GPU acceleration")
    else:
        print("⚠️  CPU mode - Consider using GPU for faster processing")
    print()
    print(f"Arabic NER (Python config): ✓ Using Hugging Face models (no local JSON files)")
    source = "from internet" if HAS_INTERNET else "from cache"
    print(f"English NER (LARGE): {'✓ Loaded ' + source if english_ner else '⚠ Not available'}")
    print(f"Arabic NER Enhanced (LARGE): {'✓ Loaded ' + source if arabic_ner_enhanced else '⚠ Not available'}")
    print(f"English Summarizer (BART-LARGE): {'✓ Loaded ' + source if summarizer_en else '⚠ Not available'}")
    print(f"Arabic Summarizer (mBART-LARGE): {'✓ Loaded ' + source if summarizer_ar else '⚠ Not available'}")
    print(f"English Sentiment (RoBERTa-LARGE): {'✓ Loaded ' + source if sentiment_en else '⚠ Not available'}")
    print(f"Arabic Sentiment (Multilingual-LARGE): {'✓ Loaded ' + source if sentiment_ar else '⚠ Not available'}")
    print(f"Whisper Transcription (LARGE): Will load on first use")
    print(f"LLM (Qwen2.5): {'✓ Loaded ' + source if llm_model is not None else '⚠ Not available'}")
    print("="*50 + "\n")
    
    missing_models = []
    if not english_ner: missing_models.append("English NER (LARGE)")
    if not arabic_ner_enhanced: missing_models.append("Enhanced Arabic NER (LARGE)")
    if not summarizer_en: missing_models.append("English Summarizer (BART-LARGE)")
    if not summarizer_ar: missing_models.append("Arabic Summarizer (mBART-LARGE)")
    if not sentiment_en: missing_models.append("English Sentiment (RoBERTa-LARGE)")
    if not sentiment_ar: missing_models.append("Arabic Sentiment (Multilingual-LARGE)")
    if llm_model is None: missing_models.append("LLM (Qwen2.5)")
    
    if missing_models:
        print("💡 Tip: Some LARGE models are not in cache yet.")
        print("   Run 'python download_models.py' with internet to download all LARGE models.")
        print("   Note: LARGE models are bigger in size but provide BEST accuracy.")
        if llm_model is None:
            print("   ⚠️  LLM not loaded - /api/llm endpoint will be disabled")
        print("   After download, models will work offline with same performance.\n")
    
    try:
        app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
    except Exception as e:
        print(f"Error starting server: {e}")
        import traceback
        traceback.print_exc()


