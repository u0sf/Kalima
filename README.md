# Kalima - AI-Powered Text Analysis Platform

A comprehensive web platform for analyzing texts in Arabic and English using artificial intelligence.

## Features

- **Named Entity Recognition (NER)**: Extract names, locations, and organizations from text
- **Sentiment Analysis**: Determine positive/negative/neutral sentiment
- **Text Summarization**: Automatically summarize long texts
- **Speech-to-Text**: Convert audio recordings to text using Whisper
- **LLM Chat**: Interactive chat using Qwen2.5 for answering questions

## Requirements

- Python 3.8+
- PyTorch
- CUDA (optional - for GPU acceleration)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/u0sf/Kalima.git
cd Kalima
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/Mac
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download models (requires internet connection):
```bash
python download_models.py
```

## Usage

Start the server:
```bash
python server.py
```

Then open your browser at: `http://localhost:5000`

## Technologies Used

- **Backend**: Flask (Python)
- **AI Models**: Hugging Face Transformers (BERT, mT5, Whisper, Qwen2.5)
- **Frontend**: HTML/CSS/JavaScript
- **GPU Support**: Uses GPU if available, otherwise CPU

## Additional Features

- ✅ Works offline after downloading models
- ✅ Simple and intuitive web interface
- ✅ Full support for Arabic and English
- ✅ Large models for improved accuracy

## Model Information

The platform uses state-of-the-art models:
- **NER**: XLM-RoBERTa (multilingual)
- **Sentiment**: CAMeL-Lab BERT (Arabic), DistilBERT (English)
- **Summarization**: mT5 (Arabic), DistilBART (English)
- **Speech-to-Text**: Whisper (OpenAI)
- **LLM**: Qwen2.5-1.5B-Instruct

## API Endpoints

- `POST /api/ner` - Named Entity Recognition
- `POST /api/sentiment` - Sentiment Analysis
- `POST /api/summarize` - Text Summarization
- `POST /api/transcribe` - Speech-to-Text
- `POST /api/llm` - LLM Chat

## License

This project is open source.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Repository

https://github.com/u0sf/Kalima.git
