# 🎤 Indic Voice-to-Text & Translator

A powerful Streamlit application that converts speech from Indian languages to text and translates it to English, with an integrated Q&A system for interactive text analysis.

## ✨ Features

- **🎵 Audio Processing**: Upload audio files in WAV, MP3, M4A, or FLAC formats
- **🗣️ Speech-to-Text**: Convert speech to text using OpenAI Whisper model
- **🌐 Translation**: Translate from Hindi, Telugu, or Tamil to English using Facebook's mBART model
- **💬 Q&A System**: Ask questions about the transcribed/translated text using Microsoft DialoGPT
- **🎨 Modern UI**: Clean, responsive interface with custom styling
- **📱 Multi-language Support**: Currently supports Hindi, Telugu, and Tamil

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- FFmpeg (for audio processing)
- At least 4GB RAM (models require significant memory)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/indic-voice-translator.git
   cd indic-voice-translator
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install FFmpeg**
   - **macOS**: `brew install ffmpeg`
   - **Ubuntu/Debian**: `sudo apt update && sudo apt install ffmpeg`
   - **Windows**: Download from [FFmpeg website](https://ffmpeg.org/download.html)

### Running the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 📖 Usage

1. **Upload Audio**: Use the sidebar to upload an audio file (WAV, MP3, M4A, FLAC)
2. **Select Language**: Choose the source language (Hindi, Telugu, or Tamil)
3. **Process**: Click "🚀 Process Audio" to transcribe and translate
4. **View Results**: See the transcribed text and English translation
5. **Ask Questions**: Use the Q&A section to ask questions about the content

## 🏗️ Project Structure

```
indic-voice-translator/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── .gitignore           # Git ignore rules
├── LICENSE              # MIT License
├── data/                # Sample audio files (optional)
│   ├── samples/
│   └── test_files/
├── docs/                # Documentation (optional)
│   ├── api.md
│   └── deployment.md
└── tests/               # Unit tests (optional)
    ├── test_audio.py
    └── test_translation.py
```

## 🔧 Dependencies

### Core Dependencies
- **Streamlit**: Web application framework
- **PyTorch**: Deep learning framework
- **OpenAI Whisper**: Speech-to-text model
- **Transformers**: Hugging Face transformers library
- **Librosa**: Audio processing library

### Model Dependencies
- **Whisper Base Model**: For speech recognition
- **Facebook mBART**: For multilingual translation
- **Microsoft DialoGPT**: For Q&A generation

## 🎯 Supported Languages

| Language | Code | Status |
|----------|------|--------|
| Hindi | hi_IN | ✅ Supported |
| Telugu | te_IN | ✅ Supported |
| Tamil | ta_IN | ✅ Supported |
| English | en_XX | ✅ Output only |

## 📸 Screenshots

<!-- Add screenshots here once available -->
*Screenshots will be added showing:*
- Main application interface
- Audio upload process
- Transcription and translation results
- Q&A interaction example

## 🚀 Deployment Options

### Local Development
```bash
streamlit run app.py
```

### Streamlit Cloud
1. Push your code to GitHub
2. Connect your repository to [Streamlit Cloud](https://streamlit.io/cloud)
3. Deploy with one click

### Docker (Optional)
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📋 Future Enhancements

- [ ] Real-time audio recording
- [ ] Support for more Indian languages
- [ ] Batch processing for multiple files
- [ ] Export functionality (PDF, Word)
- [ ] Audio quality enhancement
- [ ] Custom model fine-tuning
- [ ] API endpoints for integration
- [ ] Mobile app version

## 🐛 Known Issues

- First model loading takes several minutes
- Large audio files may cause memory issues
- Q&A responses can sometimes be generic
- No real-time audio recording (requires additional setup)

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) for speech recognition
- [Hugging Face Transformers](https://huggingface.co/transformers/) for translation models
- [Streamlit](https://streamlit.io/) for the web framework
- [Facebook Research](https://ai.facebook.com/) for mBART translation model

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/yourusername/indic-voice-translator/issues) page
2. Create a new issue with detailed description
3. Contact: [your-email@example.com]

---

**Made with ❤️ for Indian language processing**