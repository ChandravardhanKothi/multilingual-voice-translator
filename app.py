import streamlit as st
import torch
import whisper
import librosa
import soundfile as sf
import numpy as np
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    pipeline,
    AutoModelForCausalLM
)
import tempfile
import os
import warnings
from typing import Optional, Tuple
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings("ignore")

# Page configuration
st.set_page_config(
    page_title="Indic Voice-to-Text & Translator",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.375rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 0.375rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'transcribed_text' not in st.session_state:
    st.session_state.transcribed_text = ""
if 'translated_text' not in st.session_state:
    st.session_state.translated_text = ""
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

@st.cache_resource
def load_whisper_model():
    """Load OpenAI Whisper model for speech-to-text conversion."""
    try:
        logger.info("Loading Whisper model...")
        model = whisper.load_model("base")
        logger.info("Whisper model loaded successfully")
        return model
    except Exception as e:
        logger.error(f"Error loading Whisper model: {str(e)}")
        st.error(f"Failed to load Whisper model: {str(e)}")
        return None

@st.cache_resource
def load_translation_model():
    """Load Hugging Face translation model."""
    try:
        logger.info("Loading translation model...")
        model_name = "facebook/mbart-large-50-many-to-many-mmt"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        logger.info("Translation model loaded successfully")
        return tokenizer, model
    except Exception as e:
        logger.error(f"Error loading translation model: {str(e)}")
        st.error(f"Failed to load translation model: {str(e)}")
        return None, None

@st.cache_resource
def load_qa_model():
    """Load Hugging Face Q&A model."""
    try:
        logger.info("Loading Q&A model...")
        model_name = "microsoft/DialoGPT-medium"  # Using a smaller model for better performance
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        logger.info("Q&A model loaded successfully")
        return tokenizer, model
    except Exception as e:
        logger.error(f"Error loading Q&A model: {str(e)}")
        st.error(f"Failed to load Q&A model: {str(e)}")
        return None, None

def speech_to_text(audio_file_path: str, whisper_model) -> Optional[str]:
    """
    Convert audio file to text using OpenAI Whisper.
    
    Args:
        audio_file_path: Path to the audio file
        whisper_model: Loaded Whisper model
        
    Returns:
        Transcribed text or None if error
    """
    try:
        if whisper_model is None:
            st.error("Whisper model not loaded")
            return None
            
        logger.info(f"Transcribing audio file: {audio_file_path}")
        
        # Load and preprocess audio
        audio, sr = librosa.load(audio_file_path, sr=16000)
        
        # Transcribe using Whisper
        result = whisper_model.transcribe(audio)
        transcribed_text = result["text"].strip()
        
        logger.info(f"Transcription completed: {len(transcribed_text)} characters")
        return transcribed_text
        
    except Exception as e:
        logger.error(f"Error in speech_to_text: {str(e)}")
        st.error(f"Transcription failed: {str(e)}")
        return None

def translate_text(text: str, tokenizer, model, source_lang: str = "hi_IN", target_lang: str = "en_XX") -> Optional[str]:
    """
    Translate text from source language to target language.
    
    Args:
        text: Text to translate
        tokenizer: Translation model tokenizer
        model: Translation model
        source_lang: Source language code
        target_lang: Target language code
        
    Returns:
        Translated text or None if error
    """
    try:
        if tokenizer is None or model is None:
            st.error("Translation model not loaded")
            return None
            
        if not text.strip():
            st.warning("No text to translate")
            return ""
            
        logger.info(f"Translating text from {source_lang} to {target_lang}")
        
        # Prepare input
        input_text = f"{source_lang} {text}"
        
        # Tokenize
        inputs = tokenizer(input_text, return_tensors="pt", max_length=512, truncation=True)
        
        # Translate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=512,
                num_beams=4,
                early_stopping=True,
                do_sample=False
            )
        
        # Decode
        translated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        logger.info(f"Translation completed: {len(transcribed_text)} characters")
        return translated_text
        
    except Exception as e:
        logger.error(f"Error in translate_text: {str(e)}")
        st.error(f"Translation failed: {str(e)}")
        return None

def chat_with_text(question: str, context: str, tokenizer, model) -> Optional[str]:
    """
    Generate answer to question based on context using LLM.
    
    Args:
        question: User's question
        context: Context text (transcribed/translated text)
        tokenizer: Q&A model tokenizer
        model: Q&A model
        
    Returns:
        Generated answer or None if error
    """
    try:
        if tokenizer is None or model is None:
            st.error("Q&A model not loaded")
            return None
            
        if not question.strip():
            st.warning("Please enter a question")
            return ""
            
        logger.info(f"Generating answer for question: {question[:50]}...")
        
        # Prepare input
        input_text = f"Context: {context}\n\nQuestion: {question}\nAnswer:"
        
        # Tokenize
        inputs = tokenizer(input_text, return_tensors="pt", max_length=1024, truncation=True)
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=inputs.input_ids.shape[1] + 100,
                num_beams=4,
                early_stopping=True,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id
            )
        
        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the answer part
        if "Answer:" in response:
            answer = response.split("Answer:")[-1].strip()
        else:
            answer = response.strip()
            
        logger.info(f"Answer generated: {len(answer)} characters")
        return answer
        
    except Exception as e:
        logger.error(f"Error in chat_with_text: {str(e)}")
        st.error(f"Q&A generation failed: {str(e)}")
        return None

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🎤 Indic Voice-to-Text & Translator</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load models
    with st.spinner("Loading AI models... This may take a few minutes on first run."):
        whisper_model = load_whisper_model()
        translation_tokenizer, translation_model = load_translation_model()
        qa_tokenizer, qa_model = load_qa_model()
    
    # Sidebar for audio input
    with st.sidebar:
        st.markdown("## 🎵 Audio Input")
        
        # Audio upload option
        uploaded_file = st.file_uploader(
            "Upload Audio File",
            type=['wav', 'mp3', 'm4a', 'flac'],
            help="Supported formats: WAV, MP3, M4A, FLAC"
        )
        
        # Audio recording option (placeholder - would need additional setup for real recording)
        st.markdown("### Or Record Audio")
        st.info("Audio recording feature requires additional browser permissions and setup. Please use file upload for now.")
        
        # Language selection
        st.markdown("### Language Settings")
        source_language = st.selectbox(
            "Source Language",
            ["Hindi (hi_IN)", "Telugu (te_IN)", "Tamil (ta_IN)"],
            index=0
        )
        
        # Extract language code
        lang_codes = {
            "Hindi (hi_IN)": "hi_IN",
            "Telugu (te_IN)": "te_IN", 
            "Tamil (ta_IN)": "ta_IN"
        }
        source_lang_code = lang_codes[source_language]
        
        # Process audio button
        if st.button("🚀 Process Audio", type="primary", use_container_width=True):
            if uploaded_file is not None:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                try:
                    # Transcribe audio
                    with st.spinner("Transcribing audio..."):
                        transcribed_text = speech_to_text(tmp_file_path, whisper_model)
                    
                    if transcribed_text:
                        st.session_state.transcribed_text = transcribed_text
                        st.success("✅ Audio transcribed successfully!")
                        
                        # Translate text
                        with st.spinner("Translating text..."):
                            translated_text = translate_text(
                                transcribed_text, 
                                translation_tokenizer, 
                                translation_model,
                                source_lang_code
                            )
                        
                        if translated_text:
                            st.session_state.translated_text = translated_text
                            st.success("✅ Text translated successfully!")
                        else:
                            st.error("❌ Translation failed")
                    else:
                        st.error("❌ Transcription failed")
                        
                except Exception as e:
                    st.error(f"❌ Error processing audio: {str(e)}")
                finally:
                    # Clean up temporary file
                    if os.path.exists(tmp_file_path):
                        os.unlink(tmp_file_path)
            else:
                st.warning("⚠️ Please upload an audio file first")
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h2 class="section-header">📝 Transcribed Text</h2>', unsafe_allow_html=True)
        if st.session_state.transcribed_text:
            st.markdown(f'<div class="success-box">{st.session_state.transcribed_text}</div>', unsafe_allow_html=True)
        else:
            st.info("No transcribed text available. Please upload and process an audio file.")
    
    with col2:
        st.markdown('<h2 class="section-header">🌐 Translated Text (English)</h2>', unsafe_allow_html=True)
        if st.session_state.translated_text:
            st.markdown(f'<div class="success-box">{st.session_state.translated_text}</div>', unsafe_allow_html=True)
        else:
            st.info("No translated text available. Please upload and process an audio file.")
    
    # Q&A Section
    st.markdown('<h2 class="section-header">💬 Ask Questions About the Text</h2>', unsafe_allow_html=True)
    
    if st.session_state.translated_text:
        # Question input
        user_question = st.text_input(
            "Ask a question about the transcribed/translated text:",
            placeholder="e.g., What is the main topic discussed?",
            key="user_question"
        )
        
        # Ask question button
        if st.button("🤔 Ask Question", type="primary"):
            if user_question:
                with st.spinner("Generating answer..."):
                    answer = chat_with_text(
                        user_question,
                        st.session_state.translated_text,
                        qa_tokenizer,
                        qa_model
                    )
                
                if answer:
                    st.session_state.chat_history.append({
                        "question": user_question,
                        "answer": answer
                    })
                    st.success("✅ Answer generated!")
                else:
                    st.error("❌ Failed to generate answer")
            else:
                st.warning("⚠️ Please enter a question")
        
        # Display chat history
        if st.session_state.chat_history:
            st.markdown("### 💭 Conversation History")
            for i, chat in enumerate(reversed(st.session_state.chat_history[-5:])):  # Show last 5 Q&As
                with st.expander(f"Q{i+1}: {chat['question'][:50]}..."):
                    st.markdown(f"**Question:** {chat['question']}")
                    st.markdown(f"**Answer:** {chat['answer']}")
        
        # Clear chat history button
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    
    else:
        st.info("Please upload and process an audio file to enable Q&A functionality.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666; margin-top: 2rem;'>
            <p>🎤 Indic Voice-to-Text & Translator | Powered by OpenAI Whisper, Hugging Face Transformers</p>
        </div>
        """, 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
