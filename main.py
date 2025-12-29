import streamlit as st
import os
import base64
from groq import Groq
from dotenv import load_dotenv

# 1. Setup & Initialization
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.set_page_config(page_title="Multimodal Assistant", page_icon="🤖")
st.title("🤖 Unified Multimodal Chat")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: File Uploads ---
with st.sidebar:
    st.header("Media Context")
    
    # Image Support
    uploaded_image = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
    if uploaded_image:
        st.image(uploaded_image, caption="Current Image", use_container_width=True)

    # Audio Support (Files & Recording)
    st.markdown("---")
    uploaded_audio = st.file_uploader("Upload Audio File", type=["mp3", "wav", "m4a", "ogg"])
    recorded_audio = st.audio_input("Record Live Voice")

# --- Processing Functions ---
def transcribe_audio(file):
    """Sends audio to Groq Whisper for ASR."""
    try:
        transcription = client.audio.transcriptions.create(
            file=(file.name, file.read()),
            model="whisper-large-v3-turbo", # Fastest Whisper
            response_format="json"
        )
        return transcription.text
    except Exception as e:
        st.error(f"Transcription failed: {e}")
        return None

def encode_image(image_file):
    """Base64 encode for vision model."""
    return base64.b64encode(image_file.getvalue()).decode("utf-8")

# --- Chat Interaction Logic ---
user_input = st.chat_input("Ask a question or describe your media...")
final_prompt = None

# Prioritize Audio (convert speech to text first)
active_audio = recorded_audio if recorded_audio else uploaded_audio
if active_audio:
    with st.spinner("Processing audio..."):
        audio_text = transcribe_audio(active_audio)
        if audio_text:
            st.info(f"🎤 Transcribed: {audio_text}")
            # Merge with text input if both exist
            final_prompt = f"Media context: {audio_text}. User query: {user_input}" if user_input else audio_text

# If no audio, use the text input directly
if not final_prompt and user_input:
    final_prompt = user_input

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if final_prompt:
    st.session_state.messages.append({"role": "user", "content": final_prompt})
    with st.chat_message("user"):
        st.markdown(final_prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # 2. UPDATED SYSTEM PROMPT: BALANCING KNOWLEDGE & MULTIMODALITY
        # This prevents the "neutral sentiment" loop by prioritizing user intent.
        system_instruction = (
            "You are a knowledgeable AI assistant. "
            "If the user asks a general or factual question, provide a detailed answer. "
            "If media (image/audio) is provided, incorporate analysis of that media into your answer. "
            "Only focus on sentiment if explicitly asked or if it is the core of the media content."
        )
        
        # Build multimodal payload for Llama 4
        content = [{"type": "text", "text": f"{system_instruction}\n\nUser: {final_prompt}"}]
        
        if uploaded_image:
            img_b64 = encode_image(uploaded_image)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
            })

        try:
            # Using Llama 4 Scout for balanced reasoning
            stream = client.chat.completions.create(
                model="meta-llama/llama-4-scout-17b-16e-instruct",
                messages=[{"role": "user", "content": content}],
                temperature=0.5, # Lower temperature for better factual accuracy
                stream=True
            )

            for chunk in stream:
                if chunk.choices[0].delta.content:
                    full_response += chunk.choices[0].delta.content
                    message_placeholder.markdown(full_response + "▌")
            
            message_placeholder.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
            
        except Exception as e:
            st.error(f"Inference Error: {e}")