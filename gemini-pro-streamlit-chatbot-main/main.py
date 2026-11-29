import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv, set_key
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from PIL import Image, UnidentifiedImageError

from gemini_fallback import generate_with_fallback, send_chat_message


GEMINI_MODEL = "gemini-3.6-flash"
GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite",)
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
GEMINI_REQUEST_TIMEOUT_MS = 180_000

load_dotenv()

st.set_page_config(
    page_title="Gemini AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --page: #0c0e14;
        --panel: #171a23;
        --sidebar: #252630;
        --accent: #ff4b55;
        --text: #f4f5f8;
        --muted: #a4a8b5;
    }
    .stApp {
        background: var(--page);
        color: var(--text);
    }
    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
        font-size: 1.35rem;
        margin: 0.5rem 0 1.25rem;
    }
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0.45rem;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: rgba(12, 14, 20, 0.72);
        border-radius: 0.55rem;
        padding: 0.65rem 0.8rem;
        transition: background 150ms ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: var(--accent);
    }
    [data-testid="stSidebar"] [role="radiogroup"] label p {
        color: var(--text);
        font-weight: 600;
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1060px;
        padding-top: 3rem;
        padding-bottom: 5rem;
    }
    [data-testid="stChatMessage"] {
        background: var(--panel);
        border: 1px solid rgba(255, 255, 255, 0.04);
        border-radius: 0.8rem;
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stTextArea"] textarea,
    [data-testid="stTextInput"] input {
        background: var(--panel);
        border-color: rgba(255, 255, 255, 0.1);
    }
    [data-testid="stFileUploader"] section {
        background: var(--panel);
        border: 1px dashed rgba(255, 255, 255, 0.18);
        border-radius: 0.8rem;
    }
    .app-subtitle {
        color: var(--muted);
        margin-top: -0.75rem;
        margin-bottom: 1.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_key():
    env_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if st.session_state.pop("clear_api_key_input", False):
        st.session_state["api_key_input"] = ""

    with st.sidebar.expander("API key settings", expanded=True):
        with st.form("api_key_settings"):
            api_key = st.text_input(
                "Google AI API key",
                type="password",
                key="api_key_input",
                help="Saved to this computer's Git-ignored .env file.",
            ).strip()
            if env_key:
                st.caption("An API key is configured. Enter a replacement only if you need to change it.")
            save_key = st.form_submit_button("Save API key", use_container_width=True)

        if save_key:
            if not api_key:
                st.warning("Enter a replacement API key before saving.")
            else:
                env_path = Path(__file__).resolve().with_name(".env")
                try:
                    set_key(str(env_path), "GOOGLE_API_KEY", api_key)
                except OSError as error:
                    st.error(f"Could not save the API key to {env_path}: {error}")
                else:
                    os.environ["GOOGLE_API_KEY"] = api_key
                    st.session_state["clear_api_key_input"] = True
                    st.success("API key saved locally.")
                    for state_key in ("chat_session", "chat_client"):
                        if state_key in st.session_state:
                            del st.session_state[state_key]

    return api_key or env_key


def get_client(api_key):
    return genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(timeout=GEMINI_REQUEST_TIMEOUT_MS),
    )


def render_response_error(error):
    st.error(f"Gemini could not complete that request: {error}")


def format_model_name(model):
    return f"Gemini {model.removeprefix('gemini-').replace('-', ' ').title()}"


def show_fallback_notice(model):
    st.info(f"{format_model_name(GEMINI_MODEL)} is busy; this response uses {format_model_name(model)}.")


st.sidebar.markdown("## 🤖 Gemini AI")
selected_page = st.sidebar.radio(
    "Workspace",
    ("💬  ChatBot", "🖼️  Image Captioning", "🔡  Embed text", "❔  Ask me anything"),
    label_visibility="collapsed",
)
api_key = get_api_key()

if not api_key:
    st.sidebar.caption("Add an API key to use Gemini features.")


if selected_page == "💬  ChatBot":
    st.title("🤖 ChatBot")
    st.markdown(
        f'<p class="app-subtitle">A conversational assistant powered by {format_model_name(GEMINI_MODEL)}.</p>',
        unsafe_allow_html=True,
    )

    if api_key:
        if (
            "chat_client" not in st.session_state
            or st.session_state.get("chat_model_name") != GEMINI_MODEL
            or st.session_state.get("chat_sdk") != "google-genai"
        ):
            previous_client = st.session_state.get("chat_client")
            if previous_client is not None:
                previous_client.close()
            st.session_state.chat_client = get_client(api_key)
            st.session_state.chat_model_name = GEMINI_MODEL
            st.session_state.chat_sdk = "google-genai"

        if "chat_session" not in st.session_state:
            st.session_state.chat_session = st.session_state.chat_client.chats.create(
                model=GEMINI_MODEL,
                history=[],
            )

        if st.sidebar.button("Clear conversation"):
            del st.session_state.chat_session
            st.session_state.chat_model_name = GEMINI_MODEL
            st.rerun()

        if st.session_state.chat_model_name != GEMINI_MODEL:
            st.caption(
                f"Using {format_model_name(st.session_state.chat_model_name)} while {format_model_name(GEMINI_MODEL)} is busy."
            )

        for message in st.session_state.chat_session.get_history():
            role = "assistant" if message.role == "model" else "user"
            with st.chat_message(role):
                for part in message.parts or []:
                    if part.text:
                        st.markdown(part.text)

        user_prompt = st.chat_input("Ask Gemini...")
        if user_prompt:
            with st.chat_message("user"):
                st.markdown(user_prompt)
            try:
                response, chat_session, model = send_chat_message(
                    st.session_state.chat_client,
                    st.session_state.chat_session,
                    st.session_state.chat_model_name,
                    user_prompt,
                    GEMINI_FALLBACK_MODELS,
                )
                st.session_state.chat_session = chat_session
                st.session_state.chat_model_name = model
                if model != GEMINI_MODEL:
                    show_fallback_notice(model)
                with st.chat_message("assistant"):
                    st.markdown(response.text)
            except (genai_errors.APIError, ValueError) as error:
                render_response_error(error)
    else:
        st.info("Enter your Google AI API key in the sidebar to start chatting.")


elif selected_page == "🖼️  Image Captioning":
    st.title("🖼️ Image Captioning")
    st.markdown(
        '<p class="app-subtitle">Upload an image and ask Gemini to describe or analyze it.</p>',
        unsafe_allow_html=True,
    )
    uploaded_image = st.file_uploader(
        "Choose an image",
        type=("png", "jpg", "jpeg", "webp"),
        help="Supported formats: PNG, JPG, JPEG, and WEBP.",
    )

    if uploaded_image:
        try:
            image = Image.open(uploaded_image)
            st.image(image, caption=uploaded_image.name, use_column_width=True)
            image_prompt = st.text_input(
                "What would you like to know about this image?",
                value="Describe this image.",
            )
            if st.button("Analyze image", type="primary", disabled=not bool(api_key)):
                try:
                    response, model = generate_with_fallback(
                        get_client(api_key),
                        [image_prompt, image],
                        GEMINI_MODEL,
                        GEMINI_FALLBACK_MODELS,
                    )
                    if model != GEMINI_MODEL:
                        show_fallback_notice(model)
                    st.subheader("Gemini's response")
                    st.markdown(response.text)
                except (genai_errors.APIError, ValueError) as error:
                    render_response_error(error)
        except (UnidentifiedImageError, OSError):
            st.error("That file could not be read as an image. Please choose a PNG, JPG, or WEBP image.")

    if not api_key:
        st.info("Enter your Google AI API key in the sidebar to analyze images.")


elif selected_page == "🔡  Embed text":
    st.title("🔡 Embed text")
    st.markdown(
        '<p class="app-subtitle">Turn text into a numeric embedding with Gemini.</p>',
        unsafe_allow_html=True,
    )
    text_to_embed = st.text_area(
        "Text to embed",
        placeholder="Paste a sentence or paragraph here...",
        height=160,
    )
    if st.button(
        "Generate embedding",
        type="primary",
        disabled=not (api_key and text_to_embed.strip()),
    ):
        try:
            client = get_client(api_key)
            result = client.models.embed_content(
                model=GEMINI_EMBEDDING_MODEL,
                contents=text_to_embed.strip(),
                config=genai_types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            embedding = result.embeddings[0].values
            st.success(f"Created an embedding with {len(embedding)} values.")
            st.caption("First 12 values")
            st.code(", ".join(f"{value:.5f}" for value in embedding[:12]))
            st.bar_chart(embedding[:32])
        except (genai_errors.APIError, ValueError) as error:
            render_response_error(error)
    if not api_key:
        st.info("Enter your Google AI API key in the sidebar to generate embeddings.")


else:
    st.title("❔ Ask me anything")
    st.markdown(
        '<p class="app-subtitle">Ask a one-off question and get a clear answer from Gemini.</p>',
        unsafe_allow_html=True,
    )
    question = st.text_area(
        "Your question",
        placeholder="What would you like to know?",
        height=130,
    )
    if st.button(
        "Get an answer",
        type="primary",
        disabled=not (api_key and question.strip()),
    ):
        try:
            response, model = generate_with_fallback(
                get_client(api_key),
                question.strip(),
                GEMINI_MODEL,
                GEMINI_FALLBACK_MODELS,
            )
            if model != GEMINI_MODEL:
                show_fallback_notice(model)
            st.subheader("Answer")
            st.markdown(response.text)
        except (genai_errors.APIError, ValueError) as error:
            render_response_error(error)
    if not api_key:
        st.info("Enter your Google AI API key in the sidebar to ask a question.")
