# Gemini AI Streamlit app

A dark-themed Gemini application with four tools:

- **ChatBot** — a conversation that stays available during the session.
- **Image Captioning** — upload an image and ask Gemini Vision to analyze it.
- **Embed text** — create and preview a text embedding.
- **Ask me anything** — get a one-off answer from Gemini.

Chat, Q&A, and image analysis use `gemini-3.6-flash`; on a temporary 503, they fall back to `gemini-3.5-flash-lite`. Text embeddings use `gemini-embedding-001`. The Google GenAI SDK is configured with a 180-second request timeout and retries transient API failures.

## Run locally

Use Python 3.12 with the pinned dependencies.

1. Install the dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` there, or enter the key in the app sidebar. `.env` is excluded from Git.
3. Start Streamlit:

   ```powershell
   streamlit run main.py
   ```

## Deploy on Render

1. Push this project to a GitHub repository. Keep `.env` and `streamlit/credentials.toml` out of the repository; both are ignored by Git.
2. In Render, choose **New → Blueprint**, connect the repository, and deploy using `render.yaml`.
3. Enter a newly generated Google AI API key for the `GOOGLE_API_KEY` environment variable when Render prompts for it. Do not commit the key or put it in `render.yaml`.

The Blueprint sets the service root to this app folder, uses Python 3.12.10, installs `requirements.txt`, and starts Streamlit on Render's assigned port. The free instance may sleep when idle.
