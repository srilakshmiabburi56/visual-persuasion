# Visual Persuasion

## Run (Python 3.10+)
    pip install -r requirements.txt
    streamlit run app.py
The first run downloads the CLIP model (internet needed).

## VLM judge (Gemini free tier)
Create a key at aistudio.google.com. In Streamlit Secrets add
    GEMINI_API_KEY = "your-key"
    APP_PASSWORD = "choose-a-password"
Optional: GEMINI_MODEL = "model-name". Free limits can change. Images are sent to Google.
Without a key, CLIP decides (demo mode).

## Modules
Features (OpenCV), CLIP similarity, pairwise judging in both orders, Bradley-Terry ranking,
controlled attribute changes, dashboard, human agreement check.

## Limitations
Small image sets give weak conclusions. Background blur assumes a centred subject.
10 images need 90 comparisons for ranking and 100 for attribute testing.

