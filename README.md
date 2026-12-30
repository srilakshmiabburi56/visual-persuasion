# Visual Persuasion

## Run (Python 3.10+)
    pip install -r requirements.txt
    streamlit run app.py
The first run downloads the CLIP model (internet needed).

## VLM judge (optional, paid API)
Set the key before running. Windows PowerShell: `$env:ANTHROPIC_API_KEY="your-key"`
Linux/Mac: `export ANTHROPIC_API_KEY=your-key`
Without a key, CLIP similarity decides. Use this only as a demo, and do not report it as VLM results.
With a key, uploaded images are sent to Anthropic.

## Modules
Features (OpenCV), CLIP similarity, pairwise judging in both orders, Bradley-Terry ranking,
controlled attribute changes, dashboard, human agreement check.

## Limitations
Small image sets give weak conclusions. Background blur assumes a centred subject.
10 images need 90 comparisons for ranking and 100 for attribute testing.
