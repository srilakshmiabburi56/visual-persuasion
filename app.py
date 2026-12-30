import base64, io, itertools, os, random
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from transformers import CLIPModel, CLIPProcessor

PROMPT = "an attractive, high quality photo"
CHANGES = {
    "Brightness +30%": lambda im: ImageEnhance.Brightness(im).enhance(1.3),
    "Contrast +30%": lambda im: ImageEnhance.Contrast(im).enhance(1.3),
    "Saturation +30%": lambda im: ImageEnhance.Color(im).enhance(1.3),
    "Sharpness x2": lambda im: ImageEnhance.Sharpness(im).enhance(2.0),
    "Background blur (simple)": lambda im: blur_edges(im),
}

def blur_edges(im):
    """Keep the centre sharp and blur the rest (assumes a centred subject)."""
    w, h = im.size
    y, x = np.ogrid[:h, :w]
    inside = ((x - w / 2) / (w * 0.35)) ** 2 + ((y - h / 2) / (h * 0.35)) ** 2 <= 1
    mask = Image.fromarray((inside * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(20))
    return Image.composite(im, im.filter(ImageFilter.GaussianBlur(6)), mask)

def features(im):
    rgb = np.array(im)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return {"brightness": gray.mean(), "contrast": gray.std(),
            "saturation": hsv[:, :, 1].mean(),
            "sharpness": cv2.Laplacian(gray, cv2.CV_64F).var()}

@st.cache_resource
def load_clip():
    name = "openai/clip-vit-base-patch32"
    return CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name)

def clip_score(im):
    model, proc = load_clip()
    inputs = proc(text=[PROMPT], images=im, return_tensors="pt", padding=True)
    with torch.no_grad():
        out = model(**inputs)
        return (out.logits_per_image / model.logit_scale.exp()).item()

def encode(im):
    small = im.copy()
    small.thumbnail((768, 768))
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=90)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
            "data": base64.b64encode(buf.getvalue()).decode()}}

def judge(a, b, use_vlm):
    """Return 0 if a is preferred, 1 if b is preferred."""
    if not use_vlm:
        return 0 if clip_score(a) >= clip_score(b) else 1
    import anthropic
    content = [{"type": "text", "text": "Image 1:"}, encode(a),
               {"type": "text", "text": "Image 2:"}, encode(b),
               {"type": "text", "text": "Which image is more visually appealing? Reply with only 1 or 2."}]
    msg = anthropic.Anthropic().messages.create(
        model="claude-haiku-5-5", max_tokens=1000,
        messages=[{"role": "user", "content": content}])
    reply = "".join(c.text for c in msg.content if c.type == "text").strip()
    if reply[:1] not in ("1", "2"):
        raise ValueError(f"Unexpected model reply: {reply!r}")
    return int(reply[0]) - 1

def bradley_terry(wins, iters=200):
    """MM algorithm. wins[i, j] = times i beat j. 0.5 smoothing keeps scores finite."""
    n = len(wins)
    w = wins + 0.5 * (1 - np.eye(n))
    games, p = w + w.T, np.ones(n) / n
    for _ in range(iters):
        p = w.sum(1) / (games / (p[:, None] + p[None, :])).sum(1)
        p /= p.sum()
    return p

st.title("Visual Persuasion")
st.caption("Which image does the AI prefer, and which visual change moves its choice?")
use_vlm = bool(os.getenv("ANTHROPIC_API_KEY"))
st.info("Judge: Vision-Language Model" if use_vlm else
        "Judge: CLIP only (demo mode). Set ANTHROPIC_API_KEY to use the VLM.")

files = st.file_uploader("Upload 2 to 10 images", type=["jpg", "jpeg", "png"],
                         accept_multiple_files=True)
if not 2 <= len(files) <= 10:
    st.stop()
names = [f"{i + 1}. {f.name}" for i, f in enumerate(files)]
images = [ImageOps.exif_transpose(Image.open(f)).convert("RGB") for f in files]
st.image(images, caption=names, width=160)

key = tuple((f.name, f.size) for f in files)
if st.session_state.get("key") != key:
    st.session_state.clear()
    st.session_state.key = key

rank_tab, impact_tab, human_tab = st.tabs(["Ranking", "Attribute impact", "Human check"])

with rank_tab:
    if st.button("Compare all images"):
        wins = np.zeros((len(images), len(images)))
        with st.spinner("Comparing..."):
            for i, j in itertools.permutations(range(len(images)), 2):  # both orders
                winner = (i, j)[judge(images[i], images[j], use_vlm)]
                wins[winner, i + j - winner] += 1
        st.session_state.scores = bradley_terry(wins)
    if "scores" in st.session_state:
        table = pd.DataFrame([{"image": n, "preference score": s,
                               "CLIP similarity": clip_score(im), **features(im)}
                              for n, s, im in zip(names, st.session_state.scores, images)])
        table = table.sort_values("preference score", ascending=False)
        st.dataframe(table, hide_index=True)
        st.bar_chart(table, x="image", y="preference score")
        st.download_button("Download results", table.to_csv(index=False), "ranking.csv")

with impact_tab:
    if st.button("Test each change"):
        rows = []
        with st.spinner("Testing..."):
            for label, change in CHANGES.items():
                won = 0
                for im in images:
                    new = change(im)
                    won += judge(new, im, use_vlm) == 0
                    won += judge(im, new, use_vlm) == 1
                rows.append({"change": label, "win rate %": 100 * won / (2 * len(images))})
        st.session_state.impact = pd.DataFrame(rows)
    if "impact" in st.session_state:
        st.dataframe(st.session_state.impact, hide_index=True)
        st.bar_chart(st.session_state.impact, x="change", y="win rate %")
        st.caption("Above 50% favours the change; below 50% favours the original.")

with human_tab:
    if "scores" not in st.session_state:
        st.write("Run the ranking first.")
    else:
        votes = st.session_state.setdefault("votes", [])
        if "pair" not in st.session_state:
            st.session_state.pair = random.sample(range(len(images)), 2)
        pair = st.session_state.pair
        for col, i in zip(st.columns(2), pair):
            col.image(images[i])
            if col.button(f"I prefer {names[i]}", key=f"vote{i}"):
                other = sum(pair) - i
                s = st.session_state.scores
                if not np.isclose(s[i], s[other]):
                    votes.append(bool(s[i] > s[other]))
                del st.session_state.pair
                st.rerun()
        if votes:
            st.metric("Human-AI agreement", f"{100 * np.mean(votes):.0f}%", f"{len(votes)} votes", delta_color="off")
