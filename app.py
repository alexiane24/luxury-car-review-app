import os

import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# model uploaded on my huggingface account
MODEL_ID = os.environ.get("MODEL_ID", "alexianeft/luxury-car-review-sentiment")
LABELS = ["negative", "neutral", "positive"]
COLORS = {"negative": "#d9534f", "neutral": "#9e9e9e", "positive": "#2e9e5b"}
MAX_REVIEWS = 300  # limit for the free server

st.set_page_config(page_title="Luxury car review sentiment", page_icon="🚗", layout="wide")


@st.cache_resource  # load the model only 1 time and not at each click
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()
    return tokenizer, model


def predict(texts, batch_size=32):
    """return a list of [p_negative, p_neutral, p_positive] for each text"""
    tokenizer, model = load_model()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=128, padding=True, return_tensors="pt")
            probs += torch.softmax(model(**enc).logits, dim=-1).tolist()
    return probs


def get_label(p, threshold):
    # if p(negative) is higher than the threshold we say negative, even if its not the max
    # (in my notebook the model miss some negative reviews, this help to find more unhappy clients)
    if p[0] >= threshold:
        return "negative"
    return LABELS[p.index(max(p))]


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("About")
    st.write("This app helps a luxury car brand to follow what the owners think, and to find quickly "
             "the unhappy clients to contact them.")
    st.write("Model: DistilBERT fine-tuned on ~7 700 reviews of luxury cars (Edmunds, 25 brands).")
    st.write("Results on the test set: macro F1 0.62, accuracy 0.82.")

    st.header("Settings")
    threshold = st.slider("Threshold for negative", 0.1, 0.9, 0.5, 0.05,
                          help="A review is classified negative if p(negative) is above this value. "
                               "Lower = find more unhappy clients, but more false alarms.")
    st.caption("Made by Alexiane Feuillet, NLP course project")


st.title("🚗 Luxury car review sentiment")
st.write("Classify car reviews (in english) as negative, neutral or positive.")

tab1, tab2 = st.tabs(["One review", "Many reviews (brand dashboard)"])

# ---------------- tab 1: one review ----------------
with tab1:
    examples = {
        "Write my own review": "",
        "Positive example": "Best car i ever owned. The engine is amazing and the interior is pure luxury, every drive is a pleasure.",
        "Negative example": "The transmission failed after 8 months and the dealer was not able to fix it, very dissapointed for this price.",
        "Mixed example": "Nice and confortable car but the infotainment is slow and it uses a lot of fuel.",
    }
    choice = st.selectbox("Example", list(examples.keys()))
    text = st.text_area("Review", value=examples[choice], height=130)

    if st.button("Analyse", type="primary"):
        if not text.strip():
            st.warning("Please write a review first")
        else:
            with st.spinner("Analysing..."):
                p = predict([text])[0]
            label = get_label(p, threshold)
            msg = f"Prediction: {label} (confidence {max(p) * 100:.0f}%)"
            if label == "negative":
                st.error(msg + " → this client should be contacted", icon="😠")
            elif label == "neutral":
                st.warning(msg + " → mixed opinion, some points to improve", icon="😐")
            else:
                st.success(msg + " → happy client", icon="😀")

            # 1 column per class with the probability
            for col, label, prob in zip(st.columns(3), LABELS, p):
                col.markdown(f"<span style='color:{COLORS[label]}; font-size:18px'>{label}</span>", unsafe_allow_html=True)
                col.progress(prob, text=f"{prob * 100:.0f}%")

# ---------------- tab 2: many reviews ----------------
with tab2:
    st.write("Upload a csv file with a column 'review' (and optionally a column 'brand'), "
             "or use the demo file: 50 real reviews of the test set, never seen by the model during training.")

    file = st.file_uploader("CSV file", type="csv")
    use_demo = st.checkbox("Use the demo file", value=file is None)

    df = None
    if file is not None and not use_demo:
        df = pd.read_csv(file)
    elif use_demo:
        df = pd.read_csv(os.path.join(os.path.dirname(__file__), "demo_reviews.csv"))

    if df is not None:
        if "review" not in df.columns:
            st.error("The file must have a column named 'review'")
        else:
            df = df.dropna(subset=["review"]).head(MAX_REVIEWS).reset_index(drop=True)
            with st.spinner(f"Analysing {len(df)} reviews..."):
                probs = predict(df["review"].astype(str).tolist())
            df["sentiment"] = [get_label(p, threshold) for p in probs]
            df["p_negative"] = [round(p[0], 3) for p in probs]

            # key numbers
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Reviews", len(df))
            for col, label in zip([c2, c3, c4], LABELS):
                col.metric(label.capitalize(), f"{(df['sentiment'] == label).mean() * 100:.0f}%")

            # distribution per brand
            if "brand" in df.columns:
                st.subheader("Sentiment per brand")
                per_brand = pd.crosstab(df["brand"], df["sentiment"], normalize="index") * 100
                per_brand = per_brand.reindex(columns=LABELS, fill_value=0)
                st.bar_chart(per_brand, color=[COLORS[l] for l in LABELS], horizontal=True)
                n_per_brand = df["brand"].value_counts()
                st.caption("Number of reviews: " + ", ".join(f"{b} {n}" for b, n in n_per_brand.items())
                           + ". With few reviews per brand the % are not reliable, the demo file is just an example "
                           "(it also has more negative reviews than in reality).")

            # clients to contact first
            st.subheader("Clients to contact first")
            to_contact = df[df["sentiment"] == "negative"].sort_values("p_negative", ascending=False)
            if len(to_contact) == 0:
                st.info("No negative review with this threshold")
            else:
                cols = [c for c in ["brand", "p_negative", "review"] if c in to_contact.columns]
                st.dataframe(to_contact[cols], width="stretch", hide_index=True,
                             column_config={"p_negative": st.column_config.ProgressColumn(
                                 "p(negative)", min_value=0, max_value=1, format="%.2f")})

            with st.expander("All the results"):
                st.dataframe(df, width="stretch", hide_index=True)
            st.download_button("Download the results (csv)", df.to_csv(index=False), "results.csv", "text/csv")
