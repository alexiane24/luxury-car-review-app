import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# change this with your username on huggingface
MODEL_ID = "YOUR_USERNAME/luxury-car-review-sentiment"
LABELS = ["negative", "neutral", "positive"]
COLORS = {"negative": "red", "neutral": "gray", "positive": "green"}


@st.cache_resource  # load the model only 1 time and not at each click
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()
    return tokenizer, model


def predict(text, tokenizer, model):
    enc = tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    return probs.tolist()


st.title("Luxury car review sentiment")
st.write("Write a review of a car (in english) and the model will say if its negative, neutral or positive. "
         "The model is DistilBERT fine-tuned on luxury car reviews from Edmunds.")

examples = {
    "Write my own review": "",
    "Positive example": "Best car i ever owned. The engine is amazing and the interior is pure luxury.",
    "Negative example": "The transmission failed after 8 months and the dealer was not able to fix it, very dissapointed.",
    "Mixed example": "Nice and confortable car but the infotainment is slow and it uses a lot of fuel.",
}
choice = st.selectbox("Example", list(examples.keys()))
text = st.text_area("Review", value=examples[choice], height=150)

if st.button("Analyse"):
    if not text.strip():
        st.warning("Please write a review first")
    else:
        tokenizer, model = load_model()
        probs = predict(text, tokenizer, model)
        label = LABELS[probs.index(max(probs))]
        st.markdown(f"Prediction: :{COLORS[label]}[{label}] ({max(probs) * 100:.1f}%)")
        for l, p in zip(LABELS, probs):
            st.write(l)
            st.progress(p)
