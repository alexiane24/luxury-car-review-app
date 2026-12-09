# Luxury car review sentiment

Streamlit app for my NLP course project (EPF). It classify car reviews (in english) as negative, neutral or positive.

App: https://luxury-car-review-sentiment.streamlit.app

## Idea

For a luxury brand the experience of the client is very important. The app help to follow what the owners think and to find quickly the unhappy clients to contact them.

## Model

- DistilBERT (distilbert-base-uncased) fine-tuned on ~7700 reviews of luxury cars
- data: Edmunds consumer car reviews (Kaggle), 25 brands (BMW, Mercedes, Porsche, Audi, Lexus...)
- labels from the rating: negative <= 2.5, neutral between 2.5 and 4, positive >= 4
- results on the test set: macro F1 0.62, accuracy 0.82
- model on huggingface: https://huggingface.co/alexianeft/luxury-car-review-sentiment

## What the app does

- one review: prediction + probability of each class
- many reviews (csv with a column `review` and optionally `brand`): % of each class, sentiment per brand, list of clients to contact first, download of the results
- a slider to change the threshold of the negative class (lower = find more unhappy clients but more false alarms)

`demo_reviews.csv` contains 50 reviews of the test set (not seen during training), to try the dashboard.

## Run in local

```
pip install -r requirements.txt
streamlit run app.py
```
