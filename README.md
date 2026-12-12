# FAQ Chatbot

Task 2 of my CodeAlpha AI internship.

A chatbot that answers frequently asked questions for an online store (ShopEasy, a made up store). You type a question and it finds the most similar FAQ and replies with its answer.

## How it works

- The FAQs are stored in `faqs.json`. Each FAQ has a question, a few other ways of asking it, and the answer.
- Text is preprocessed with NLTK: lowercase, tokenize, remove stopwords and punctuation, lemmatize.
- All the FAQ questions are converted to TF-IDF vectors with scikit-learn. I used two vectorizers, one on words and one on character n-grams, so that small spelling mistakes (like "shiping") still work.
- The user's question is converted the same way and compared with every FAQ using cosine similarity. The best match is returned.
- If the best score is below 0.35 the bot says it didn't understand and suggests some similar questions.

## Files

- `chatbot.py` - preprocessing and matching (can also be run on its own to chat in the terminal)
- `app.py` - Flask server
- `templates/index.html` - chat page
- `faqs.json` - the FAQ data

## How to run

```
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in the browser.

To use it in the terminal instead:

```
python chatbot.py
```

NLTK data (punkt, stopwords, wordnet) is downloaded automatically the first time.

## Example questions

- "is shiping free" -> How much does shipping cost?
- "my laptop came broken" -> I received a damaged or wrong item
- "do you deliver to india" -> Do you ship internationally?
