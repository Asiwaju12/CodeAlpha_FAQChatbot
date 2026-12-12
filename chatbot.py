# FAQ chatbot - matches the user's question to the closest FAQ using
# TF-IDF + cosine similarity. Run this file directly to chat in the terminal.

import json
import random
import string
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# download nltk data if it's not there yet
for path, pkg in [("tokenizers/punkt", "punkt"), ("tokenizers/punkt_tab", "punkt_tab"),
                  ("corpora/stopwords", "stopwords"), ("corpora/wordnet", "wordnet")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, quiet=True)

# keep "not"/"no" because they change the meaning
stop_words = set(stopwords.words("english")) - {"not", "no"}
lemmatizer = WordNetLemmatizer()

greetings = ["hi", "hello", "hey", "hii", "good morning", "good evening", "hello there"]
thanks = ["thanks", "thank you", "thx", "thanks a lot", "ok thanks"]
goodbyes = ["bye", "goodbye", "see you", "exit", "quit"]


def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    words = []
    for t in tokens:
        t = t.strip(string.punctuation)
        if t and t not in stop_words:
            # lemmatize as verb then noun, e.g. "returning" -> "return"
            t = lemmatizer.lemmatize(lemmatizer.lemmatize(t, pos="v"))
            words.append(t)
    return " ".join(words)


class FAQBot:
    def __init__(self, faq_file="faqs.json", threshold=0.35):
        with open(faq_file, encoding="utf-8") as f:
            data = json.load(f)
        self.topic = data["topic"]
        self.faqs = data["faqs"]
        self.threshold = threshold

        # each question + its alternative phrasings, remembering which faq it belongs to
        self.questions = []
        self.faq_index = []
        for i, faq in enumerate(self.faqs):
            for q in [faq["question"]] + faq["alternatives"]:
                self.questions.append(preprocess(q))
                self.faq_index.append(i)

        # word level tfidf for meaning, char level tfidf so small typos still match
        self.word_tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.word_vectors = self.word_tfidf.fit_transform(self.questions)
        self.char_tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.char_vectors = self.char_tfidf.fit_transform(self.questions)

    def top_matches(self, message, n=3):
        text = preprocess(message)
        if not text:
            return []
        word_sim = cosine_similarity(self.word_tfidf.transform([text]), self.word_vectors)[0]
        char_sim = cosine_similarity(self.char_tfidf.transform([text]), self.char_vectors)[0]
        scores = 0.6 * word_sim + 0.4 * char_sim

        # best score for every faq
        best = {}
        for j, score in enumerate(scores):
            i = self.faq_index[j]
            best[i] = max(best.get(i, 0), float(score))
        return sorted(best.items(), key=lambda x: x[1], reverse=True)[:n]

    def get_response(self, message):
        msg = message.strip().lower().strip("!.?")
        if not msg:
            return {"answer": "Please type a question.", "matched": None, "score": 0, "suggestions": []}
        if msg in greetings:
            return {"answer": "Hello! How can I help you today?", "matched": None, "score": 1, "suggestions": []}
        if msg in thanks:
            return {"answer": "You're welcome! Anything else?", "matched": None, "score": 1, "suggestions": []}
        if msg in goodbyes:
            return {"answer": "Goodbye, have a nice day!", "matched": None, "score": 1, "suggestions": []}

        matches = self.top_matches(message)
        if matches and matches[0][1] >= self.threshold:
            i, score = matches[0]
            return {
                "answer": self.faqs[i]["answer"],
                "matched": self.faqs[i]["question"],
                "score": round(score, 2),
                "suggestions": [self.faqs[k]["question"] for k, s in matches[1:] if s > 0.25],
            }

        # no good match, suggest the closest questions
        suggestions = [self.faqs[k]["question"] for k, s in matches if s > 0.05]
        if not suggestions:
            suggestions = [f["question"] for f in random.sample(self.faqs, 3)]
        return {
            "answer": "Sorry, I didn't understand that. Can you rephrase it? Maybe one of these helps:",
            "matched": None,
            "score": round(matches[0][1], 2) if matches else 0,
            "suggestions": suggestions,
        }


if __name__ == "__main__":
    bot = FAQBot(Path(__file__).parent / "faqs.json")
    print(bot.topic, "FAQ bot (type 'bye' to quit)\n")
    while True:
        user = input("You: ")
        reply = bot.get_response(user)
        print("Bot:", reply["answer"])
        if reply["matched"]:
            print(f"     [matched '{reply['matched']}', score {reply['score']}]")
        for s in reply["suggestions"]:
            print("     -", s)
        print()
        if user.strip().lower() in goodbyes:
            break
