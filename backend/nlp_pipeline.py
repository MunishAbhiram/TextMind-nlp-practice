"""Reusable Python NLP pipeline shared by the API and Jupyter notebook."""
from collections import Counter
import nltk
from nltk import pos_tag, word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

def ensure_nltk_data():
    """Download the small NLTK datasets needed by this project if absent."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, package in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)

def describe_tag(tag: str) -> str:
    descriptions = {
        "NN":"Noun, singular", "NNS":"Noun, plural", "NNP":"Proper noun",
        "NNPS":"Proper noun, plural", "VB":"Verb, base form", "VBD":"Verb, past tense",
        "VBG":"Verb, gerund/present participle", "VBN":"Verb, past participle",
        "VBP":"Verb, non-3rd person singular", "VBZ":"Verb, 3rd person singular",
        "JJ":"Adjective", "JJR":"Adjective, comparative", "JJS":"Adjective, superlative",
        "RB":"Adverb", "RBR":"Adverb, comparative", "RBS":"Adverb, superlative",
        "DT":"Determiner", "IN":"Preposition/subordinating conjunction", "PRP":"Personal pronoun",
        "PRP$":"Possessive pronoun", "CC":"Coordinating conjunction", "CD":"Cardinal number",
        "TO":"to", "MD":"Modal", "UH":"Interjection", "WDT":"Wh-determiner",
        "WP":"Wh-pronoun", "WRB":"Wh-adverb", "RP":"Particle", "EX":"Existential there",
    }
    return descriptions.get(tag, "Punctuation or other tag")

def analyze_text(text: str, padding_length: int = 16) -> dict:
    ensure_nltk_data()
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")
    if len(text) > 5000:
        raise ValueError("Please keep the input under 5,000 characters.")
    if not 5 <= padding_length <= 40:
        raise ValueError("Padding length must be between 5 and 40.")

    # 1. Sentence and word tokenization
    sentences = sent_tokenize(text)
    tokens = word_tokenize(text)
    word_tokens = [token.lower() for token in tokens if any(ch.isalnum() for ch in token)]

    # 2. Stopword removal (retain punctuation-free word tokens only)
    stop_words = set(stopwords.words("english"))
    filtered = [word for word in word_tokens if word not in stop_words]
    removed = [word for word in word_tokens if word in stop_words]

    # 3. Stemming and lemmatization
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    word_forms = [
        {"word": word, "stem": stemmer.stem(word), "lemma": lemmatizer.lemmatize(word)}
        for word in filtered
    ]

    # 4. POS tagging (tag original word tokens, preserving sentence context)
    tagged = pos_tag(word_tokens)
    pos_tags = [
        {"word": word, "tag": tag, "description": describe_tag(tag)}
        for word, tag in tagged
    ]

    # 5. Integer encoding: deterministic frequency-ranked vocabulary.
    counts = Counter(filtered)
    vocabulary_words = sorted(counts, key=lambda word: (-counts[word], word))
    word_to_index = {word: index + 1 for index, word in enumerate(vocabulary_words)}
    encoded = [word_to_index[word] for word in filtered]

    # 6. Post-padding / post-truncation. 0 is reserved for padding.
    original_length = len(encoded)
    padded = encoded[:padding_length]
    if len(padded) < padding_length:
        padded.extend([0] * (padding_length - len(padded)))
        padding_action = "Post-padding with zeros"
    else:
        padding_action = "Truncated to target length" if original_length > padding_length else "No padding required"

    # 7. One-hot vectors for padded sequence, including index 0 (padding).
    vector_width = len(vocabulary_words) + 1
    one_hot = []
    for index in padded:
        row = [0] * vector_width
        row[index] = 1
        one_hot.append(row)

    return {
        "sentences": sentences,
        "tokens": word_tokens,
        "filtered_tokens": filtered,
        "removed_stopwords": removed,
        "word_forms": word_forms,
        "pos_tags": pos_tags,
        "vocabulary": [
            {"word": word, "index": word_to_index[word], "count": counts[word]}
            for word in vocabulary_words
        ],
        "encoded_sequence": encoded,
        "padding_length": padding_length,
        "padded_sequence": padded,
        "padding_action": padding_action,
        "one_hot": one_hot,
        "stats": {
            "sentences": len(sentences),
            "tokens": len(word_tokens),
            "filtered_tokens": len(filtered),
            "vocabulary_size": len(vocabulary_words),
        },
        "notes": {
            "encoding": "Vocabulary is built from this input only; IDs may change for a different input.",
            "lemmatization": "Default noun lemmatization is used; POS-aware lemmatization can be added as an extension.",
            "padding": "Post-padding with 0; sequences longer than the target are truncated at the end.",
        },
    }


def analyze_insights(text: str) -> dict:
    """Return a short, accessible interpretation of the text."""
    ensure_nltk_data()
    if not text or not text.strip():
        raise ValueError("Text cannot be empty.")
    if len(text) > 5000:
        raise ValueError("Please keep the input under 5,000 characters.")

    sentences = [s.strip() for s in sent_tokenize(text) if s.strip()]
    if not sentences:
        sentences = [text.strip()]

    # Lightweight built-in word scoring avoids loading an extra sentiment model.
    positive_words = {"good","great","excellent","amazing","love","loved","happy","helpful","fast","easy","best","wonderful","enjoy","enjoyed","recommend","satisfied","成功"}
    negative_words = {"bad","terrible","awful","hate","hated","sad","angry","slow","late","unhelpful","worst","poor","disappointed","frustrated","problem","broken","fail","failed"}
    tokens_for_sentiment = [w.lower().strip(".,!?;:()[]{}\"'") for w in word_tokenize(text)]
    positive_count = sum(1 for w in tokens_for_sentiment if w in positive_words)
    negative_count = sum(1 for w in tokens_for_sentiment if w in negative_words)
    # Handle simple negation (e.g. "not good") by reversing the nearby word's contribution.
    for i, word in enumerate(tokens_for_sentiment):
        if word in {"not", "never", "no"} and i + 1 < len(tokens_for_sentiment):
            next_word = tokens_for_sentiment[i + 1]
            if next_word in positive_words:
                positive_count -= 1
                negative_count += 1
            elif next_word in negative_words:
                negative_count -= 1
                positive_count += 1
    if positive_count > negative_count:
        sentiment = "Positive"
        explanation = "The wording is mostly positive and expresses approval, satisfaction or optimism."
    elif negative_count > positive_count:
        sentiment = "Negative"
        explanation = "The wording is mostly negative and expresses dissatisfaction, concern or frustration."
    else:
        sentiment = "Neutral"
        explanation = "The wording is mostly factual or balanced, without a strong positive or negative feeling."

    stop_words = set(stopwords.words("english"))
    words_by_sentence = []
    frequency = Counter()
    for sentence in sentences:
        words = [w.lower() for w in word_tokenize(sentence) if any(ch.isalnum() for ch in w) and w.lower() not in stop_words]
        words_by_sentence.append(words)
        frequency.update(words)
    ranked = []
    for i, words in enumerate(words_by_sentence):
        score = sum(frequency[w] for w in words) / max(len(words), 1)
        ranked.append((score, i))
    selected = sorted(i for _, i in sorted(ranked, reverse=True)[:min(2, len(sentences))])
    summary = " ".join(sentences[i] for i in selected)
    if len(summary) > 420:
        summary = summary[:417].rsplit(" ", 1)[0] + "..."

    emotion_words = {
        "joy or excitement": {"happy", "glad", "love", "great", "excellent", "excited", "wonderful", "delighted", "amazing"},
        "frustration or disappointment": {"angry", "annoyed", "frustrated", "disappointed", "terrible", "awful", "late", "unhelpful"},
        "worry or concern": {"worried", "concerned", "afraid", "anxious", "risk", "problem", "uncertain", "fear"},
        "appreciation or gratitude": {"thanks", "thankful", "grateful", "appreciate"},
        "sadness": {"sad", "unhappy", "upset", "sorry", "regret", "lonely"},
    }
    lowered = {w.lower().strip(".,!?;:") for w in word_tokenize(text)}
    detected = [label for label, terms in emotion_words.items() if lowered & terms]
    if detected:
        emotional_tone = "The text may show " + ", ".join(detected[:2]) + "."
    else:
        emotional_tone = "The text does not contain strong emotional wording; it comes across as mostly matter-of-fact."

    return {
        "sentiment": sentiment,
        "sentiment_explanation": explanation,
        "summary": summary or "The text does not contain enough detail for a short summary.",
        "emotional_tone": emotional_tone,
        "key_points": [sentences[i] for i in selected[:3]],
        "method_note": "Sentiment uses a lightweight positive/negative word list with simple negation handling; summary and tone clues use lightweight text analysis. Results are estimates.",
    }
