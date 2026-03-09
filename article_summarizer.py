import nltk
import heapq
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

nltk.download('punkt')
nltk.download('stopwords')

# Function to summarize text
def summarize_text(text, summary_length=3):
    
    # Clean text
    text = text.replace('\n', ' ')

    # Sentence tokenization
    sentences = sent_tokenize(text)

    # Word tokenization
    words = word_tokenize(text.lower())

    # Remove stopwords
    stop_words = set(stopwords.words("english"))
    filtered_words = [word for word in words if word.isalnum() and word not in stop_words]

    # Calculate word frequencies
    word_freq = {}
    for word in filtered_words:
        if word not in word_freq:
            word_freq[word] = 1
        else:
            word_freq[word] += 1

    # Normalize frequencies
    max_freq = max(word_freq.values())
    for word in word_freq:
        word_freq[word] = word_freq[word] / max_freq

    # Score sentences
    sentence_scores = {}
    for sentence in sentences:
        for word in word_tokenize(sentence.lower()):
            if word in word_freq:
                if sentence not in sentence_scores:
                    sentence_scores[sentence] = word_freq[word]
                else:
                    sentence_scores[sentence] += word_freq[word]

    # Select top sentences
    summary_sentences = heapq.nlargest(summary_length, sentence_scores, key=sentence_scores.get)

    summary = " ".join(summary_sentences)

    return summary


# Example Article
article = """
Artificial Intelligence is transforming industries across the world. 
From healthcare to finance, AI systems are helping organizations make better decisions.
Machine learning algorithms can analyze massive datasets quickly and accurately.
However, implementing AI solutions requires careful planning and ethical considerations.
Companies must ensure transparency, fairness, and accountability when deploying AI technologies.
"""

print("\n===== ORIGINAL TEXT =====\n")
print(article)

summary = summarize_text(article)

print("\n===== SUMMARY =====\n")
print(summary)