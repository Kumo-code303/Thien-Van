import nltk
import stanza
import re
import string  
# Download required NLTK resources (run once)
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
stanza.download('en')

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Initialize Stanza pipeline
nlp = stanza.Pipeline(lang='en', processors='tokenize,pos,lemma')
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# Input text for analysis
text = ("My name is Qui Tran Thien Van. I'm 300 years old."
        "My email is 9a9vanqui@gmail.com."
        "I am fond of the course Computational Linguistics.")

# Print original text
print("ORIGINAL TEXT:\n", text)
print("-" * 60)

#nlkt sentence segmentation
sentences = sent_tokenize(text)
print("NLTK SENTENCE SEGMENTATION:")
for i, sentence in enumerate(sentences, 1):
    print(f"Sentence {i}: {sentence}")
print("-" * 60)
#nltk word tokenization
nltk_words = word_tokenize(text)
print("NLTK WORD TOKENIZATION:")
print(nltk_words)
print("-" * 60)

# NLTK Normalization
# Lowercasing all words
lowercased_words = [word.lower() for word in nltk_words]
print("LOWERCASED WORDS:")
print(lowercased_words)
print("-" * 60)

# Removing punctuation
punctuation_removed_words = [word for word in lowercased_words if word not in string.punctuation]
print("PUNCTUATION REMOVED WORDS:")
print(punctuation_removed_words)
print("-" * 60)

# Reconstruct normalized text
normalized_text = ' '.join(punctuation_removed_words)
print("NORMALIZED TEXT:\n", normalized_text)
print("-" * 60)

# Stanza POS tagging
doc = nlp(normalized_text)
print("STANZA POS TAGGING:")
for sentence in doc.sentences:
    for word in sentence.words:
        print(f"Word: {word.text}\tPOS: {word.upos}")
print("-" * 60)

# Stanza Dependency Parsing
print("STANZA DEPENDENCY PARSING:")
for sentence in doc.sentences:
    for word in sentence.words:
        # Print word, its head, and dependency relation
        print(f"Word: {word.text}\tHead: {word.head}\tDepRel: {word.deprel}")
print("-" * 60)

# Stanza Constituency Parsing
# Note: Stanza does not support constituency parsing directly.
print("STANZA CONSTITUENCY PARSING:(Not available in Stanza)")
print("Stanza does not support constituency parsing directly.")
print("-" * 60)