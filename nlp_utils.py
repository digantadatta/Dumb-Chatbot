import string

import nltk
from nltk import pos_tag
from nltk.stem import WordNetLemmatizer
from nltk.stem import SnowballStemmer

from contractions import expand_contraction

# removing contractions
def contraction_remove(sample_text):
    return expand_contraction(sample_text)


# word tokenization
special = string.punctuation
def w_tokenization(sentence):
    # convert into lower case
    sentence = sentence.lower()
    # contraction
    sentence = contraction_remove(sentence)
    # 
    tokens = nltk.word_tokenize(sentence) # word tokens
    # step-1: compare
    without_special = []
    for word in tokens:
        # drop tokens made only of punctuation (``...`` and quotes included)
        if any(ch not in special for ch in word):
            without_special.append(word)

    return without_special

# stemming
snow = SnowballStemmer('english')
def stemming(sentence):
    tokens = w_tokenization(sentence)
    stem_words = []
    for w in tokens:
        stem_words.append(snow.stem(w))

    return " ".join(stem_words)

# lemmatization
lemma = WordNetLemmatizer() # initilizing word net
def lemmatization_sentence(sentence):#,stopwords,stop=True):
    # computing parts of speech
    tokens = w_tokenization(sentence)
    tag_list = pos_tag(tokens,tagset=None)
    lema_sent =[] # initizaing empty list

    for token,pos_token in tag_list:
        #if token not in stopwords:

        if pos_token.startswith('V'): # verb
            pos_val = 'v'
        elif pos_token.startswith('J'): # adjective
            pos_val = 'a'
        elif pos_token.startswith('R'): # adverb
            pos_val = 'r'
        else:# any parts of speech except verb, adjective, adverb
            pos_val = 'n'

        lema_token = lemma.lemmatize(token,pos_val) # computing lematization
        lema_sent.append(lema_token) # append values in list
    return " ".join(lema_sent)
