# Dumb-Chatbot

A small command-line chatbot that answers your questions by finding the most similar question in a conversation dataset and replying with the response paired with it. It is not a generative model, so the answers are often funny and sometimes unrelated - hence the name.

![Sample chat in a Jupyter notebook](Screenshot%20%283%29.png)

## Features

- Retrieval-based replies: your input is cleaned, converted to a TF-IDF vector and compared (cosine similarity) against every question in `dialogs.txt`; the best match's response is printed.
- Replies `Please rephrase your Question.` when the best similarity score is 0.2 or lower.
- Text cleaning in `nlp_utils.py`: lower-casing, contraction expansion, NLTK word tokenization, removal of punctuation tokens and POS-aware WordNet lemmatization.
- VADER sentiment scores (`neg`, `neu`, `pos`, `compound`) are computed for every question in the dataset, and word clouds of the query and response columns are generated with `wordcloud` and `matplotlib`.
- Type `exit` to quit.

The same logic is also available as a notebook, `Chatbot.ipynb`.

## Tech stack

Python, NLTK, pandas, scikit-learn, matplotlib, wordcloud.

## Setup

1. Install Python 3 (the project was checked with Python 3.12).
2. Create a virtual environment (optional) and install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download the NLTK data the bot needs (one time):

   ```bash
   python -m nltk.downloader punkt punkt_tab wordnet omw-1.4 averaged_perceptron_tagger averaged_perceptron_tagger_eng vader_lexicon
   ```

   `punkt_tab` and `averaged_perceptron_tagger_eng` are required by recent NLTK versions (3.8.2+/3.9+); older versions use `punkt` and `averaged_perceptron_tagger`. Downloading all of the above is safe for either.

## How to run

From the repository folder (so that `dialogs.txt` is found):

```bash
python Chatbot.py
```

At startup the script prints the contents of `dialogs.txt` and builds the model, which takes a moment. Then type a message at the `USER:` prompt and read the `BOT:` reply. Type `exit` to quit.

Note: `Chatbot.py` builds word clouds with matplotlib but does not call `plt.show()`, so no plot windows are displayed when it runs as a script. They are displayed when the notebook is run.

## Project structure

| File | Purpose |
| --- | --- |
| `Chatbot.py` | Main script: loads data, computes sentiment, builds TF-IDF matrix, runs the chat loop |
| `Chatbot.ipynb` | Notebook version of the same pipeline |
| `nlp_utils.py` | Text preprocessing helpers (tokenization, contraction expansion, stemming, lemmatization) |
| `contractions.py` | Contraction map and expansion helper (not imported by `Chatbot.py`) |
| `dialogs.txt` | Tab-separated `question<TAB>response` pairs (about 3,700 lines) used as the knowledge base |
| `requirements.txt` | Python dependencies |
| `.github/workflows/ci.yml` | CI that byte-compiles the Python files |

## License

Released under the MIT License - see [LICENSE](LICENSE).
