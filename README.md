# 🤖 Intelligent Multi-Class NLP Text Sentiment Classifier

An end-to-end Natural Language Processing (NLP) pipeline built using Python, Scikit-Learn, and NLTK. This project preprocesses unstructured text statements (tweets/reviews) and classifies them into **Positive**, **Neutral**, or **Negative** sentiment categories using TF-IDF feature extraction and Multinomial Logistic Regression.

---

## 📌 Features & Pipeline Architecture

1. **Text Preprocessing & Cleaning:**
   * Lowercasing & noise removal (special characters/numbers).
   * Tokenization & Stop-words elimination via `NLTK`.
   * WordNet Lemmatization to reduce words to root forms.
2. **Feature Extraction (Vectorization):**
   * TF-IDF (Term Frequency-Inverse Document Frequency) capturing unigrams and bigrams (`ngram_range=(1,2)`).
   * Feature space optimized to top 10,000 max features.
3. **Model Architecture & Training:**
   * Multi-Class Logistic Regression (`multinomial` formulation with `lbfgs` solver).
   * Multi-core parallel processing enabled (`n_jobs=-1`).
4. **Evaluation & Artifact Export:**
   * Performance metrics calculated using Macro and Weighted F1-Scores.
   * Visual Confusion Matrix generated via Seaborn & Matplotlib.
   * Trained model (`.pkl`) and vectorizer artifacts saved via `joblib` for inference deployment.

---

## 📂 Repository Structure

```text
task1/
    ├── app.py                  # Main Python training & inference script
    ├── Twitter_Data.csv        # Dataset containing unstructured text & labels
    ├── requirements.txt        # Project dependencies
    ├── confusion_matrix.png     # Visual evaluation heatmap (Confusion Matrix)
    ├── sentiment_model.pkl     # Trained Logistic Regression model artifact
    ├── tfidf_vectorizer.pkl    # Fitted TF-IDF Vectorizer artifact
    ├── task-code.png           # Screenshot of project code implementation
    └── task-output.png         # Screenshot of terminal evaluation output
```
🚀 Quick Start & Usage
1. Clone the Repository
Bash
git clone [https://github.com/YSweeta-w/sentimentor-analyzer.git](https://github.com/YOUR_USERNAME/nlp-sentiment-classifier.git)
cd task1

2. Install Dependencies
Bash
pip install -r requirements.txt
3. Run the Application
Bash
python app.py

# 👩‍💻 Author

**Sweeta**

GitHub:  
https://github.com/Sweeta-w

LinkedIn:  
https://www.linkedin.com/in/sweeta-k-7103972a6/

