# News Headline Category Classification (NLP)

A text classification system that predicts a news article's topic category from its headline, using classical NLP techniques.

## Business Problem

Digital news platforms publish enormous volumes of content daily. Automatically categorizing articles improves content personalization, supports recommendation systems, and reduces manual tagging work for editors. This project builds a baseline classifier that assigns a topic category (e.g., Politics, Business, Wellness) to a headline, using only the text available at publication time.

## Dataset

- **Source:** [News Category Dataset v3](https://www.kaggle.com/datasets/rmisra/news-category-dataset) (HuffPost articles), via Kaggle
- **Size:** ~209,000 articles, ~40 original categories
- Not included in this repo due to size (~85 MB) — download link above
- Scope narrowed to the **10 most frequent categories** (~60% of the dataset) to ensure sufficient examples per class

## Approach

1. **Exploratory analysis** — examined class distribution; found a strong long-tail imbalance (POLITICS alone accounts for 35k+ examples), which motivated restricting the task to the top 10 categories
2. **Text cleaning** — lowercasing, removing non-alphabetic characters and extra whitespace
3. **Train/validation/test split (70/15/15)**, stratified by category, with validation used for model selection and test reserved for a single final evaluation
4. **Feature extraction** — TF-IDF vectorization (max 10,000 features) over combined headline + short description text
5. **Model** — multinomial Logistic Regression as an interpretable, fast baseline
6. **Evaluation** — accuracy, macro/micro F1-score, and a full confusion matrix analysis

## Results

| Metric              | Validation | Test  |
|---------------------|-----------|-------|
| Accuracy            | —         | 79.2% |
| F1-score (macro)    | —         | 0.735 |
| F1-score (micro)    | —         | 0.792 |

**Confusion matrix insights:** most misclassifications occurred between thematically overlapping categories rather than random noise — e.g., WELLNESS ↔ HEALTHY LIVING (shared health/lifestyle vocabulary), BUSINESS ↔ POLITICS (economic policy topics), and ENTERTAINMENT ↔ STYLE & BEAUTY (celebrity/lifestyle content). This suggests the errors reflect genuine semantic overlap in the source categories rather than model weakness alone.

## Limitations & Next Steps

- The model only sees headlines (+ short descriptions), so it lacks the broader context full article text would provide.
- TF-IDF + Logistic Regression is a strong, fast baseline but doesn't capture word order or deeper semantics.
- **Planned extension:** transformer-based embeddings (BERT/RoBERTa) to better capture contextual meaning and likely reduce confusion between semantically related categories.

## Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` (TF-IDF, Logistic Regression) · `matplotlib` · `seaborn`

## Repository Contents

- `news_category_classification.ipynb` — full pipeline: EDA → preprocessing → TF-IDF vectorization → model training → evaluation
- `requirements.txt` — Python dependencies

## Running It Yourself

1. Download `News_Category_Dataset_v3.json` from the [Kaggle source](https://www.kaggle.com/datasets/rmisra/news-category-dataset) and place it in the repo root.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the notebook.
