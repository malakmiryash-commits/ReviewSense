# ReviewSense

### User Review Sentiment Analysis & Aspect Grouping using Gaussian Mixture Models

ReviewSense is an academic Machine Learning micro-project focused on analysing product reviews using Natural Language Processing (NLP) and unsupervised learning techniques.

The project aims to identify sentiment in user reviews, extract product-related aspects, and group similar reviews using Gaussian Mixture Models (GMM).

> **Project Status:** 🚧 Under Development

---

## 🎯 Objectives

* Analyse customer reviews using Natural Language Processing.
* Identify positive, negative, and neutral sentiments.
* Extract important product aspects such as battery, camera, display, and performance.
* Group similar reviews using Gaussian Mixture Models (GMM).
* Visualize review patterns and clustering results through an interactive dashboard.

---

## 🛠️ Tech Stack

| Technology   | Purpose                                   |
| ------------ | ----------------------------------------- |
| Python       | Core programming language                 |
| Streamlit    | Interactive web application               |
| Pandas       | Dataset handling                          |
| NumPy        | Numerical computations                    |
| Scikit-learn | TF-IDF, dimensionality reduction, and GMM |
| NLTK         | Text preprocessing                        |
| Plotly       | Interactive visualizations                |

---

## 🧠 Machine Learning Workflow

The proposed workflow consists of:

1. **Data Collection** – Load product reviews from a dataset or CSV file.
2. **Preprocessing** – Clean and normalize review text.
3. **Sentiment Analysis** – Identify the sentiment expressed in reviews.
4. **Aspect Extraction** – Identify product-related aspects mentioned in reviews.
5. **Feature Extraction** – Convert review text into numerical representations using TF-IDF.
6. **Dimensionality Reduction** – Apply TruncatedSVD if required.
7. **Clustering** – Apply Gaussian Mixture Model to group similar reviews.
8. **Visualization** – Display sentiment distribution, aspects, and clustering results.

---

## 📂 Project Structure

```text
ReviewSense/
│
├── data/
│   └── sample_reviews.csv
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── sentiment.py
│   ├── aspects.py
│   ├── clustering.py
│   └── visualization.py
│
├── PROJECT_SPECIFICATION.md
├── requirements.txt
├── README.md
└── app.py
```

*The project structure may evolve during development.*

---

## 🚀 Planned Features

* Review text input
* CSV review dataset upload
* Sentiment classification
* Aspect and opinion extraction
* Review clustering using GMM
* Cluster membership probability visualization
* Interactive Streamlit dashboard

---

## 📊 Expected Outcome

ReviewSense aims to provide an interactive platform for exploring customer opinions, identifying product-related aspects, and discovering patterns in review data through sentiment analysis and probabilistic clustering.

---

## 👥 Team Members

* Prajwal Tanaji Salunkhe
* Yash Vijay Malakmir
* Samrudhi Kachare
* Sumit Anna Kalange

---

## 📌 Academic Project

Developed as a Machine Learning Micro-Project.

**Domain:** Natural Language Processing & Text Mining
**Algorithm Focus:** Gaussian Mixture Model (GMM)
