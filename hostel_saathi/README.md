# Hostel Saathi

An AI-powered web app that helps students find safe, fairly priced hostels near their university.

Built with Python, Streamlit and scikit-learn.

## Features
- **Find a hostel**: Recommends the top hostels based on gender, campus, budget, room type and wanted facilities (AC, WiFi, meals), using distance, safety score and review sentiment.
- **Price checker**: Predicts the fair rent for a hostel. Two models (Linear Regression and Random Forest) are compared with 5-fold cross-validation and the better one is used.
- **Review analyzer**: Sentiment analysis (TF-IDF + Logistic Regression) on English and Roman Urdu reviews, with aspect detection such as food, noise and safety.
- **Fake listing check**: Flags suspicious listings using unusual rent, duplicate photos (image hashing) and reused contact numbers.

## Tech stack
Python, Streamlit, pandas, NumPy, scikit-learn, Pillow

## How to run (Python 3.10+)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `models.py` | AI models and helper functions |
| `generate_data.py` | Creates demo data (running it again overwrites the CSV files) |
| `data/` | Hostels, reviews, training phrases, test reviews |
| `Project_Report.docx` | Full project report |

## Using your own data
Put your survey data in `data/hostels.csv` and `data/reviews.csv` using the same columns. Do not run `generate_data.py` again, or your data will be overwritten.

## Note
All data in this repository is demo data created for a university project. It is not real.
