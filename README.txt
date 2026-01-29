# AI Resume Screening System

This project is an AI-based Resume Screening application that predicts whether a candidate will be hired or rejected based on resume information.

It uses Transformer embeddings (Sentence Transformers) along with numeric features like experience, projects count, and AI score. The model is trained using XGBoost and deployed through a Streamlit web interface.

## Features

- Hire/Reject prediction
- Resume text understanding using Transformers
- PDF resume upload support
- Streamlit web app deployment

## Tech Stack

- Python
- Pandas, Scikit-learn
- Sentence Transformers
- XGBoost
- Streamlit

## Run the Project

Install dependencies:

```bash
pip install -r requirements.txt
Train the model:

python train_model.py
Start the app:

streamlit run app.py
Author
Developed by Owais Ahmed