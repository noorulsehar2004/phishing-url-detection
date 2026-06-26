# Phishing URL Detection System
A solo project I built during my summer vacation that detects whether 
a URL is phishing or legitimate using a transformer model and machine learning

## What does it do?
Paste any URL and get an instant risk score with an explanation of 
why it was flagged.

## Models Used
DistilBERT reads the URL as text and learns suspicious patterns
Random Forest trained on 22 handcrafted URL features
## Dataset
UCI PhiUSIIL Dataset 235000 plus real phishing URLs

## Results
99.8% accuracy only 10 wrong out of 4,000 test URLs

## Dashboard Features
Real-time URL scanner
SHAP explainability
Batch CSV checker
Analytics page

## Technologies Used
Python, DistilBERT, HuggingFace, Scikit-learn, SHAP, Streamlit

## How to Run
pip install -r requirements.txt
streamlit run app.py


## Note
Run the notebook first to train and save the models before launching 
the dashboard.
