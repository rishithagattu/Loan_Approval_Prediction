# Loan Approval Prediction

This notebook compares six classifiers for predicting recorded loan approval decisions. It walks through data cleaning, visualization, scaling, encoding, five-fold validation and error analysis.

[View the executed notebook](Loan_Approval.ipynb)

Gradient Boosting achieved 98.16% mean validation accuracy and matched 839 of 854 held-out decisions (98.24%). These results measure agreement with dataset labels, not repayment risk or suitability for lending decisions.

## Run locally

In a fresh Python environment, run:

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To retrain, open the notebook in VS Code or Jupyter, select the same environment and run all cells from the project root. The notebook reads the [applications CSV](data/loan_approval_dataset.csv) and saves preprocessing and the classifier together in `loan_model.joblib`.

Data source: [Loan Approval Prediction Dataset on Kaggle](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset).
