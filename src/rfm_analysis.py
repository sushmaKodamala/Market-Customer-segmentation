# src/rfm_analysis.py

import pandas as pd

def create_rfm(df):

    df["Recency"] = 100 - df["Spending Score (1-100)"]

    df["Frequency"] = df["Age"]

    df["Monetary"] = df["Annual Income (k$)"]

    rfm = df[["CustomerID",
              "Recency",
              "Frequency",
              "Monetary"]]

    return rfm