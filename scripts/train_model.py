import os
import torch
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from models.cnn_model import CNN1D
def train():

    df = pd.read_csv("Dataset/breathing_dataset.csv")
    labels = df.iloc[:, -1]
    features = df.iloc[:, :-1].values.astype(np.float32)

    le = LabelEncoder()
    labels = le.fit_transform(labels)

    participants = df["participant"].unique()

    for test_participant in participants:

        train_idx = df["participant"] != test_participant
        test_idx = df["participant"] == test_participant

        X_train = torch.tensor(features[train_idx])
        y_train = torch.tensor(labels[train_idx])

        X_test = torch.tensor(features[test_idx])
        y_test = torch.tensor(labels[test_idx])

        model = CNN1D()
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(5):
            optimizer.zero_grad()
            outputs = model(X_train)
            loss = criterion(outputs, y_train)
            loss.backward()
            optimizer.step()

        preds = model(X_test).argmax(dim=1)

        print("Accuracy:", accuracy_score(y_test, preds))
        print("Precision:", precision_score(y_test, preds, average="macro"))
        print("Recall:", recall_score(y_test, preds, average="macro"))
        print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

if __name__ == "__main__":
    train()