# DL- Developing a Deep Learning Model for NER using LSTM

## AIM
To develop an LSTM-based model for recognizing the named entities in the text.

## Problem Statement and Dataset
Named Entity Recognition (NER) is a fundamental task in Natural Language Processing (NLP) that involves identifying and classifying entities such as person names, organizations, locations, dates, and other predefined categories from unstructured text data. Traditional rule-based and statistical approaches often struggle with handling contextual dependencies and sequential information in sentences.

The objective of this project is to develop a Deep Learning-based Named Entity Recognition model using Long Short-Term Memory (LSTM) networks. The model should be capable of learning contextual relationships within sequences of words and accurately predicting entity labels for each token in a sentence.

The system will take annotated text data as input, preprocess it into suitable numerical representations (such as word embeddings), and train an LSTM model to perform sequence labeling. The performance of the model will be evaluated based on metrics such as accuracy, precision, recall, and F1-score.

The developed model aims to improve entity recognition performance by leveraging the sequential learning capability of LSTMs and handling long-range dependencies in text.



## DESIGN STEPS
### STEP 1: 

Load data, create word/tag mappings, and group sentences.

### STEP 2: 

Convert sentences to index sequences, pad to fixed length, and split into training/testing sets.

### STEP 3: 

Define dataset and DataLoader for batching.

### STEP 4: 

Build a bidirectional LSTM model for sequence tagging.

### STEP 5: 

Train the model over multiple epochs, tracking loss.

### Name: PARTHIPAN M
### Register Number: 212225040294
## PROGRAM
```PYTHON
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from torch.nn.utils.rnn import pad_sequence
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load and prepare data
from google.colab import files
uploaded = files.upload()

file_name = next(iter(uploaded))
data = pd.read_csv(file_name, encoding="latin1").ffill()
data = data.dropna(subset=["Sentence #", "Word", "Tag"])

words = list(data["Word"].unique())
tags = list(data["Tag"].unique())

if "ENDPAD" not in words:
    words.append("ENDPAD")

word2idx = {w: i + 1 for i, w in enumerate(words)}
tag2idx = {t: i for i, t in enumerate(tags)}
idx2tag = {i: t for t, i in tag2idx.items()}
idx2word = {i: w for w, i in word2idx.items()}

# Padding tag
PAD_TAG = len(tags)

data.head(50)

print("Unique words in corpus:", data["Word"].nunique())
print("Unique tags in corpus:", data["Tag"].nunique())
print("Unique tags are:", tags)

# Group words by sentences
class SentenceGetter:
    def __init__(self, data):
        self.sentences = [
            list(zip(group["Word"], group["Tag"]))
            for _, group in data.groupby("Sentence #", sort=False)
        ]

getter = SentenceGetter(data)
sentences = getter.sentences

# Encode sentences
X = [[word2idx[w] for w, t in s] for s in sentences]
y = [[tag2idx[t] for w, t in s] for s in sentences]

# Plot sentence lengths
plt.hist([len(s) for s in sentences], bins=50)
plt.xlabel("Sentence Length")
plt.ylabel("Frequency")
plt.show()

# Pad sequences
max_len = 50

X_pad = pad_sequence(
    [torch.tensor(seq) for seq in X],
    batch_first=True,
    padding_value=word2idx["ENDPAD"]
)

y_pad = pad_sequence(
    [torch.tensor(seq) for seq in y],
    batch_first=True,
    padding_value=PAD_TAG
)

X_pad = X_pad[:, :max_len]
y_pad = y_pad[:, :max_len]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_pad, y_pad, test_size=0.2, random_state=1
)

# Dataset class
class NERDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return {
            "input_ids": self.X[idx],
            "labels": self.y[idx]
        }

train_loader = DataLoader(
    NERDataset(X_train, y_train),
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    NERDataset(X_test, y_test),
    batch_size=32
)

# Model definition
class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, tagset_size,
                 embedding_dim=100, hidden_dim=256):
        super(BiLSTMTagger, self).__init__()

        self.word_embeddings = nn.Embedding(
            vocab_size, embedding_dim,
            padding_idx=word2idx["ENDPAD"]
        )

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            bidirectional=True,
            batch_first=True
        )

        self.hidden2tag = nn.Linear(
            hidden_dim * 2, tagset_size
        )

    def forward(self, input_ids):
        embeddings = self.word_embeddings(input_ids)
        lstm_out, _ = self.lstm(embeddings)
        tag_space = self.hidden2tag(lstm_out)
        return tag_space

model = BiLSTMTagger(
    len(words) + 1, len(tags)
).to(device)

loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_TAG)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training and evaluation functions
def train_model(model, train_loader, test_loader,
                loss_fn, optimizer, epochs=3):

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            outputs = model(input_ids)

            loss = loss_fn(
                outputs.reshape(-1, len(tag2idx)),
                labels.reshape(-1)
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_losses.append(total_loss)

        model.eval()
        val_loss = 0

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids)

                loss = loss_fn(
                    outputs.reshape(-1, len(tag2idx)),
                    labels.reshape(-1)
                )

                val_loss += loss.item()

        val_losses.append(val_loss)

        print(
            f"Epoch {epoch+1}: "
            f"Train Loss = {total_loss:.4f}, "
            f"Val Loss = {val_loss:.4f}"
        )

    return train_losses, val_losses

# Model evaluation
def evaluate_model(model, test_loader):
    model.eval()
    true_tags, pred_tags = [], []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids)
            preds = torch.argmax(outputs, dim=-1)

            mask = labels != PAD_TAG

            true_tags.extend(labels[mask].cpu().tolist())
            pred_tags.extend(preds[mask].cpu().tolist())

    print("\nClassification Report:")
    print(classification_report(
        true_tags,
        pred_tags,
        labels=list(range(len(tags))),
        target_names=tags,
        zero_division=0
    ))

# Run training and evaluation
train_losses, val_losses = train_model(
    model, train_loader, test_loader,
    loss_fn, optimizer, epochs=3
)

evaluate_model(model, test_loader)

# Plot loss
print("Name: PARTHIPAN M")
print("Register Number: 212225040294")

history_df = pd.DataFrame({
    "loss": train_losses,
    "val_loss": val_losses
})

history_df.plot(title="Loss Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()

# Inference and prediction
i = min(125, len(X_test) - 1)

model.eval()

sample = X_test[i].unsqueeze(0).to(device)

with torch.no_grad():
    output = model(sample)

preds = torch.argmax(output, dim=-1).squeeze(0).cpu().numpy()
true = y_test[i].numpy()

print("\nName: PARTHIPAN M")
print("Register Number: 212225040294")

print("{:<15} {:<10} {}".format(
    "Word", "True", "Pred"
))
print("-" * 40)

for w_id, true_tag, pred_tag in zip(
    X_test[i], y_test[i], preds
):
    if w_id.item() != word2idx["ENDPAD"]:
        word = idx2word[w_id.item()]
        true_label = idx2tag[true_tag.item()]
        pred_label = idx2tag[int(pred_tag)]

        print(
            f"{word:<15} {true_label:<10} {pred_label}"
        )
```




### OUTPUT

<img width="695" height="513" alt="Screenshot 2026-11-30 103405" src="https://github.com/user-attachments/assets/7cfeb00b-e93b-4f3f-95c6-93451a939901" />


## Loss Vs Epoch Plot

<img width="738" height="582" alt="Screenshot 2026-11-30 103341" src="https://github.com/user-attachments/assets/b8945296-9ebd-4251-9457-937c1c113e45" />



### Sample Text Prediction

<img width="322" height="507" alt="Screenshot 2026-11-30 103327" src="https://github.com/user-attachments/assets/1f35c642-ab43-4bb2-a9eb-5dcf63971644" />


## RESULT

Thus, an LSTM-based model for recognizing the named entities in the text has been developed successfully.
