# ==============================
# Phishing Email Detection Model
# ==============================

# Import libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ------------------------------
# Step 1: Create Dataset
# ------------------------------

data = {
    'email': [
        'Congratulations! You won a free iPhone. Click here now!',
        'Your bank account has been suspended. Verify immediately.',
        'Meeting scheduled for tomorrow at 10 AM.',
        'Please find attached the project report.',
        'Urgent! Update your password using this link.',
        'Lunch at 1 PM today?',
        'You have received a lottery prize.',
        'Team meeting has been postponed.',
        'Claim your reward by clicking this suspicious URL.',
        'Can we reschedule the appointment?'
    ],

    'label': [
        'Phishing',
        'Phishing',
        'Safe',
        'Safe',
        'Phishing',
        'Safe',
        'Phishing',
        'Safe',
        'Phishing',
        'Safe'
    ]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# ------------------------------
# Step 2: Split Dataset
# ------------------------------

X = df['email']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

# ------------------------------
# Step 3: Build ML Pipeline
# ------------------------------

model = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('classifier', MultinomialNB())
])

# Train model
model.fit(X_train, y_train)

# ------------------------------
# Step 4: Predictions
# ------------------------------

y_pred = model.predict(X_test)

# ------------------------------
# Step 5: Evaluation
# ------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\n========== RESULTS ==========")
print("Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ------------------------------
# Step 6: Test Custom Email
# ------------------------------

test_email = [
    "Dear user, your account is compromised. Click this link to secure it."
]

prediction = model.predict(test_email)

print("\nCustom Email Prediction:")
print("Email:", test_email[0])
print("Prediction:", prediction[0])