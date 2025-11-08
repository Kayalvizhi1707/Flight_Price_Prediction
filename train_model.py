import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Load the dataset from root folder
df = pd.read_csv("international_flight_dataset.csv")

# Convert Date_of_Journey to datetime
df['Date_of_Journey'] = pd.to_datetime(df['Date_of_Journey'], dayfirst=True)

# Extract day and month
df['Journey_day'] = df['Date_of_Journey'].dt.day
df['Journey_month'] = df['Date_of_Journey'].dt.month

# Encode Source and Destination
le_source = LabelEncoder()
le_destination = LabelEncoder()

df['Source'] = le_source.fit_transform(df['Source'])
df['Destination'] = le_destination.fit_transform(df['Destination'])

# Features & Target
X = df[['Source', 'Destination', 'Journey_day', 'Journey_month']]
y = df['Price']

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Save model and encoders
with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/source_encoder.pkl", "wb") as f:
    pickle.dump(le_source, f)

with open("model/destination_encoder.pkl", "wb") as f:
    pickle.dump(le_destination, f)

print("✅ Model trained successfully using the dataset from root folder!")
