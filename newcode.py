# house_price_app.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv(r"C:\Users\omkar joshi\DATA SCIENCE\House Price Prediction\Housing.csv")

# Select features and target
X = data[["bedrooms", "bathrooms", "area"]]  # Adjust if your dataset has different column names
y = data["price"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# Streamlit Frontend
st.title("🏠 House Price Prediction App")

st.write("Enter the details of the house:")

bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=20, step=1)
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=20, step=1)
living_area = st.number_input("Living Area (sqft)", min_value=100, max_value=20000, step=50)

if st.button("Predict Price"):
    predicted_price = model.predict([[bedrooms, bathrooms, living_area]])
    st.success(f"Predicted House Price: ${predicted_price[0]:,.2f}")

# Show model accuracy
st.write(f"📊 Model Accuracy: {model.score(X_test, y_test):.2f}")


#  Visualization 

st.subheader("📊 Visualizations")

# 1. Actual vs Predicted Scatter Plot
y_pred = model.predict(X_test)
fig1, ax1 = plt.subplots()
ax1.scatter(y_test, y_pred, alpha=0.6, color="blue")
ax1.set_xlabel("Actual Prices")
ax1.set_ylabel("Predicted Prices")
ax1.set_title("Actual vs Predicted Prices")
st.pyplot(fig1)

# 2. Price Distribution
fig2, ax2 = plt.subplots()
sns.histplot(y, bins=30, kde=True, color="green", ax=ax2)
ax2.set_title("House Price Distribution")
st.pyplot(fig2)

# 3. Feature Importance (Coefficients)
coeff_df = pd.DataFrame(model.coef_, X.columns, columns=["Coefficient"])
st.write("### 🔑 Feature Importance")
st.bar_chart(coeff_df)