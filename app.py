import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

st.title("🎓 College Dropout Prediction Dashboard")

# Step 1: Upload dataset
uploaded = st.file_uploader("📂 Upload student dataset (CSV)", type="csv")

if uploaded:
    data = pd.read_csv(uploaded)
    st.subheader("📊 Data Preview")
    st.write(data.head())

    # Assuming last column is target (0 = continue, 1 = dropout)
    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]

    # Step 2: Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Step 3: Train model
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Step 4: Show evaluation
    st.subheader("📈 Model Performance")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.write(pd.DataFrame(report).transpose())

    # Confusion matrix heatmap
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Continue", "Dropout"], yticklabels=["Continue", "Dropout"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    st.pyplot(fig)

    # Step 5: New predictions
    st.subheader("🔮 Predict Dropout for New Students")
    new_file = st.file_uploader("Upload new student data (CSV without target column)", type="csv")
    if new_file:
        new_data = pd.read_csv(new_file)
        st.write("Uploaded New Data Preview:", new_data.head())
        new_preds = model.predict(new_data)
        new_data["Dropout Prediction"] = ["Dropout" if p == 1 else "Continue" for p in new_preds]
        st.write(new_data)

        # Download predictions
        csv = new_data.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Predictions", csv, "predictions.csv", "text/csv")

    # Step 6: Simple insights
    st.subheader("📉 Dropout Insights")
    fig2, ax2 = plt.subplots()
    y.value_counts().plot(kind="bar", ax=ax2)
    plt.xticks([0,1], ["Continue", "Dropout"], rotation=0)
    plt.ylabel("Count")
    st.pyplot(fig2)

else:
    st.info("👆 Upload a dataset to start.")
