import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# --- Streamlit page setup ---
st.set_page_config(page_title="Students Performance Analysis", layout="wide")
st.title("🎓 Students Performance Analysis — Enhanced Version")

# --- Data upload or default ---
uploaded_file = st.sidebar.file_uploader("Upload CSV (or use default dataset)", type=["csv"])

@st.cache_data
def load_default():
    try:
        return pd.read_csv("/mnt/data/StudentsPerformance_Final.csv")
    except:
        return None

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.sidebar.success("✅ Custom CSV loaded")
else:
    df = load_default()
    if df is None:
        st.error("❌ No dataset found. Please upload a file.")
        st.stop()

st.sidebar.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
st.header("📄 Data Preview")
st.dataframe(df.head())

# --- Data preparation ---
# Replace NaN values for boys/girls roll numbers to identify gender
df["Gender"] = np.where(df["Girls Roll No"].notna(), "Female", "Male")

# Compute average score for each student
df["Average Score"] = df[["Maths Marks", "English Marks", "Chemistry Marks", "Physics Marks"]].mean(axis=1)

# Determine pass/fail (average >= 50)
df["Result"] = np.where(df["Average Score"] >= 50, "Pass", "Fail")

# --- New Insights Section ---
st.header("📊 Insights and Comparisons")

# 1️⃣ Compare Boys vs Girls Average Performance
st.subheader("🧍‍♂️🧍‍♀️ Average Performance: Boys vs Girls")
gender_avg = df.groupby("Gender")[["Maths Marks", "English Marks", "Chemistry Marks", "Physics Marks", "Average Score"]].mean()

st.dataframe(gender_avg.style.highlight_max(axis=0, color='lightgreen'))

fig, ax = plt.subplots()
gender_avg["Average Score"].plot(kind="bar", color=["skyblue", "lightpink"], ax=ax)
ax.set_ylabel("Average Score")
ax.set_title("Average Marks Comparison Between Boys and Girls")
st.pyplot(fig)

# 2️⃣ Find Best and Worst Subjects Overall
st.subheader("📈 Best and Worst Performing Subjects")
subject_means = df[["Maths Marks", "English Marks", "Chemistry Marks", "Physics Marks"]].mean().sort_values(ascending=False)
best_subject = subject_means.idxmax()
worst_subject = subject_means.idxmin()

st.write(f"🏆 **Best Performing Subject:** {best_subject} ({subject_means.max():.2f} average marks)")
st.write(f"📉 **Weakest Subject:** {worst_subject} ({subject_means.min():.2f} average marks)")

fig2, ax2 = plt.subplots()
subject_means.plot(kind="bar", ax=ax2, color="lightgreen")
ax2.set_ylabel("Average Marks")
ax2.set_title("Average Marks per Subject")
st.pyplot(fig2)

# 3️⃣ Overall Average and Pass/Fail Percentages
st.subheader("📊 Overall Performance Summary")
overall_avg = df["Average Score"].mean()
pass_percentage = (df["Result"].value_counts(normalize=True).get("Pass", 0)) * 100
fail_percentage = (df["Result"].value_counts(normalize=True).get("Fail", 0)) * 100

col1, col2, col3 = st.columns(3)
col1.metric("Overall Class Average", f"{overall_avg:.2f}")
col2.metric("Pass Percentage", f"{pass_percentage:.2f}%")
col3.metric("Fail Percentage", f"{fail_percentage:.2f}%")

fig3, ax3 = plt.subplots()
df["Result"].value_counts().plot.pie(autopct="%1.1f%%", colors=["lightgreen", "salmon"], ax=ax3)
ax3.set_ylabel("")
ax3.set_title("Pass vs Fail Distribution")
st.pyplot(fig3)

# --- Keep existing model section if needed ---
st.header("🎯 Predict Student Performance (Pass / Fail)")
st.write("This model predicts whether a student will pass based on their marks using Random Forest.")

# Prepare data
X = df[["Maths Marks", "English Marks", "Chemistry Marks", "Physics Marks"]]
y = (df["Average Score"] >= 50).astype(int)

# Split and train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Evaluate model
preds = clf.predict(X_test)
acc = accuracy_score(y_test, preds)

st.write(f"✅ Model Accuracy: **{acc:.2f}**")
st.write("Confusion Matrix:")
st.write(confusion_matrix(y_test, preds))

# Prediction form
st.subheader("🧮 Try Predicting a Student’s Result")
with st.form("prediction_form"):
    maths = st.number_input("Maths Marks", 0, 100, 60)
    english = st.number_input("English Marks", 0, 100, 60)
    chemistry = st.number_input("Chemistry Marks", 0, 100, 60)
    physics = st.number_input("Physics Marks", 0, 100, 60)
    submitted = st.form_submit_button("Predict")
if submitted:
    sample = pd.DataFrame([[maths, english, chemistry, physics]], columns=X.columns)
    prob = clf.predict_proba(sample)[0][1]
    label = "Pass" if clf.predict(sample)[0] == 1 else "Fail"
    st.success(f"Predicted Result: **{label}** (Pass Probability: {prob*100:.2f}%)")

