import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from io import StringIO
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="Students Performance Analysis", layout="wide")

st.title("🎓 Students Performance Analysis — Interactive Demo")

# --- Data load (upload or default) ---
uploaded_file = st.sidebar.file_uploader("Upload CSV (or use default dataset)", type=["csv"])
@st.cache_data
def load_default():
    try:
        return pd.read_csv("/mnt/data/StudentsPerformance.csv")
    except Exception as e:
        return None

@st.cache_data
def load_csv(file):
    return pd.read_csv(file)

if uploaded_file is not None:
    try:
        df = load_csv(uploaded_file)
        st.sidebar.success("Custom CSV loaded")
    except Exception as e:
        st.sidebar.error("Couldn't read uploaded file: " + str(e))
        df = load_default()
else:
    df = load_default()
    if df is None:
        st.error("Default dataset not found. Please upload a CSV.")
        st.stop()

st.sidebar.markdown("**Data preview & filters**")

# Basic cleaning: ensure score columns exist and are numeric
score_cols = [c for c in df.columns if 'math' in c.lower() or 'reading' in c.lower() or 'writing' in c.lower()]
# Try common names
if not score_cols:
    for name in ['math score','reading score','writing score','math','reading','writing']:
        if name in df.columns:
            score_cols.append(name)
score_cols = list(dict.fromkeys(score_cols))  # unique preserve order

# Convert to numeric where possible
for c in score_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce')

# Add average score
if 'avg_score' not in df.columns:
    if score_cols:
        df['avg_score'] = df[score_cols].mean(axis=1)
    else:
        df['avg_score'] = np.nan

st.sidebar.write(f"Rows: {df.shape[0]}  •  Columns: {df.shape[1]}")

# Filters
gender_col = None
for cand in ['gender','sex']:
    if cand in df.columns:
        gender_col = cand
        break

if gender_col:
    genders = ['All'] + sorted(df[gender_col].dropna().unique().tolist())
    gender_filter = st.sidebar.selectbox("Gender", genders)
else:
    gender_filter = 'All'

# Subject filter (choose which score to display)
subject_choice = st.sidebar.selectbox("Subject to visualize", ['Average'] + score_cols)

min_score, max_score = int(np.nanmin(df['avg_score'].dropna())) if not df['avg_score'].dropna().empty else 0, int(np.nanmax(df['avg_score'].dropna())) if not df['avg_score'].dropna().empty else 100
score_range = st.sidebar.slider("Average score range", min_value=0, max_value=100, value=(min_score, max_score))

# Apply filters
df_filtered = df.copy()
if gender_filter != 'All' and gender_col:
    df_filtered = df_filtered[df_filtered[gender_col] == gender_filter]

df_filtered = df_filtered[(df_filtered['avg_score'] >= score_range[0]) & (df_filtered['avg_score'] <= score_range[1])]

st.header("📥 Data Preview")
st.dataframe(df_filtered.head(100))

# --- Summary statistics ---
st.header("📊 Summary Statistics")
with st.expander("Show summary"):
    st.write("Numeric summary of selected data:")
    st.write(df_filtered.describe(include='all'))

# Summary metrics
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Mean Average Score", f"{df_filtered['avg_score'].mean():.2f}" if not df_filtered['avg_score'].dropna().empty else "N/A")
with col2:
    st.metric("Min Average Score", f"{df_filtered['avg_score'].min():.2f}" if not df_filtered['avg_score'].dropna().empty else "N/A")
with col3:
    st.metric("Max Average Score", f"{df_filtered['avg_score'].max():.2f}" if not df_filtered['avg_score'].dropna().empty else "N/A")

# --- Visualizations ---
st.header("📈 Visualizations")

# 1) Bar chart: average score by gender (if available)
if gender_col:
    st.subheader("Average score by gender")
    try:
        grouped = df_filtered.groupby(gender_col)['avg_score'].mean().reset_index()
        st.bar_chart(grouped.set_index(gender_col))
    except Exception as e:
        st.write("Could not create bar chart: " + str(e))

# 2) Pie chart: pass/fail distribution (pass defined as avg >= 50)
st.subheader("Pass / Fail distribution (avg >= 50)")
df_filtered['pass'] = df_filtered['avg_score'] >= 50
pass_counts = df_filtered['pass'].value_counts().reindex([True, False]).fillna(0)
fig1, ax1 = plt.subplots()
ax1.pie(pass_counts, labels=['Pass','Fail'], autopct='%1.1f%%', startangle=90)
ax1.axis('equal')
st.pyplot(fig1)

# 3) Correlation heatmap for numeric columns
st.subheader("Correlation Heatmap (numeric columns)")
num_df = df_filtered.select_dtypes(include=[np.number]).dropna(axis=1, how='all')
if not num_df.empty and num_df.shape[1] > 1:
    corr = num_df.corr()
    fig2, ax2 = plt.subplots(figsize=(6,5))
    cax = ax2.imshow(corr, interpolation='nearest', aspect='auto')
    ax2.set_xticks(range(len(corr.columns)))
    ax2.set_yticks(range(len(corr.columns)))
    ax2.set_xticklabels(corr.columns, rotation=45, ha='right')
    ax2.set_yticklabels(corr.columns)
    fig2.colorbar(cax)
    st.pyplot(fig2)
else:
    st.write("Not enough numeric columns to compute correlation.")

# Additional charts: histogram for selected subject
st.subheader("Score distribution for selected subject")
if subject_choice == 'Average':
    arr = df_filtered['avg_score'].dropna()
else:
    arr = df_filtered[subject_choice].dropna()

fig3, ax3 = plt.subplots()
ax3.hist(arr, bins=20)
ax3.set_xlabel("Score")
ax3.set_ylabel("Count")
st.pyplot(fig3)

# --- Simple prediction model ---
st.header("🎯 Predict Student Performance (Pass / Fail)")
st.write("We'll train a simple RandomForest model to predict whether a student will pass (average >= 50) using available numeric features. This is for demo purposes only.")

# Prepare data for modeling
model_df = df.dropna(subset=['avg_score']).copy()
model_df['target_pass'] = model_df['avg_score'] >= 50

# Select numeric predictors
numeric_predictors = model_df.select_dtypes(include=[np.number]).columns.tolist()
if 'avg_score' in numeric_predictors:
    numeric_predictors.remove('avg_score')  # avoid using target-derived value
if 'target_pass' in numeric_predictors:
    numeric_predictors.remove('target_pass')

if numeric_predictors:
    X = model_df[numeric_predictors].fillna(model_df[numeric_predictors].median())
    y = model_df['target_pass'].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    st.write(f"Model trained using features: {numeric_predictors}")
    st.write(f"Accuracy on holdout test set: **{acc:.2f}**")

    # Show confusion matrix
    cm = confusion_matrix(y_test, preds)
    st.write("Confusion matrix:")
    st.write(cm)

    # Input form for prediction
    st.subheader("Make a prediction")
    with st.form("pred_form"):
        input_vals = {}
        for feat in numeric_predictors:
            minv = float(X[feat].min())
            maxv = float(X[feat].max())
            meanv = float(X[feat].mean())
            input_vals[feat] = st.number_input(feat, value=meanv, min_value=minv, max_value=maxv)
        submitted = st.form_submit_button("Predict pass probability")
    if submitted:
        sample = pd.DataFrame([input_vals])
        prob = clf.predict_proba(sample)[0][1]
        pred_label = clf.predict(sample)[0]
        st.write(f"Predicted pass probability: **{prob:.2%}**")
        st.write("Predicted label:", "Pass" if pred_label==1 else "Fail")
else:
    st.write("Not enough numeric predictor columns available to train a model.")

st.sidebar.markdown("""---
Made with ❤️ — Streamlit demo generated from your notebook.
Tips: you can upload a new CSV in the sidebar to analyze different data.""")
