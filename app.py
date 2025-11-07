import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Insurance Policy Intelligence Dashboard", layout="wide")

# -----------------------------
# Utilities
# -----------------------------
@st.cache_data
def load_data(default_path="Insurance.csv"):
    # Try to load a local CSV packaged with the repo
    try:
        df = pd.read_csv(default_path)
    except Exception:
        st.warning("Default 'Insurance.csv' not found. Please upload a dataset in the 'Predict' tab or place Insurance.csv in the repo root.")
        df = pd.DataFrame()
    if not df.empty:
        df.columns = df.columns.str.strip()
    return df

def split_feature_types(df):
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]
    return num_cols, cat_cols

def impute_df(df):
    df = df.copy()
    num_cols, cat_cols = split_feature_types(df)
    for c in num_cols:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].mean())
    for c in cat_cols:
        if df[c].isna().any():
            mode = df[c].mode(dropna=True)
            df[c] = df[c].fillna(mode.iloc[0] if len(mode)>0 else "Missing")
    return df

def fit_label_encoders(df, exclude_cols=None):
    encoders = {}
    df_enc = df.copy()
    obj_cols = df_enc.select_dtypes(include=["object","category"]).columns.tolist()
    if exclude_cols:
        obj_cols = [c for c in obj_cols if c not in exclude_cols]
    for c in obj_cols:
        le = LabelEncoder()
        df_enc[c] = le.fit_transform(df_enc[c].astype(str))
        encoders[c] = le
    return df_enc, encoders

def apply_label_encoders(df, encoders):
    df = df.copy()
    for c, le in encoders.items():
        vals = df[c].astype(str).fillna("Missing")
        # handle unseen labels by mapping to nearest known class (as string) with fallback to first class
        known = set(le.classes_)
        # expand classes if unseen appear (sklearn >=1.4 supports set_params, but we do generic workaround)
        unseen = sorted(set(vals.unique()) - known)
        if unseen:
            le.classes_ = np.concatenate([le.classes_, np.array(unseen)])
        df[c] = le.transform(vals)
    return df

def light_clean(df):
    df = df.copy()
    df.columns = df.columns.str.strip()
    return df

def get_target_name(df):
    cols = [c.strip() for c in df.columns]
    if "POLICY_STATUS" in cols:
        return "POLICY_STATUS"
    # Fallback: try case-insensitive
    for c in df.columns:
        if c.strip().lower() == "policy_status":
            return c
    st.error("Target column 'POLICY_STATUS' was not found. Please ensure the dataset has this column.")
    return None

def accuracy_table(models, X_train, y_train, X_test, y_test):
    rows = []
    for name, clf in models.items():
        y_tr = clf.predict(X_train)
        y_te = clf.predict(X_test)
        rows.append({
            "Model": name,
            "Train Accuracy": accuracy_score(y_train, y_tr),
            "Test Accuracy": accuracy_score(y_test, y_te)
        })
    return pd.DataFrame(rows).sort_values("Test Accuracy", ascending=False)

def plot_confusion(cm, class_names, title):
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=class_names, y=class_names, text=cm, texttemplate="%{text}",
        showscale=True
    ))
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="Actual")
    return fig

def feat_importance_figure(importances, feature_names, title, top_n=15):
    order = np.argsort(importances)[::-1][:top_n]
    fig = go.Figure(go.Bar(x=importances[order][::-1], y=np.array(feature_names)[order][::-1], orientation='h'))
    fig.update_layout(title=title, xaxis_title="Importance", yaxis_title="Feature")
    return fig

# -----------------------------
# Load dataset
# -----------------------------
df = load_data()
if not df.empty:
    df = light_clean(df)
    df = impute_df(df)

st.title("🏦 Insurance Policy Intelligence Dashboard")

# Sidebar filters (apply to all charts)
if not df.empty:
    with st.sidebar:
        st.header("Filters")
        # Occupation filter (multiselect)
        occ_options = sorted(df["PI_OCCUPATION"].dropna().astype(str).unique()) if "PI_OCCUPATION" in df.columns else []
        selected_occ = st.multiselect("Job Roles (PI_OCCUPATION)", occ_options, default=occ_options[:3] if occ_options else [])
        # Satisfaction-related slider over a numeric column of choice (default to PI_ANNUAL_INCOME if present)
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        default_metric = "PI_ANNUAL_INCOME" if "PI_ANNUAL_INCOME" in num_cols else (num_cols[0] if num_cols else None)
        chosen_metric = st.selectbox("Choose 'satisfaction-related' metric (numeric)", num_cols, index=num_cols.index(default_metric) if default_metric in num_cols else 0 if num_cols else 0) if num_cols else None
        if chosen_metric:
            vmin, vmax = float(df[chosen_metric].min()), float(df[chosen_metric].max())
            slider_val = st.slider(f"Filter by {chosen_metric}", min_value=vmin, max_value=vmax, value=(vmin, vmax))
        else:
            slider_val = None

    # Apply filters
    dff = df.copy()
    if selected_occ and "PI_OCCUPATION" in dff.columns:
        dff = dff[dff["PI_OCCUPATION"].astype(str).isin(selected_occ)]
    if chosen_metric and slider_val:
        dff = dff[(dff[chosen_metric] >= slider_val[0]) & (dff[chosen_metric] <= slider_val[1])]

# -----------------------------
# Tabs
# -----------------------------
tabs = st.tabs(["📊 Insights", "🧠 Models", "📤 Predict"])

# -----------------------------
# Tab 1: Insights (5 different charts)
# -----------------------------
with tabs[0]:
    st.subheader("Actionable Insights for HR & Policy Design")

    if df.empty or dff.empty:
        st.info("Please ensure the dataset is available and filters are not too restrictive.")
    else:
        col1, col2 = st.columns(2)

        # 1) Conversion (policy status) by Occupation (normalized stacked bar)
        if "PI_OCCUPATION" in dff.columns and "POLICY_STATUS" in dff.columns:
            conv = (dff.groupby(["PI_OCCUPATION","POLICY_STATUS"]).size()
                        .reset_index(name="count"))
            denom = conv.groupby("PI_OCCUPATION")["count"].transform("sum")
            conv["rate"] = conv["count"] / denom
            fig1 = px.bar(conv, x="PI_OCCUPATION", y="rate", color="POLICY_STATUS", barmode="stack",
                          title="Policy Status Rate by Occupation (Normalized)")
            fig1.update_layout(xaxis_title="Occupation", yaxis_title="Rate")
            col1.plotly_chart(fig1, use_container_width=True)

        # 2) Box plot of Sum Assured by Policy Status split by Gender
        if all(c in dff.columns for c in ["SUM_ASSURED","POLICY_STATUS","PI_GENDER"]):
            fig2 = px.box(dff, x="POLICY_STATUS", y="SUM_ASSURED", color="PI_GENDER",
                          title="Sum Assured Distribution by Policy Status & Gender", points="suspectedoutliers")
            col2.plotly_chart(fig2, use_container_width=True)

        # 3) Heatmap: Reason for Claim vs Policy Status (frequency)
        if all(c in dff.columns for c in ["REASON_FOR_CLAIM","POLICY_STATUS"]):
            pivot = pd.pivot_table(dff, values="POLICY_NO" if "POLICY_NO" in dff.columns else None,
                                   index="REASON_FOR_CLAIM", columns="POLICY_STATUS",
                                   aggfunc="count", fill_value=0)
            fig3 = go.Figure(data=go.Heatmap(
                z=pivot.values, x=pivot.columns.astype(str), y=pivot.index.astype(str),
                text=pivot.values, texttemplate="%{text}"
            ))
            fig3.update_layout(title="Claim Reason vs Policy Status (Counts)",
                               xaxis_title="Policy Status", yaxis_title="Reason for Claim")
            st.plotly_chart(fig3, use_container_width=True)

        # 4) Sankey: Occupation -> Payment Mode -> Policy Status
        if all(c in dff.columns for c in ["PI_OCCUPATION","PAYMENT_MODE","POLICY_STATUS"]):
            a = dff[["PI_OCCUPATION","PAYMENT_MODE","POLICY_STATUS"]].astype(str)
            # Build nodes
            src_labels = list(pd.unique(a["PI_OCCUPATION"]))
            mid_labels = list(pd.unique(a["PAYMENT_MODE"]))
            dst_labels = list(pd.unique(a["POLICY_STATUS"]))
            labels = src_labels + mid_labels + dst_labels
            label_to_idx = {l:i for i,l in enumerate(labels)}

            # Links: Occupation->Payment Mode
            g1 = a.groupby(["PI_OCCUPATION","PAYMENT_MODE"]).size().reset_index(name="count")
            # Links: Payment Mode->Policy Status
            g2 = a.groupby(["PAYMENT_MODE","POLICY_STATUS"]).size().reset_index(name="count")

            links_s = list(g1["PI_OCCUPATION"].map(label_to_idx)) + list(g2["PAYMENT_MODE"].map(lambda x: label_to_idx[x]))
            links_t = list(g1["PAYMENT_MODE"].map(lambda x: label_to_idx[x])) + list(g2["POLICY_STATUS"].map(lambda x: label_to_idx[x]))
            links_v = list(g1["count"]) + list(g2["count"])

            sankey = go.Figure(data=[go.Sankey(
                node=dict(pad=10, thickness=15, line=dict(width=0.5), label=labels),
                link=dict(source=links_s, target=links_t, value=links_v)
            )])
            sankey.update_layout(title_text="Flow: Occupation → Payment Mode → Policy Status")
            st.plotly_chart(sankey, use_container_width=True)

        # 5) Feature importance from Random Forest trained on filtered data
        if "POLICY_STATUS" in dff.columns:
            # Prepare encoded data (exclude potential identifiers for fairness)
            to_model = dff.copy()
            target = get_target_name(to_model)
            if target:
                # Drop obvious identifiers if present
                for idc in ["POLICY_NO", "PI_NAME"]:
                    if idc in to_model.columns:
                        to_model = to_model.drop(columns=[idc])
                to_model = impute_df(to_model)
                y = to_model[target].astype(str)
                X = to_model.drop(columns=[target])

                # Fit encoders
                X_enc, encs = fit_label_encoders(X)
                y_le = LabelEncoder()
                y_enc = y_le.fit_transform(y)

                rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
                if len(np.unique(y_enc)) >= 2 and X_enc.shape[1] > 0:
                    rf.fit(X_enc, y_enc)
                    fig5 = feat_importance_figure(rf.feature_importances_, X_enc.columns, "Random Forest Feature Importances (Filtered Data)")
                    st.plotly_chart(fig5, use_container_width=True)

        st.caption("All charts respect the sidebar filters (job role multiselect and numeric slider).")

# -----------------------------
# Tab 2: Models (3 algorithms + metrics)
# -----------------------------
with tabs[1]:
    st.subheader("Train & Evaluate Models")
    if df.empty:
        st.info("Dataset not found. Please ensure Insurance.csv is in the repo root.")
    else:
        target = get_target_name(df)
        if target:
            # Prepare data
            data_for_model = df.copy()
            # Drop identifiers that can leak patterns
            for idc in ["POLICY_NO", "PI_NAME"]:
                if idc in data_for_model.columns:
                    data_for_model = data_for_model.drop(columns=[idc])
            data_for_model = impute_df(data_for_model)

            y = data_for_model[target].astype(str)
            X = data_for_model.drop(columns=[target])

            X_enc, encoders_X = fit_label_encoders(X)
            le_y = LabelEncoder()
            y_enc = le_y.fit_transform(y)

            c1, c2 = st.columns([1,2])
            with c1:
                if st.button("Run 3 Models"):
                    st.session_state["run_models"] = True
            run = st.session_state.get("run_models", False)

            if run:
                X_train, X_test, y_train, y_test = train_test_split(X_enc, y_enc, test_size=0.2, stratify=y_enc, random_state=42)

                models = {
                    "Decision Tree": DecisionTreeClassifier(random_state=42),
                    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
                    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
                }

                fitted = {}
                for name, clf in models.items():
                    clf.fit(X_train, y_train)
                    fitted[name] = clf

                st.write("### Accuracy")
                st.dataframe(accuracy_table(fitted, X_train, y_train, X_test, y_test))

                # Confusion matrices
                class_names = list(le_y.classes_)
                st.write("### Confusion Matrices")
                for name, clf in fitted.items():
                    cm = confusion_matrix(y_test, clf.predict(X_test))
                    fig = plot_confusion(cm, class_names, f"{name} — Confusion Matrix")
                    st.plotly_chart(fig, use_container_width=True)

                # Feature Importances
                st.write("### Feature Importances")
                for name, clf in fitted.items():
                    if hasattr(clf, "feature_importances_"):
                        fig = feat_importance_figure(clf.feature_importances_, X_enc.columns, f"{name} — Feature Importances")
                        st.plotly_chart(fig, use_container_width=True)

                # Classification reports
                st.write("### Classification Reports")
                for name, clf in fitted.items():
                    y_pred = clf.predict(X_test)
                    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=False, zero_division=0)
                    st.code(report)

# -----------------------------
# Tab 3: Predict on New Data
# -----------------------------
with tabs[2]:
    st.subheader("Upload & Predict")
    st.write("Upload a new dataset with the same schema. The model will impute missing values, encode categories, predict **POLICY_STATUS**, and let you download the results.")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        new_df = pd.read_csv(uploaded)
        new_df.columns = new_df.columns.str.strip()
        base_df = df.copy()
        base_df.columns = base_df.columns.str.strip()

        target = get_target_name(base_df)
        if not target:
            st.stop()

        # Train a base Random Forest on the repository dataset for inference
        work = base_df.copy()
        for idc in ["POLICY_NO", "PI_NAME"]:
            if idc in work.columns:
                work = work.drop(columns=[idc])
        work = impute_df(work)
        y = work[target].astype(str)
        X = work.drop(columns=[target])

        X_enc, enc_X = fit_label_encoders(X)
        le_y = LabelEncoder()
        y_enc = le_y.fit_transform(y)
        X_train, X_test, y_train, y_test = train_test_split(X_enc, y_enc, test_size=0.2, stratify=y_enc, random_state=42)
        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        rf.fit(X_train, y_train)

        # Prepare new data
        new = new_df.copy()
        for idc in ["POLICY_NO", "PI_NAME"]:
            if idc in new.columns:
                new = new.drop(columns=[idc])
        new = impute_df(new)

        # Ensure columns alignment
        missing_cols = [c for c in X.columns if c not in new.columns]
        for c in missing_cols:
            new[c] = np.nan
        new = new[X.columns]  # same order

        new_enc = apply_label_encoders(new, enc_X)
        preds = rf.predict(new_enc)
        preds_lbl = le_y.inverse_transform(preds)

        out = new_df.copy()
        out["PREDICTED_POLICY_STATUS"] = preds_lbl

        st.write("Preview of predictions:")
        st.dataframe(out.head(20))

        # Download button
        csv = out.to_csv(index=False).encode("utf-8")
        st.download_button("Download Predictions CSV", data=csv, file_name="predictions_with_labels.csv", mime="text/csv")

st.caption("Tip: To deploy on Streamlit Cloud, push these files to a GitHub repo and set the app entrypoint to 'app.py'.")
