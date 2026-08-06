"""
DataPrep AI - Streamlit App (Light Theme Locked)
Upload any CSV -> automatic cleaning, visualization, model training, and
LLM-generated insights (via a local Ollama model, no API key required).

Run with: streamlit run app.py

Requires:
    pip install streamlit pandas numpy plotly scikit-learn joblib ollama streamlit-option-menu
"""

import re
import json
import io

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
)
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
)
import joblib
from streamlit_option_menu import option_menu

st.set_page_config(
    page_title="DataPrep AI | Modern ML & Data Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ======================================================================
# SECTION 1: Type detection & cleaning (generic, no hardcoded columns)
# ======================================================================

MISSING_TOKENS = {"na", "n/a", "null", "none", "-", "?", "", "nan", "missing", "unknown"}
PLACEHOLDER_PHRASES = {
    "ask for price", "call for price", "price on request", "poa",
    "negotiable", "contact for price", "on request", "tbd", "n.a.",
}
MULTIPLIER_WORDS = {
    "lakh": 1e5, "lakhs": 1e5, "crore": 1e7, "crores": 1e7,
    "k": 1e3, "thousand": 1e3, "million": 1e6, "m": 1e6,
    "billion": 1e9, "b": 1e9,
}


def standardize_missing(series):
    return series.apply(lambda v: np.nan if (pd.isna(v) or
                         (isinstance(v, str) and v.strip().lower() in MISSING_TOKENS)) else v)


def clean_numeric_string(series):
    """Generic numeric extractor: '45,000 kms' -> 45000, '3.5 Lakh' -> 350000, etc."""
    s = series.astype(str).str.strip().str.lower()
    s = s.apply(lambda v: np.nan if v in PLACEHOLDER_PHRASES else v)
    s = s.astype(str)

    def parse_value(v):
        if v == "nan" or pd.isna(v):
            return np.nan
        v = v.replace(",", "")
        multiplier = 1
        for word, factor in MULTIPLIER_WORDS.items():
            if re.search(r"\b" + word + r"\b", v):
                multiplier = factor
                v = re.sub(r"\b" + word + r"\b", "", v)
                break
        match = re.search(r"-?\d+\.?\d*", v)
        return float(match.group()) * multiplier if match else np.nan

    return s.apply(parse_value)


def try_parse_dates(series):
    s = series.astype(str).str.strip()
    parsed_default = pd.to_datetime(s, errors="coerce")
    parsed_dayfirst = pd.to_datetime(s, errors="coerce", dayfirst=True)
    if parsed_dayfirst.notna().sum() > parsed_default.notna().sum():
        return parsed_dayfirst, "dayfirst"
    return parsed_default, "monthfirst"


def detect_column_type(series):
    s = standardize_missing(series)
    non_null = s.dropna()
    if len(non_null) == 0:
        return "text"
    n = len(non_null)

    cleaned = clean_numeric_string(non_null)
    numeric_try = pd.to_numeric(cleaned, errors="coerce")
    if numeric_try.notna().sum() / n >= 0.8:
        n_unique = non_null.nunique()
        if n_unique <= 15 and n_unique / n < 0.05:
            return "categorical"
        return "numeric"

    parsed, _ = try_parse_dates(non_null)
    if parsed.notna().sum() / n >= 0.85:
        return "datetime"

    n_unique = non_null.nunique()
    return "categorical" if n_unique / n < 0.5 else "text"


def clean_dataframe(df):
    """Full cleaning pipeline: type detection, coercion, imputation, outlier flags."""
    report = []
    df = df.copy()

    for col in df.columns:
        df[col] = standardize_missing(df[col])
    report.append("Standardized missing value tokens (N/A, null, ?, blank, etc.)")

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)

    before = len(df)
    df = df.drop_duplicates()
    if len(df) < before:
        report.append(f"Removed {before - len(df)} duplicate rows")

    col_types = {col: detect_column_type(df[col]) for col in df.columns}

    conversion_casualties = {}
    outlier_summary = {}

    for col, t in col_types.items():
        if t == "numeric":
            before_missing = df[col].isna().sum()
            df[col] = pd.to_numeric(clean_numeric_string(df[col]), errors="coerce")
            wiped = df[col].isna().sum() - before_missing
            if wiped > 0:
                conversion_casualties[col] = int(wiped)

            missing_pct = df[col].isna().mean() * 100
            if missing_pct > 0:
                if missing_pct <= 50:
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    report.append(f"'{col}': filled {missing_pct:.1f}% missing with median ({median_val:.2f})")
                else:
                    report.append(f"'{col}': {missing_pct:.1f}% missing — flagged, not auto-filled")

            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            n_out = int(((df[col] < lower) | (df[col] > upper)).sum())
            if n_out > 0:
                outlier_summary[col] = n_out

        elif t == "datetime":
            parsed, mode = try_parse_dates(df[col])
            df[col] = parsed
            report.append(f"'{col}': parsed as {mode} date format")

        elif t == "categorical":
            missing_pct = df[col].isna().mean() * 100
            if missing_pct > 0:
                if missing_pct <= 50:
                    mode_val = df[col].mode(dropna=True)
                    fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
                    df[col] = df[col].fillna(fill_val)
                    report.append(f"'{col}': filled {missing_pct:.1f}% missing with mode ('{fill_val}')")
                else:
                    report.append(f"'{col}': {missing_pct:.1f}% missing — flagged, not auto-filled")

    return {
        "cleaned_df": df,
        "column_types": col_types,
        "report": report,
        "outlier_summary": outlier_summary,
        "conversion_casualties": conversion_casualties,
    }


def validate_dataframe(df, col_types):
    """Logical validation: catches values that are valid format but implausible."""
    issues = []

    def flag(col, mask, msg):
        n = int(mask.sum())
        if n > 0:
            issues.append(f"'{col}': {n} rows — {msg}")

    for col, t in col_types.items():
        if t != "numeric" or col not in df.columns:
            continue
        lname = col.lower()
        if any(k in lname for k in ["age", "price", "salary", "cost", "count", "quantity", "amount"]):
            flag(col, df[col] < 0, "negative values (likely invalid)")
        if "age" in lname:
            flag(col, df[col] > 120, "age > 120 (likely invalid)")
        if "percent" in lname or "pct" in lname:
            flag(col, (df[col] < 0) | (df[col] > 100), "outside 0-100 range for a percentage")

    for col, t in col_types.items():
        if t != "datetime" or col not in df.columns:
            continue
        lname = col.lower()
        if any(k in lname for k in ["birth", "dob", "signup", "created", "start"]):
            flag(col, df[col] > pd.Timestamp.now(), "future date (likely invalid)")

    return issues


# ======================================================================
# SECTION 2: Visualization
# ======================================================================

def generate_visualizations(df, column_types, max_bars=15):
    figures = []
    numeric_cols = [c for c, t in column_types.items() if t == "numeric" and c in df.columns]
    categorical_cols = [c for c, t in column_types.items() if t == "categorical" and c in df.columns]
    datetime_cols = [c for c, t in column_types.items() if t == "datetime" and c in df.columns]

    bg_color = "rgba(0,0,0,0)"
    font_color = "#1E293B"
    grid_color = "#E2E8F0"
    bar_color = "#2563EB"
    line_color = "#4F46E5"

    for col in numeric_cols:
        fig = px.histogram(df, x=col, title=f"Distribution: {col}", nbins=30)
        fig.update_traces(marker_color=bar_color, marker_line_color="#1D4ED8", marker_line_width=1)
        fig.update_layout(
            paper_bgcolor=bg_color, plot_bgcolor=bg_color,
            font=dict(family="Plus Jakarta Sans, sans-serif", color=font_color),
            xaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
            yaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        figures.append((f"Histogram: {col}", fig))

    for col in numeric_cols:
        fig = px.box(df, y=col, title=f"Box Plot: {col}")
        fig.update_traces(marker_color=line_color, fillcolor="rgba(37, 99, 235, 0.1)")
        fig.update_layout(
            paper_bgcolor=bg_color, plot_bgcolor=bg_color,
            font=dict(family="Plus Jakarta Sans, sans-serif", color=font_color),
            xaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
            yaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        figures.append((f"Box Plot: {col}", fig))

    for col in categorical_cols:
        n_unique = df[col].nunique()
        if n_unique / len(df) > 0.5:
            continue
        counts = df[col].value_counts()
        if len(counts) > max_bars:
            top = counts.head(max_bars)
            other = counts.iloc[max_bars:].sum()
            counts = pd.concat([top, pd.Series({"Other": other})])
        fig = px.bar(x=counts.index.astype(str), y=counts.values,
                     title=f"Count Plot: {col}", labels={"x": col, "y": "count"})
        fig.update_traces(marker_color=bar_color)
        fig.update_layout(
            paper_bgcolor=bg_color, plot_bgcolor=bg_color,
            font=dict(family="Plus Jakarta Sans, sans-serif", color=font_color),
            xaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
            yaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        figures.append((f"Count Plot: {col}", fig))

    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", title="Correlation Heatmap", color_continuous_scale="Blues")
        fig.update_layout(
            paper_bgcolor=bg_color, plot_bgcolor=bg_color,
            font=dict(family="Plus Jakarta Sans, sans-serif", color=font_color),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        figures.append(("Correlation Heatmap", fig))

    for col in datetime_cols:
        temp = df.dropna(subset=[col]).copy()
        if temp.empty:
            continue
        temp["_period"] = temp[col].dt.to_period("M").astype(str)
        counts = temp.groupby("_period").size().reset_index(name="count")
        fig = px.line(counts, x="_period", y="count", title=f"Records Over Time: {col}")
        fig.update_traces(line_color=line_color, line_width=3)
        fig.update_layout(
            paper_bgcolor=bg_color, plot_bgcolor=bg_color,
            font=dict(family="Plus Jakarta Sans, sans-serif", color=font_color),
            xaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
            yaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
            margin=dict(l=20, r=20, t=40, b=20)
        )
        figures.append((f"Time Series: {col}", fig))

    return figures


# ======================================================================
# SECTION 3: Model building
# ======================================================================

def build_features(df, column_types, target_column):
    df_model = df.copy()

    text_cols = [c for c, t in column_types.items() if t == "text" and c in df_model.columns and c != target_column]
    for col in text_cols:
        freq_map = df_model[col].value_counts(normalize=True)
        df_model[col + "_freq"] = df_model[col].map(freq_map)
    df_model = df_model.drop(columns=text_cols, errors="ignore")

    cat_cols = [c for c, t in column_types.items() if t == "categorical" and c in df_model.columns and c != target_column]
    label_encoders = {}
    for col in cat_cols:
        n_unique = df_model[col].nunique()
        if n_unique <= 10:
            dummies = pd.get_dummies(df_model[col], prefix=col, drop_first=True)
            df_model = pd.concat([df_model.drop(columns=[col]), dummies], axis=1)
        else:
            le = LabelEncoder()
            df_model[col] = le.fit_transform(df_model[col].astype(str))
            label_encoders[col] = le

    date_cols = [c for c, t in column_types.items() if t == "datetime" and c in df_model.columns]
    for col in date_cols:
        df_model[col + "_year"] = df_model[col].dt.year
        df_model[col + "_month"] = df_model[col].dt.month
        df_model[col + "_day"] = df_model[col].dt.day
        df_model = df_model.drop(columns=[col])

    df_model = df_model.dropna()
    return df_model, label_encoders


def train_and_evaluate(df_model, target_column, problem_type):
    X = df_model.drop(columns=[target_column])
    y = df_model[target_column]

    if problem_type == "regression":
        cap = y.quantile(0.99)
        keep_mask = y <= cap
        X, y = X[keep_mask], y[keep_mask]
        y_transformed = np.log1p(y)
    else:
        target_encoder = LabelEncoder()
        y_transformed = pd.Series(target_encoder.fit_transform(y.astype(str)), index=y.index)

    X_train, X_test, y_train, y_test = train_test_split(X, y_transformed, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    numeric_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    depth_options = [3, 5, 8, None]
    results = []
    trained_models = {}

    if problem_type == "regression":
        candidates = {
            "Linear Regression": LinearRegression(),
        }
        best_depth, best_cv = 5, -np.inf
        for d in depth_options:
            m = RandomForestRegressor(n_estimators=150, max_depth=d, min_samples_leaf=5, random_state=42)
            score = cross_val_score(m, X_train, y_train, cv=3, scoring="r2").mean()
            if score > best_cv:
                best_cv, best_depth = score, d
        candidates["Random Forest"] = RandomForestRegressor(n_estimators=150, max_depth=best_depth, min_samples_leaf=5, random_state=42)
        candidates["Decision Tree"] = DecisionTreeRegressor(max_depth=best_depth, min_samples_leaf=5, random_state=42)
        candidates["Gradient Boosting"] = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)
    else:
        candidates = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
        }
        best_depth, best_cv = 5, -np.inf
        for d in depth_options:
            m = RandomForestClassifier(n_estimators=150, max_depth=d, min_samples_leaf=5, random_state=42)
            score = cross_val_score(m, X_train, y_train, cv=3, scoring="accuracy").mean()
            if score > best_cv:
                best_cv, best_depth = score, d
        candidates["Random Forest"] = RandomForestClassifier(n_estimators=150, max_depth=best_depth, min_samples_leaf=5, random_state=42)
        candidates["Decision Tree"] = DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=5, random_state=42)
        candidates["Gradient Boosting"] = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        y_pred = model.predict(X_test)

        if problem_type == "regression":
            y_pred_actual = np.expm1(y_pred)
            y_test_actual = np.expm1(y_test)
            results.append({
                "Model": name,
                "MAE": mean_absolute_error(y_test_actual, y_pred_actual),
                "RMSE": np.sqrt(mean_squared_error(y_test_actual, y_pred_actual)),
                "R2 Score": r2_score(y_test_actual, y_pred_actual),
            })
        else:
            results.append({
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
                "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
                "F1 Score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            })

    results_df = pd.DataFrame(results)
    metric_col = "R2 Score" if problem_type == "regression" else "Accuracy"
    best_model_name = results_df.loc[results_df[metric_col].idxmax(), "Model"]
    best_model = trained_models[best_model_name]

    return {
        "results_df": results_df,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "scaler": scaler,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


# ======================================================================
# SECTION 4: LLM insights via Ollama (local, no API key)
# ======================================================================

def get_ollama_response(prompt, model_name="llama3.1"):
    try:
        import ollama
        response = ollama.chat(model=model_name, messages=[{"role": "user", "content": prompt}])
        return response["message"]["content"], None
    except ImportError:
        return None, "The 'ollama' package isn't installed. Run: pip install ollama"
    except Exception as e:
        return None, (f"Could not reach Ollama: {e}. Make sure Ollama is installed and running, "
                       f"and that you've run: ollama pull {model_name}")


def build_dataset_context(df, column_types):
    context = {
        "shape": {"rows": df.shape[0], "columns": df.shape[1]},
        "column_types": column_types,
        "sample_rows": df.head(5).to_dict(orient="records"),
    }
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    if not numeric_df.empty:
        context["numeric_summary"] = numeric_df.describe().to_dict()
    return json.dumps(context, default=str)


# ======================================================================
# SECTION 5: Large-file-safe CSV loading
# ======================================================================

LARGE_FILE_CHUNK_THRESHOLD_MB = 200
CHUNK_ROWS = 250_000
VIZ_SAMPLE_ROWS = 200_000


def optimize_dtypes(df):
    """Downcast numeric columns to the smallest safe dtype to cut memory use."""
    df = df.copy()
    int_cols = df.select_dtypes(include=["int64", "int32"]).columns
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    float_cols = df.select_dtypes(include=["float64"]).columns
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], downcast="float")
    return df


def load_csv_safely(uploaded_file):
    """Reads an uploaded CSV with optimized chunking for large datasets."""
    size_mb = uploaded_file.size / (1024 * 1024)

    if size_mb <= LARGE_FILE_CHUNK_THRESHOLD_MB:
        df = pd.read_csv(uploaded_file)
        return optimize_dtypes(df), size_mb

    st.info(f"Large file detected ({size_mb:,.0f} MB) — reading in chunks, this may take a bit.")
    progress = st.progress(0.0, text="Reading file...")
    reader = pd.read_csv(uploaded_file, chunksize=CHUNK_ROWS, low_memory=False)

    chunks = []
    rows_read = 0
    for i, chunk in enumerate(reader):
        chunks.append(optimize_dtypes(chunk))
        rows_read += len(chunk)
        progress.progress(min(0.95, 1 - 1 / (i + 2)), text=f"Read {rows_read:,} rows so far...")

    df = pd.concat(chunks, ignore_index=True)
    progress.progress(1.0, text=f"Done — {rows_read:,} rows loaded.")
    progress.empty()
    return df, size_mb


def sample_for_viz(df):
    """Fixed-size random sample for charting on large datasets."""
    if len(df) <= VIZ_SAMPLE_ROWS:
        return df, False
    return df.sample(VIZ_SAMPLE_ROWS, random_state=42), True


# ======================================================================
# SECTION 6: User-driven column editing
# ======================================================================

def action_drop_column(df, column, **_):
    if column not in df.columns:
        return df, f"Column '{column}' not found — nothing changed."
    return df.drop(columns=[column]), f"Dropped column '{column}'."


def action_rename_column(df, column, new_name, **_):
    if column not in df.columns:
        return df, f"Column '{column}' not found — nothing changed."
    if not new_name or not str(new_name).strip():
        return df, "No new name given — nothing changed."
    return df.rename(columns={column: new_name}), f"Renamed '{column}' to '{new_name}'."


def action_change_dtype(df, column, target_type, **_):
    if column not in df.columns:
        return df, f"Column '{column}' not found — nothing changed."
    df = df.copy()
    try:
        if target_type == "numeric":
            df[column] = pd.to_numeric(clean_numeric_string(df[column]), errors="coerce")
        elif target_type == "datetime":
            parsed, mode = try_parse_dates(df[column])
            df[column] = parsed
        elif target_type == "text":
            df[column] = df[column].astype(str)
        else:
            return df, f"Unknown target type '{target_type}' — nothing changed."
        return df, f"Converted '{column}' to {target_type}."
    except Exception as e:
        return df, f"Could not convert '{column}': {e}"


def action_drop_missing_rows(df, column, **_):
    if column not in df.columns:
        return df, f"Column '{column}' not found — nothing changed."
    before = len(df)
    df = df.dropna(subset=[column])
    return df, f"Dropped {before - len(df)} row(s) with missing '{column}'."


ACTIONS = {
    "drop_column": action_drop_column,
    "rename_column": action_rename_column,
    "change_dtype": action_change_dtype,
    "drop_missing_rows": action_drop_missing_rows,
}

ACTION_DESCRIPTIONS = {
    "drop_column": 'Remove a column entirely — {"action": "drop_column", "column": "<col>"}',
    "rename_column": 'Rename a column — {"action": "rename_column", "column": "<col>", "new_name": "<new>"}',
    "change_dtype": 'Change a column\'s type — {"action": "change_dtype", "column": "<col>", "target_type": "numeric|datetime|text"}',
    "drop_missing_rows": 'Drop rows where a column is missing — {"action": "drop_missing_rows", "column": "<col>"}',
}


def apply_action(action):
    """Applies one whitelisted action to the working dataframe with single-step undo."""
    st.session_state.undo_snapshot = st.session_state.raw_df.copy()
    fn = ACTIONS[action["action"]]
    kwargs = {k: v for k, v in action.items() if k != "action"}
    new_df, message = fn(st.session_state.raw_df, **kwargs)
    st.session_state.raw_df = new_df
    st.session_state.setdefault("edit_history", []).append(message)
    return message


# ======================================================================
# SECTION 7: Natural-language column edits via Ollama
# ======================================================================

def parse_instruction_to_action(instruction, columns, model_name="llama3.1"):
    action_list = "\n".join(f"- {desc}" for desc in ACTION_DESCRIPTIONS.values())
    prompt = (
        "You convert a user's data-editing instruction into exactly one JSON action.\n"
        f"Available columns: {list(columns)}\n\n"
        f"Allowed actions (respond with ONE of these JSON shapes, nothing else):\n{action_list}\n\n"
        f'User instruction: "{instruction}"\n\n'
        "Respond with ONLY the JSON object — no explanation, no markdown code fences."
    )
    raw, err = get_ollama_response(prompt, model_name=model_name)
    if err:
        return None, err

    cleaned = raw.strip().strip("`")
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].strip()

    action = None
    try:
        action = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                action = json.loads(match.group())
            except json.JSONDecodeError:
                pass

    if action is None:
        return None, "Couldn't parse a valid action from the model's response. Try rephrasing."
    if action.get("action") not in ACTIONS:
        return None, f"Model returned an unsupported action: {action.get('action')!r}"
    col = action.get("column")
    if col is not None and col not in columns:
        return None, f"Column '{col}' doesn't exist in this dataset."
    return action, None


# ======================================================================
# SECTION 8: Clean Light Design System
# ======================================================================

def icon(name, size=18, color=None):
    """Vector Bootstrap Icons helper."""
    color_style = f"color:{color};" if color else "color:var(--primary-blue);"
    return f'<i class="bi bi-{name}" style="font-size:{size}px; {color_style}"></i>'


def inject_css():
    st.markdown("""
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800;1,400&family=Outfit:wght@400;500;600;700;800&display=swap" rel="stylesheet">

<style>
:root {
    --bg-primary: #F8FAFC;
    --bg-secondary: #FFFFFF;
    --bg-card: #FFFFFF;
    --bg-card-hover: #F1F5F9;
    --bg-input: #FFFFFF;
    --text-primary: #0F172A;
    --text-secondary: #475569;
    --text-muted: #64748B;
    --border-color: #E2E8F0;
    --border-hover: #2563EB;
    --primary-blue: #2563EB;
    --primary-blue-hover: #1D4ED8;
    --accent-indigo: #4F46E5;
    --sidebar-bg: #F1F5F9;
    --shadow-color: rgba(0, 0, 0, 0.05);
    --shadow-glow: rgba(37, 99, 235, 0.15);
    --gradient-blue: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%);
    --gradient-blue-hover: linear-gradient(135deg, #1D4ED8 0%, #4338CA 100%);
    --gradient-title: linear-gradient(135deg, #1E3A8A 0%, #2563EB 50%, #4F46E5 100%);
    --gradient-brand: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%);
    --gradient-result: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Structural Light Mode Overrides */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main, [data-testid="stHeader"] {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

[data-testid="stHeader"], [data-testid="stToolbar"] {
    background-color: transparent !important;
    color: var(--text-primary) !important;
}

/* Sidebar Overrides */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
    background-color: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border-color) !important;
}

[data-testid="stSidebar"] iframe {
    background-color: transparent !important;
}

[data-testid="stSidebar"] * {
    color: var(--text-primary);
}

/* Global Text Colors */
p, span, label, h1, h2, h3, h4, h5, h6, li, small, summary, [data-testid="stMarkdownContainer"] p {
    color: var(--text-primary) !important;
}

[data-testid="stCaptionContainer"] p, caption, small {
    color: var(--text-muted) !important;
}

/* Streamlit Selectbox and Input Element Fixes */
div[data-baseweb="select"] > div {
    background-color: var(--bg-input) !important;
    border-color: var(--border-color) !important;
    color: var(--text-primary) !important;
    border-radius: 14px !important;
}

div[data-baseweb="select"] span, div[data-baseweb="select"] div {
    color: var(--text-primary) !important;
}

div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"], [data-baseweb="menu"] {
    background-color: var(--bg-secondary) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 14px !important;
    color: var(--text-primary) !important;
    box-shadow: 0 10px 25px var(--shadow-color) !important;
}

li[role="option"], div[data-baseweb="option"] {
    background-color: transparent !important;
    color: var(--text-primary) !important;
}

li[role="option"]:hover, div[data-baseweb="option"]:hover, li[aria-selected="true"] {
    background-color: rgba(37, 99, 235, 0.08) !important;
    color: var(--primary-blue) !important;
}

/* Streamlit Native DataFrame Overrides */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border-radius: 18px !important;
    border: 1px solid var(--border-color) !important;
    box-shadow: 0 4px 12px var(--shadow-color) !important;
    overflow: hidden !important;
    background-color: var(--bg-card) !important;
}

/* Custom Component Layout Cards */
.dp-title-wrap {
    text-align: center;
    padding: 1.2rem 0 1.8rem 0;
}

.dp-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.45rem 1.1rem;
    border-radius: 9999px;
    background: rgba(37, 99, 235, 0.08);
    border: 1px solid rgba(37, 99, 235, 0.2);
    color: var(--primary-blue);
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
}

.dp-title {
    font-family: 'Outfit', sans-serif !important;
    font-size: 3.2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    margin: 0;
    line-height: 1.1;
}

.dp-title .grad {
    background: var(--gradient-title);
    background-size: 200% auto;
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
}

.dp-subtitle {
    color: var(--text-secondary) !important;
    font-size: 1.05rem;
    font-weight: 400;
    margin-top: 0.6rem;
    max-width: 680px;
    margin-left: auto;
    margin-right: auto;
    line-height: 1.5;
}

.dp-brand-logo {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    margin-bottom: 1.2rem;
}

.dp-brand-icon {
    width: 42px;
    height: 42px;
    border-radius: 14px;
    background: var(--gradient-brand);
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-size: 1.3rem;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
}

.dp-brand-text {
    font-family: 'Outfit', sans-serif !important;
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--text-primary) !important;
}

.dp-brand-text span {
    color: var(--primary-blue) !important;
}

.dp-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 24px;
    padding: 1.5rem 1.6rem;
    box-shadow: 0 10px 20px -5px var(--shadow-color);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
    color: var(--text-primary) !important;
}

.dp-card p, .dp-card div, .dp-card span {
    color: var(--text-primary) !important;
}

.dp-card:hover {
    transform: translateY(-3px);
    border-color: var(--border-hover);
    box-shadow: 0 12px 24px -5px rgba(37, 99, 235, 0.12);
}

.dp-stat-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.6rem;
}

.dp-icon-wrapper {
    width: 44px;
    height: 44px;
    border-radius: 14px;
    background: rgba(37, 99, 235, 0.08);
    border: 1px solid rgba(37, 99, 235, 0.15);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--primary-blue);
    font-size: 1.3rem;
}

.dp-stat-value {
    font-family: 'Outfit', sans-serif !important;
    font-size: 2rem;
    font-weight: 800;
    color: var(--text-primary) !important;
    line-height: 1.15;
    letter-spacing: -0.02em;
}

.dp-stat-label {
    color: var(--text-secondary) !important;
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.2rem;
}

.dp-section-header {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    font-family: 'Outfit', sans-serif !important;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--text-primary) !important;
    margin: 0.8rem 0 1.4rem 0;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid var(--border-color);
    position: relative;
}

.dp-section-header::after {
    content: '';
    position: absolute;
    bottom: -1px;
    left: 0;
    width: 70px;
    height: 3px;
    background: var(--gradient-brand);
    border-radius: 3px;
}

.stButton > button, .stDownloadButton > button {
    border-radius: 16px !important;
    border: none !important;
    background: var(--gradient-blue) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    padding: 0.75rem 1.6rem !important;
    font-size: 0.95rem !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25) !important;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    background: var(--gradient-blue-hover) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 16px rgba(37, 99, 235, 0.35) !important;
}

[data-testid="stExpander"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 18px !important;
    box-shadow: 0 4px 12px var(--shadow-color) !important;
}

[data-testid="stExpander"] summary {
    color: var(--text-primary) !important;
    font-weight: 700 !important;
}

.dp-step {
    display: flex;
    gap: 1rem;
    align-items: flex-start;
    padding: 0.9rem 0;
    border-bottom: 1px solid var(--border-color);
}

.dp-step:last-child {
    border-bottom: none;
}

.dp-step-num {
    width: 32px;
    height: 32px;
    border-radius: 12px;
    background: var(--gradient-brand);
    color: white;
    font-weight: 800;
    font-size: 0.88rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.dp-step-desc {
    color: var(--text-secondary) !important;
    font-size: 0.88rem;
    margin-top: 0.2rem;
    line-height: 1.45;
}

footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


def render_title():
    st.markdown("""
    <div class="dp-title-wrap">
        <div class="dp-badge">
            <i class="bi bi-stars"></i> Artificial Intelligence Platform
        </div>
        <div class="dp-title"><span class="grad">DataPrep AI</span></div>
        <div class="dp-subtitle">Automated Data Cleaning, Predictive Intelligence &amp; Local LLM Insights</div>
    </div>
    """, unsafe_allow_html=True)


def stat_card(icon_name, label, value, color=None):
    return f"""<div class="dp-card">
        <div class="dp-stat-header">
            <div class="dp-stat-label">{label}</div>
            <div class="dp-icon-wrapper">{icon(icon_name, 20, color)}</div>
        </div>
        <div class="dp-stat-value">{value}</div>
    </div>"""


def section_header(text, icon_name):
    st.markdown(f'<div class="dp-section-header">{icon(icon_name, 22)} {text}</div>',
                unsafe_allow_html=True)


ONBOARDING_STEPS = [
    ("cloud-upload", "Upload your CSV", "Drop any CSV in the sidebar uploader — up to 8 GB. No column mapping needed."),
    ("speedometer2", "Check the Overview", "Row/column counts, detected data types, and a quick preview of your data."),
    ("pencil-square", "Edit columns if needed", "Drop, rename, or retype columns with buttons — or describe the change in plain English."),
    ("clipboard2-check", "Review the Cleaning Report", "See exactly what was fixed: missing values, outliers, and validation issues."),
    ("bar-chart-line", "Explore Visualizations", "Charts are chosen automatically based on what's actually in your data."),
    ("cpu", "Train a Model", "Pick a target column — four algorithms are compared and the best one is kept."),
    ("stars", "Read AI Insights", "A local LLM (Ollama) explains your dataset and model results in plain English."),
]


def render_onboarding():
    html = '<div class="dp-card">'
    for i, (ic, title, desc) in enumerate(ONBOARDING_STEPS, start=1):
        html += f"""<div class="dp-step">
            <div class="dp-step-num">{i}</div>
            <div>
                <div style="font-weight:700; font-size:0.95rem;">{icon(ic, 16)} {title}</div>
                <div class="dp-step-desc">{desc}</div>
            </div>
        </div>"""
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ======================================================================
# MAIN APP FLOW
# ======================================================================

inject_css()
render_title()

with st.sidebar:
    st.markdown(
        f'<div class="dp-brand-logo">'
        f'<div class="dp-brand-icon"><i class="bi bi-cpu-fill"></i></div>'
        f'<div class="dp-brand-text">DataPrep<span>AI</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.caption("Local-first Data Cleaning & Machine Learning")

    st.divider()
    uploaded_file = st.file_uploader("Upload CSV (up to 8 GB)", type=["csv"])

    st.divider()
    selected = option_menu(
        menu_title=None,
        options=["Overview", "Edit Data", "Cleaning Report", "Visualizations", "Model Training", "AI Insights"],
        icons=["speedometer2", "pencil-square", "clipboard2-check", "bar-chart-line", "cpu", "stars"],
        default_index=0,
        styles={
            "container": {
                "padding": "0!important",
                "background-color": "#FFFFFF",
                "border": "1px solid #E2E8F0",
                "border-radius": "14px",
            },
            "icon": {
                "font-size": "16px",
                "color": "#2563EB"
            },
            "nav-link": {
                "font-size": "14px",
                "text-align": "left",
                "margin": "4px 0",
                "border-radius": "12px",
                "font-family": "Plus Jakarta Sans",
                "color": "#475569",
                "padding": "10px 14px",
                "border": "1px solid transparent",
                "background-color": "transparent",
            },
            "nav-link-selected": {
                "background-color": "rgba(37, 99, 235, 0.1)",
                "color": "#2563EB",
                "border": "1px solid rgba(37, 99, 235, 0.2)",
                "font-weight": "700",
            },
        },
    )

    with st.expander("How to use this app"):
        render_onboarding()

    st.divider()
    st.caption("Powered by Streamlit + scikit-learn + Ollama")

if uploaded_file is not None:
    if "raw_df" not in st.session_state or st.session_state.get("_file_name") != uploaded_file.name:
        try:
            df_loaded, size_mb = load_csv_safely(uploaded_file)
            st.session_state.raw_df = df_loaded
            st.session_state._file_name = uploaded_file.name
            st.session_state._file_size_mb = size_mb
            st.session_state.edit_history = []
            st.session_state.undo_snapshot = None
            st.session_state.pending_action = None
        except Exception as e:
            st.error(f"Could not read this file: {e}")
            st.stop()

    df_raw = st.session_state.raw_df
    with st.spinner("Cleaning data..."):
        clean_result = clean_dataframe(df_raw)
    df = clean_result["cleaned_df"]
    col_types = clean_result["column_types"]
    validation_issues = validate_dataframe(df, col_types)

    with st.sidebar:
        st.markdown(
            f'{icon("file-earmark-text", 15, "#059669")} **{st.session_state._file_name}**',
            unsafe_allow_html=True,
        )
        st.caption(f"{df.shape[0]:,} rows · {df.shape[1]} cols · {st.session_state._file_size_mb:,.1f} MB")

    # ------------------------------------------------------------------
    if selected == "Overview":
        section_header("Overview Dashboard", "speedometer2")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(stat_card("table", "Total Rows", f"{df.shape[0]:,}", "#2563EB"), unsafe_allow_html=True)
        with c2:
            st.markdown(stat_card("layout-three-columns", "Columns", df.shape[1], "#0284C7"), unsafe_allow_html=True)
        with c3:
            st.markdown(stat_card("exclamation-circle", "Missing Cells", int(df.isna().sum().sum()), "#DC2626"),
                        unsafe_allow_html=True)
        with c4:
            st.markdown(stat_card("hdd", "File Size", f"{st.session_state._file_size_mb:,.0f} MB", "#059669"),
                        unsafe_allow_html=True)

        st.write("")
        st.markdown(f'**{icon("list-columns-reverse", 16)} Detected Column Types**', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(col_types.items(), columns=["Column", "Inferred Type"]), use_container_width=True)

        st.markdown(f'**{icon("eye", 16)} Dataset Preview**', unsafe_allow_html=True)
        st.dataframe(df.head(50), use_container_width=True)

        st.download_button("Download cleaned CSV", data=df.to_csv(index=False).encode("utf-8"),
                            file_name="cleaned_data.csv", mime="text/csv")

    # ------------------------------------------------------------------
    elif selected == "Edit Data":
        section_header("Interactive Column Editor", "pencil-square")
        st.caption("Changes apply to the raw data, then the cleaning pipeline automatically re-runs.")
        current_cols = list(st.session_state.raw_df.columns)

        ec1, ec2 = st.columns(2)
        with ec1:
            st.markdown(f'**{icon("dash-circle", 15, "#DC2626")} Remove a column**', unsafe_allow_html=True)
            drop_col = st.selectbox("Column to remove", current_cols, key="drop_col_select")
            if st.button("Drop column"):
                msg = apply_action({"action": "drop_column", "column": drop_col})
                st.toast(msg, icon="✅")
                st.rerun()

            st.markdown(f'**{icon("input-cursor-text", 15, "#2563EB")} Rename a column**', unsafe_allow_html=True)
            rename_col = st.selectbox("Column to rename", current_cols, key="rename_col_select")
            new_name = st.text_input("New name", key="rename_new_name")
            if st.button("Rename column") and new_name:
                msg = apply_action({"action": "rename_column", "column": rename_col, "new_name": new_name})
                st.toast(msg, icon="✅")
                st.rerun()

        with ec2:
            st.markdown(f'**{icon("arrow-repeat", 15, "#D97706")} Change data type**', unsafe_allow_html=True)
            dtype_col = st.selectbox("Column", current_cols, key="dtype_col_select")
            target_type = st.selectbox("Convert to", ["numeric", "datetime", "text"], key="dtype_target_select")
            if st.button("Convert type"):
                msg = apply_action({"action": "change_dtype", "column": dtype_col, "target_type": target_type})
                st.toast(msg, icon="✅")
                st.rerun()

            st.markdown(f'**{icon("funnel", 15, "#059669")} Drop missing rows**', unsafe_allow_html=True)
            missing_col = st.selectbox("Column", current_cols, key="missing_col_select")
            if st.button("Drop rows with missing values"):
                msg = apply_action({"action": "drop_missing_rows", "column": missing_col})
                st.toast(msg, icon="✅")
                st.rerun()

        st.divider()
        st.markdown(f'**{icon("chat-square-text", 16, "#2563EB")} AI Instruction (Natural Language)**',
                    unsafe_allow_html=True)
        st.caption('e.g. "remove the year column", "rename kms_driven to mileage", "convert price to numeric"')
        nl_instruction = st.text_input("Instruction", key="nl_instruction")

        if st.button("Interpret instruction") and nl_instruction:
            with st.spinner("Asking the local LLM to interpret this..."):
                action, err = parse_instruction_to_action(nl_instruction, current_cols)
            if err:
                st.error(err)
            else:
                st.session_state.pending_action = action

        if st.session_state.get("pending_action"):
            st.info(f"Interpreted as: `{st.session_state.pending_action}` — confirm to apply.")
            cA, cB = st.columns(2)
            if cA.button("Apply this action"):
                msg = apply_action(st.session_state.pending_action)
                st.session_state.pending_action = None
                st.toast(msg, icon="✅")
                st.rerun()
            if cB.button("Cancel"):
                st.session_state.pending_action = None
                st.rerun()

        st.divider()
        uc1, uc2 = st.columns([1, 3])
        with uc1:
            if st.session_state.get("undo_snapshot") is not None:
                if st.button("Undo last edit"):
                    st.session_state.raw_df = st.session_state.undo_snapshot
                    st.session_state.undo_snapshot = None
                    if st.session_state.get("edit_history"):
                        st.session_state.edit_history.pop()
                    st.rerun()
        with uc2:
            if st.session_state.get("edit_history"):
                st.markdown(f'**{icon("clock-history", 15)} Edit history**', unsafe_allow_html=True)
                for line in st.session_state.edit_history:
                    st.write(f"- {line}")

    # ------------------------------------------------------------------
    elif selected == "Cleaning Report":
        section_header("Data Quality & Cleaning Report", "clipboard2-check")

        st.markdown(f'**{icon("list-check", 16)} Standard Cleaning Actions**', unsafe_allow_html=True)
        for line in clean_result["report"]:
            st.write(f"- {line}")

        if clean_result["outlier_summary"]:
            st.markdown(f'**{icon("graph-down-arrow", 16, "#D97706")} Outliers Detected (IQR method)**',
                        unsafe_allow_html=True)
            outlier_df = pd.DataFrame(
                list(clean_result["outlier_summary"].items()),
                columns=["Column Name", "Outliers Count"]
            )
            st.dataframe(outlier_df, use_container_width=True)

        if clean_result["conversion_casualties"]:
            st.markdown(f'**{icon("exclamation-triangle", 16, "#DC2626")} Type Coercion Flags**',
                        unsafe_allow_html=True)
            st.caption("Values that could not be parsed during numeric/date coercion:")
            coercion_df = pd.DataFrame(
                list(clean_result["conversion_casualties"].items()),
                columns=["Column Name", "Unparseable Row Count"]
            )
            st.dataframe(coercion_df, use_container_width=True)

        if validation_issues:
            st.markdown(f'**{icon("exclamation-triangle", 16, "#DC2626")} Data Validation Warnings**',
                        unsafe_allow_html=True)
            st.caption("Structurally valid but logically implausible values:")
            for issue in validation_issues:
                st.write(f"- {issue}")
        else:
            st.success("No logical validation issues detected.")

    # ------------------------------------------------------------------
    elif selected == "Visualizations":
        section_header("Automated Data Visualizations", "bar-chart-line")

        df_viz, was_sampled = sample_for_viz(df)
        if was_sampled:
            st.caption(f"Charts are generated from a random sample of {VIZ_SAMPLE_ROWS:,} rows.")

        with st.spinner("Generating interactive Plotly charts..."):
            figures = generate_visualizations(df_viz, col_types)

        if not figures:
            st.info("No suitable numeric or categorical columns found for automatic visualization.")
        for title, fig in figures:
            st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------
    elif selected == "Model Training":
        section_header("Machine Learning Studio", "cpu")

        eligible_targets = [c for c, t in col_types.items() if t in ("numeric", "categorical")]
        if not eligible_targets:
            st.warning("No numeric or categorical column found to use as a prediction target.")
        else:
            target_column = st.selectbox("Select target column to predict", eligible_targets)
            problem_type = "regression" if col_types[target_column] == "numeric" else "classification"
            st.caption(f"Detected problem type: **{problem_type.upper()}**")

            if st.button("Train & Compare Models"):
                with st.spinner("Engineering features and training ML algorithms..."):
                    df_model, label_encoders = build_features(df, col_types, target_column)
                    if target_column not in df_model.columns:
                        st.error("Target column was altered during feature engineering. Try a different target.")
                    else:
                        train_result = train_and_evaluate(df_model, target_column, problem_type)
                        st.session_state.train_result = train_result
                        st.session_state.train_target = target_column
                        st.session_state.train_problem_type = problem_type
                        st.session_state.label_encoders = label_encoders
                        st.toast("Model training complete", icon="✅")

            if "train_result" in st.session_state:
                train_result = st.session_state.train_result
                
                best_name = train_result['best_model_name']
                results_df = train_result['results_df']
                metric_name = "R2 Score" if problem_type == "regression" else "Accuracy"
                best_score = results_df.loc[results_df["Model"] == best_name, metric_name].values[0]
                
                st.markdown(f"""
                <div class="dp-card" style="border:2px solid var(--primary-blue); background: var(--gradient-result); margin-top:1rem; margin-bottom:1.5rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:1rem;">
                        <div>
                            <span class="dp-badge"><i class="bi bi-trophy-fill"></i> Best Trained Model</span>
                            <h2 style="font-size:1.8rem; font-weight:800; margin:0.3rem 0; color:var(--text-primary);">{best_name}</h2>
                            <p style="margin:0; color:var(--text-secondary); font-size:0.92rem;">
                                Optimization Metric ({metric_name}): <strong style="color:var(--primary-blue); font-size:1.1rem;">{best_score:.4f}</strong>
                            </p>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:0.85rem; color:var(--text-secondary); text-transform:uppercase; letter-spacing:0.05em;">Target Variable</div>
                            <div style="font-size:1.3rem; font-weight:700; color:var(--text-primary);">{target_column}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f'**{icon("bar-chart-steps", 16)} Leaderboard & Model Metrics**', unsafe_allow_html=True)
                st.dataframe(results_df, use_container_width=True)

                if st.button("Save best model to disk"):
                    joblib.dump(train_result["best_model"], "best_model.pkl")
                    joblib.dump(train_result["scaler"], "scaler.pkl")
                    joblib.dump(st.session_state.label_encoders, "label_encoders.pkl")
                    st.toast("Saved best_model.pkl, scaler.pkl, label_encoders.pkl", icon="✅")

    # ------------------------------------------------------------------
    elif selected == "AI Insights":
        section_header("AI Insights & Explanations", "stars")
        st.caption("Runs locally through Ollama — no external API key required.")
        
        st.info(
        "⚠️ AI Insights are available only in the Local version.\n\n"
        "This project uses Ollama (Llama 3.1), which runs only on a local computer.\n"
        "Streamlit Cloud does not support running Ollama."
)

        if st.button("Generate dataset summary"):
            with st.spinner("Asking local LLM to summarize dataset..."):
                context = build_dataset_context(df, col_types)
                prompt = (
                    f"Given this dataset context (JSON): {context}\n\n"
                    "Write a short, plain-English summary of what this dataset contains, "
                    "its data quality, and any interesting patterns worth highlighting."
                )
                summary, err = get_ollama_response(prompt)
            if err:
                st.error(err)
            else:
                st.session_state.dataset_summary = summary

        if st.session_state.get("dataset_summary"):
            st.markdown(f'<div class="dp-card">{st.session_state.dataset_summary}</div>', unsafe_allow_html=True)

        st.divider()

        if "train_result" in st.session_state:
            if st.button("Generate model assessment"):
                with st.spinner("Asking local LLM to assess model performance..."):
                    results_df = st.session_state.train_result["results_df"]
                    prompt = (
                        f"A {st.session_state.train_problem_type} model was trained to predict "
                        f"'{st.session_state.train_target}'. Results:\n{results_df.to_string()}\n\n"
                        "Give an honest, plain-English assessment: is this performance reasonable, "
                        "what might be limiting it, and one concrete suggestion to improve it."
                    )
                    assessment, err = get_ollama_response(prompt)
                if err:
                    st.error(err)
                else:
                    st.session_state.model_assessment = assessment

            if st.session_state.get("model_assessment"):
                st.markdown(f'<div class="dp-card">{st.session_state.model_assessment}</div>', unsafe_allow_html=True)
        else:
            st.info("Train a model in the 'Model Training' section first to also get a model performance assessment.")

        if st.session_state.get("dataset_summary") or st.session_state.get("model_assessment"):
            report_text = "DATAPREP AI - INSIGHTS REPORT\n" + "=" * 50 + "\n\n"
            report_text += "DATASET SUMMARY\n" + st.session_state.get("dataset_summary", "") + "\n\n"
            report_text += "MODEL PERFORMANCE ASSESSMENT\n" + st.session_state.get("model_assessment", "")
            st.download_button("Download insights report", data=report_text.encode("utf-8"),
                                file_name="insights_report.txt", mime="text/plain")

else:
    st.markdown(f'**{icon("signpost-2", 18)} Getting started**', unsafe_allow_html=True)
    render_onboarding()
    st.info("Upload a CSV file from the sidebar to get started.")