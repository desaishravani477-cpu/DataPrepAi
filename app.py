"""
DataPrep AI - Streamlit App
Upload any CSV -> automatic cleaning, visualization, model training, and
LLM-generated insights (via a local Ollama model, no API key required).

Run with: streamlit run app.py

Requires:
    pip install streamlit pandas numpy plotly scikit-learn joblib ollama

Optional (for the AI Insights tab):
    Install Ollama from https://ollama.com, then run: ollama pull llama3.1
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
    page_title="DataPrep AI",
    page_icon="🗂️",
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

    for col in numeric_cols:
        fig = px.histogram(df, x=col, title=f"Distribution: {col}", nbins=30)
        figures.append((f"Histogram: {col}", fig))

    for col in numeric_cols:
        fig = px.box(df, y=col, title=f"Box Plot: {col}")
        figures.append((f"Box Plot: {col}", fig))

    for col in categorical_cols:
        n_unique = df[col].nunique()
        if n_unique / len(df) > 0.5:
            continue  # skip near-identifier columns
        counts = df[col].value_counts()
        if len(counts) > max_bars:
            top = counts.head(max_bars)
            other = counts.iloc[max_bars:].sum()
            counts = pd.concat([top, pd.Series({"Other": other})])
        fig = px.bar(x=counts.index.astype(str), y=counts.values,
                     title=f"Count Plot: {col}", labels={"x": col, "y": "count"})
        figures.append((f"Count Plot: {col}", fig))

    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", title="Correlation Heatmap", color_continuous_scale="RdBu_r")
        figures.append(("Correlation Heatmap", fig))

    for col in datetime_cols:
        temp = df.dropna(subset=[col]).copy()
        if temp.empty:
            continue
        temp["_period"] = temp[col].dt.to_period("M").astype(str)
        counts = temp.groupby("_period").size().reset_index(name="count")
        fig = px.line(counts, x="_period", y="count", title=f"Records Over Time: {col}")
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
# SECTION 5: Large-file-safe CSV loading (supports up to ~8 GB uploads)
# ======================================================================
#
# Streamlit's own upload limit is set separately in .streamlit/config.toml:
#   [server]
#   maxUploadSize = 8000   # MB
#
# Raising that number alone is not enough — pandas normally needs several
# times a CSV's on-disk size in RAM to parse it. The two things below keep
# memory in check: (1) read in chunks with a progress bar instead of one
# big pd.read_csv() call, and (2) downcast numeric columns immediately so
# the in-memory frame is smaller than the raw text was.

LARGE_FILE_CHUNK_THRESHOLD_MB = 200   # above this, switch to chunked reading
CHUNK_ROWS = 250_000
VIZ_SAMPLE_ROWS = 200_000             # cap rows used for charts/correlation on huge datasets


def optimize_dtypes(df):
    """Downcast numeric columns to the smallest safe dtype to cut memory use.
    Left as a separate, cheap pass so it's safe to call after every load or edit."""
    df = df.copy()
    int_cols = df.select_dtypes(include=["int64", "int32"]).columns
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    float_cols = df.select_dtypes(include=["float64"]).columns
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], downcast="float")
    return df


def load_csv_safely(uploaded_file):
    """Reads an uploaded CSV, switching to chunked reading + a progress bar
    for large files so a multi-GB upload doesn't stall the app or blow up RAM."""
    size_mb = uploaded_file.size / (1024 * 1024)

    if size_mb <= LARGE_FILE_CHUNK_THRESHOLD_MB:
        df = pd.read_csv(uploaded_file)
        return optimize_dtypes(df), size_mb

    st.info(f"Large file detected ({size_mb:,.0f} MB) — reading in chunks, this may take a bit.")
    progress = st.progress(0.0, text="Reading file...")
    reader = pd.read_csv(uploaded_file, chunksize=CHUNK_ROWS, low_memory=False)

    chunks = []
    rows_read = 0
    # We don't know the total row count up front, so the bar fills asymptotically
    # rather than reaching an exact percentage — still gives useful feedback.
    for i, chunk in enumerate(reader):
        chunks.append(optimize_dtypes(chunk))
        rows_read += len(chunk)
        progress.progress(min(0.95, 1 - 1 / (i + 2)), text=f"Read {rows_read:,} rows so far...")

    df = pd.concat(chunks, ignore_index=True)
    progress.progress(1.0, text=f"Done — {rows_read:,} rows loaded.")
    progress.empty()
    return df, size_mb


def sample_for_viz(df):
    """Use a fixed-size random sample for charting on very large datasets so
    plotly doesn't choke trying to render millions of points."""
    if len(df) <= VIZ_SAMPLE_ROWS:
        return df, False
    return df.sample(VIZ_SAMPLE_ROWS, random_state=42), True


# ======================================================================
# SECTION 6: User-driven column editing (structured actions + undo)
# ======================================================================
#
# Every edit — whether triggered by a button click or by a parsed natural-
# language instruction — goes through this same small, whitelisted set of
# functions. Nothing outside this list is ever executed, which matters
# once free-text / LLM-interpreted instructions are involved: we never
# eval() or exec() anything the model returns.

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
    """Applies one whitelisted action to the working dataframe, keeping a
    single-step undo snapshot (not a full stack, to bound memory on large data)."""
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
#
# The LLM's only job is to turn a plain-English instruction into ONE JSON
# object naming a whitelisted action. We never let it produce or run raw
# code — the JSON is validated against ACTIONS and the target column list
# before anything is applied, and the user confirms before it's executed.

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
# SECTION 8: Design system — theme, icons, animation, layout helpers
# ======================================================================
#
# Palette follows Google's classic Material palette (the four brand
# colors used across Search/Drive/Photos), Roboto (Google's own
# typeface) for text, and Bootstrap Icons for crisp line-icons in place
# of emoji. Both a light and dark variant are defined; the active one
# is picked at runtime from st.session_state.theme.

ACCENT_BLUE = "#4285F4"
ACCENT_RED = "#EA4335"
ACCENT_YELLOW = "#FBBC04"
ACCENT_GREEN = "#34A853"

THEMES = {
    "light": {
        "bg": "#ffffff", "bg_secondary": "#f8f9fa", "bg_card": "#ffffff",
        "text": "#202124", "text_secondary": "#5f6368",
        "border": "#dadce0", "shadow": "rgba(60,64,67,0.15)",
        "sidebar_bg": "#f8f9fa",
    },
    "dark": {
        "bg": "#202124", "bg_secondary": "#292a2d", "bg_card": "#2d2e30",
        "text": "#e8eaed", "text_secondary": "#9aa0a6",
        "border": "#3c4043", "shadow": "rgba(0,0,0,0.45)",
        "sidebar_bg": "#292a2d",
    },
}


def icon(name, size=16, color=None):
    """A Bootstrap Icons <i> tag — real vector line-icons instead of emoji.
    Only usable inside st.markdown(..., unsafe_allow_html=True); native
    Streamlit widgets like st.button don't render HTML in their labels."""
    style = f"font-size:{size}px;"
    if color:
        style += f"color:{color};"
    return f'<i class="bi bi-{name}" style="{style}"></i>'


def inject_css(theme_name):
    t = THEMES[theme_name]
    st.markdown(f"""
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.css">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700;900&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"] {{ font-family: 'Roboto','Segoe UI',sans-serif; }}

.stApp {{
    background-color: {t['bg']};
    color: {t['text']};
    transition: background-color 0.35s ease, color 0.35s ease;
}}
[data-testid="stSidebar"] {{
    background-color: {t['sidebar_bg']};
    border-right: 1px solid {t['border']};
}}

/* ---- Animated hero title ---- */
.dp-title-wrap {{ text-align:center; padding: 0.3rem 0 1.1rem 0; animation: fadeInDown 0.7s ease; }}
.dp-title {{ font-size: 2.7rem; font-weight: 900; letter-spacing:-1px; margin:0; }}
.dp-title .grad {{
    background: linear-gradient(90deg, {ACCENT_BLUE}, {ACCENT_RED}, {ACCENT_YELLOW}, {ACCENT_GREEN}, {ACCENT_BLUE});
    background-size: 300% auto;
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shine 8s linear infinite;
}}
.dp-subtitle {{ color:{t['text_secondary']}; font-size:1.02rem; margin-top:0.3rem; animation: fadeInUp 0.9s ease 0.15s both; }}
@keyframes shine {{ to {{ background-position: 300% center; }} }}
@keyframes fadeInDown {{ from {{opacity:0; transform:translateY(-14px);}} to {{opacity:1; transform:translateY(0);}} }}
@keyframes fadeInUp {{ from {{opacity:0; transform:translateY(14px);}} to {{opacity:1; transform:translateY(0);}} }}

.block-container > div {{ animation: fadeInUp 0.45s ease; }}

/* ---- Buttons ---- */
.stButton > button, .stDownloadButton > button {{
    border-radius: 8px; border: 1px solid {ACCENT_BLUE};
    background: {ACCENT_BLUE}; color: white; font-weight: 500;
    padding: 0.5rem 1.1rem; transition: all 0.18s ease;
    box-shadow: 0 1px 2px {t['shadow']};
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background: #3367d6; transform: translateY(-1px); box-shadow: 0 4px 10px {t['shadow']};
}}
.stButton > button:active {{ transform: translateY(0); }}

/* ---- Cards ---- */
.dp-card {{
    background:{t['bg_card']}; border:1px solid {t['border']}; border-radius:12px;
    padding:1.1rem 1.2rem; box-shadow:0 1px 3px {t['shadow']};
    transition: transform 0.18s ease, box-shadow 0.18s ease; height:100%;
}}
.dp-card:hover {{ transform: translateY(-3px); box-shadow: 0 8px 20px {t['shadow']}; }}
.dp-stat-value {{ font-size:1.55rem; font-weight:700; margin-top:0.3rem; }}
.dp-stat-label {{ color:{t['text_secondary']}; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.05em; margin-top:0.15rem; }}

/* ---- Section headers ---- */
.dp-section-header {{
    display:flex; align-items:center; gap:0.55rem;
    font-size:1.35rem; font-weight:700; margin:0.2rem 0 1rem 0;
    border-bottom: 3px solid {ACCENT_BLUE}; padding-bottom:0.45rem;
}}

/* ---- File uploader ---- */
[data-testid="stFileUploader"] section {{
    border: 2px dashed {t['border']}; border-radius: 12px; background:{t['bg_secondary']};
    transition: border-color 0.2s ease;
}}
[data-testid="stFileUploader"] section:hover {{ border-color: {ACCENT_BLUE}; }}

/* ---- Misc surfaces ---- */
[data-testid="stDataFrame"] {{ border-radius:10px; overflow:hidden; border:1px solid {t['border']}; }}
.stAlert {{ border-radius:10px; }}
[data-testid="stExpander"] {{ border-radius:10px; border:1px solid {t['border']}; }}

/* ---- Onboarding steps ---- */
.dp-step {{ display:flex; gap:0.8rem; align-items:flex-start; padding:0.65rem 0; border-bottom:1px solid {t['border']}; }}
.dp-step:last-child {{ border-bottom:none; }}
.dp-step-num {{
    min-width:26px; height:26px; border-radius:50%; background:{ACCENT_BLUE}; color:white;
    font-weight:700; font-size:0.8rem; display:flex; align-items:center; justify-content:center; flex-shrink:0;
}}
.dp-step-desc {{ color:{t['text_secondary']}; font-size:0.87rem; margin-top:0.1rem; }}

footer {{visibility:hidden;}}
#MainMenu {{visibility:hidden;}}
</style>
""", unsafe_allow_html=True)


def render_title():
    st.markdown("""
    <div class="dp-title-wrap">
        <div class="dp-title"><span class="grad">DataPrep</span>&nbsp;AI</div>
        <div class="dp-subtitle">Automated data cleaning, visualization &amp; predictive modeling — with a local, private LLM</div>
    </div>
    """, unsafe_allow_html=True)


def stat_card(icon_name, label, value, color=ACCENT_BLUE):
    return f"""<div class="dp-card">
        {icon(icon_name, 22, color)}
        <div class="dp-stat-value">{value}</div>
        <div class="dp-stat-label">{label}</div>
    </div>"""


def section_header(text, icon_name):
    st.markdown(f'<div class="dp-section-header">{icon(icon_name, 22, ACCENT_BLUE)} {text}</div>',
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
                <div style="font-weight:600;">{icon(ic, 15, ACCENT_BLUE)} {title}</div>
                <div class="dp-step-desc">{desc}</div>
            </div>
        </div>"""
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

# ======================================================================
# MAIN APP FLOW
# ======================================================================

if "theme" not in st.session_state:
    st.session_state.theme = "light"

inject_css(st.session_state.theme)
render_title()

with st.sidebar:
    st.markdown(
        f'<div style="font-weight:700;font-size:1.05rem;display:flex;align-items:center;gap:0.45rem;">'
        f'{icon("database-gear", 20, ACCENT_BLUE)} DataPrep AI</div>',
        unsafe_allow_html=True,
    )
    st.caption("Local-first CSV cleaning & modeling")

    dark_mode = st.toggle("Dark Mode", value=(st.session_state.theme == "dark"))
    new_theme = "dark" if dark_mode else "light"
    if new_theme != st.session_state.theme:
        st.session_state.theme = new_theme
        st.rerun()

    st.divider()
    uploaded_file = st.file_uploader("Upload CSV (up to 8 GB)", type=["csv"])

    st.divider()
    selected = option_menu(
        menu_title=None,
        options=["Overview", "Edit Data", "Cleaning Report", "Visualizations", "Model Training", "AI Insights"],
        icons=["speedometer2", "pencil-square", "clipboard2-check", "bar-chart-line", "cpu", "stars"],
        default_index=0,
        styles={
            "container": {"padding": "0", "background-color": "transparent"},
            "icon": {"font-size": "15px"},
            "nav-link": {"font-size": "14px", "text-align": "left", "margin": "3px 0", "border-radius": "8px"},
            "nav-link-selected": {"background-color": ACCENT_BLUE, "color": "white"},
        },
    )

    with st.expander("How to use this app"):
        render_onboarding()

    st.divider()
    st.caption("Built with Streamlit + scikit-learn + Ollama")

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
            f'{icon("file-earmark-text", 14, ACCENT_GREEN)} **{st.session_state._file_name}**',
            unsafe_allow_html=True,
        )
        st.caption(f"{df.shape[0]:,} rows · {df.shape[1]} cols · {st.session_state._file_size_mb:,.1f} MB")

    # ------------------------------------------------------------------
    if selected == "Overview":
        section_header("Overview", "speedometer2")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(stat_card("table", "Rows", f"{df.shape[0]:,}"), unsafe_allow_html=True)
        with c2:
            st.markdown(stat_card("layout-three-columns", "Columns", df.shape[1]), unsafe_allow_html=True)
        with c3:
            st.markdown(stat_card("exclamation-circle", "Missing cells", int(df.isna().sum().sum()), ACCENT_RED),
                        unsafe_allow_html=True)
        with c4:
            st.markdown(stat_card("hdd", "File size", f"{st.session_state._file_size_mb:,.0f} MB", ACCENT_GREEN),
                        unsafe_allow_html=True)

        st.write("")
        st.markdown(f'**{icon("list-columns-reverse", 15)} Detected Column Types**', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(col_types.items(), columns=["Column", "Inferred Type"]), use_container_width=True)

        st.markdown(f'**{icon("eye", 15)} Preview**', unsafe_allow_html=True)
        st.dataframe(df.head(50), use_container_width=True)

        st.download_button("Download cleaned CSV", data=df.to_csv(index=False).encode("utf-8"),
                            file_name="cleaned_data.csv", mime="text/csv")

    # ------------------------------------------------------------------
    elif selected == "Edit Data":
        section_header("Edit Data", "pencil-square")
        st.caption("Changes apply to the raw data, then the cleaning pipeline automatically re-runs.")
        current_cols = list(st.session_state.raw_df.columns)

        ec1, ec2 = st.columns(2)
        with ec1:
            st.markdown(f'**{icon("dash-circle", 14, ACCENT_RED)} Remove a column**', unsafe_allow_html=True)
            drop_col = st.selectbox("Column to remove", current_cols, key="drop_col_select")
            if st.button("Drop column"):
                msg = apply_action({"action": "drop_column", "column": drop_col})
                st.toast(msg, icon="✅")
                st.rerun()

            st.markdown(f'**{icon("input-cursor-text", 14, ACCENT_BLUE)} Rename a column**', unsafe_allow_html=True)
            rename_col = st.selectbox("Column to rename", current_cols, key="rename_col_select")
            new_name = st.text_input("New name", key="rename_new_name")
            if st.button("Rename column") and new_name:
                msg = apply_action({"action": "rename_column", "column": rename_col, "new_name": new_name})
                st.toast(msg, icon="✅")
                st.rerun()

        with ec2:
            st.markdown(f'**{icon("arrow-repeat", 14, ACCENT_YELLOW)} Change a column\'s data type**', unsafe_allow_html=True)
            dtype_col = st.selectbox("Column", current_cols, key="dtype_col_select")
            target_type = st.selectbox("Convert to", ["numeric", "datetime", "text"], key="dtype_target_select")
            if st.button("Convert type"):
                msg = apply_action({"action": "change_dtype", "column": dtype_col, "target_type": target_type})
                st.toast(msg, icon="✅")
                st.rerun()

            st.markdown(f'**{icon("funnel", 14, ACCENT_GREEN)} Drop rows missing a column**', unsafe_allow_html=True)
            missing_col = st.selectbox("Column", current_cols, key="missing_col_select")
            if st.button("Drop rows with missing values"):
                msg = apply_action({"action": "drop_missing_rows", "column": missing_col})
                st.toast(msg, icon="✅")
                st.rerun()

        st.divider()
        st.markdown(f'**{icon("chat-square-text", 15, ACCENT_BLUE)} Or describe the change in plain English**',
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
                st.markdown(f'**{icon("clock-history", 14)} Edit history**', unsafe_allow_html=True)
                for line in st.session_state.edit_history:
                    st.write(f"- {line}")

    # ------------------------------------------------------------------
    elif selected == "Cleaning Report":
        section_header("Cleaning Report", "clipboard2-check")

        st.markdown(f'**{icon("list-check", 15)} Cleaning Actions**', unsafe_allow_html=True)
        for line in clean_result["report"]:
            st.write(f"- {line}")

        if clean_result["outlier_summary"]:
            st.markdown(f'**{icon("graph-down-arrow", 15, ACCENT_YELLOW)} Outliers Detected (IQR method)**',
                        unsafe_allow_html=True)
            st.json(clean_result["outlier_summary"])

        if clean_result["conversion_casualties"]:
            st.markdown(f'**{icon("exclamation-triangle", 15, ACCENT_RED)} Conversion Casualties**',
                        unsafe_allow_html=True)
            st.caption("Values that could not be converted during type coercion, now missing:")
            st.json(clean_result["conversion_casualties"])

        if validation_issues:
            st.markdown(f'**{icon("exclamation-triangle", 15, ACCENT_RED)} Data Validation Issues**',
                        unsafe_allow_html=True)
            st.caption("Structurally valid but logically implausible values (flagged, not altered):")
            for issue in validation_issues:
                st.write(f"- {issue}")
        else:
            st.success("No logical validation issues detected.")

    # ------------------------------------------------------------------
    elif selected == "Visualizations":
        section_header("Visualizations", "bar-chart-line")

        df_viz, was_sampled = sample_for_viz(df)
        if was_sampled:
            st.caption(f"Charts are based on a random sample of {VIZ_SAMPLE_ROWS:,} rows (dataset has {len(df):,}).")

        with st.spinner("Generating charts..."):
            figures = generate_visualizations(df_viz, col_types)

        if not figures:
            st.info("No suitable columns found for automatic visualization.")
        for title, fig in figures:
            st.plotly_chart(fig, use_container_width=True)

    # ------------------------------------------------------------------
    elif selected == "Model Training":
        section_header("Model Training", "cpu")

        eligible_targets = [c for c, t in col_types.items() if t in ("numeric", "categorical")]
        if not eligible_targets:
            st.warning("No numeric or categorical column found to use as a prediction target.")
        else:
            target_column = st.selectbox("Select target column to predict", eligible_targets)
            problem_type = "regression" if col_types[target_column] == "numeric" else "classification"
            st.caption(f"Detected problem type: **{problem_type}**")

            if st.button("Train models"):
                with st.spinner("Engineering features and training models — this can take a while on large data..."):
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
                st.markdown(f'**{icon("bar-chart-steps", 15)} Model Comparison**', unsafe_allow_html=True)
                st.dataframe(train_result["results_df"], use_container_width=True)
                st.success(f"Best model: **{train_result['best_model_name']}**")

                if st.button("Save best model to disk"):
                    joblib.dump(train_result["best_model"], "best_model.pkl")
                    joblib.dump(train_result["scaler"], "scaler.pkl")
                    joblib.dump(st.session_state.label_encoders, "label_encoders.pkl")
                    st.toast("Saved best_model.pkl, scaler.pkl, label_encoders.pkl", icon="✅")

    # ------------------------------------------------------------------
    elif selected == "AI Insights":
        section_header("AI Insights", "stars")
        st.caption("Runs entirely locally through Ollama — no API key or internet connection required.")

        if st.button("Generate dataset summary"):
            with st.spinner("Asking the local LLM to summarize the dataset..."):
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
                with st.spinner("Asking the local LLM to assess model performance..."):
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
    st.markdown(f'**{icon("signpost-2", 16, ACCENT_BLUE)} Getting started**', unsafe_allow_html=True)
    render_onboarding()
    st.info("Upload a CSV file from the sidebar to get started.")
