
import streamlit as st

import pandas as pd
import plotly.express as px
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
import seaborn as sns
import matplotlib.pyplot as plt

# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data():
    # Locate the CSV in the project's data folder
    data_path = Path(__file__).resolve().parent.parent / "data" / "animal-shelter-intakes-and-outcomes.csv"

    df = pd.read_csv(data_path)

    # Convert date columns
    for col in ["Intake Date", "Outcome Date", "DOB"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    return df


df = load_data()

# Create a separate dataset for preprocessing
if "working_df" not in st.session_state:
    st.session_state.working_df = df.copy()

@st.cache_resource
def load_test_data():

    test_path = (
        Path(__file__).resolve().parent.parent
        / "models"
        / "test_data.pkl"
    )

    if test_path.exists():
        return joblib.load(test_path)

    return None


test_data = load_test_data()


# --------------------------------------------------
# Models' Loading
# --------------------------------------------------

# Load trained models only once and cache them
@st.cache_resource
def load_models():

    models_path = Path(__file__).resolve().parent.parent / "models"

    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Decision Tree": "decision_tree.pkl",
        "Random Forest": "random_forest.pkl"
    }

    loaded_models = {}

    for model_name, filename in model_files.items():

        file_path = models_path / filename

        if file_path.exists():
            loaded_models[model_name] = joblib.load(file_path)

    return loaded_models


models = load_models()

# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Animal Shelter Analytics",
    page_icon="🐾",
    layout="wide"
)


# --------------------------------------------------
# 1. Dashboard
# --------------------------------------------------

def dashboard_page():
    st.title("🐾 Animal Shelter Analytics")
    st.write("Welcome to the Animal Shelter Analytics and Machine Learning application.")
    st.info("Here you can explore the dataset, preprocess it, and review the machine learning algorithms applied.")

    st.divider()

  
    # KPI CARDS

    total_records = len(df)
    unique_animals = df["Animal ID"].nunique()
    animal_types = df["Animal Type"].nunique()

    recorded_outcomes = df["Outcome Type"].dropna()
    adoption_rate = (
        (recorded_outcomes == "ADOPTION").sum()
        / len(recorded_outcomes) * 100
        if len(recorded_outcomes) > 0 else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Intake Records", f"{total_records:,}")
    col2.metric("Unique Animals", f"{unique_animals:,}")
    col3.metric("Animal Types", animal_types)
    col4.metric("Adoption Rate", f"{adoption_rate:.1f}%")

    st.divider()


    # COLOUR PALETTE

    palette = [
        "#247BA0",  # Blue
        "#70C1B3",  # Teal
        "#F3A683",  # Soft coral
        "#B2DBBF",  # Mint
        "#5B6C8F",  # Muted navy
        "#F6BD60",  # Warm yellow
        "#9B8EC4",  # Soft purple
        "#E07A5F"   # Terracotta
    ]


    # CHART 1: ANIMAL TYPE DISTRIBUTION

    st.subheader("Animal Shelter Overview")

    col1, col2 = st.columns(2)

    with col1:

        animal_counts = (
            df["Animal Type"]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
        )

        animal_counts.columns = ["Animal Type", "Records"]

        fig_animals = px.bar(
            animal_counts.sort_values("Records"),
            x="Records",
            y="Animal Type",
            orientation="h",
            color="Animal Type",
            color_discrete_sequence=palette,
            text="Records",
            title="Distribution by Animal Type"
        )

        fig_animals.update_traces(
            texttemplate="%{text:,}",
            textposition="outside",
            showlegend=False
        )

        fig_animals.update_layout(
            height=420,
            xaxis_title="Number of Records",
            yaxis_title="",
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(l=10, r=35, t=60, b=30)
        )

        st.plotly_chart(fig_animals, use_container_width=True)


    # CHART 2: OUTCOME DISTRIBUTION

    with col2:

        outcome_counts = (
            df["Outcome Type"]
            .dropna()
            .value_counts()
            .reset_index()
        )

        outcome_counts.columns = ["Outcome", "Records"]

        fig_outcomes = px.pie(
            outcome_counts,
            names="Outcome",
            values="Records",
            hole=0.55,
            color_discrete_sequence=palette,
            title="Distribution of Shelter Outcomes"
        )

        fig_outcomes.update_traces(
            textposition="inside",
            textinfo="percent",
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Records: %{value:,}<br>"
                "Share: %{percent}<extra></extra>"
            )
        )

        fig_outcomes.update_layout(
            height=420,
            paper_bgcolor="white",
            legend_title="Outcome",
            margin=dict(l=10, r=10, t=60, b=20)
        )

        st.plotly_chart(fig_outcomes, use_container_width=True)


    # CHART 3: MONTHLY INTAKE TREND

    st.divider()
    st.subheader("Monthly Intake Trend")

    monthly_data = df.dropna(subset=["Intake Date"]).copy()

    monthly_data["Month"] = (
        monthly_data["Intake Date"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    monthly_counts = (
        monthly_data.groupby("Month")
        .size()
        .reset_index(name="Intakes")
    )

    fig_monthly = px.line(
        monthly_counts,
        x="Month",
        y="Intakes",
        markers=True,
        title="Number of Animal Intakes Over Time"
    )

    fig_monthly.update_traces(
        line=dict(color="#247BA0", width=3),
        marker=dict(size=6, color="#70C1B3")
    )

    fig_monthly.update_layout(
        height=400,
        xaxis_title="Month",
        yaxis_title="Number of Intakes",
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified"
    )

    st.plotly_chart(fig_monthly, use_container_width=True)


    # CHART 4: OUTCOMES BY ANIMAL TYPE

    st.divider()
    st.subheader("Shelter Outcomes by Animal Type")

    outcome_data = df.dropna(
        subset=["Animal Type", "Outcome Type"]
    )

    outcome_table = pd.crosstab(
        outcome_data["Animal Type"],
        outcome_data["Outcome Type"],
        normalize="index"
    ) * 100

    fig_comparison = px.bar(
        outcome_table.reset_index(),
        x="Animal Type",
        y=outcome_table.columns,
        barmode="stack",
        title="Outcome Composition by Animal Type",
        color_discrete_sequence=palette
    )

    fig_comparison.update_layout(
        height=480,
        xaxis_title="Animal Type",
        yaxis_title="Percentage (%)",
        yaxis=dict(range=[0, 100]),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend_title="Outcome",
        hovermode="x unified"
    )

    st.plotly_chart(fig_comparison, use_container_width=True)


    # FOOTER

    st.caption(
        "Source: Animal Shelter Intakes and Outcomes — "
        "City of Long Beach, California."
    )


# --------------------------------------------------
# 2. Data Exploration
# --------------------------------------------------

def exploration_page():
    st.title("Data Exploration (EDA)")
    st.info("Here you can explore the dataset using summary statistics and visualizations.")


    st.divider()

    # Work with a copy so the original dataset remains unchanged
    eda_df = st.session_state.working_df.copy()

    # Calculate age at intake, as in the Jupyter Notebook
    eda_df["Age at Intake"] = (
        (eda_df["Intake Date"] - eda_df["DOB"]).dt.days / 365.25
    )


    # 1. DATASET OVERVIEW

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{len(eda_df):,}")
    col2.metric("Total Features", len(eda_df.columns))
    col3.metric("Missing Values", f"{eda_df.isna().sum().sum():,}")
    col4.metric("Duplicate Rows", f"{eda_df.duplicated().sum():,}")

    with st.expander("View dataset preview and descriptive statistics"):
        st.markdown("**First five records**")
        st.dataframe(eda_df.head(), use_container_width=True)

        st.markdown("**Numerical descriptive statistics**")
        st.dataframe(
            eda_df.describe().T.round(2),
            use_container_width=True
        )

        st.markdown("**Categorical descriptive statistics**")
        st.dataframe(
            eda_df.describe(include="object").T,
            use_container_width=True
        )

    st.divider()


    # 2. MISSING VALUES

    st.subheader("Missing Values Analysis")

    missing = (
        eda_df.isna().sum()
        .reset_index()
    )
    missing.columns = ["Feature", "Missing Values"]
    missing["Percentage"] = (
        missing["Missing Values"] / len(eda_df) * 100
    )
    missing = missing[missing["Missing Values"] > 0]
    missing = missing.sort_values("Percentage", ascending=False)

    if not missing.empty:

        fig_missing = px.bar(
            missing,
            x="Percentage",
            y="Feature",
            orientation="h",
            text="Percentage",
            title="Percentage of Missing Values by Feature",
            color="Percentage",
            color_continuous_scale=["#B2DBBF", "#247BA0"]
        )

        fig_missing.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside"
        )

        fig_missing.update_layout(
            height=max(400, len(missing) * 25),
            xaxis_title="Missing Values (%)",
            yaxis_title="",
            plot_bgcolor="white",
            paper_bgcolor="white",
            coloraxis_showscale=False,
            yaxis=dict(autorange="reversed")
        )

        st.plotly_chart(fig_missing, use_container_width=True)
        st.dataframe(missing.round(2), use_container_width=True)

    else:
        st.success("No missing values found.")

    st.divider()


    # 3. CORRELATION HEATMAP

    st.subheader("Correlation Heatmap")
    st.write("Select numerical variables to explore their correlations.")

    # Convert boolean columns to integers
    corr_data = eda_df.copy()

    bool_cols = corr_data.select_dtypes(include="bool").columns
    corr_data[bool_cols] = corr_data[bool_cols].astype(int)

    # Exclude ID and coordinate columns from the default selection
    corr_candidates = [
        col for col in corr_data.select_dtypes(include="number").columns
        if col not in ["Kennel ID", "latitude", "longitude"]
    ]

    default_corr = [
        col for col in [
            "Age at Intake",
            "intake_duration",
            "intake_is_dead",
            "outcome_is_dead",
            "outcome_is_alive"
        ]
        if col in corr_candidates
    ]

    selected_corr = st.multiselect(
        "Choose variables:",
        options=corr_candidates,
        default=default_corr
    )

    if len(selected_corr) < 2:
        st.info("Please select at least two variables to display the correlation heatmap.")
    else:
        correlation = corr_data[selected_corr].corr()

        fig, ax = plt.subplots(figsize=(9, 6))
        sns.heatmap(
            correlation,
            annot=True,
            cmap="RdBu_r",
            center=0,
            fmt=".2f",
            linewidths=0.5,
            ax=ax
        )
        ax.set_title("Correlation Matrix")
        st.pyplot(fig)
        plt.close(fig)


    # 4. DUPLICATES DETECTION

        st.divider()
    st.subheader("Duplicate Detection")
    st.write("Identify duplicate records and inspect them in the data preview. No records will be removed.")

    duplicate_mode = st.radio(
        "Select duplicate detection mode:",
        ["Full row duplicates", "By selected columns"],
        horizontal=True
    )

    if duplicate_mode == "By selected columns":
        duplicate_columns = st.multiselect(
            "Select columns to check duplicates:",
            options=eda_df.columns.tolist()
        )
    else:
        duplicate_columns = eda_df.columns.tolist()

    keep_option = st.selectbox(
        "Keep:",
        options=["first", "last", "none"],
        help=(
            "First: keep the first occurrence. "
            "Last: keep the last occurrence. "
            "None: mark all occurrences as duplicates."
        )
    )

    if duplicate_mode == "By selected columns" and not duplicate_columns:
        st.warning("Please select at least one column.")
    else:
        keep_value = False if keep_option == "none" else keep_option

        # Count duplicate rows according to the selected keep option
        duplicate_count = eda_df.duplicated(
            subset=duplicate_columns,
            keep=keep_value
        ).sum()

        st.markdown(
            f"**Total duplicate rows by selected criteria:** {duplicate_count}"
        )

        # Find every row belonging to a duplicate group for the preview
        duplicate_mask = eda_df.duplicated(
            subset=duplicate_columns,
            keep=False
        )

        duplicate_rows = eda_df.loc[duplicate_mask]

        show_duplicates = st.checkbox("Show duplicate rows")

        if show_duplicates:
            if duplicate_rows.empty:
                st.success("No duplicate rows found.")
            else:
                st.dataframe(
                    duplicate_rows,
                    use_container_width=True,
                    height=350
                )
    

    # 5. OUTCOMES BY ANIMAL TYPE

    st.subheader("Shelter Outcomes by Animal Type")

    outcome_data = eda_df.dropna(
        subset=["Animal Type", "Outcome Type"]
    ).copy()

    # Group less frequent outcomes into OTHER, consistent with the ML target
    major_outcomes = [
        "RESCUE",
        "ADOPTION",
        "EUTHANASIA",
        "TRANSFER",
        "RETURN TO OWNER",
        "DIED"
    ]

    outcome_data["Outcome Group"] = outcome_data["Outcome Type"].where(
        outcome_data["Outcome Type"].isin(major_outcomes),
        "OTHER"
    )

    animal_options = sorted(outcome_data["Animal Type"].unique())

    selected_animals = st.multiselect(
        "Select animal types to display",
        options=animal_options,
        default=animal_options
    )

    filtered_outcomes = outcome_data[
        outcome_data["Animal Type"].isin(selected_animals)
    ]

    if not filtered_outcomes.empty:

        outcome_table = pd.crosstab(
            filtered_outcomes["Animal Type"],
            filtered_outcomes["Outcome Group"],
            normalize="index"
        ) * 100

        # Keep outcome categories in a consistent order
        outcome_order = major_outcomes + ["OTHER"]
        outcome_table = outcome_table.reindex(
            columns=outcome_order,
            fill_value=0
        )

        fig_outcomes = px.bar(
            outcome_table.reset_index(),
            x="Animal Type",
            y=outcome_order,
            barmode="stack",
            title="Outcome Composition by Animal Type",
            color_discrete_sequence=[
                "#247BA0",
                "#70C1B3",
                "#E07A5F",
                "#5B6C8F",
                "#F6BD60",
                "#9B8EC4",
                "#B2DBBF"
            ]
        )

        fig_outcomes.update_layout(
            height=500,
            xaxis_title="Animal Type",
            yaxis_title="Percentage (%)",
            yaxis=dict(range=[0, 100]),
            plot_bgcolor="white",
            paper_bgcolor="white",
            legend_title="Outcome",
            hovermode="x unified"
        )

        st.plotly_chart(fig_outcomes, use_container_width=True)

    else:
        st.info("Select at least one animal type to display the chart.")

    st.caption(
        "Source: Animal Shelter Intakes and Outcomes — "
        "City of Long Beach, California."
    )


# --------------------------------------------------
# 3. Data Preprocessing
# --------------------------------------------------


def preprocessing_page():
    st.title("Data Preprocessing")
    st.info("Here you can perform the data cleaning and feature engineering, and export the modified dataset")

 # Work with the session dataset
    data = st.session_state.working_df

    # Subpage navigation
    section = st.radio(
        "Select a cleaning operation:",
        [
            "Missing Values",
            "Duplicates",
            "Data Types",
            "Categorical Tools"
        ],
        horizontal=True,
        label_visibility="collapsed"
    )

    st.divider()

  
    # 1. MISSING VALUES

    if section == "Missing Values":

        st.header("Missing Values")

        missing = data.isnull().sum()
        missing_table = pd.DataFrame({
            "Missing Values": missing,
            "Missing (%)": (missing / len(data) * 100).round(2)
        })
        missing_table = missing_table[missing_table["Missing Values"] > 0]
        missing_table = missing_table.sort_values(
            "Missing (%)", ascending=False
        )

        st.subheader("Missing Values by Column")

        if missing_table.empty:
            st.success("There are no missing values in the dataset.")
        else:
            st.dataframe(missing_table, use_container_width=True)

        st.divider()

        # Drop rows
        with st.expander("🗑️ Drop Rows with Missing Values", expanded=True):

            st.write(
                "Remove rows containing missing values in the selected columns."
            )

            row_columns = st.multiselect(
                "Select columns to check:",
                options=data.columns.tolist(),
                key="drop_row_columns"
            )

            if st.button("Drop Rows", key="drop_rows_button"):

                if not row_columns:
                    st.warning("Please select at least one column.")
                else:
                    before = len(data)

                    st.session_state.working_df = data.dropna(
                        subset=row_columns
                    ).copy()

                    removed = before - len(st.session_state.working_df)

                    st.success(f"{removed:,} rows removed successfully.")
                    st.rerun()

        # Drop columns
        with st.expander("🗑️ Drop Columns with Missing Values"):

            st.write(
                "Remove columns whose percentage of missing values exceeds the selected threshold."
            )

            threshold = st.slider(
                "Missing value threshold (%):",
                min_value=0,
                max_value=100,
                value=50,
                key="drop_column_threshold"
            )

            if st.button("Drop Columns", key="drop_columns_button"):

                missing_percent = data.isnull().mean() * 100

                columns_to_drop = missing_percent[
                    missing_percent > threshold
                ].index.tolist()

                if columns_to_drop:
                    st.session_state.working_df = data.drop(
                        columns=columns_to_drop
                    ).copy()

                    st.success(
                        f"{len(columns_to_drop)} columns removed: "
                        + ", ".join(columns_to_drop)
                    )
                    st.rerun()
                else:
                    st.info("No columns exceed this threshold.")

        # Fill missing values
        with st.expander("📝 Fill Missing Values"):

            columns_with_missing = data.columns[
                data.isnull().any()
            ].tolist()

            if not columns_with_missing:
                st.success("There are no missing values to fill.")
            else:
                selected_column = st.selectbox(
                    "Select column to fill missing values:",
                    columns_with_missing,
                    key="fill_column"
                )

                method = st.selectbox(
                    "Select filling method:",
                    [
                        "Constant Value",
                        "Mode",
                        "Most frequent (Categorical)",
                        "Forward Fill",
                        "Backward Fill"
                    ],
                    key="fill_method"
                )

                if method == "Constant Value":
                    constant_value = st.text_input(
                        "Enter constant value:",
                        value="Unknown",
                        key="constant_value"
                    )

                if st.button("Fill Missing Values", key="fill_button"):

                    new_data = data.copy()
                    new_data[selected_column] = new_data[selected_column].astype("string")

                    if method == "Constant Value":
                        new_data[selected_column] = (
                            new_data[selected_column].fillna(constant_value)
                        )

                    elif method in [
                        "Mode",
                        "Most frequent (Categorical)"
                    ]:
                        mode_values = new_data[selected_column].mode(
                            dropna=True
                        )

                        if len(mode_values) > 0:
                            new_data[selected_column] = (
                                new_data[selected_column].fillna(
                                    mode_values.iloc[0]
                                )
                            )
                        else:
                            st.warning(
                                "Cannot calculate the mode: "
                                "the column contains only missing values."
                            )
                            st.stop()

                    elif method == "Forward Fill":
                        new_data[selected_column] = (
                            new_data[selected_column].ffill()
                        )

                    elif method == "Backward Fill":
                        new_data[selected_column] = (
                            new_data[selected_column].bfill()
                        )

                    st.session_state.working_df = new_data
                    st.success("Missing values filled successfully.")
                    st.rerun()


    # 2. DUPLICATES

    elif section == "Duplicates":

        st.header("Duplicate Detection & Removal")

        st.warning(
            "Important: Repeated Animal IDs do not necessarily indicate "
            "duplicate records. The same animal may have visited the shelter "
            "multiple times. Avoid removing records based on Animal ID alone."
        )

        duplicate_mode = st.radio(
            "Select duplicate detection mode:",
            ["Full row duplicates", "By selected columns"],
            horizontal=True,
            key="duplicate_mode"
        )

        if duplicate_mode == "Full row duplicates":
            duplicate_columns = data.columns.tolist()
        else:
            duplicate_columns = st.multiselect(
                "Select columns to identify duplicates:",
                data.columns.tolist(),
                key="duplicate_columns"
            )

        keep_option = st.selectbox(
            "Keep:",
            ["first", "last"],
            key="duplicate_keep"
        )

        if duplicate_mode == "By selected columns" and not duplicate_columns:
            st.info("Please select at least one column.")
        else:
            duplicate_mask = data.duplicated(
                subset=duplicate_columns,
                keep=False
            )

            duplicate_rows = data.loc[duplicate_mask]

            duplicate_count = data.duplicated(
                subset=duplicate_columns,
                keep=keep_option
            ).sum()

            st.metric("Duplicate rows detected", f"{duplicate_count:,}")

            if not duplicate_rows.empty:
                if st.checkbox("Show duplicate rows", key="show_duplicates"):
                    st.dataframe(
                        duplicate_rows,
                        use_container_width=True,
                        height=300
                    )

                st.divider()

                st.write(
                    "You can remove the detected duplicates from the "
                    "working dataset. This action cannot be undone except "
                    "by resetting the dataset."
                )

                if st.button("Remove Duplicates", key="remove_duplicates"):

                    before = len(data)

                    st.session_state.working_df = data.drop_duplicates(
                        subset=duplicate_columns,
                        keep=keep_option
                    ).copy()

                    removed = before - len(st.session_state.working_df)

                    st.success(f"{removed:,} duplicate rows removed.")
                    st.rerun()
            else:
                st.success("No duplicate records found.")


    # 3. DATA TYPES

    elif section == "Data Types":

        st.header("Data Types Conversion")

        st.write("Convert selected columns into the required data type.")

        type_table = pd.DataFrame({
            "Column": data.columns,
            "Current Data Type": data.dtypes.astype(str).values
        })

        st.dataframe(type_table, use_container_width=True)

        selected_columns = st.multiselect(
            "Select columns:",
            data.columns.tolist(),
            key="type_columns"
        )

        conversion_type = st.selectbox(
            "Convert to:",
            ["Numeric", "Text", "Datetime", "Category"],
            key="conversion_type"
        )

        if st.button("Apply Type Conversion", key="convert_types"):

            if not selected_columns:
                st.warning("Please select at least one column.")
            else:
                new_data = data.copy()

                try:
                    for column in selected_columns:

                        if conversion_type == "Numeric":
                            new_data[column] = pd.to_numeric(
                                new_data[column], errors="coerce"
                            )

                        elif conversion_type == "Text":
                            new_data[column] = (
                                new_data[column].astype("string")
                            )

                        elif conversion_type == "Datetime":
                            new_data[column] = pd.to_datetime(
                                new_data[column], errors="coerce"
                            )

                        elif conversion_type == "Category":
                            new_data[column] = (
                                new_data[column].astype("category")
                            )

                    st.session_state.working_df = new_data
                    st.success("Data types converted successfully.")
                    st.rerun()

                except Exception as e:
                    st.error(f"Conversion failed: {e}")


    # 4. CATEGORICAL TOOLS

    elif section == "Categorical Tools":

        st.header("Categorical Data Tools")

        categorical_columns = data.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()

        if not categorical_columns:
            st.info("No categorical columns available.")
        else:

            # Standardization
            with st.expander("🔤 Category Standardization"):

                st.write(
                    "Standardize text formatting to avoid inconsistent "
                    "category labels."
                )

                selected_column = st.selectbox(
                    "Select categorical column:",
                    categorical_columns,
                    key="standardize_column"
                )

                text_format = st.selectbox(
                    "Choose standardization format:",
                    ["UPPERCASE", "lowercase", "Title Case"]
                )

                if st.button(
                    "Apply Standardization",
                    key="standardize_button"
                ):

                    new_data = data.copy()

                    if text_format == "UPPERCASE":
                        new_data[selected_column] = (
                            new_data[selected_column].str.strip().str.upper()
                        )

                    elif text_format == "lowercase":
                        new_data[selected_column] = (
                            new_data[selected_column].str.strip().str.lower()
                        )

                    else:
                        new_data[selected_column] = (
                            new_data[selected_column].str.strip().str.title()
                        )

                    st.session_state.working_df = new_data
                    st.success("Categories standardized successfully.")
                    st.rerun()

            # One-hot encoding
            with st.expander("🔢 One-Hot Encoding"):

                st.write(
                    "Convert categorical variables into binary columns."
                )

                encoding_columns = st.multiselect(
                    "Select columns to encode:",
                    categorical_columns,
                    key="encoding_columns"
                )

                if st.button("Apply One-Hot Encoding", key="encoding_button"):

                    if not encoding_columns:
                        st.warning("Please select at least one column.")
                    else:
                        new_data = pd.get_dummies(
                            data,
                            columns=encoding_columns,
                            dtype=int
                        )

                        st.session_state.working_df = new_data
                        st.success("One-hot encoding applied successfully.")
                        st.rerun()

            # Rare category grouping
            with st.expander("📊 Rare Category Grouping"):

                selected_column = st.selectbox(
                    "Select categorical column:",
                    categorical_columns,
                    key="rare_column"
                )

                st.write("Category frequencies:")

                frequencies = (
                    data[selected_column]
                    .value_counts(normalize=True, dropna=False) * 100
                )

                frequency_table = frequencies.reset_index()
                frequency_table.columns = [
                    selected_column, "Frequency (%)"
                ]

                st.dataframe(
                    frequency_table.round(2),
                    use_container_width=True
                )

                threshold = st.slider(
                    "Minimum frequency threshold (%):",
                    min_value=0.0,
                    max_value=20.0,
                    value=1.0,
                    step=0.5,
                    key="rare_threshold"
                )

                if st.button(
                    "Group Rare Categories",
                    key="rare_group_button"
                ):

                    new_data = data.copy()
                    new_data[selected_column] = new_data[selected_column].astype("string")

                    category_frequency = (
                        new_data[selected_column]
                        .value_counts(normalize=True) * 100
                    )

                    rare_categories = category_frequency[
                        category_frequency < threshold
                    ].index

                    new_data[selected_column] = (
                        new_data[selected_column].where(
                            new_data[selected_column].isna()
                            | ~new_data[selected_column].isin(rare_categories),
                            "OTHER"
                        )
                    )

                    st.session_state.working_df = new_data
                    st.success(
                        f"{len(rare_categories)} rare categories grouped."
                    )
                    st.rerun()


    # DATASET PREVIEW

    st.divider()

    st.subheader("Current Dataset Preview")

    current_data = st.session_state.working_df

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", f"{len(current_data):,}")
    col2.metric("Columns", f"{len(current_data.columns):,}")
    col3.metric(
        "Missing Values",
        f"{current_data.isnull().sum().sum():,}"
    )

    st.dataframe(
        current_data.head(10),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "Download Processed Dataset",
            data=current_data.to_csv(index=False).encode("utf-8"),
            file_name="processed_animal_shelter_data.csv",
            mime="text/csv"
        )

    with col2:
        if st.button("Reset to Original Dataset", key="reset_dataset"):
            st.session_state.working_df = df.copy()
            st.success("Dataset reset successfully.")
            st.rerun()


# --------------------------------------------------
# 4. Models' Training
# --------------------------------------------------


def training_page():
    st.title("Models' Training")
    st.info("Here you can review the ML algorithms' training performed.")

    # 1. PREDICTION TASK

    st.subheader("What are we trying to predict?")

    st.info(
        "**Predicting an animal's shelter outcome (Outcome Type) using its characteristics and information available at intake.**\n\n"
    )

    st.write("The models predict one of seven possible outcomes:")

    outcome_names = [
        "ADOPTION", "RESCUE", "EUTHANASIA", "TRANSFER",
        "RETURN TO OWNER", "DIED", "OTHER"
    ]

    outcome_cols = st.columns(4)

    for i, outcome in enumerate(outcome_names):
        with outcome_cols[i % 4]:
            st.markdown(
                f"""
                <div style="
                    background-color: #E8F4F2;
                    padding: 10px;
                    border-radius: 8px;
                    text-align: center;
                    margin-bottom: 8px;
                    color: #246F68;
                    font-weight: 600;
                ">
                    {outcome}
                </div>
                """,
                unsafe_allow_html=True
            )

    st.caption(
        "Predictions are based on intake characteristics such as "
        "animal type, sex, colour, intake condition, intake type, "
        "intake subtype, age and intake month."
    )

    st.divider()

    st.warning(
    "**Important — Model training conditions:** "
    "The three models were trained in the Jupyter Notebook using "
    "the original Animal Shelter dataset and a fixed preprocessing "
    "pipeline. Changes made in the Data Preprocessing page do not "
    "automatically retrain or update these saved models. "
    "Their predictions therefore use the preprocessing steps "
    "and feature structure established during model training."
)

    # 2. ALGORITHMS

    st.subheader("Machine Learning Algorithms")

    model_information = {
        "Logistic Regression": {
            "icon": "📈",
            "type": "Linear classification",
            "description": (
                "Logistic Regression estimates the probability of each "
                "possible outcome using a mathematical relationship "
                "between the input features and the target classes."
            ),
            "how": (
                "It calculates class probabilities and selects the "
                "outcome with the highest predicted probability."
            ),
            "purpose": (
                "Used as a baseline model to understand how well a "
                "relatively simple classification algorithm performs."
            ),
            "parameters": "C = 1; class_weight = 'balanced'",
            "cv_f1": 0.4582
        },

        "Decision Tree": {
            "icon": "🌳",
            "type": "Tree-based classification",
            "description": (
                "A Decision Tree makes predictions by dividing the data "
                "into smaller groups using a sequence of decision rules."
            ),
            "how": (
                "It follows branches based on feature values until it "
                "reaches a final class prediction."
            ),
            "purpose": (
                "Captures non-linear relationships and interactions "
                "between animal characteristics and shelter outcomes."
            ),
            "parameters": "max_depth = 10; min_samples_leaf = 2",
            "cv_f1": 0.4906
        },

        "Random Forest": {
            "icon": "🌲",
            "type": "Ensemble classification",
            "description": (
                "Random Forest combines predictions from multiple "
                "Decision Trees to produce a more robust result."
            ),
            "how": (
                "Each tree makes a prediction, and the forest combines "
                "their results to select the most likely outcome."
            ),
            "purpose": (
                "Captures more complex patterns while reducing the "
                "dependence on a single decision tree."
            ),
            "parameters": "n_estimators = 150; max_depth = 20; min_samples_leaf = 1",
            "cv_f1": 0.5115
        }
    }

    selected_model = st.selectbox(
        "Explore an algorithm:",
        list(model_information.keys())
    )

    info = model_information[selected_model]

    st.markdown(
        f"""
        <div style="
            background-color: #E8F4F2;
            padding: 20px;
            border-radius: 12px;
            border-left: 5px solid #269B8B;
        ">
            <h3 style="color: #246F68;">
                {info['icon']} {selected_model}
            </h3>
            <p style="color: #246F68; font-weight: 600;">
                {info['type']}
            </p>
            <p>{info['description']}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("#### How does it work?")
    st.write(info["how"])

    st.markdown("#### Why did we use it?")
    st.write(info["purpose"])

    st.markdown("#### Selected hyperparameters")
    st.code(info["parameters"])

    st.metric(
        "Best cross-validation Macro F1",
        f"{info['cv_f1']:.4f}"
    )

    st.caption(
        "Hyperparameters were selected using GridSearchCV "
        "with 5-fold stratified cross-validation."
    )

    st.divider()


    # 3. MODEL COMPARISON

    st.subheader("Model Comparison")

    st.write(
        "The algorithms were evaluated using five performance "
        "metrics to compare their classification ability."
    )

    # Explain evaluation metrics
    with st.expander("Understanding the evaluation metrics", expanded=True):

        st.markdown("""
        | Metric | What it measures |
        |---|---|
        | **Accuracy** | Percentage of all predictions that are correct. |
        | **Macro Precision** | Average precision across all classes, treating each class equally. |
        | **Macro Recall** | Average recall across all classes, treating each class equally. |
        | **Macro F1-score** | Harmonic mean of macro precision and macro recall. |
        | **Macro ROC-AUC** | Measures how well the model distinguishes between classes across different probability thresholds. |
        """)

        st.markdown("""
        **Why was Macro F1-score selected as the main comparison metric?**

        The dataset contains imbalanced outcome classes, meaning some
        outcomes occur much more frequently than others. Accuracy alone
        may therefore hide poor performance on less common classes.

        Macro F1 calculates the F1-score separately for each class and
        gives every class equal importance. This makes it more suitable
        for comparing models when performance across all seven outcome
        categories matters.
        """)

    # Cross-validation results
    comparison = pd.DataFrame({
        "Algorithm": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ],
        "Accuracy": [0.4947, 0.5791, 0.6008],
        "Macro Precision": [0.4702, 0.5174, 0.5536],
        "Macro Recall": [0.4930, 0.4907, 0.5067],
        "Macro F1-score": [0.4582, 0.4906, 0.5115],
        "Macro ROC-AUC": [0.8441, 0.8447, 0.8699]
    })

    st.markdown("#### Cross-validation performance")

    st.caption(
        "Results obtained using 5-fold stratified cross-validation."
    )

    st.dataframe(
        comparison.style.format({
            "Accuracy": "{:.4f}",
            "Macro Precision": "{:.4f}",
            "Macro Recall": "{:.4f}",
            "Macro F1-score": "{:.4f}",
            "Macro ROC-AUC": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # Macro F1 comparison chart
    st.markdown("#### Main comparison: Macro F1-score")

    fig = px.bar(
        comparison,
        x="Algorithm",
        y="Macro F1-score",
        color="Algorithm",
        text="Macro F1-score",
        color_discrete_sequence=[
            "#8CCFC3", "#4E9FAD", "#287C83"
        ],
        title="Cross-validation Macro F1-score"
    )

    fig.update_traces(
        texttemplate="%{text:.4f}",
        textposition="outside"
    )

    fig.update_layout(
        showlegend=False,
        yaxis_range=[0, 0.65],
        yaxis_title="Macro F1-score",
        xaxis_title="",
        plot_bgcolor="white",
        paper_bgcolor="white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success(
        "**Best overall model: Random Forest** — it achieved "
        "the highest cross-validation Macro F1-score (0.5115) "
        "among the three algorithms."
    )


# --------------------------------------------------
# 5. Models' Evaluation and Prediction
# --------------------------------------------------

def evaluation_page():
    st.title("Models' Evaluation and Prediction")
    st.info("Here you can evaluate and compare the performance of selected machine learning models.")

     # Check that models and test data are available
    if test_data is None:
        st.warning(
            "Test data was not found. Please save X_test and y_test "
            "as test_data.pkl in the models folder."
        )
        return

    if not models:
        st.warning(
            "No trained models were found. Please check the models folder."
        )
        return

    X_test = test_data["X_test"]
    y_test = test_data["y_test"]


    # 1. ALGORITHM SELECTION

    st.subheader("Select Algorithms to Evaluate")

    selected_models = st.multiselect(
        "Choose one or more models:",
        options=list(models.keys()),
        default=list(models.keys())
    )

    if not selected_models:
        st.info("Please select at least one algorithm.")
        return

    st.caption(
        "All selected models are evaluated using the same held-out test set."
    )


    # 2. EVALUATE SELECTED MODELS

    results = {}
    predictions = {}

    for model_name in selected_models:

        model = models[model_name]

        # Generate predictions
        y_pred = model.predict(X_test)
        predictions[model_name] = y_pred

        # Calculate performance metrics
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, average="macro", zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, average="macro", zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, average="macro", zero_division=0
        )

        # Calculate multiclass ROC-AUC using predicted probabilities
        try:
            y_prob = model.predict_proba(X_test)

            roc_auc = roc_auc_score(
                y_test,
                y_prob,
                labels=model.classes_,
                multi_class="ovr",
                average="macro"
            )

        except (AttributeError, ValueError):
            roc_auc = float("nan")

        results[model_name] = {
            "Accuracy": accuracy,
            "Macro Precision": precision,
            "Macro Recall": recall,
            "Macro F1-score": f1,
            "Macro ROC-AUC": roc_auc
        }


    # 3. PERFORMANCE COMPARISON

    st.divider()
    st.subheader("Overall Model Performance")

    results_df = pd.DataFrame(results).T
    results_df.index.name = "Algorithm"

    # Highlight the best result for each metric
    st.dataframe(
        results_df.style.format("{:.4f}").highlight_max(
            axis=0,
            color="#D9F0EA"
        ),
        use_container_width=True
    )

    # Display key metrics for the best selected model
    best_model_name = results_df["Macro F1-score"].idxmax()
    best_f1 = results_df.loc[best_model_name, "Macro F1-score"]

    col1, col2 = st.columns(2)

    col1.metric("Best out of selected models", best_model_name)
    col2.metric("Highest Macro F1-score", f"{best_f1:.4f}")


    # 4. CONFUSION MATRIX

    st.divider()
    st.subheader("Confusion Matrix")

    st.write(
        "The confusion matrix shows how actual outcomes compare "
        "with the outcomes predicted by each model."
    )

    confusion_model = st.selectbox(
        "Select model for confusion matrix:",
        selected_models,
        key="confusion_model"
    )

    display_type = st.radio(
        "Display format:",
        ["Percentages", "Number of predictions"],
        horizontal=True
    )

    selected_pipeline = models[confusion_model]
    class_labels = selected_pipeline.classes_

    cm = confusion_matrix(
        y_test,
        predictions[confusion_model],
        labels=class_labels,
        normalize="true" if display_type == "Percentages" else None
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt=".1%" if display_type == "Percentages" else "d",
        cmap="GnBu",
        xticklabels=class_labels,
        yticklabels=class_labels,
        linewidths=0.5,
        ax=ax
    )

    ax.set_xlabel("Predicted Outcome")
    ax.set_ylabel("Actual Outcome")
    ax.set_title(f"{confusion_model} - Confusion Matrix")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Rows represent actual outcomes and columns represent "
        "predicted outcomes. The diagonal shows correct predictions. "
        "In percentage mode, each row sums to 100%."
    )


    # 5. CLASS-LEVEL PERFORMANCE

    st.divider()
    st.subheader("Performance by Outcome Category")

    class_model = st.selectbox(
        "Select model for class-level analysis:",
        selected_models,
        key="class_model"
    )

    report = classification_report(
        y_test,
        predictions[class_model],
        labels=models[class_model].classes_,
        output_dict=True,
        zero_division=0
    )

    class_report = pd.DataFrame(report).T

    # Keep only the individual outcome categories
    class_report = class_report.loc[
        list(models[class_model].classes_),
        ["precision", "recall", "f1-score", "support"]
    ]

    class_report.columns = [
        "Precision", "Recall", "F1-score", "Support"
    ]

    st.dataframe(
        class_report.style.format({
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1-score": "{:.3f}",
            "Support": "{:.0f}"
        }),
        use_container_width=True
    )

    # Class-level F1 chart
    class_chart = class_report.reset_index()
    class_chart = class_chart.rename(columns={"index": "Outcome"})

    fig = px.bar(
        class_chart,
        x="Outcome",
        y="F1-score",
        color="F1-score",
        color_continuous_scale=["#B9E3DB", "#287C83"],
        text="F1-score",
        title=f"{class_model}: F1-score by Outcome"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_range=[0, 1],
        yaxis_title="F1-score",
        xaxis_title="",
        plot_bgcolor="white",
        paper_bgcolor="white",
        coloraxis_showscale=False
    )

    st.plotly_chart(fig, use_container_width=True)


    # 6. AUTOMATIC PERFORMANCE ASSESSMENT

    st.divider()
    st.subheader("Model Assessment")

    selected_f1 = results_df.loc[
        class_model, "Macro F1-score"
    ]

    weakest_class = class_report["Recall"].idxmin()
    weakest_recall = class_report.loc[weakest_class, "Recall"]

    strongest_class = class_report["F1-score"].idxmax()
    strongest_f1 = class_report.loc[strongest_class, "F1-score"]

    st.markdown(
        f"""
        **{class_model} — Evaluation summary**

        - **Overall Macro F1-score:** {selected_f1:.3f}
        - **Best-performing outcome:** {strongest_class} 
          (F1-score: {strongest_f1:.3f})
        - **Lowest-recall outcome:** {weakest_class}
          (Recall: {weakest_recall:.3f})
        """
    )

    st.info(
        "A low recall means that the model misses a larger proportion "
        "of actual cases belonging to that outcome category. "
        "This is particularly important when assessing less frequent "
        "shelter outcomes."
    )

    st.caption(
        "All evaluation results are based on the original held-out "
        "test dataset. They are not affected by changes made in the "
        "Data Preprocessing page."
    )


# --------------------------------------------------
# 6. Navigation menu
# --------------------------------------------------

dashboard = st.Page(
    dashboard_page,
    title="Dashboard",
    icon=":material/dashboard:",
    default=True
)

exploration = st.Page(
    exploration_page,
    title="Data Exploration (EDA)",
    icon=":material/bar_chart:"
)

preprocessing = st.Page(
    preprocessing_page,
    title="Data Preprocessing",
    icon=":material/tune:"
)

training = st.Page(
    training_page,
    title="Models' Training",
    icon=":material/model_training:"
)

evaluation = st.Page(
    evaluation_page,
    title="Models' Evaluation and Prediction",
    icon=":material/analytics:"
)


# --------------------------------------------------
# 7. Run the application
# --------------------------------------------------

pg = st.navigation([
    dashboard,
    exploration,
    preprocessing,
    training,
    evaluation
])

pg.run()

