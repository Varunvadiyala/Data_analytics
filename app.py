"""Ask-Your-Orders: a Streamlit app for weekly production-order planning.

Part 1 (no API key needed): load the orders, classify them, show a weekly planning view.
Part 2 (optional): ask questions in plain English; an LLM writes pandas code to answer.
"""
import builtins
import os
import re
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).parent / "data"
# Groq free tier (OpenAI-compatible). Check console.groq.com/docs/models if the model name stops working.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"
KEY_NAME = "GROQ_API_KEY"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]

st.set_page_config(page_title="Ask Your Orders", layout="wide")


# ---------------------------------------------------------------- loading
@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "synthetic_orders.csv")
    lookup = pd.read_csv(DATA_DIR / "sku_subcategory_lookup.csv")

    # 1. Fix types and clean text
    df["Planned Delivery Date"] = pd.to_datetime(df["Planned Delivery Date"])
    df["Completion Date"] = pd.to_datetime(df["Completion Date"])
    df["Item (child)"] = df["Item (child)"].str.strip()
    df["Item (child) (child)"] = df["Item (child) (child)"].str.strip()
    df["Quantity Scrapped"] = df["Quantity Scrapped"].fillna(0)

    # 2. Product type rule: SR + "PAN" -> Shower Pan, SR without PAN -> Custom Pan, TR + "TUB" -> Tub
    item = df["Item (child)"].str.upper()
    desc = df["Item (child) (child)"].str.upper()
    df["Product Type"] = np.select(
        [
            item.str.startswith("SR") & desc.str.contains("PAN"),
            item.str.startswith("SR"),
            item.str.startswith("TR") & desc.str.contains("TUB"),
        ],
        ["Shower Pan", "Custom Pan", "Tub"],
        default="Other",
    )

    # 3. Subcategory: the longest matching "Item starts" prefix wins
    prefixes = sorted(lookup["Item starts"], key=len, reverse=True)
    names = dict(zip(lookup["Item starts"], lookup["Subcategory name"]))

    def find_subcategory(code: str) -> str:
        code = code.upper()
        for p in prefixes:
            if code.startswith(p.upper()):
                return names[p].strip()
        return "UNMAPPED"

    df["Subcategory"] = df["Item (child)"].map(find_subcategory)
    df["Weekday"] = df["Planned Delivery Date"].dt.day_name().str[:3]
    return df


# ---------------------------------------------------------------- AI question box
BANNED = ["import", "open(", "exec", "eval", "__", "os.", "sys.", "subprocess", "input(",
          "getattr", "setattr", "globals", "locals", "compile", "read_csv", "to_csv", "to_excel"]
SAFE_BUILTINS = {n: getattr(builtins, n)
                 for n in ["len", "range", "sum", "min", "max", "sorted", "round", "abs", "list",
                           "dict", "set", "str", "int", "float", "enumerate", "zip", "any", "all",
                           "tuple", "bool"]}


def get_api_key():
    key = os.environ.get(KEY_NAME)
    if key:
        return key
    try:  # Streamlit Cloud stores secrets here
        return st.secrets[KEY_NAME]
    except Exception:
        return None


def make_prompt(df: pd.DataFrame, question: str) -> str:
    return f"""You analyze a pandas DataFrame named `df` of production orders.
Columns and types:
{df.dtypes.to_string()}

Sample rows:
{df.head(3).to_string()}

Product Type values: {sorted(df['Product Type'].unique())}
Subcategory values: {sorted(df['Subcategory'].unique())}
Order Status values: {sorted(df['Order Status'].unique())}
Dates in 'Planned Delivery Date' run from {df['Planned Delivery Date'].min().date()} to {df['Planned Delivery Date'].max().date()}.
'Quantity Ordered' is the number of units. Count units with sum of 'Quantity Ordered', count orders with len or nunique of 'Production Order'.

Question: {question}

Write Python using only pandas (`pd`) and `df`. Do not import anything or read files.
Store the final answer in a variable named `result` (a number, string, Series, or DataFrame).
Return only the code inside one ```python block."""


def ask_llm(df: pd.DataFrame, question: str) -> str:
    from openai import OpenAI  # Groq uses the OpenAI-style interface

    client = OpenAI(api_key=get_api_key(), base_url=GROQ_BASE_URL)
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=1000,
        messages=[{"role": "user", "content": make_prompt(df, question)}],
    )
    text = resp.choices[0].message.content
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    return (match.group(1) if match else text).strip()


def run_code(code: str, df: pd.DataFrame):
    lowered = code.lower()
    for word in BANNED:
        if word in lowered:
            raise ValueError(f"Blocked: generated code contains '{word}'")
    scope = {"df": df.copy(), "pd": pd}
    exec(code, {"__builtins__": SAFE_BUILTINS}, scope)  # restricted, but still: local use only
    return scope.get("result")


# ---------------------------------------------------------------- page
df = load_data()
st.title("Ask Your Orders")
st.caption("Synthetic production-order data. Weekly planning view plus plain-English questions.")

# default week = the week after the latest finished order
finished = df[df["Order Status"].isin(["Completed", "Closed"])]["Planned Delivery Date"].max()
default_monday = finished + timedelta(days=(7 - finished.weekday()) % 7 or 7)

with st.sidebar:
    st.header("Filters")
    picked = st.date_input("Pick any day in the week", value=default_monday.date())
    sites = st.multiselect("Site", sorted(df["Site"].unique()), default=sorted(df["Site"].unique()))
    measure = st.radio("Measure", ["Units (Quantity Ordered)", "Number of orders"])

monday = pd.Timestamp(picked) - timedelta(days=pd.Timestamp(picked).weekday())
friday = monday + timedelta(days=4)
week = df[(df["Planned Delivery Date"].between(monday, friday)) & (df["Site"].isin(sites))].copy()

st.subheader(f"Week of {monday:%b %d, %Y} to {friday:%b %d, %Y}")

if week.empty:
    st.warning("No orders in that week. Pick another date.")
else:
    value_col = "Quantity Ordered" if measure.startswith("Units") else "Production Order"
    agg = "sum" if value_col == "Quantity Ordered" else "nunique"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Orders", f"{week['Production Order'].nunique():,}")
    c2.metric("Units", f"{week['Quantity Ordered'].sum():,}")
    c3.metric("Pans (shower + custom)", f"{week.loc[week['Product Type'].isin(['Shower Pan', 'Custom Pan']), 'Quantity Ordered'].sum():,}")
    c4.metric("Tubs", f"{week.loc[week['Product Type'] == 'Tub', 'Quantity Ordered'].sum():,}")

    # Chart: product type by day
    by_type = (week.pivot_table(index="Weekday", columns="Product Type", values=value_col,
                                aggfunc=agg, fill_value=0)
               .reindex(DAYS).fillna(0))
    st.markdown("**By day and product type**")
    st.bar_chart(by_type)

    # Table: subcategory by day (what the foaming team plans from)
    by_sub = (week.pivot_table(index=["Product Type", "Subcategory"], columns="Weekday",
                               values=value_col, aggfunc=agg, fill_value=0)
              .reindex(columns=DAYS, fill_value=0))
    by_sub["Week total"] = by_sub.sum(axis=1)
    by_sub = by_sub.sort_values("Week total", ascending=False)
    st.markdown("**By subcategory and day**")
    st.dataframe(by_sub, width="stretch")
    st.download_button("Download this table (CSV)", by_sub.to_csv().encode(), "weekly_plan.csv", "text/csv")

    with st.expander("Show the raw orders for this week"):
        st.dataframe(week.drop(columns=["Weekday"]), width="stretch")

# ---------------------------------------------------------------- questions
st.divider()
st.subheader("Ask a question about all the orders")
if not get_api_key():
    st.info("The question box is off because no API key is set. See Step 5 in the setup guide. "
            "Everything above works without one.")
else:
    st.caption("Examples: Which day next week has the most custom pans? "
               "How many tubs were scrapped in 2026? Top 5 subcategories by units last month.")
    q = st.text_input("Your question")
    if q:
        try:
            with st.spinner("Thinking..."):
                code = ask_llm(df, q)
            st.markdown("**Code the AI wrote (check it):**")
            st.code(code, language="python")
            answer = run_code(code, df)
            st.markdown("**Answer**")
            if isinstance(answer, (pd.DataFrame, pd.Series)):
                st.dataframe(answer, width="stretch")
            else:
                st.write(answer)
        except Exception as e:
            st.error(f"Could not answer that: {e}")
