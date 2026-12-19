import streamlit as st
import pandas as pd

st.set_page_config(page_title="05 · Budget basics")
st.title("My monthly budget")
name = st.text_input("Nickname", "Student")
month = st.date_input("Select a date in the budget month")
category = st.selectbox("Expense category", ["Food", "Transport", "Rent", "Other"])
budget = st.slider("Monthly budget (RM)", 100, 5000, 1000, 50)
cost = st.number_input("Expense (RM)", 0, 100000, 50)
if st.button("Calculate balance"):
    st.write(f"{name} · {month:%B %Y} · {category}")
    st.metric("Balance after this expense", f"RM {budget-cost:,}")
    if cost > budget:
        st.warning("This expense exceeds the monthly budget.")
    else:
        st.success("Within budget")
st.subheader("Preview a CSV")
f = st.file_uploader("Select an anonymised file for preview only", type="csv")
if f:
    try:
        st.dataframe(pd.read_csv(f, nrows=10))
    except (ValueError, UnicodeError) as e:
        st.error(str(e))
