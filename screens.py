import streamlit as st
from budget import ROOT, MODEL, CATEGORIES, choices, inputs
import pandas as pd, joblib


@st.cache_resource
def load_model(modified):
    return joblib.load(MODEL)


@st.cache_data
def load_data(modified):
    return pd.read_csv(ROOT / "data/cleaned_data.csv")


def header(section):
    st.set_page_config(page_title="Budget Check · CSC649", layout="wide")
    st.caption("CSC649    /    STUDENT FINANCE    /    " + section)
    st.title("Budget Check")
    st.caption(
        "Day 15  ·  Malaysian ringgit  ·  Classroom prototype"
    )


def predictor():
    model = load_model(MODEL.stat().st_mtime_ns)
    st.session_state.setdefault("history", [])
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        with st.form("check"):
            st.subheader("First 15 days")
            st.caption(
                "Edit the example amounts. Include only payments already made, once per category."
            )
            budget = st.number_input("Planned monthly budget (RM)", 0, 100000, 1000)
            cols = st.columns(2)
            costs = [
                cols[i % 2].number_input(k, 0, 100000, v)
                for i, (k, v) in enumerate(zip(CATEGORIES, [180, 200, 50, 30, 35, 60]))
            ]
            st.markdown("**Spending habits**")
            habits = [
                st.selectbox(label, choices(q), index=i)
                for label, q, i in zip(
                    [
                        "Budget planning",
                        "Expense tracking",
                        "Impulse purchases",
                        "Eating out",
                    ],
                    range(9, 13),
                    [1, 1, 2, 2],
                )
            ]
            submit = st.form_submit_button("Check budget & save", type="primary")
    if submit:
        total = sum(costs)
        score = None
        if not budget:
            status = "No fixed budget"
        elif total > budget:
            status = "Already over budget"
        else:
            x = inputs(budget, costs, habits)
            score = float(model.predict_proba(x)[0, 1])
            status = "Early warning" if model.predict(x)[0] else "Below alert threshold"
        st.session_state.history.append(
            {
                "Check": len(st.session_state.history) + 1,
                "Budget": budget,
                "Spent": total,
                "Balance": budget - total if budget else None,
                "Result": status,
                "Score": score,
                **dict(zip(CATEGORIES, costs)),
                **dict(zip(["Planning", "Tracking", "Impulse", "Dining"], habits)),
            }
        )
    with right:
        with st.container(border=True):
            st.subheader("Last saved check")
            if not st.session_state.history:
                st.info("Submit the form to see your balance and month-end warning.")
            else:
                r = st.session_state.history[-1]
                a, b = st.columns(2)
                a.metric("Spent", f"RM {r['Spent']:,}")
                b.metric("Remaining", f"RM {r['Balance']:,}" if r["Budget"] else "—")
                if r["Budget"]:
                    ratio = r["Spent"] / r["Budget"]
                    st.progress(min(1.0, ratio), text=f"{ratio:.1%} of budget used")
                if r["Score"] is None:
                    st.warning(r["Result"] + " · No prediction issued.")
                else:
                    (st.warning if r["Result"] == "Early warning" else st.success)(
                        r["Result"]
                    )
                    st.metric("Model score", f"{r['Score']:.3f}")
                    st.caption(
                        "Alert at 0.40 or higher. The score is not a verified probability for real students."
                    )
                    st.write(
                        "Allow for unpaid bills before dividing the remaining balance across the rest of the month."
                    )
                    st.caption(
                        "Amounts are converted to survey bands for the model. The balance uses the exact amounts entered."
                    )
        st.caption(
            "Each check is a separate snapshot. Editing the form does not change the last saved check."
        )
    st.subheader("Session history")
    if st.session_state.history:
        h = pd.DataFrame(st.session_state.history)
        st.dataframe(h.iloc[::-1], hide_index=True)
        a, b = st.columns(2)
        a.download_button(
            "Download checks (CSV)",
            h.to_csv(index=False).encode("utf-8-sig"),
            "budget_checks.csv",
            "text/csv",
        )
        if b.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("Checks are kept in this browser session only.")


def dashboard():
    d = load_data((ROOT / "data/cleaned_data.csv").stat().st_mtime_ns)
    st.sidebar.header("Dashboard filters")
    st.sidebar.caption("Filters apply only to the dashboard.")
    sex = st.sidebar.radio("Gender", ["All", "Female", "Male"])
    homes = st.sidebar.multiselect("Accommodation", choices(5), default=choices(5))
    lo, hi = st.sidebar.slider("Day-15 usage bands (%)", 0, 100, (0, 100), 25)
    bands = choices(13)[:4][lo // 25 : hi // 25]
    z = d[d.Q5.isin(homes) & d.Q13.isin(bands)]
    if sex != "All":
        z = z[z.Q2 == sex]
    st.sidebar.caption(f"{len(z)} of {len(d)} eligible profiles")
    if not len(z):
        st.info("No matching profiles. Select accommodation and widen the usage range.")
        return
    a, b, c = st.tabs(["Overview", "Spending patterns", "Data explorer"])
    with a:
        m, n, o = st.columns(3)
        m.metric("Profiles", len(z))
        n.metric("Exceeded budget", int(z.Q20.sum()))
        o.metric("Overspending rate", f"{z.Q20.mean():.1%}")
        st.subheader("Planned monthly budget")
        st.bar_chart(
            z.Q8.value_counts()
            .reindex(choices(8)[:6], fill_value=0)
            .rename("Profiles"),
            color="#00786A",
        )
    with b:
        st.subheader("Month-end overspending by day-15 usage")
        t = z.groupby("Q13").Q20.agg(["size", "sum", "mean"]).reindex(bands).dropna()
        t.columns = ["Profiles", "Exceeded", "Rate"]
        st.bar_chart((100 * t.Rate).rename("Overspending (%)"), color="#096C89")
        st.dataframe(
            t.style.format(
                {"Rate": "{:.1%}", "Profiles": "{:.0f}", "Exceeded": "{:.0f}"}
            )
        )
        st.caption(
            "Small groups can produce unstable rates."
        )
        st.subheader("Impulse purchases by outcome")
        st.bar_chart(
            pd.crosstab(z.Q11, z.Q20)
            .reindex(index=choices(11), columns=[0, 1], fill_value=0)
            .rename(columns={0: "Within", 1: "Exceeded"})
        )
    with c:
        st.caption("Q20 is the final outcome. 1 = exceeded, 0 = within budget.")
        st.dataframe(z, hide_index=True)
        st.download_button(
            "Download selection",
            z.to_csv(index=False).encode("utf-8-sig"),
            "filtered_profiles.csv",
            "text/csv",
        )


def explain():
    m = load_model(MODEL.stat().st_mtime_ns)
    with st.expander("How the warning works"):
        st.write(
            "Logistic regression uses 10 standardised inputs. Positive coefficients raise the score when other inputs stay constant. These associations do not establish causation."
        )
        names = m.estimator_[0].transformers_[0][2]
        st.dataframe(
            pd.DataFrame({"Input": names, "Coefficient": m.estimator_[-1].coef_[0]}),
            hide_index=True,
        )
        st.caption(
            "Q9 planning · Q10 tracking · Q11 impulsivity · Q12 dining · Q13 budget used. Other features summarise flexible spending and paid bills."
        )
        st.dataframe(
            pd.read_csv(ROOT / "results/validation.csv").round(4), hide_index=True
        )
        st.caption(
            "Original = 92 test records. Fresh = 4,592 additional eligible profiles. No real-world validation."
        )
