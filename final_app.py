import streamlit as st
import joblib
from budget import ROOT, MODEL, CATEGORIES, choices, inputs

st.set_page_config(page_title="Budget Check | CSC649", layout="wide")
st.markdown("""<style>
.block-container{max-width:1340px;padding-top:3rem}
div[data-testid="stMetric"]{background:#edf6f5;color:#103c43;border-radius:12px;padding:12px 18px}
div[data-testid="stMetric"] *{color:#103c43}
button[data-baseweb="tab"] p{font-weight:600}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def classifier(version):
    return joblib.load(MODEL)

st.caption("CSC649    /    STUDENT FINANCE")
st.title("Student budget & overspending")
st.write("Explore monthly spending patterns or use the first 15 days of expenses to predict a month-end budget overrun.")
eda, prediction = st.tabs(["Data Visualisation", "Classification and Prediction"])

with eda:
    a,b,c=st.columns(3)
    a.metric("Total profiles",500)
    b.metric("Eligible for prediction",456)
    c.metric("Exceeded budget · eligible","39.9%")
    groups={"Student profile":range(1,5),"Income & planning":range(5,9),
            "Spending behaviour":range(9,12),"Expenses & risk":range(12,17)}
    left,right=st.columns([2,1])
    group=left.selectbox("Explore by topic",["All 16 graphs",*groups])
    width=right.radio("Graph layout",["Grid","Large"],horizontal=True)
    for title,nums in groups.items():
        if group not in ("All 16 graphs",title):
            continue
        st.subheader(title)
        size=2 if width=="Grid" else 1
        for pos,i in enumerate(nums):
            if pos%size==0:
                cols=st.columns(size)
            with cols[pos%size].container(border=True):
                st.image(str(ROOT/"graphs"/f"{i:02}.png"),width="stretch")

with prediction:
    st.subheader("Will spending exceed the monthly budget?")
    st.caption("Enter amounts in whole RM. The example values can be changed. Include each payment only once.")
    left,right=st.columns(2,gap="large")
    with left:
        st.markdown("#### Budget & habits")
        budget=st.number_input("Q8 · Planned monthly budget (RM)",0,100000,1000)
        habits=[st.selectbox(f"Q{q} · {label}",choices(q),index=i)
                for q,label,i in zip(range(9,13),["How often do you plan a budget?","How often do you track expenses?","How often do you make impulse purchases?","How often do you eat out?"],[1,1,2,2])]
    with right:
        st.markdown("#### Expenses on days 1–15")
        costs=[st.number_input(f"Q{i+14} · {k} (RM)",0,100000,v)
               for i,(k,v) in enumerate(zip(CATEGORIES,[180,200,50,30,35,60]))]
    total=sum(costs)
    a,b,c=st.columns(3)
    a.metric("Total spending",f"RM {total:,}")
    b.metric("Q13 · Budget used",f"{total/budget:.1%}" if budget else "—")
    c.metric("Remaining budget",f"RM {budget-total:,}" if budget else "—")
    if not budget:
        st.info("Set a positive monthly budget to classify.")
    elif total>budget:
        st.warning("Already over budget. Early prediction applies only while spending is within budget.")
    if st.button("Classify",type="primary",disabled=not budget or total>budget):
        model=classifier(MODEL.stat().st_mtime_ns)
        x=inputs(budget,costs,habits)
        over=bool(model.predict(x)[0])
        score=model.predict_proba(x)[0,1]
        if over:
            st.warning("**Prediction · Likely to exceed budget** — Early warning for the end of this month.")
        else:
            st.success("**Prediction · Likely to stay within budget** — No early warning at this threshold.")
        st.write(f"Model score **{score:.3f}**   ·   Warning threshold **{model.threshold:.2f}**")
        st.caption("Logistic regression · This score has not been validated as a real-world probability.")
