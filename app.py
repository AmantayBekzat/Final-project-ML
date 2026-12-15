from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ChurnScope · Customer Churn Predictor",
                   page_icon="📞", layout="wide")


@st.cache_resource
def load_model():
    # Saved scikit-learn Pipeline: StandardScaler + KNN (k=5). Loaded once, never retrained.
    return joblib.load(Path(__file__).parent / "model.joblib")


model = load_model()

# ---------- Style ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;500;600;700;800&display=swap');

body, p, li, label, h1, h2, h3, h4, input, textarea, button p,
[data-testid="stMarkdownContainer"], [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {
    font-family: 'Montserrat', sans-serif !important;
}
.stApp {
    background: radial-gradient(circle at 12% 0%, #FBF8F1 0%, transparent 50%),
                linear-gradient(135deg, #F5F0E6 0%, #F0EADD 50%, #E8E0CF 100%);
    background-attachment: fixed;
}
.block-container {max-width: 100%; padding: 6rem 3.5rem 2rem 3.5rem;}
[data-testid="stAppDeployButton"] {display: none;}

/* ---- Header: brand left, pill navigation ---- */
[data-testid="stHeader"] {background: transparent; height: 76px;}
[data-testid="stHeader"] > div {height: 76px;}
[data-testid="stTopNav"] {padding-left: 1.75rem; align-items: center;}
[data-testid="stTopNav"]::before {
    content: "CHURNSCOPE"; font-family: 'Montserrat', sans-serif; font-weight: 800;
    font-size: 1rem; letter-spacing: .18em; color: #1B2433; margin-right: 3rem;
    align-self: center; white-space: nowrap;
}
[data-testid="stTopNavLinkContainer"] {margin: 0 2px;}
[data-testid="stTopNavLink"] {
    background: rgba(255, 255, 255, .55) !important; border-radius: 999px !important;
    padding: 9px 20px !important; border: 1px solid rgba(31, 58, 95, .15) !important;
    backdrop-filter: blur(6px);
}
[data-testid="stTopNavLink"] p {
    font-size: .78rem !important; font-weight: 600 !important; letter-spacing: .1em;
    text-transform: uppercase; color: #3A4352 !important;
}
[data-testid="stTopNavLink"]:hover {background: rgba(255, 255, 255, .85) !important;}
[data-testid="stTopNavLink"][aria-current="page"] {background: #1F3A5F !important; border-color: #1F3A5F !important;}
[data-testid="stTopNavLink"][aria-current="page"] p {color: #FFFFFF !important;}

/* ---- Glass cards (st.container with key card_*) ---- */
[class*="st-key-card"] {
    background: rgba(255, 255, 255, .55);
    border: 1px solid rgba(255, 255, 255, .85); border-radius: 28px;
    box-shadow: 0 24px 50px rgba(60, 50, 30, .10); backdrop-filter: blur(14px);
    padding: 36px 40px; margin-bottom: 26px;
}

/* ---- Typography ---- */
.eyebrow {font-size: .74rem; font-weight: 700; letter-spacing: .2em; text-transform: uppercase;
          color: #4A6385; margin-bottom: 14px;}
.headline {font-size: 3.4rem; font-weight: 600; line-height: 1.05; letter-spacing: -.02em;
           color: #1B2433; margin: 0 0 18px 0;}
.lead {font-size: 1rem; line-height: 1.7; color: #4A5363; max-width: 560px; margin: 0 0 24px 0;}
.h2 {font-size: 1.15rem; font-weight: 700; color: #1B2433; margin: 4px 0 14px 0;}
.muted {color: #5A6373; font-size: .9rem; line-height: 1.6;}
.section {font-size: .72rem; font-weight: 700; letter-spacing: .2em; text-transform: uppercase;
          color: #4A6385; margin: 6px 0 12px 0;}
.tagline {text-align: center; font-size: 1.05rem; color: #3A4352; margin-top: 8px;}

/* ---- Big number block ---- */
.big-block {text-align: right;}
.big-block .num {font-size: 4.2rem; font-weight: 600; line-height: 1; color: #1B2433; letter-spacing: -.03em;}
.big-block .old {font-size: 1.5rem; color: #8E95A0; text-decoration: line-through; margin-top: 6px;}
.big-block .cap {font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: #5A6373; margin-top: 10px;}
.chips {display: flex; gap: 10px; justify-content: flex-end; margin-top: 16px; flex-wrap: wrap;}
.chip {width: 64px; height: 64px; border-radius: 50%; display: flex; flex-direction: column;
       align-items: center; justify-content: center; background: rgba(255,255,255,.75);
       border: 1px solid #DDD5C5; color: #1F3A5F; font-weight: 700; font-size: .95rem;}
.chip span {font-size: .55rem; font-weight: 600; letter-spacing: .08em; opacity: .85;}
.chip.on {background: #8C2F39; border-color: #8C2F39; color: #FFFFFF;}
.verdict {display: inline-block; padding: 7px 16px; border-radius: 999px; font-size: .75rem;
          font-weight: 700; letter-spacing: .14em; text-transform: uppercase; margin-bottom: 14px;}
.verdict.churn {background: #F3DEDF; color: #7A2530;}
.verdict.stay {background: #DDE6F0; color: #1F3A5F;}
.bar {height: 6px; background: #E8E2D5; border-radius: 6px; margin: 14px 0 0 auto; max-width: 280px;}
.bar > div {height: 6px; background: #1F3A5F; border-radius: 6px;}

/* ---- Inputs ---- */
label p {color: #3A4352 !important; font-weight: 500 !important;}
[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"], [data-baseweb="input"] {
    background: rgba(255, 255, 255, .75) !important; border: 1px solid #E1DACB !important;
    border-radius: 14px !important;
}
[data-testid="stNumberInputContainer"] [data-baseweb="input"] {border: none !important; background: transparent !important;}
[data-testid="stNumberInput"] input {color: #1B2433 !important;}
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] {background: transparent !important;}
[data-testid="stNumberInputStepDown"] svg, [data-testid="stNumberInputStepUp"] svg {fill: #3A4352 !important;}
[data-testid="stSlider"] [role="slider"] {background: #1F3A5F !important; box-shadow: 0 0 0 4px rgba(31,58,95,.18);}
[data-testid="stSliderThumbValue"] {color: #1F3A5F !important; font-weight: 700;}

/* Radio as round pills */
[data-testid="stRadioGroup"] {gap: 8px !important; flex-wrap: wrap;}
[data-testid="stRadioOption"] {
    background: rgba(255, 255, 255, .7); border: 1px solid #DDD5C5;
    border-radius: 999px; padding: 8px 18px !important; margin: 0 !important; cursor: pointer;
}
[data-testid="stRadioOption"] > div > div:first-child {display: none !important;}
[data-testid="stRadioOption"][data-selected="true"] {background: #1F3A5F; border-color: #1F3A5F;}
[data-testid="stRadioOption"][data-selected="true"] p {color: #FFFFFF !important; font-weight: 700 !important;}
[data-testid="stRadioOption"] p {font-size: .88rem; color: #1B2433;}
[data-testid="stRadioOption"]:hover {border-color: #1F3A5F;}

/* Buttons: pills */
.stButton button {
    border-radius: 999px !important; background: rgba(255,255,255,.7) !important;
    border: 1px solid #DDD5C5 !important; min-height: 44px; padding: 0 22px;
}
.stButton button p {color: #1F3A5F !important; font-weight: 600 !important;}
.stButton button:hover {border-color: #1F3A5F !important; background: #FFFFFF !important;}
[data-testid="stFormSubmitButton"] button {
    border-radius: 999px !important; background: #1F3A5F !important; border: none !important;
    min-height: 52px; box-shadow: 0 10px 24px rgba(31,58,95,.25);
}
[data-testid="stFormSubmitButton"] button:hover {background: #172C49 !important;}
[data-testid="stFormSubmitButton"] button p {color: #FFFFFF !important; font-weight: 700 !important;
    letter-spacing: .14em; text-transform: uppercase; font-size: .9rem !important;}
[data-testid="stForm"] {border: none; padding: 0;}

/* ---- Info panels ---- */
.panel {background: rgba(255, 255, 255, .6); border: 1px solid rgba(31,58,95,.12);
        border-radius: 22px; padding: 24px 26px; margin-bottom: 16px; height: 100%;}
.panel h3 {font-size: .78rem; font-weight: 700; letter-spacing: .18em; text-transform: uppercase;
           color: #4A6385; margin: 0 0 10px 0; padding: 0;}
.panel p {color: #1B2433; font-size: .95rem; line-height: 1.65; margin: 0;}
[data-testid="stMetric"] {background: rgba(255, 255, 255, .6); border: 1px solid rgba(31,58,95,.12);
                          border-radius: 22px; padding: 18px 22px;}
[data-testid="stMetricValue"] {font-weight: 600; color: #1B2433;}

@media (max-width: 760px) {
    .block-container {padding: 5.5rem 1rem 2rem 1rem;}
    [class*="st-key-card"] {padding: 24px 20px;}
    .headline {font-size: 2.3rem;}
    .big-block {text-align: left;}
    .chips {justify-content: flex-start;}
    .bar {margin-left: 0;}
    [data-testid="stTopNav"]::before {display: none;}
}
.footer {text-align: center; color: #5A6373; font-size: .8rem; margin-top: 30px;
         letter-spacing: .04em;}
</style>
""", unsafe_allow_html=True)

# Age groups in the dataset map one-to-one to these ages
AGE_GROUPS = {1: 15, 2: 25, 3: 30, 4: 45, 5: 55}
AGE_LABELS = {1: "~15", 2: "~25", 3: "~30", 4: "~45", 5: "~55"}

# Two ready examples for the live demo
EXAMPLES = {
    "loyal": dict(call_failure=8, complains="No", sub_len=38, charge=0,
                  seconds=4370, freq=71, sms=5, distinct=17, age_group=3,
                  tariff="Pay as you go", status="Active", value=197.64),
    "risky": dict(call_failure=10, complains="Yes", sub_len=35, charge=0,
                  seconds=600, freq=12, sms=2, distinct=5, age_group=3,
                  tariff="Pay as you go", status="Non-active", value=30.0),
}
for k, v in EXAMPLES["loyal"].items():
    st.session_state.setdefault(k, v)


def load_example(name):
    for k, v in EXAMPLES[name].items():
        st.session_state[k] = v


def page_head(eyebrow, title, sub):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div><div class="headline">{title}</div>'
                f'<p class="lead">{sub}</p>', unsafe_allow_html=True)


# ---------- Predict ----------
def predict_page():
    hero = st.container(key="card_hero")
    with hero:
        h_left, h_right = st.columns([1.5, 1], gap="large")
        with h_left:
            st.markdown("""
            <div class="eyebrow">Team 36 · Customer retention</div>
            <div class="headline">Will this customer<br>leave or stay?</div>
            <p class="lead">Enter a telecom customer's profile and 9 months of usage.
            Our model compares them with the 5 most similar customers it has seen
            and predicts whether they will churn.</p>
            """, unsafe_allow_html=True)
            b1, b2, _ = st.columns([1, 1, 1.2])
            b1.button("Loyal example", on_click=load_example, args=("loyal",), width="stretch")
            b2.button("Unhappy example", on_click=load_example, args=("risky",), width="stretch")
        with h_right:
            result_slot = st.empty()

    card = st.container(key="card_form")
    with card:
        form = st.form("customer", border=False)
        form.markdown('<div class="section">Customer profile</div>', unsafe_allow_html=True)
        p1, p2, p3, p4 = form.columns([1, 1, 1.2, 1.6], gap="medium")
        with p1:
            complains = st.radio("Complained?", ["No", "Yes"], key="complains", horizontal=True)
        with p2:
            status = st.radio("Status", ["Active", "Non-active"], key="status", horizontal=True)
        with p3:
            tariff = st.radio("Tariff plan", ["Pay as you go", "Contractual"], key="tariff",
                              horizontal=True)
        with p4:
            age_group = st.radio("Age group (approx. age)", list(AGE_GROUPS), key="age_group",
                                 horizontal=True, format_func=lambda g: AGE_LABELS[g])
        s1, s2 = form.columns(2, gap="large")
        with s1:
            sub_len = st.slider("Subscription length (months)", 3, 47, key="sub_len")
        with s2:
            charge = st.slider("Charge amount (0 to 10)", 0, 10, key="charge")

        form.markdown('<div class="section" style="margin-top:14px">Usage over 9 months</div>',
                      unsafe_allow_html=True)
        u = form.columns(6, gap="small")
        with u[0]:
            seconds = st.number_input("Seconds of calls", 0, 20000, step=100, key="seconds")
        with u[1]:
            freq = st.number_input("Number of calls", 0, 300, key="freq")
        with u[2]:
            sms = st.number_input("Number of SMS", 0, 600, key="sms")
        with u[3]:
            distinct = st.number_input("Distinct numbers", 0, 100, key="distinct")
        with u[4]:
            call_failure = st.number_input("Call failures", 0, 40, key="call_failure")
        with u[5]:
            value = st.number_input("Customer value", 0.0, 2500.0, step=10.0, key="value")

        _, mid, _ = form.columns([1, 1.2, 1])
        predict = mid.form_submit_button("Predict  →", width="stretch")

    if predict:
        # Same feature engineering and encoding as in our Week 2/3 notebooks
        X = pd.DataFrame([{
            "Call Failure": call_failure,
            "Complains": 1 if complains == "Yes" else 0,
            "Subscription Length": sub_len,
            "Charge Amount": charge,
            "Seconds of Use": seconds,
            "Frequency of use": freq,
            "Frequency of SMS": sms,
            "Distinct Called Numbers": distinct,
            "Age Group": age_group,
            "Tariff Plan": 1 if tariff == "Contractual" else 0,
            "Status": 1 if status == "Non-active" else 0,
            "Age": AGE_GROUPS[age_group],
            "Customer Value": value,
            "Sec per Call": seconds / freq if freq > 0 else 0,
        }])
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0][1]

        churned_n = round(proba * 5)
        css, word = ("churn", "Will churn") if pred == 1 else ("stay", "Will stay")
        chips = "".join(
            f'<div class="chip{" on" if i < churned_n else ""}">{i + 1}<span>'
            f'{"LEFT" if i < churned_n else "STAYED"}</span></div>' for i in range(5))
        result_slot.markdown(f"""
        <div class="big-block">
          <span class="verdict {css}">Prediction: {word}</span>
          <div class="num">{proba:.0%}</div>
          <div class="cap">Churn probability</div>
          <div class="bar"><div style="width:{max(proba, 0.02) * 100:.0f}%"></div></div>
          <div class="cap" style="margin-top:22px">The 5 most similar customers</div>
          <div class="chips">{chips}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        result_slot.markdown("""
        <div class="big-block">
          <div class="num">94.2%</div>
          <div class="old">84.4%</div>
          <div class="cap">Our accuracy vs. always guessing "stay"</div>
          <div class="cap" style="margin-top:22px">Fill in the form below and press Predict</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="tagline">Know who is leaving, before they leave.</div>',
                unsafe_allow_html=True)


# ---------- About the model ----------
# Results copied from our Week 3 notebook (test set: 570 customers, 89 churners)
COMPARISON = pd.DataFrame({
    "Model": ["Logistic Regression", "KNN (k=5), chosen", "Decision Tree"],
    "Accuracy": [0.9035, 0.9421, 0.9404],
    "Precision": [0.8269, 0.8111, 0.7957],
    "Recall": [0.4831, 0.8202, 0.8315],
    "F1-Score": [0.6099, 0.8156, 0.8132],
    "CV F1 (mean)": [0.5877, 0.8417, 0.8198],
    "CV F1 (std)": [0.0443, 0.0178, 0.0258],
})
TREE_IMPORTANCE = pd.DataFrame({
    "Feature": ["Complains", "Seconds of Use", "Status", "Subscription Length",
                "Sec per Call", "Customer Value", "Call Failure", "Age",
                "Frequency of use", "Distinct Called Numbers"],
    "Importance": [0.288, 0.145, 0.129, 0.111, 0.088, 0.078, 0.053, 0.031, 0.031, 0.026],
})

AXIS = dict(labelColor="#3A4352", titleColor="#3A4352", gridColor="rgba(27,36,51,0.08)",
            domainColor="rgba(27,36,51,0.25)", tickColor="rgba(27,36,51,0.25)",
            labelFont="Montserrat", titleFont="Montserrat", labelFontSize=12, titleFontSize=12)


def styled(chart):
    return (chart.configure(background="transparent", padding={"left": 24, "top": 8, "right": 8, "bottom": 4})
            .configure_axis(**AXIS).configure_view(strokeWidth=0))


def panel(title, body):
    return f'<div class="panel"><h3>{title}</h3><p>{body}</p></div>'


def about_page():
    with st.container(key="card_about_head"):
        page_head("The model", "About the model", "How we built it and how well it works.")
        c1, c2, c3 = st.columns(3, gap="medium")
        c1.markdown(panel("Data", "Iranian Customer Churn (UCI): 3,150 customers and 13 features "
                          "collected over 9 months. 300 duplicate rows removed, so 2,850 "
                          "customers were used. About 16% of them churned."),
                    unsafe_allow_html=True)
        c2.markdown(panel("Preprocessing", "New feature <b>Sec per Call</b> (seconds / calls). "
                          "Tariff Plan and Status encoded as 0/1. <b>StandardScaler</b> on "
                          "numeric features, fitted on the training data only."),
                    unsafe_allow_html=True)
        c3.markdown(panel("Model", "<b>K-Nearest Neighbors, k=5</b>, inside a scikit-learn "
                          "Pipeline. 80/20 stratified train/test split with random_state=42, "
                          "plus 5-fold cross-validation."), unsafe_allow_html=True)

    with st.container(key="card_about_results"):
        st.markdown('<div class="h2">Model comparison</div>', unsafe_allow_html=True)
        st.dataframe(COMPARISON, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in COMPARISON.columns if c != "Model"})
        st.markdown('<p class="muted">Only 16% of customers churn, so always predicting "stay" '
                    'already gives 84% accuracy. That is why we chose the model by Recall and '
                    'F1 for the churn class.</p>', unsafe_allow_html=True)

        left, right = st.columns([1, 1.3], gap="large")
        with left:
            st.markdown('<div class="h2">Confusion matrix (570 test customers)</div>',
                        unsafe_allow_html=True)
            cm = pd.DataFrame({
                "Actual": ["Stayed", "Stayed", "Churned", "Churned"],
                "Predicted": ["Stay", "Churn", "Stay", "Churn"],
                "Customers": [464, 17, 16, 73],
                "Correct": [True, False, False, True],
            })
            base = alt.Chart(cm).encode(
                x=alt.X("Predicted:N", sort=["Stay", "Churn"],
                        axis=alt.Axis(labelAngle=0, orient="top")),
                y=alt.Y("Actual:N", sort=["Stayed", "Churned"], axis=alt.Axis(minExtent=70)),
            )
            heat = base.mark_rect(cornerRadius=14, stroke="#F7F3EB", strokeWidth=6).encode(
                color=alt.condition("datum.Correct", alt.value("#1F3A5F"),
                                    alt.value("#F3DEDF")))
            text = base.mark_text(fontSize=26, fontWeight=600, font="Montserrat").encode(
                text="Customers:Q",
                color=alt.condition("datum.Correct", alt.value("#FFFFFF"), alt.value("#7A2530")))
            st.altair_chart(styled((heat + text).properties(height=260)),
                            width="stretch", theme=None)
            st.markdown('<p class="muted">Green = correct. 17 false alarms and '
                        '16 missed churners.</p>', unsafe_allow_html=True)
        with right:
            st.markdown('<div class="h2">Most important features (Decision Tree)</div>',
                        unsafe_allow_html=True)
            chart = alt.Chart(TREE_IMPORTANCE).mark_bar(
                cornerRadiusEnd=8, color="#1F3A5F", height=16).encode(
                x=alt.X("Importance:Q", title="Importance", axis=alt.Axis(tickCount=6, format=".2f")),
                y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(minExtent=175)),
                tooltip=["Feature", "Importance"],
            ).properties(height=300)
            st.altair_chart(styled(chart), width="stretch", theme=None)

    s1, s2 = st.columns(2, gap="medium")
    s1.markdown(panel("Strength", "Finds about 82% of the customers who really leave, with "
                      "stable cross-validation results (F1 0.84 ± 0.02)."), unsafe_allow_html=True)
    s2.markdown(panel("Limitation", "Still misses about 1 in 5 churners. We did not tune k "
                      "and did not handle the class imbalance."), unsafe_allow_html=True)


# ---------- Data insights ----------
@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / "Customer Churn.csv")
    df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates().reset_index(drop=True)
    df["Churned"] = df["Churn"].map({0: "Stayed", 1: "Churned"})
    return df


COLORS = alt.Scale(domain=["Stayed", "Churned"], range=["#1F3A5F", "#8C2F39"])


def rate_chart(data, x, sort=None):
    bars = alt.Chart(data).mark_bar(cornerRadiusTopLeft=10, cornerRadiusTopRight=10,
                                    color="#8C2F39", size=56).encode(
        x=alt.X(f"{x}:N", title=None, sort=sort, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Churn rate:Q", axis=alt.Axis(format="%"), title="Churn rate"),
        tooltip=[x, alt.Tooltip("Churn rate:Q", format=".1%")],
    )
    labels = bars.mark_text(dy=-10, color="#1B2433", fontWeight=700, font="Montserrat").encode(
        text=alt.Text("Churn rate:Q", format=".0%"))
    return styled((bars + labels).properties(height=280))


def insights_page():
    df = load_data()
    with st.container(key="card_ins_head"):
        page_head("The data", "Data insights",
                  "What our exploratory analysis showed (2,850 customers after removing duplicates).")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Customers", f"{len(df):,}")
        k2.metric("Churned", f"{df['Churn'].sum():,}")
        k3.metric("Churn rate", f"{df['Churn'].mean():.1%}")
        k4.metric("Features used", "14")

    with st.container(key="card_ins_charts"):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown('<div class="h2">Complaints</div>', unsafe_allow_html=True)
            d = df.groupby("Complains")["Churn"].mean().reset_index(name="Churn rate")
            d["Complains"] = d["Complains"].map({0: "No complaint", 1: "Complained"})
            st.altair_chart(rate_chart(d, "Complains"), width="stretch", theme=None)
            st.markdown('<p class="muted">82.6% of customers who complained left, '
                        'vs 9.8% of the others.</p>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="h2">Account status</div>', unsafe_allow_html=True)
            d = df.groupby("Status")["Churn"].mean().reset_index(name="Churn rate")
            d["Status"] = d["Status"].map({1: "Active", 2: "Non-active"})
            st.altair_chart(rate_chart(d, "Status"), width="stretch", theme=None)
            st.markdown('<p class="muted">Non-active customers churn much more often.</p>',
                        unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="h2">Usage quartile</div>', unsafe_allow_html=True)
            q = pd.qcut(df["Seconds of Use"], 4,
                        labels=["Lowest 25%", "25–50%", "50–75%", "Top 25%"])
            d = df.groupby(q, observed=True)["Churn"].mean().reset_index(name="Churn rate")
            d["Seconds of Use"] = d["Seconds of Use"].astype(str)
            st.altair_chart(rate_chart(d, "Seconds of Use",
                                       sort=["Lowest 25%", "25–50%", "50–75%", "Top 25%"]),
                            width="stretch", theme=None)
            st.markdown('<p class="muted">The less a customer calls, the more likely they '
                        'leave.</p>', unsafe_allow_html=True)

    with st.container(key="card_ins_box"):
        st.markdown('<div class="h2">Call usage (seconds) by churn</div>', unsafe_allow_html=True)
        box = alt.Chart(df).mark_boxplot(size=60, extent=1.5, median={"color": "#FFFFFF"},
                                         rule={"color": "#5A6373"}, outliers={"color": "#8E95A0"}
                                         ).encode(
            y=alt.Y("Churned:N", title=None, sort=["Stayed", "Churned"], axis=alt.Axis(minExtent=80)),
            x=alt.X("Seconds of Use:Q", title="Seconds of Use"),
            color=alt.Color("Churned:N", scale=COLORS, legend=None),
        ).properties(height=220)
        st.altair_chart(styled(box), width="stretch", theme=None)
        st.markdown('<p class="muted">Churned customers use the phone much less. Nobody with '
                    'more than 6,500 seconds of calls churned.</p>', unsafe_allow_html=True)


pg = st.navigation([
    st.Page(predict_page, title="Predict", default=True),
    st.Page(about_page, title="About the model", url_path="about"),
    st.Page(insights_page, title="Data insights", url_path="insights"),
], position="top")
pg.run()

st.markdown("""
<div class="footer">Team 36 · The Retention Analysts · Introduction to Machine Learning ·
Dataset: Iranian Customer Churn (UCI)</div>
""", unsafe_allow_html=True)
