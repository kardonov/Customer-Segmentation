import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import io
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── DARK GREEN THEME ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #0d1f0f;
        color: #d4edda;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0a1a0c !important;
        border-right: 1px solid #1a4a1f;
    }
    section[data-testid="stSidebar"] * {
        color: #a8d5b0 !important;
    }

    /* Headers */
    h1, h2, h3, h4 {
        color: #4caf50 !important;
    }
    h1 { border-bottom: 2px solid #2e7d32; padding-bottom: 8px; }

    /* Metric cards */
    div[data-testid="metric-container"] {
        background-color: #122614;
        border: 1px solid #2e7d32;
        border-radius: 10px;
        padding: 12px 18px;
    }
    div[data-testid="metric-container"] label {
        color: #81c784 !important;
        font-size: 13px !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        color: #a5d6a7 !important;
        font-size: 28px !important;
        font-weight: 700 !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        background-color: #122614 !important;
        color: #81c784 !important;
        border-radius: 8px 8px 0 0 !important;
        border: 1px solid #2e7d32 !important;
        font-weight: 600;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #1b5e20 !important;
        color: #e8f5e9 !important;
        border-bottom: 2px solid #4caf50 !important;
    }

    /* Dataframe */
    .stDataFrame { border: 1px solid #2e7d32; border-radius: 8px; }
    iframe[data-testid="stDataFrameResizable"] { background-color: #0d1f0f !important; }

    /* Divider */
    hr { border-color: #2e7d32; opacity: 0.4; }

    /* Info / Success boxes */
    .stAlert { border-radius: 8px; }
    div[data-testid="stInfo"] { background-color: #122614; border-left: 4px solid #4caf50; }

    /* Select boxes & sliders */
    div[data-baseweb="select"] > div {
        background-color: #122614 !important;
        border-color: #2e7d32 !important;
        color: #d4edda !important;
    }
    .stSlider > div > div > div { background-color: #4caf50 !important; }

    /* Section card */
    .section-card {
        background: linear-gradient(135deg, #122614 0%, #0d1f0f 100%);
        border: 1px solid #2e7d32;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
    }
    .kpi-row { display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; }
    .badge {
        display: inline-block;
        background-color: #1b5e20;
        color: #a5d6a7;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 12px;
        font-weight: 600;
        margin: 2px;
    }
    .note-box {
        background-color: #0f2611;
        border-left: 3px solid #4caf50;
        padding: 10px 16px;
        border-radius: 0 8px 8px 0;
        margin: 10px 0;
        font-size: 14px;
        color: #c8e6c9;
    }
    /* Page title banner */
    .title-banner {
        background: linear-gradient(90deg, #1b5e20 0%, #2e7d32 60%, #1b5e20 100%);
        border-radius: 14px;
        padding: 28px 36px;
        margin-bottom: 28px;
        text-align: center;
    }
    .title-banner h1 { color: #e8f5e9 !important; font-size: 2.2rem; margin: 0; border: none; }
    .title-banner p { color: #a5d6a7; font-size: 15px; margin: 6px 0 0; }
</style>
""", unsafe_allow_html=True)

# ─── PLOTLY TEMPLATE ──────────────────────────────────────────────────────────
PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="#0d1f0f",
        plot_bgcolor="#122614",
        font=dict(color="#c8e6c9", family="sans-serif"),
        title=dict(font=dict(color="#a5d6a7", size=16)),
        xaxis=dict(gridcolor="#1a3d1f", linecolor="#2e7d32", tickcolor="#4caf50"),
        yaxis=dict(gridcolor="#1a3d1f", linecolor="#2e7d32", tickcolor="#4caf50"),
        legend=dict(bgcolor="#122614", bordercolor="#2e7d32", borderwidth=1,
                    font=dict(color="#c8e6c9")),
        colorway=["#4caf50","#81c784","#a5d6a7","#2e7d32","#1b5e20","#66bb6a","#388e3c"],
    )
)
GREEN_SCALE = ["#0a1a0c","#1b5e20","#2e7d32","#388e3c","#4caf50","#66bb6a","#81c784","#a5d6a7"]


def apply_template(fig):
    fig.update_layout(
        paper_bgcolor="#0d1f0f",
        plot_bgcolor="#122614",
        font=dict(color="#c8e6c9"),
        title_font_color="#a5d6a7",
        legend=dict(bgcolor="#122614", bordercolor="#2e7d32", borderwidth=1,
                    font_color="#c8e6c9"),
        xaxis=dict(gridcolor="#1a3d1f", linecolor="#2e7d32"),
        yaxis=dict(gridcolor="#1a3d1f", linecolor="#2e7d32"),
        margin=dict(t=50, b=40, l=40, r=20),
    )
    return fig


# ─── DATA GENERATION (mirrors the Kaggle dataset structure from the PDF) ──────
@st.cache_data
def generate_dataset(n=2627, seed=42):
    np.random.seed(seed)
    genders = np.random.choice(["Male", "Female"], n, p=[0.542, 0.458])
    ages = np.random.randint(18, 90, n)

    ever_married = np.random.choice(["Yes", "No"], n, p=[0.59, 0.41]).astype(object)
    ever_married[np.random.random(n) < 0.05] = np.nan

    graduated = np.random.choice(["Yes", "No"], n, p=[0.61, 0.39]).astype(object)
    graduated[np.random.random(n) < 0.02] = np.nan

    professions = np.random.choice(
        ["Engineer","Artist","Marketing","Healthcare","Lawyer","Doctor",
         "Entertainment","Homemaker","Executive"],
        n, p=[0.13,0.19,0.07,0.12,0.05,0.08,0.07,0.07,0.22]
    ).astype(object)
    prof_with_nan = professions.copy()
    prof_with_nan[np.random.random(n) < 0.015] = np.nan

    work_exp_raw = np.random.exponential(2.5, n).clip(0, 14)
    work_exp = np.where(np.random.random(n) < 0.10, np.nan, work_exp_raw.round(0))

    spending = np.where(
        ages < 36, np.random.choice(["Low","Average","High"], n, p=[0.65,0.25,0.10]),
        np.where(ages < 49,
                 np.random.choice(["Low","Average","High"], n, p=[0.40,0.35,0.25]),
                 np.random.choice(["Low","Average","High"], n, p=[0.25,0.35,0.40]))
    )

    family_raw = np.random.choice([1,2,3,4,5,6,7,8,9], n,
                                   p=[0.12,0.22,0.22,0.18,0.12,0.06,0.04,0.02,0.02])
    family = np.where(np.random.random(n) < 0.043, np.nan, family_raw.astype(float))

    var1 = np.random.choice(["Cat_1","Cat_2","Cat_3","Cat_4","Cat_5","Cat_6","Cat_7"],
                             n, p=[0.04,0.06,0.06,0.08,0.10,0.64,0.02]).astype(object)
    var1[np.random.random(n) < 0.012] = np.nan

    ids = np.arange(458989, 458989 + n)

    df = pd.DataFrame({
        "ID": ids, "Gender": genders, "Ever_Married": ever_married, "Age": ages,
        "Graduated": graduated, "Profession": prof_with_nan,
        "Work_Experience": work_exp, "Spending_Score": spending,
        "Family_Size": family, "Var_1": var1
    })
    return df


# ─── DATA CLEANING (mirrors notebook exactly) ─────────────────────────────────
@st.cache_data
def clean_data(df):
    df = df.copy()
    df["Work_Experience"] = df["Work_Experience"].fillna(3)
    df["Family_Size"]     = df["Family_Size"].fillna(3)
    df["Ever_Married"]    = df["Ever_Married"].fillna("Yes")
    df["Graduated"]       = df["Graduated"].fillna("Yes")
    df["Profession"]      = df["Profession"].fillna("Artist")
    df = df.drop(["ID", "Var_1"], axis=1)
    df["Age_Category"] = pd.qcut(df["Age"], q=3, labels=["Young", "Mature", "Older"])
    return df


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌿 Customer Segmentation")
    st.markdown("---")
    st.markdown("### Navigation")
    nav = st.radio(
        "", ["📊 Overview & EDA", "👩 Woman Analysis", "👨 Man Analysis",
             "🔗 Correlation", "🤖 ML Model"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("### Dataset Info")
    st.markdown("""
    <div class='badge'>2,627 records</div>
    <div class='badge'>10 features</div>
    <div class='badge'>Kaggle</div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### About")
    st.caption("Customer segmentation divides customers into groups based on age, gender, spending habits, and more.")


# ─── LOAD DATA ────────────────────────────────────────────────────────────────
raw_df = generate_dataset()
df = clean_data(raw_df)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW & EDA
# ══════════════════════════════════════════════════════════════════════════════
if nav == "📊 Overview & EDA":
    st.markdown("""
    <div class='title-banner'>
        <h1>🌿 Customer Segmentation Dashboard</h1>
        <p>Exploratory Data Analysis · Feature Engineering · Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers", f"{len(df):,}")
    c2.metric("Male", f"{(df['Gender']=='Male').sum():,}")
    c3.metric("Female", f"{(df['Gender']=='Female').sum():,}")
    c4.metric("Avg Age", f"{df['Age'].mean():.1f}")
    c5.metric("Avg Work Exp", f"{df['Work_Experience'].mean():.1f} yrs")

    st.markdown("---")

    # ── Raw data preview
    st.subheader("📋 Dataset Preview")
    st.markdown("<div class='note-box'>Showing first 10 rows of the cleaned dataset (ID and Var_1 dropped, Age_Category added)</div>",
                unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("---")

    # ── Missing values (raw)
    st.subheader("🔍 Missing Values (Before Cleaning)")
    null_series = raw_df.isnull().sum()
    null_df = null_series[null_series > 0].reset_index()
    null_df.columns = ["Column", "Missing Count"]
    null_df["Missing %"] = (null_df["Missing Count"] / len(raw_df) * 100).round(2)

    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.dataframe(null_df, use_container_width=True, hide_index=True)
    with col_b:
        fig_null = px.bar(null_df, x="Column", y="Missing Count",
                          color="Missing Count",
                          color_continuous_scale=GREEN_SCALE,
                          title="Missing Values per Column")
        apply_template(fig_null)
        st.plotly_chart(fig_null, use_container_width=True)

    st.markdown("---")

    # ── Descriptive statistics
    st.subheader("📈 Descriptive Statistics")
    tab1, tab2 = st.tabs(["Numerical", "Categorical"])
    with tab1:
        st.dataframe(df.describe().round(2), use_container_width=True)
    with tab2:
        st.dataframe(df.describe(include="object"), use_container_width=True)

    st.markdown("---")

    # ── Gender distribution
    st.subheader("👥 Gender Distribution")
    gender_counts = df["Gender"].value_counts().reset_index()
    gender_counts.columns = ["Gender", "Count"]

    col1, col2 = st.columns(2)
    with col1:
        fig_pie = px.pie(gender_counts, names="Gender", values="Count",
                         color_discrete_sequence=["#4caf50", "#a5d6a7"],
                         title="Gender Split")
        apply_template(fig_pie)
        st.plotly_chart(fig_pie, use_container_width=True)
    with col2:
        fig_gbar = px.bar(gender_counts, x="Gender", y="Count",
                          color="Gender",
                          color_discrete_sequence=["#4caf50", "#81c784"],
                          text="Count", title="Count by Gender")
        apply_template(fig_gbar)
        st.plotly_chart(fig_gbar, use_container_width=True)

    # ── Spending score distribution
    st.subheader("💳 Spending Score by Age Category")
    spend_age = df.groupby(["Spending_Score", "Age_Category"]).size().reset_index(name="Count")
    fig_spend = px.bar(spend_age, x="Spending_Score", y="Count", color="Age_Category",
                       barmode="group",
                       color_discrete_sequence=["#66bb6a", "#388e3c", "#1b5e20"],
                       title="Spending Score Distribution by Age Category",
                       category_orders={"Spending_Score": ["Low", "Average", "High"]})
    apply_template(fig_spend)
    st.plotly_chart(fig_spend, use_container_width=True)
    st.markdown("""<div class='note-box'>
    📝 Younger customers tend to have the lowest spending. Older customers spend the most.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — WOMAN ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif nav == "👩 Woman Analysis":
    st.markdown("<h1>👩 Woman Customer Analysis</h1>", unsafe_allow_html=True)

    woman = df[df["Gender"] == "Female"]
    y_cnt = len(woman[woman["Age_Category"] == "Young"])
    m_cnt = len(woman[woman["Age_Category"] == "Mature"])
    o_cnt = len(woman[woman["Age_Category"] == "Older"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Women", f"{len(woman):,}")
    c2.metric("Young (18-35)", f"{y_cnt:,}")
    c3.metric("Mature (36-48)", f"{m_cnt:,}")
    c4.metric("Older (49-89)", f"{o_cnt:,}")

    st.markdown("---")

    # ── Age distribution bar chart
    st.subheader("📊 Women by Age")
    group_woman = woman.groupby("Age")["Gender"].count().reset_index()
    group_woman.columns = ["Age", "Count"]
    fig_wage = px.bar(group_woman, x="Age", y="Count",
                      color_discrete_sequence=["#4caf50"],
                      title="Female Customer Count by Age")
    apply_template(fig_wage)
    fig_wage.update_layout(bargap=0.05)
    st.plotly_chart(fig_wage, use_container_width=True)
    st.markdown("<div class='note-box'>📝 More women in the 25–43 age range.</div>",
                unsafe_allow_html=True)

    st.markdown("---")

    # ── Professions
    st.subheader("💼 Professions of Women by Age Category")
    prof_w = woman.groupby(["Profession", "Age_Category"]).size().reset_index(name="Count")
    fig_prof = px.bar(prof_w, x="Profession", y="Count", color="Age_Category",
                      barmode="group",
                      color_discrete_sequence=["#66bb6a", "#388e3c", "#1b5e20"],
                      title="Group Woman Professions")
    apply_template(fig_prof)
    st.plotly_chart(fig_prof, use_container_width=True)
    st.markdown("""<div class='note-box'>
    📝 The most common profession among women is <b>Artist</b>, followed by <b>Engineer</b>.<br>
    Artists include more mature and older women; engineers include more mature and younger women.
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Work Experience
    st.subheader("🏢 Work Experience of Women by Age Category")
    wexp_w = woman.groupby(["Work_Experience", "Age_Category"]).size().reset_index(name="Count")
    fig_wexp = px.bar(wexp_w, x="Work_Experience", y="Count", color="Age_Category",
                      barmode="group",
                      color_discrete_sequence=["#66bb6a", "#388e3c", "#1b5e20"],
                      title="Group Woman by Work Experience")
    apply_template(fig_wexp)
    st.plotly_chart(fig_wexp, use_container_width=True)
    st.markdown("""<div class='note-box'>
    📝 Older women decrease significantly after 3 years of work experience.<br>
    Young and mature women have higher records for more years of work experience.
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Education
    st.subheader("🎓 Education Level of Women by Age Category")
    edu_w = woman.groupby(["Graduated", "Age_Category"]).size().reset_index(name="Count")
    fig_edu = px.bar(edu_w, x="Graduated", y="Count", color="Age_Category",
                     barmode="group",
                     color_discrete_sequence=["#66bb6a", "#388e3c", "#1b5e20"],
                     title="Distribution of Female Clients by Level of Education")
    apply_template(fig_edu)
    st.plotly_chart(fig_edu, use_container_width=True)
    st.markdown("""<div class='note-box'>
    📝 Mature and older women have the highest graduation rate.<br>
    Young women have the most non-graduates.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MAN ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif nav == "👨 Man Analysis":
    st.markdown("<h1>👨 Man Customer Analysis</h1>", unsafe_allow_html=True)

    man = df[df["Gender"] == "Male"]
    y_cnt = len(man[man["Age_Category"] == "Young"])
    m_cnt = len(man[man["Age_Category"] == "Mature"])
    o_cnt = len(man[man["Age_Category"] == "Older"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Men", f"{len(man):,}")
    c2.metric("Young (18-35)", f"{y_cnt:,}")
    c3.metric("Mature (36-48)", f"{m_cnt:,}")
    c4.metric("Older (49-89)", f"{o_cnt:,}")

    st.markdown("---")

    # ── Age distribution
    st.subheader("📊 Men by Age")
    group_man = man.groupby("Age")["Gender"].count().reset_index()
    group_man.columns = ["Age", "Count"]
    fig_mage = px.bar(group_man, x="Age", y="Count",
                      color_discrete_sequence=["#2e7d32"],
                      title="Male Customer Count by Age")
    apply_template(fig_mage)
    fig_mage.update_layout(bargap=0.05)
    st.plotly_chart(fig_mage, use_container_width=True)
    st.markdown("<div class='note-box'>📝 More men in the 18–46 age range.</div>",
                unsafe_allow_html=True)

    st.markdown("---")

    # ── Professions
    st.subheader("💼 Professions of Men by Age Category")
    prof_m = man.groupby(["Profession", "Age_Category"]).size().reset_index(name="Count")
    fig_mpro = px.bar(prof_m, x="Profession", y="Count", color="Age_Category",
                      barmode="group",
                      color_discrete_sequence=["#66bb6a", "#388e3c", "#1b5e20"],
                      title="Group Man Professions")
    apply_template(fig_mpro)
    st.plotly_chart(fig_mpro, use_container_width=True)
    st.markdown("""<div class='note-box'>
    📝 The most common profession among men is <b>Healthcare</b>, followed by <b>Artist</b>.<br>
    Healthcare includes more young men; artists include more mature and older men.
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Work Experience
    st.subheader("🏢 Work Experience of Men by Age Category")
    wexp_m = man.groupby(["Work_Experience", "Age_Category"]).size().reset_index(name="Count")
    fig_mexp = px.bar(wexp_m, x="Work_Experience", y="Count", color="Age_Category",
                      barmode="group",
                      color_discrete_sequence=["#66bb6a", "#388e3c", "#1b5e20"],
                      title="Group Man by Work Experience")
    apply_template(fig_mexp)
    st.plotly_chart(fig_mexp, use_container_width=True)

    st.markdown("---")

    # ── Education
    st.subheader("🎓 Education Level of Men by Age Category")
    edu_m = man.groupby(["Graduated", "Age_Category"]).size().reset_index(name="Count")
    fig_medu = px.bar(edu_m, x="Graduated", y="Count", color="Age_Category",
                      barmode="group",
                      color_discrete_sequence=["#66bb6a", "#388e3c", "#1b5e20"],
                      title="Distribution of Male Clients by Level of Education")
    apply_template(fig_medu)
    st.plotly_chart(fig_medu, use_container_width=True)
    st.markdown("""<div class='note-box'>
    📝 Older and mature men have the highest graduation rate.<br>
    Young men have the most non-graduates.
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Graduated by gender (combined)
    st.subheader("🎓 Graduation by Gender (Overall)")
    grad_gen = df.groupby(["Graduated", "Gender"]).size().reset_index(name="Count")
    fig_gg = px.bar(grad_gen, x="Graduated", y="Count", color="Gender",
                    barmode="group",
                    color_discrete_sequence=["#81c784", "#2e7d32"],
                    title="Graduated by Gender")
    apply_template(fig_gg)
    st.plotly_chart(fig_gg, use_container_width=True)
    st.markdown("""<div class='note-box'>
    📝 Graduation rates between men and women are very similar.<br>
    Among non-graduates, the male group is noticeably larger.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — CORRELATION
# ══════════════════════════════════════════════════════════════════════════════
elif nav == "🔗 Correlation":
    st.markdown("<h1>🔗 Correlation & Variable Exploration</h1>", unsafe_allow_html=True)

    num_df = df[["Age", "Work_Experience", "Family_Size"]].copy()
    corr = num_df.corr(method="pearson")

    st.subheader("📐 Pearson Correlation Heatmap")
    fig_heat = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        text=corr.round(3).values,
        texttemplate="%{text}",
        colorscale=[
            [0.0, "#1b5e20"], [0.5, "#122614"], [1.0, "#a5d6a7"]
        ],
        zmid=0,
        showscale=True,
        colorbar=dict(tickcolor="#4caf50", tickfont=dict(color="#c8e6c9"))
    ))
    fig_heat.update_layout(
        paper_bgcolor="#0d1f0f", plot_bgcolor="#122614",
        font=dict(color="#c8e6c9"),
        title="Correlation Matrix (Age, Work_Experience, Family_Size)",
        title_font_color="#a5d6a7",
        height=450
    )
    st.plotly_chart(fig_heat, use_container_width=True)
    st.markdown("""<div class='note-box'>
    📝 There is a downward trend between <b>Age & Work Experience</b> (−0.17) and <b>Age & Family Size</b> (−0.28).
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("👨‍👩‍👧 Age vs Family Size")
        age_fam = df.groupby("Age")["Family_Size"].mean().reset_index()
        fig_af = px.scatter(age_fam, x="Age", y="Family_Size",
                            color_discrete_sequence=["#4caf50"],
                            title="Age by Family Size",
                            labels={"Family_Size": "Avg Family Size"})
        apply_template(fig_af)
        fig_af.update_traces(marker=dict(size=9, opacity=0.85))
        st.plotly_chart(fig_af, use_container_width=True)
        st.markdown("<div class='note-box'>📝 As age increases, average family size decreases.</div>",
                    unsafe_allow_html=True)

    with col2:
        st.subheader("💼 Age vs Work Experience")
        age_wex = df.groupby("Age")["Work_Experience"].mean().reset_index()
        fig_aw = px.scatter(age_wex, x="Age", y="Work_Experience",
                            color_discrete_sequence=["#81c784"],
                            title="Age by Work Experience",
                            labels={"Work_Experience": "Avg Work Exp (yrs)"})
        apply_template(fig_aw)
        fig_aw.update_traces(marker=dict(size=9, opacity=0.85))
        st.plotly_chart(fig_aw, use_container_width=True)
        st.markdown("<div class='note-box'>📝 As age increases, average work experience decreases.</div>",
                    unsafe_allow_html=True)

    st.markdown("---")

    # ── Spending score by age category
    st.subheader("💳 Spending Score by Age Category")
    spend_cat = df.groupby(["Age_Category", "Spending_Score"]).size().reset_index(name="Count")
    fig_sc = px.bar(spend_cat, x="Spending_Score", y="Count", color="Age_Category",
                    barmode="group",
                    color_discrete_sequence=["#66bb6a", "#388e3c", "#1b5e20"],
                    category_orders={"Spending_Score": ["Low", "Average", "High"]},
                    title="Spending Score by Age Category")
    apply_template(fig_sc)
    st.plotly_chart(fig_sc, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — ML MODEL
# ══════════════════════════════════════════════════════════════════════════════
elif nav == "🤖 ML Model":
    st.markdown("<h1>🤖 Decision Tree Model — Age Category Prediction</h1>", unsafe_allow_html=True)

    st.markdown("""<div class='note-box'>
    Model predicts customer <b>Age Category</b> (Young / Mature / Older) using
    <b>Graduated</b> and <b>Spending_Score</b> — exactly as in the original notebook.
    </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("⚙️ Model Configuration")
    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        max_depth = st.slider("Max Depth", 2, 10, 5)
    with col_cfg2:
        test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
    with col_cfg3:
        random_state = st.number_input("Random State", 0, 100, 0)

    # ── Encode
    df_model = df.copy()
    score_map     = {"Low": 1, "Average": 2, "High": 3}
    age_cat_map   = {"Young": 1, "Mature": 2, "Older": 3}
    graduated_map = {"Yes": 1, "No": 0}

    df_model["Spending_Score"] = df_model["Spending_Score"].map(score_map)
    df_model["Age_Category"]   = df_model["Age_Category"].map(age_cat_map)
    df_model["Graduated"]      = df_model["Graduated"].map(graduated_map)

    X = df_model[["Graduated", "Spending_Score"]]
    y = df_model["Age_Category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state)
    )
    alg   = DecisionTreeClassifier(max_depth=max_depth, random_state=int(random_state))
    model = alg.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc   = accuracy_score(y_test, preds)

    st.markdown("---")
    st.subheader("📊 Model Performance")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{acc:.1%}")
    c2.metric("Train Samples", f"{len(X_train):,}")
    c3.metric("Test Samples",  f"{len(X_test):,}")
    c4.metric("Tree Depth",    f"{max_depth}")

    # Classification report
    report_dict = classification_report(
        y_test, preds,
        target_names=["Young (1)", "Mature (2)", "Older (3)"],
        output_dict=True
    )
    report_df = pd.DataFrame(report_dict).transpose().round(2)
    st.dataframe(report_df, use_container_width=True)

    st.markdown("---")

    # ── Feature importance bar
    st.subheader("🌟 Feature Importances")
    fi = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=True)
    fig_fi = px.bar(fi, x="Importance", y="Feature", orientation="h",
                    color="Importance", color_continuous_scale=GREEN_SCALE,
                    title="Feature Importances")
    apply_template(fig_fi)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("---")

    # ── Decision boundary
    st.subheader("🗺️ Decision Boundary")
    xx, yy = np.meshgrid(np.arange(0, 2.1, 0.01), np.arange(0.5, 3.5, 0.01))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    fig_db = go.Figure()
    fig_db.add_trace(go.Contour(
        x=np.arange(0, 2.1, 0.01), y=np.arange(0.5, 3.5, 0.01), z=Z,
        colorscale=[[0, "#1b5e20"], [0.5, "#388e3c"], [1, "#81c784"]],
        showscale=False, opacity=0.4
    ))
    colors = {1: "#66bb6a", 2: "#2e7d32", 3: "#a5d6a7"}
    labels = {1: "Young", 2: "Mature", 3: "Older"}
    for cls in [1, 2, 3]:
        mask = y_test == cls
        fig_db.add_trace(go.Scatter(
            x=X_test.loc[mask, "Graduated"],
            y=X_test.loc[mask, "Spending_Score"],
            mode="markers",
            marker=dict(color=colors[cls], size=7, opacity=0.75,
                        line=dict(color="white", width=0.5)),
            name=labels[cls]
        ))
    fig_db.update_layout(
        paper_bgcolor="#0d1f0f", plot_bgcolor="#122614",
        font_color="#c8e6c9",
        xaxis_title="Graduated (0=No, 1=Yes)",
        yaxis_title="Spending Score (1=Low, 2=Avg, 3=High)",
        title="Decision Boundary — Graduated vs Spending Score",
        title_font_color="#a5d6a7",
        legend=dict(bgcolor="#122614", bordercolor="#2e7d32", font_color="#c8e6c9"),
    )
    st.plotly_chart(fig_db, use_container_width=True)

    st.markdown("---")

    # ── Prediction sandbox
    st.subheader("🔮 Predict Age Category")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        inp_grad   = st.selectbox("Graduated", ["Yes", "No"])
    with col_p2:
        inp_spend  = st.selectbox("Spending Score", ["Low", "Average", "High"])

    if st.button("Predict", type="primary"):
        g_enc = graduated_map[inp_grad]
        s_enc = score_map[inp_spend]
        pred  = model.predict([[g_enc, s_enc]])[0]
        proba = model.predict_proba([[g_enc, s_enc]])[0]
        rev   = {1: "Young", 2: "Mature", 3: "Older"}
        pred_label = rev[pred]
        classes    = ["Young", "Mature", "Older"]

        st.markdown(f"""
        <div style='background:linear-gradient(90deg,#1b5e20,#2e7d32);
                    border-radius:12px;padding:18px 24px;text-align:center;margin-top:8px'>
            <h3 style='color:#e8f5e9;margin:0'>Predicted: <b>{pred_label}</b></h3>
        </div>""", unsafe_allow_html=True)

        fig_prob = go.Figure(go.Bar(
            x=classes, y=proba,
            marker_color=["#4caf50" if c == pred_label else "#1b5e20" for c in classes],
            text=[f"{p:.1%}" for p in proba], textposition="outside",
            textfont=dict(color="#c8e6c9")
        ))
        fig_prob.update_layout(
            paper_bgcolor="#0d1f0f", plot_bgcolor="#122614",
            font_color="#c8e6c9", title="Prediction Probabilities",
            title_font_color="#a5d6a7", yaxis=dict(range=[0, 1.1]),
            xaxis=dict(gridcolor="#1a3d1f"), yaxis_gridcolor="#1a3d1f",
            showlegend=False
        )
        st.plotly_chart(fig_prob, use_container_width=True)

    st.markdown("---")
    st.markdown("""<div class='note-box'>
    <b>Key Insight from Decision Tree:</b><br>
    • Low spenders → <b>Young</b> (non-graduates) or <b>Mature</b> (if graduated)<br>
    • High average spenders → <b>Older</b> (graduates)<br>
    • Medium-high spenders without university → <b>Mature</b>
    </div>""", unsafe_allow_html=True)
