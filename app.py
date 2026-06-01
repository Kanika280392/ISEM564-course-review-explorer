"""
=======================================================================
Campus Course Review Sentiment & Topic Explorer
ISEM 564 · Cloud Computing, Big Data Applications and Machine Learning
=======================================================================

New in v2:
  • Upload your own CSV — any dataset with the 5 required columns
  • Semester-over-semester comparison — delta cards + trend line chart

Run locally:  streamlit run app.py
Deploy:       push to GitHub → Streamlit Cloud → connect → done
"""

# ─── Standard library ────────────────────────────────────────────────
import os
from collections import Counter

# ─── Third-party ─────────────────────────────────────────────────────
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ════════════════════════════════════════════════════════════════════
# 0.  PAGE CONFIG
# ════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Course Review Explorer",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════════
# 1.  CONSTANTS
# ════════════════════════════════════════════════════════════════════
DATA_PATH = "sample_course_reviews.csv"

SENT_COLORS = {
    "Positive": "#27AE60",
    "Neutral":  "#F39C12",
    "Negative": "#E74C3C",
}

TOPIC_KEYWORDS: dict[str, list[str]] = {
    "Workload":             ["workload", "heavy", "assignment", "assignments", "homework",
                             "reading", "readings", "time-consuming", "demanding", "hours",
                             "week", "overwhelming", "lot of work", "too much"],
    "Grading Clarity":      ["grading", "grade", "grades", "rubric", "rubrics", "criteria",
                             "feedback", "fair", "unfair", "unclear", "points", "score",
                             "harsh", "vague", "transparent", "deductions"],
    "Professor Clarity":    ["professor", "instructor", "explains", "explained", "clear",
                             "confusing", "lecture", "lectures", "teaching", "presentation",
                             "slides", "office hours", "engaging", "knowledgeable",
                             "approachable", "accessible"],
    "Project Focus":        ["project", "projects", "build", "implementation", "develop",
                             "design", "capstone", "deliverable", "portfolio",
                             "deployed", "deploy", "deployment"],
    "Exams":                ["exam", "exams", "test", "tests", "midterm", "midterms",
                             "final exam", "quiz", "quizzes", "questions", "assessment"],
    "Course Difficulty":    ["difficult", "hard", "challenging", "complex", "easy",
                             "straightforward", "steep", "advanced", "tough", "manageable",
                             "rigorous", "demanding"],
    "Practical Usefulness": ["practical", "useful", "applicable", "industry", "real-world",
                             "relevant", "job", "career", "skills", "applied",
                             "hands-on", "workplace", "professional", "real world"],
    "Group Work":           ["group", "team", "teams", "collaborative", "collaboration",
                             "partner", "partners", "teamwork", "group project",
                             "group work", "member", "members"],
    "Deadlines":            ["deadline", "deadlines", "due date", "submission", "late",
                             "rushed", "last-minute", "schedule", "timeline", "pace",
                             "buffer"],
}

# Chronological semester order used for sorting trend charts
SEMESTER_ORDER = [
    "Fall 2022", "Spring 2023", "Fall 2023",
    "Spring 2024", "Fall 2024", "Spring 2025",
]

# Required columns for any CSV (sample or uploaded)
REQUIRED_COLS = {"course_id", "course_name", "review_text", "rating", "semester"}

# ════════════════════════════════════════════════════════════════════
# 2.  GLOBAL CSS
# ════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
[data-testid="stSidebar"] { background: #1B2631; }
[data-testid="stSidebar"] * { color: #ECF0F1 !important; }

/* ── KPI cards ── */
.kpi-card {
    background: #FFFFFF; border: 1px solid #E8ECEF; border-radius: 12px;
    padding: 18px 22px; text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06); height: 110px;
    display: flex; flex-direction: column; justify-content: center; align-items: center;
}
.kpi-value { font-size: 2rem; font-weight: 800; color: #2C3E50; line-height: 1.1; }
.kpi-label { font-size: 0.78rem; font-weight: 600; color: #7F8C8D;
             text-transform: uppercase; letter-spacing: 0.06em; margin-top: 4px; }
.kpi-sub   { font-size: 0.72rem; color: #95A5A6; margin-top: 2px; }

/* ── Semester delta cards ── */
.delta-card {
    border-radius: 12px; padding: 16px 18px; text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07); height: 130px;
    display: flex; flex-direction: column; justify-content: center; align-items: center;
    background: #FDFEFE;
}
.delta-up   { border: 2px solid #27AE60; }
.delta-down { border: 2px solid #E74C3C; }
.delta-flat { border: 2px solid #F39C12; }
.delta-value { font-size: 1.6rem; font-weight: 800; line-height: 1.1; }
.delta-label { font-size: 0.75rem; font-weight: 700; color: #7F8C8D;
               text-transform: uppercase; letter-spacing: 0.05em; margin-top: 5px; }
.delta-sub   { font-size: 0.68rem; color: #95A5A6; margin-top: 3px; }

/* ── Upload banner ── */
.upload-banner {
    background: #EBF5FB; border: 1px dashed #2980B9; border-radius: 8px;
    padding: 10px 14px; font-size: 0.8rem; color: #1A5276; margin-bottom: 6px;
}

/* ── Section headers ── */
.section-head {
    font-size: 1.05rem; font-weight: 700; color: #2C3E50;
    margin: 1.6rem 0 0.6rem 0; border-bottom: 2px solid #EBF5FB; padding-bottom: 6px;
}

/* ── Badges ── */
.badge {
    display: inline-block; padding: 3px 10px; border-radius: 20px;
    font-size: 0.73rem; font-weight: 700; color: #fff; margin: 2px 3px;
}
.badge-pos   { background: #27AE60; }
.badge-neu   { background: #F39C12; }
.badge-neg   { background: #E74C3C; }
.badge-topic { background: #2980B9; }

/* ── Summary box ── */
.summary-box {
    background: #EAF4FB; border-left: 5px solid #2980B9;
    border-radius: 8px; padding: 16px 20px;
    font-size: 0.95rem; line-height: 1.65; color: #1A2535;
}

/* ── Review card ── */
.review-card {
    background: #FDFEFE; border: 1px solid #E5E8E8;
    border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
}
.review-meta { font-size: 0.75rem; color: #7F8C8D; margin-bottom: 6px; }
.review-text { font-size: 0.91rem; color: #2C3E50; }
.review-tags { margin-top: 7px; }

/* ── Analyzer result ── */
.analyzer-result {
    background: #FDFEFE; border: 2px solid;
    border-radius: 12px; padding: 18px 22px; margin-top: 14px;
}
.score-big { font-size: 2.4rem; font-weight: 900; }

/* ── Submit review form ── */
.submit-preview {
    background: #FDFEFE; border-radius: 10px; padding: 14px 18px;
    margin: 10px 0; border-left: 5px solid;
}
.submit-preview-score { font-size: 1.6rem; font-weight: 800; }
.submit-success {
    background: #EAFAF1; border: 2px solid #27AE60;
    border-radius: 10px; padding: 14px 18px; margin-top: 10px;
    font-size: 0.95rem; color: #1E8449;
}
.star-display { font-size: 1.4rem; letter-spacing: 2px; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# 3.  NLP UTILITIES
# ════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def get_vader() -> SentimentIntensityAnalyzer:
    return SentimentIntensityAnalyzer()


def sentiment_score(text: str) -> dict:
    """Run VADER. Returns compound, pos, neu, neg, label."""
    scores = get_vader().polarity_scores(str(text))
    c = scores["compound"]
    label = "Positive" if c >= 0.05 else "Negative" if c <= -0.05 else "Neutral"
    return {
        "compound": round(c, 4),
        "pos":      round(scores["pos"], 3),
        "neu":      round(scores["neu"], 3),
        "neg":      round(scores["neg"], 3),
        "label":    label,
    }


def detect_topics(text: str) -> list[str]:
    """Keyword-based topic tagger. Returns list of matched topic labels."""
    lower = text.lower()
    tags = [t for t, kws in TOPIC_KEYWORDS.items() if any(kw in lower for kw in kws)]
    return tags if tags else ["General Feedback"]


def badge_html(label: str) -> str:
    css = {"Positive": "pos", "Neutral": "neu", "Negative": "neg"}.get(label, "neu")
    return f'<span class="badge badge-{css}">{label}</span>'


def topic_badge_html(tag: str) -> str:
    return f'<span class="badge badge-topic">{tag}</span>'


# ════════════════════════════════════════════════════════════════════
# 4.  DATA LOADING
# ════════════════════════════════════════════════════════════════════

def _run_nlp_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Shared: run VADER + topic tagger on every row."""
    sent = df["review_text"].apply(lambda t: pd.Series(sentiment_score(t)))
    df   = pd.concat([df.reset_index(drop=True), sent], axis=1)
    df["topics"]     = df["review_text"].apply(detect_topics)
    df["topics_str"] = df["topics"].apply(lambda t: ", ".join(t))
    return df


def _apply_semester_order(df: pd.DataFrame) -> pd.DataFrame:
    """Ordered Categorical for semesters — known ones chronologically, unknowns appended."""
    known   = [s for s in SEMESTER_ORDER if s in df["semester"].values]
    unknown = sorted(s for s in df["semester"].unique() if s not in SEMESTER_ORDER)
    df["semester"] = pd.Categorical(
        df["semester"], categories=known + unknown, ordered=True
    )
    return df


@st.cache_data(show_spinner="Loading sample data…")
def load_data(path: str) -> pd.DataFrame:
    """Load the bundled sample CSV."""
    if not os.path.exists(path):
        st.error(f"❌ Sample data not found: `{path}`.")
        st.stop()
    df = _run_nlp_pipeline(pd.read_csv(path))
    return _apply_semester_order(df)


@st.cache_data(show_spinner="Analysing your uploaded data…")
def load_uploaded_file(uploaded_file) -> tuple[pd.DataFrame, list[str]]:
    """
    Read, validate, and process an uploaded CSV.
    Returns (processed_df, list_of_warnings).
    Calls st.stop() on fatal errors so the user sees a clear message.
    """
    warnings: list[str] = []

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"❌ Could not read your file: {exc}")
        st.stop()

    # ── Required columns check ──
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        st.error(
            f"❌ Your CSV is missing: **{', '.join(sorted(missing))}**\n\n"
            f"Required: `course_id`, `course_name`, `review_text`, `rating`, `semester`"
        )
        st.stop()

    # ── Soft warnings ──
    if df["rating"].isna().any():
        warnings.append("Some rows had missing ratings — filled with 0.")
        df["rating"] = df["rating"].fillna(0)

    n_empty = df["review_text"].isna().sum()
    if n_empty:
        warnings.append(f"{n_empty} rows with empty review text were removed.")
        df = df.dropna(subset=["review_text"])

    if len(df) == 0:
        st.error("❌ No valid rows remain after cleaning.")
        st.stop()

    df = _run_nlp_pipeline(df)
    return _apply_semester_order(df), warnings


# ════════════════════════════════════════════════════════════════════
# 5.  COURSE SUMMARY (deterministic text)
# ════════════════════════════════════════════════════════════════════

def generate_course_summary(course_name: str, sub: pd.DataFrame) -> str:
    total = len(sub)
    if total == 0:
        return "No reviews match the current filters."

    pos_n = (sub["label"] == "Positive").sum()
    neu_n = (sub["label"] == "Neutral").sum()
    neg_n = (sub["label"] == "Negative").sum()
    pos_pct, neu_pct, neg_pct = pos_n/total*100, neu_n/total*100, neg_n/total*100
    avg_rating = sub["rating"].mean()

    if pos_pct >= 65:   sdesc = "very positively"
    elif pos_pct >= 50: sdesc = "positively"
    elif pos_pct >= 35: sdesc = "with mixed opinions"
    else:               sdesc = "negatively"

    all_tags  = [t for tags in sub["topics"] for t in tags]
    top3      = [t for t, _ in Counter(all_tags).most_common(3)]
    top3_str  = ", ".join(f"**{t}**" for t in top3) if top3 else "general course quality"

    neg_tags  = [t for tags in sub[sub["label"] == "Negative"]["topics"] for t in tags]
    neg_top   = Counter(neg_tags).most_common(1)
    neg_str   = f"**{neg_top[0][0]}**" if neg_top else "**no specific concern**"

    pos_tags  = [t for tags in sub[sub["label"] == "Positive"]["topics"] for t in tags]
    pos_top   = Counter(pos_tags).most_common(1)
    pos_str   = f"**{pos_top[0][0]}**" if pos_top else "**overall quality**"

    s = (
        f"Students generally view **{course_name}** {sdesc}, "
        f"with **{pos_pct:.0f}%** positive, **{neu_pct:.0f}%** neutral, "
        f"and **{neg_pct:.0f}%** negative. "
        f"Average rating: **{avg_rating:.1f} / 5**. "
        f"Top themes: {top3_str}. "
    )
    if neg_n > 0: s += f"Negative reviews mainly mention {neg_str}. "
    if pos_n > 0: s += f"Positive reviews frequently highlight {pos_str}."
    return s


# ════════════════════════════════════════════════════════════════════
# 6.  CHART HELPERS
# ════════════════════════════════════════════════════════════════════

CM = dict(t=30, b=20, l=10, r=10)   # common chart margin


def sentiment_donut(sub: pd.DataFrame) -> go.Figure:
    counts = sub["label"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]
    fig = px.pie(counts, names="Sentiment", values="Count", hole=0.55,
                 color="Sentiment", color_discrete_map=SENT_COLORS,
                 title="Sentiment Distribution")
    fig.update_traces(textposition="outside", textinfo="percent+label",
                      marker=dict(line=dict(color="#fff", width=2)))
    fig.update_layout(showlegend=False, margin=CM, height=320, title_font_size=13)
    return fig


def topic_bar(sub: pd.DataFrame) -> go.Figure:
    all_tags = [t for tags in sub["topics"] for t in tags]
    if not all_tags:
        return go.Figure()
    t_df = pd.DataFrame(Counter(all_tags).items(),
                        columns=["Topic", "Mentions"]).sort_values("Mentions")
    fig = px.bar(t_df, x="Mentions", y="Topic", orientation="h",
                 color="Mentions", color_continuous_scale=["#AED6F1", "#1A5276"],
                 text="Mentions", title="Topic / Theme Distribution")
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, margin=CM, height=320,
                      title_font_size=13, yaxis_title=None, xaxis_title="Mentions")
    return fig


def course_comparison_chart(df: pd.DataFrame) -> go.Figure:
    agg = (
        df.groupby(["course_id", "course_name"], observed=True)
        .agg(avg_compound=("compound", "mean"),
             pos_pct=("label", lambda s: (s == "Positive").mean() * 100))
        .reset_index().round({"avg_compound": 3, "pos_pct": 1})
    )
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Avg Sentiment Score", x=agg["course_id"], y=agg["avg_compound"],
        marker_color="#2980B9",
        text=agg["avg_compound"].apply(lambda v: f"{v:+.3f}"),
        textposition="outside", yaxis="y1",
    ))
    fig.add_trace(go.Scatter(
        name="% Positive Reviews", x=agg["course_id"], y=agg["pos_pct"],
        mode="markers+lines",
        marker=dict(size=10, color="#27AE60"),
        line=dict(color="#27AE60", dash="dot"), yaxis="y2",
    ))
    fig.update_layout(
        title="Course Comparison — Sentiment Score vs % Positive Reviews",
        title_font_size=13,
        yaxis=dict(title="Avg Compound Score", range=[-1, 1],
                   zeroline=True, zerolinecolor="#BDC3C7", gridcolor="#ECF0F1"),
        yaxis2=dict(title="% Positive Reviews", overlaying="y",
                    side="right", range=[0, 105], showgrid=False),
        legend=dict(orientation="h", y=-0.18), barmode="group",
        margin=dict(t=40, b=60, l=10, r=50), height=380,
        plot_bgcolor="#FDFEFE", paper_bgcolor="#FDFEFE",
    )
    return fig


def course_sparkline(
    course_id: str,
    course_name: str,
    ct: pd.DataFrame,
    delta: float,
) -> go.Figure:
    """
    Small individual line chart for one course's sentiment trend.
    Line colour reflects overall direction: green = improving, red = declining.
    """
    color = "#27AE60" if delta > 0.02 else "#E74C3C" if delta < -0.02 else "#F39C12"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ct["semester"],
        y=ct["avg_sentiment"],
        mode="lines+markers",
        line=dict(color=color, width=3),
        marker=dict(size=9, color=color,
                    line=dict(color="#fff", width=2)),
        fill="tozeroy",
        fillcolor=f"rgba(39,174,96,0.08)" if delta > 0.02 else
                  f"rgba(231,76,60,0.08)"  if delta < -0.02 else
                  f"rgba(243,156,18,0.08)",
        hovertemplate="%{x}: %{y:+.3f}<extra></extra>",
    ))
    # Threshold lines
    fig.add_hline(y=0.05,  line_dash="dot", line_color="#27AE60", line_width=1)
    fig.add_hline(y=-0.05, line_dash="dot", line_color="#E74C3C", line_width=1)

    # Subtitle showing delta
    delta_str  = f"{delta:+.3f}" if abs(delta) > 0.02 else "stable"
    title_text = (
        f"<b>{course_id}</b><br>"
        f"<span style='font-size:11px;color:{color}'>{delta_str}</span>"
    )

    fig.update_layout(
        title=dict(text=title_text, x=0.5, xanchor="center", font_size=13),
        height=210,
        margin=dict(t=50, b=30, l=30, r=10),
        yaxis=dict(range=[-1, 1], showgrid=True, gridcolor="#F0F0F0",
                   zeroline=True, zerolinecolor="#D5D8DC", tickfont_size=9),
        xaxis=dict(showgrid=False, tickfont_size=9),
        plot_bgcolor="#FDFEFE",
        paper_bgcolor="#FDFEFE",
        showlegend=False,
    )
    return fig


# ════════════════════════════════════════════════════════════════════
# 7.  SEMESTER-OVER-SEMESTER SECTION  ★ NEW ★
# ════════════════════════════════════════════════════════════════════

def semester_over_semester_section(
    df: pd.DataFrame,
    selected_courses: list[str],
    selected_semesters: list[str],
) -> None:
    """
    Renders:
      1. Delta cards — one per course showing the change from its
         previous semester to its most recent semester.
      2. Multi-line trend chart across all selected courses.
      3. Plain-English insight captions.
    """
    st.markdown(
        '<p class="section-head">📅 Semester-over-Semester Comparison</p>',
        unsafe_allow_html=True,
    )

    sub = df[
        df["course_id"].isin(selected_courses) &
        df["semester"].isin(selected_semesters)
    ]

    if sub.empty:
        st.info("No data available for the selected filters.")
        return

    # ── Per-course per-semester averages ──────────────────────────
    trend = (
        sub.groupby(["course_id", "course_name", "semester"], observed=True)["compound"]
        .mean()
        .reset_index()
        .rename(columns={"compound": "avg_sentiment"})
        .sort_values(["course_id", "semester"])
    )
    trend["avg_sentiment"] = trend["avg_sentiment"].round(3)

    # ── Delta cards ───────────────────────────────────────────────
    st.markdown("#### Change from previous semester")
    valid = [c for c in selected_courses if c in trend["course_id"].values]
    n_cols = min(len(valid), 5)

    if not valid:
        st.info("Not enough data to compute semester deltas.")
    else:
        cols = st.columns(n_cols)
        for i, cid in enumerate(valid):
            ct    = trend[trend["course_id"] == cid].reset_index(drop=True)
            cname = ct["course_name"].iloc[0]

            if len(ct) < 2:
                cols[i % n_cols].markdown(
                    f'<div class="delta-card delta-flat">'
                    f'<div class="delta-value" style="color:#F39C12">—</div>'
                    f'<div class="delta-label">{cid}</div>'
                    f'<div class="delta-sub">Need ≥ 2 semesters</div>'
                    f'</div>', unsafe_allow_html=True,
                )
                continue

            latest   = ct.iloc[-1]
            previous = ct.iloc[-2]
            delta    = latest["avg_sentiment"] - previous["avg_sentiment"]

            if delta > 0.02:
                icon, css, color, word = "📈", "delta-up",   "#27AE60", "improved"
            elif delta < -0.02:
                icon, css, color, word = "📉", "delta-down", "#E74C3C", "declined"
            else:
                icon, css, color, word = "➡️", "delta-flat", "#F39C12", "stable"

            cols[i % n_cols].markdown(
                f'<div class="delta-card {css}">'
                f'<div class="delta-value" style="color:{color}">{icon} {delta:+.3f}</div>'
                f'<div class="delta-label">{cid}</div>'
                f'<div class="delta-sub">{previous["semester"]} → {latest["semester"]}</div>'
                f'<div class="delta-sub" style="font-style:italic">Sentiment {word}</div>'
                f'</div>', unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Per-course sparklines (3 per row) ────────────────────────
    if trend["semester"].nunique() >= 2:
        st.markdown("#### Sentiment Trend per Course")

        COLS_PER_ROW = 3
        courses_with_data = [
            c for c in valid
            if len(trend[trend["course_id"] == c]) >= 2
        ]

        for row_start in range(0, len(courses_with_data), COLS_PER_ROW):
            batch = courses_with_data[row_start: row_start + COLS_PER_ROW]
            cols  = st.columns(COLS_PER_ROW)
            for j, cid in enumerate(batch):
                ct    = trend[trend["course_id"] == cid].reset_index(drop=True)
                cname = ct["course_name"].iloc[0]
                delta = ct.iloc[-1]["avg_sentiment"] - ct.iloc[-2]["avg_sentiment"]
                cols[j].plotly_chart(
                    course_sparkline(cid, cname, ct, delta),
                    use_container_width=True,
                )

        # Plain-English insight captions
        st.markdown("**Trend Insights:**")
        for cid in valid:
            ct = trend[trend["course_id"] == cid].reset_index(drop=True)
            if len(ct) < 2:
                continue
            cname       = ct["course_name"].iloc[0]
            first, last = ct.iloc[0], ct.iloc[-1]
            total_delta = last["avg_sentiment"] - first["avg_sentiment"]

            if total_delta > 0.02:
                desc, emoji = f"**improved** by **{total_delta:+.3f}** points", "✅"
            elif total_delta < -0.02:
                desc, emoji = f"**declined** by **{abs(total_delta):.3f}** points", "⚠️"
            else:
                desc, emoji = "remained **stable**", "ℹ️"

            st.caption(
                f"{emoji} **{cid} – {cname}**: Sentiment {desc} "
                f"from {first['semester']} ({first['avg_sentiment']:+.3f}) "
                f"to {last['semester']} ({last['avg_sentiment']:+.3f})."
            )
    else:
        st.info("Select at least 2 semesters to display the trend chart.")


# ════════════════════════════════════════════════════════════════════
# 8.  SUBMIT A REVIEW SECTION  ★ NEW ★
# ════════════════════════════════════════════════════════════════════

def submit_review_section(df: pd.DataFrame, data_path: str, using_upload: bool) -> None:
    """
    Interactive review submission form.
    - Live sentiment + topic preview updates as the user types.
    - On submit: appends to sample_course_reviews.csv, clears cache, reruns
      the app so the new review immediately appears in all charts.
    """
    st.divider()
    st.markdown(
        '<p class="section-head">✍️ Submit a Review</p>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Write your own course review below. "
        "Sentiment and topics are predicted **live as you type**. "
        "Hit **Submit** to save it — the dashboard updates instantly."
    )

    if using_upload:
        st.info(
            "ℹ️ You're viewing an uploaded dataset. "
            "Submitted reviews will be saved to **sample_course_reviews.csv** "
            "and visible when you switch back to sample data."
        )

    # ── Show success banner if a review was just submitted ──────────
    if st.session_state.get("just_submitted"):
        info = st.session_state["just_submitted"]
        st.markdown(
            f'<div class="submit-success">'
            f'✅ <b>Review submitted!</b> &nbsp;'
            f'Sentiment: <b>{info["label"]}</b> &nbsp;|&nbsp; '
            f'Score: <b>{info["compound"]:+.3f}</b> &nbsp;|&nbsp; '
            f'Topics: {" ".join(topic_badge_html(t) for t in info["topics"])}'
            f'</div>',
            unsafe_allow_html=True,
        )
        del st.session_state["just_submitted"]

    # ── Form fields ──────────────────────────────────────────────────
    # Build course options from existing data
    course_map = (
        df[["course_id", "course_name"]]
        .drop_duplicates()
        .sort_values("course_id")
    )
    course_options = [
        f"{r['course_id']} – {r['course_name']}"
        for _, r in course_map.iterrows()
    ]

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        selected_course_str = st.selectbox(
            "📚 Course", course_options, key="sub_course"
        )
        sub_course_id   = selected_course_str.split(" – ")[0]
        sub_course_name = selected_course_str.split(" – ", 1)[1]

    with col2:
        sub_semester = st.selectbox(
            "📅 Semester", SEMESTER_ORDER,
            index=len(SEMESTER_ORDER) - 1, key="sub_semester"
        )

    with col3:
        sub_rating = st.slider("⭐ Rating", 1, 5, 4, key="sub_rating")
        stars = "⭐" * sub_rating + "☆" * (5 - sub_rating)
        st.markdown(
            f'<div class="star-display">{stars}</div>',
            unsafe_allow_html=True,
        )

    # Key-counter pattern: increment on submit so Streamlit treats it as a new widget (renders empty)
    if "submit_count" not in st.session_state:
        st.session_state["submit_count"] = 0

    sub_text = st.text_area(
        "✏️ Your Review",
        height=130,
        placeholder="e.g. 'The professor was incredibly clear and the cloud labs gave me real hands-on experience…'",
        key=f"sub_text_{st.session_state['submit_count']}",
    )

    # ── Live sentiment preview (updates on every keystroke) ──────────
    if sub_text.strip():
        result = sentiment_score(sub_text)
        topics = detect_topics(sub_text)
        label  = result["label"]
        comp   = result["compound"]
        bc     = SENT_COLORS.get(label, "#7F8C8D")

        # Sentiment bar (pos / neu / neg proportions)
        pos_w = result["pos"] * 100
        neu_w = result["neu"] * 100
        neg_w = result["neg"] * 100

        st.markdown("**🔮 Live Preview**")
        st.markdown(
            f'<div class="submit-preview" style="border-left-color:{bc};">'

            # Score + label
            f'<span class="submit-preview-score" style="color:{bc}">'
            f'{comp:+.4f}</span>&ensp;{badge_html(label)}'
            f'<br>'

            # Proportion bar
            f'<div style="display:flex;height:8px;border-radius:4px;'
            f'overflow:hidden;margin:10px 0 6px 0;width:100%">'
            f'<div style="width:{pos_w:.0f}%;background:#27AE60"></div>'
            f'<div style="width:{neu_w:.0f}%;background:#F39C12"></div>'
            f'<div style="width:{neg_w:.0f}%;background:#E74C3C"></div>'
            f'</div>'

            # Labels under bar
            f'<span style="font-size:0.72rem;color:#7F8C8D">'
            f'Positive {result["pos"]:.0%} &nbsp;·&nbsp; '
            f'Neutral {result["neu"]:.0%} &nbsp;·&nbsp; '
            f'Negative {result["neg"]:.0%}</span>'
            f'<br><br>'

            # Topic tags
            f'<b>Detected topics:</b>&nbsp;'
            + "".join(topic_badge_html(t) for t in topics) +
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="color:#BDC3C7;font-size:0.88rem;padding:10px 0;">'
            '💡 Start typing your review to see live sentiment prediction…</div>',
            unsafe_allow_html=True,
        )

    # ── Submit button ────────────────────────────────────────────────
    col_btn, col_note = st.columns([1, 3])
    with col_btn:
        submit_clicked = st.button(
            "📨 Submit Review",
            type="primary",
            disabled=not sub_text.strip(),
            use_container_width=True,
        )
    with col_note:
        if not sub_text.strip():
            st.caption("Enter a review to enable the Submit button.")
        else:
            st.caption(f"Ready to submit to **{sub_course_id}** · {sub_semester} · ⭐{sub_rating}")

    if submit_clicked and sub_text.strip():
        # ── Compute final NLP result ──
        result = sentiment_score(sub_text)
        topics = detect_topics(sub_text)

        # ── Append new row to CSV ──
        new_row = pd.DataFrame([{
            "course_id":   sub_course_id,
            "course_name": sub_course_name,
            "review_text": sub_text.strip(),
            "rating":      sub_rating,
            "semester":    sub_semester,
        }])
        if os.path.exists(data_path):
            new_row.to_csv(data_path, mode="a", header=False, index=False)
        else:
            new_row.to_csv(data_path, index=False)

        # ── Clear cache so dashboard reloads with the new review ──
        st.cache_data.clear()

        # ── Store success info in session state (shown after rerun) ──
        st.session_state["just_submitted"] = {
            "label":    result["label"],
            "compound": result["compound"],
            "topics":   topics,
        }

        # ── Clear the text field by incrementing the key counter ──
        # (Streamlit forbids setting session_state for a rendered widget key in the same run;
        #  incrementing the counter forces a new widget key on rerun → renders empty)
        st.session_state["submit_count"] = st.session_state.get("submit_count", 0) + 1

        st.rerun()


# ════════════════════════════════════════════════════════════════════
# 9.  MAIN APPLICATION
# ════════════════════════════════════════════════════════════════════

def main():

    # ── Sidebar ─────────────────────────────────────────────────────
    # Defined FIRST so uploaded_file is available before load_data is called.
    with st.sidebar:
        st.markdown("### 🎓 Course Review\nExplorer")
        st.caption("ISEM 564 · Cloud / Big Data / ML")
        st.divider()

        # ── ★ Upload your own CSV ★ ────────────────────────────────
        st.markdown("**📂 Data Source**")
        uploaded_file = st.file_uploader(
            "Upload your own CSV",
            type=["csv"],
            help=(
                "Required columns:\n"
                "`course_id`, `course_name`, `review_text`, `rating`, `semester`"
            ),
        )
        if uploaded_file:
            st.markdown(
                f'<div class="upload-banner">✅ Using: <b>{uploaded_file.name}</b></div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("📄 Using: sample_course_reviews.csv")

        st.divider()
        filter_ph = st.container()   # filters rendered after df is loaded
        st.divider()
        stats_ph  = st.empty()
        st.caption("NLP: VADER + Keyword Topics")
        st.caption("Built for ISEM 564")

    # ── Load data ────────────────────────────────────────────────────
    upload_warnings: list[str] = []
    if uploaded_file is not None:
        df, upload_warnings = load_uploaded_file(uploaded_file)
    else:
        df = load_data(DATA_PATH)

    # ── Sidebar filters (now that df is ready) ────────────────────────
    semesters_available = [
        s for s in (
            df["semester"].cat.categories.tolist()
            if hasattr(df["semester"], "cat")
            else df["semester"].unique().tolist()
        )
        if s in df["semester"].values
    ]
    with filter_ph:
        selected_courses = st.multiselect(
            "📚 Filter by Course",
            options=sorted(df["course_id"].unique()),
            default=sorted(df["course_id"].unique()),
        )
        selected_semesters = st.multiselect(
            "📅 Filter by Semester",
            options=semesters_available,
            default=semesters_available,
        )
        sentiment_filter = st.radio(
            "🔎 Sentiment",
            ["All", "Positive", "Neutral", "Negative"],
        )

    stats_ph.caption(
        f"**{len(df)}** reviews · **{df['course_id'].nunique()}** courses"
    )

    # ── Page header ──────────────────────────────────────────────────
    st.markdown(
        "<h1 style='color:#2C3E50;margin-bottom:2px;'>"
        "🎓 Campus Course Review Explorer</h1>"
        "<p style='color:#7F8C8D;font-size:1rem;margin-top:0;'>"
        "Sentiment analysis &amp; topic mining on student course reviews</p>",
        unsafe_allow_html=True,
    )

    # Upload feedback
    for w in upload_warnings:
        st.warning(f"⚠️ {w}")

    if uploaded_file is not None:
        with st.expander(
            f"📋 Preview: {uploaded_file.name}  ({len(df)} rows loaded)",
            expanded=False,
        ):
            preview = ["course_id", "course_name", "semester", "rating", "review_text"]
            st.dataframe(df[preview].head(10), use_container_width=True, hide_index=True)

    # ── Guard: need at least one course ──────────────────────────────
    if not selected_courses:
        st.warning("⚠️  Please select at least one course in the sidebar.")
        return

    # ── Apply filters ────────────────────────────────────────────────
    mask = (
        df["course_id"].isin(selected_courses) &
        df["semester"].isin(selected_semesters)
    )
    if sentiment_filter != "All":
        mask &= df["label"] == sentiment_filter
    filtered = df[mask].copy()

    if filtered.empty:
        st.warning("⚠️  No reviews match the current filters.")
        return

    # ════════════════════════════════════════════════════════════
    # A — KPI Cards
    # ════════════════════════════════════════════════════════════
    st.markdown('<p class="section-head">📊 Key Metrics</p>', unsafe_allow_html=True)

    total    = len(filtered)
    avg_rat  = filtered["rating"].mean()
    avg_sent = filtered["compound"].mean()
    top_tag  = Counter(t for tags in filtered["topics"] for t in tags).most_common(1)
    top_tag_label = top_tag[0][0] if top_tag else "—"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{total}</div>'
            f'<div class="kpi-label">Total Reviews</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-value">{avg_rat:.2f}</div>'
            f'<div class="kpi-label">Avg Rating</div>'
            f'<div class="kpi-sub">{"⭐" * round(avg_rat)}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        sc = SENT_COLORS["Positive"] if avg_sent >= 0.05 else (
             SENT_COLORS["Negative"] if avg_sent <= -0.05 else SENT_COLORS["Neutral"])
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-value" style="color:{sc}">{avg_sent:+.3f}</div>'
            f'<div class="kpi-label">Avg Sentiment Score</div>'
            f'<div class="kpi-sub">VADER compound (−1 → +1)</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-value" style="font-size:1.1rem">{top_tag_label}</div>'
            f'<div class="kpi-label">Most Common Topic</div></div>',
            unsafe_allow_html=True,
        )
    st.markdown("<br>", unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════
    # B — Sentiment + Topic Distribution
    # ════════════════════════════════════════════════════════════
    st.markdown('<p class="section-head">📈 Sentiment & Topics</p>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(sentiment_donut(filtered), use_container_width=True)
    with col2:
        st.plotly_chart(topic_bar(filtered), use_container_width=True)

    # ════════════════════════════════════════════════════════════
    # C — Course Comparison
    # ════════════════════════════════════════════════════════════
    st.markdown('<p class="section-head">🏫 Course Comparison</p>', unsafe_allow_html=True)
    comp_df = df[df["course_id"].isin(selected_courses) &
                 df["semester"].isin(selected_semesters)]
    if comp_df["course_id"].nunique() >= 2:
        st.plotly_chart(course_comparison_chart(comp_df), use_container_width=True)
    else:
        st.info("Select at least 2 courses to see the comparison chart.")

    # ════════════════════════════════════════════════════════════
    # D — ★ Semester-over-Semester Comparison ★
    # ════════════════════════════════════════════════════════════
    semester_over_semester_section(df, selected_courses, selected_semesters)

    # ════════════════════════════════════════════════════════════
    # E — Course Summaries
    # ════════════════════════════════════════════════════════════
    st.markdown('<p class="section-head">📝 Course Summaries</p>', unsafe_allow_html=True)
    sum_df = df[df["course_id"].isin(selected_courses) &
                df["semester"].isin(selected_semesters)]
    for cid in selected_courses:
        sub = sum_df[sum_df["course_id"] == cid]
        if sub.empty:
            continue
        cname = sub["course_name"].iloc[0]
        st.markdown(
            f'<div class="summary-box">'
            f'<strong>🔬 {cid} — {cname}</strong><br><br>'
            f'{generate_course_summary(cname, sub)}'
            f'</div><br>',
            unsafe_allow_html=True,
        )

    # ════════════════════════════════════════════════════════════
    # F — Review Browser
    # ════════════════════════════════════════════════════════════
    st.markdown('<p class="section-head">📋 Review Browser</p>', unsafe_allow_html=True)

    search = st.text_input(
        "Search", placeholder="Type a keyword to filter reviews…",
        label_visibility="collapsed",
    )
    disp = filtered.copy()
    if search.strip():
        disp = disp[disp["review_text"].str.contains(search.strip(), case=False, na=False)]

    n = st.slider("Reviews to display", 5, min(80, max(5, len(disp))), 10)
    sample = disp.sample(n=min(n, len(disp)), random_state=42)

    if sample.empty:
        st.info("No reviews match the search term.")
    else:
        for _, row in sample.iterrows():
            tags_html = "".join(topic_badge_html(t) for t in row["topics"])
            st.markdown(
                f'<div class="review-card">'
                f'<div class="review-meta">'
                f'{badge_html(row["label"])} &nbsp;'
                f'<b>{row["course_id"]}</b> · {row["semester"]} · '
                f'Rating: {"⭐"*int(row["rating"])} &nbsp;|&nbsp; '
                f'Score: <b>{row["compound"]:+.3f}</b>'
                f'</div>'
                f'<div class="review-text">{row["review_text"]}</div>'
                f'<div class="review-tags">{tags_html}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with st.expander("📊 Raw data table"):
        show = ["course_id","semester","rating","label","compound","topics_str","review_text"]
        st.dataframe(
            disp[show].rename(columns={
                "course_id": "Course", "semester": "Semester", "rating": "Rating",
                "label": "Sentiment", "compound": "Score",
                "topics_str": "Topics", "review_text": "Review Text",
            }),
            use_container_width=True, hide_index=True,
        )

    # ════════════════════════════════════════════════════════════
    # G — Live Review Analyzer
    # ════════════════════════════════════════════════════════════
    st.divider()
    st.markdown('<p class="section-head">🧪 Live Review Analyzer</p>', unsafe_allow_html=True)
    st.caption("Paste any review → instant sentiment + topic tags, no page reload.")

    compare_course = st.selectbox(
        "Compare against course average (optional)",
        ["— none —"] + sorted(df["course_id"].unique()),
    )
    user_review = st.text_area(
        "Review text", height=120,
        placeholder="e.g. 'The workload was manageable and the professor explained concepts clearly…'",
        label_visibility="collapsed",
    )

    if st.button("🔍 Analyze Review", type="primary", disabled=not user_review.strip()):
        result = sentiment_score(user_review)
        topics = detect_topics(user_review)
        label  = result["label"]
        comp   = result["compound"]
        bc     = SENT_COLORS.get(label, "#7F8C8D")

        st.markdown(
            f'<div class="analyzer-result" style="border-color:{bc}">'
            f'<span class="score-big" style="color:{bc}">{comp:+.4f}</span>'
            f'&ensp;{badge_html(label)}'
            f'<br><br>'
            f'<b>Positive:</b> {result["pos"]:.0%} &nbsp;|&nbsp;'
            f'<b>Neutral:</b>  {result["neu"]:.0%} &nbsp;|&nbsp;'
            f'<b>Negative:</b> {result["neg"]:.0%}'
            f'<br><br><b>Detected topics:</b>&nbsp;'
            + "".join(topic_badge_html(t) for t in topics) +
            f'</div>',
            unsafe_allow_html=True,
        )

        fig_g = go.Figure(go.Indicator(
            mode="gauge+number", value=comp,
            number={"font": {"size": 30, "color": bc}},
            gauge={
                "axis":  {"range": [-1, 1], "tickwidth": 1},
                "bar":   {"color": bc, "thickness": 0.25},
                "steps": [{"range": [-1.0, -0.05], "color": "#FDEDEC"},
                           {"range": [-0.05, 0.05], "color": "#FEF9E7"},
                           {"range": [0.05,  1.0],  "color": "#EAFAF1"}],
                "threshold": {"line": {"color": bc, "width": 3},
                              "thickness": 0.75, "value": comp},
            },
            domain={"x": [0, 1], "y": [0, 1]},
        ))
        fig_g.update_layout(height=240, margin=dict(t=20, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_g, use_container_width=True)

        if compare_course != "— none —":
            cavg  = df[df["course_id"] == compare_course]["compound"].mean()
            delta = comp - float(cavg)
            fig_c = go.Figure(go.Bar(
                x=["Your Review", f"{compare_course} Avg"],
                y=[comp, round(float(cavg), 3)],
                marker_color=[bc, "#2980B9"],
                text=[f"{comp:+.3f}", f"{cavg:+.3f}"],
                textposition="outside",
            ))
            fig_c.update_layout(
                title=f"Your review vs {compare_course} average",
                yaxis_range=[-1, 1], height=260,
                margin=dict(t=40, b=10, l=0, r=0),
                plot_bgcolor="#FDFEFE", paper_bgcolor="#FDFEFE",
            )
            st.plotly_chart(fig_c, use_container_width=True)
            st.caption(
                f"Your review is **{abs(delta):.3f} points "
                f"{'above' if delta >= 0 else 'below'}** the "
                f"{compare_course} average of **{cavg:+.3f}**."
            )

    # ════════════════════════════════════════════════════════════
    # H — Submit a Review  ★ NEW ★
    # ════════════════════════════════════════════════════════════
    submit_review_section(
        df=df,
        data_path=DATA_PATH,
        using_upload=(uploaded_file is not None),
    )

    # ── Footer ──────────────────────────────────────────────────────
    st.divider()
    st.caption(
        "ISEM 564 · Campus Course Review Sentiment & Topic Explorer &nbsp;·&nbsp; "
        "NLP: VADER + keyword topic matching &nbsp;·&nbsp; "
        "Charts: Plotly · Framework: Streamlit"
    )


if __name__ == "__main__":
    main()
