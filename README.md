# Campus Course Review Sentiment & Topic Explorer
**ISEM 564 — Cloud Computing, Big Data Applications and Machine Learning**

---

## Project Goal

Universities collect thousands of student course reviews each semester, but no one has time to read them all. This app uses **Natural Language Processing (NLP)** to automatically classify the sentiment of each review (Positive / Neutral / Negative), tag it with one or more thematic topics (e.g., Workload, Grading Clarity, Professor Clarity), and visualise the results in an interactive dashboard — giving students and faculty immediate insight into course strengths and pain points.

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│  sample_course_reviews.csv  (100 reviews, 5 courses)
└───────────────────┬─────────────────────────────┘
                    │ pd.read_csv()
                    ▼
┌─────────────────────────────────────────────────┐
│  Data Preprocessing Layer  (app.py)             │
│   • load_data()  ← @st.cache_data               │
│   • sentiment_score()  ← VADER                  │
│   • detect_topics()    ← keyword matching       │
└───────────────────┬─────────────────────────────┘
                    │ enriched DataFrame
                    ▼
┌─────────────────────────────────────────────────┐
│  Streamlit UI Layer  (app.py)                   │
│   • Sidebar: course / semester / sentiment      │
│   • KPI cards (4 metrics)                       │
│   • Sentiment donut chart (Plotly)              │
│   • Topic distribution bar chart (Plotly)       │
│   • Course comparison chart (Plotly)            │
│   • Course summary text (deterministic NLP)     │
│   • Review browser + keyword search             │
│   • Live review analyzer (VADER + topic tagger) │
└─────────────────────────────────────────────────┘
```

All processing runs **in-process** inside Streamlit — no backend server, no database, no external API calls.

---

## NLP / ML Method

### Sentiment Analysis — VADER
**VADER** (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based lexicon model specifically tuned for short, informal text (social media, reviews). It requires **no training data** and no internet connection.

| Output | Meaning |
|--------|---------|
| `compound` | Float in [−1, +1]. Overall sentiment strength. |
| `pos / neu / neg` | Proportions of each valence in the text. |
| Label | Positive (≥ 0.05) · Neutral (±0.05) · Negative (≤ −0.05) |

### Topic Detection — Keyword Matching
Each review is tagged with up to 9 predefined themes using **case-insensitive keyword substring matching**:

| Topic | Example seed keywords |
|-------|----------------------|
| Workload | workload, heavy, assignments, overwhelming |
| Grading Clarity | grading, rubric, fair, unclear, vague |
| Professor Clarity | professor, explains, engaging, office hours |
| Project Focus | project, deploy, build, capstone |
| Exams | exam, midterm, quiz, final |
| Course Difficulty | hard, challenging, manageable, tough |
| Practical Usefulness | practical, industry, career, applicable |
| Group Work | group, team, collaboration |
| Deadlines | deadline, submission, rushed, schedule |

### Course Summary — Deterministic Text Generation
The plain-English summary is assembled from statistics (no LLM, no randomness):
- % positive / neutral / negative reviews
- Top 3 most frequent topics
- Most frequent topic in negative reviews
- Most frequent topic in positive reviews

---

## How to Run Locally

### Prerequisites
- Python 3.10 or higher
- pip

### Step 1 — Install dependencies
```bash
cd campus_review_explorer_v2      # or wherever you placed the files
pip install -r requirements.txt
```

### Step 2 — Verify the data file
`sample_course_reviews.csv` must be in the **same folder** as `app.py`. It is included in this repo.

### Step 3 — Launch
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

**That's it — no API keys, no paid services, no internet required at runtime.**

---

## How to Deploy to Streamlit Cloud (Free)

1. Create a **public GitHub repository** and push all four files:
   - `app.py`
   - `sample_course_reviews.csv`
   - `requirements.txt`
   - `README.md`
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** → select your repo → set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt` automatically.
5. Your app will be live at `https://<your-app-name>.streamlit.app` within 2–3 minutes.

> No server management, no Docker, no charges for the free tier.

---

## Project File Structure

```
/
├── app.py                      # Complete Streamlit application (all logic)
├── sample_course_reviews.csv   # 100-row dataset (5 courses × 20 reviews)
├── requirements.txt            # 4 Python dependencies
└── README.md                   # This file
```

---

## Dataset Schema

| Column | Type | Description |
|--------|------|-------------|
| `course_id` | string | e.g. ISEM564, CS401 |
| `course_name` | string | Full course title |
| `review_text` | string | Student review (1–3 sentences) |
| `rating` | int 1–5 | Star rating |
| `semester` | string | e.g. Fall 2023 |

---

## Known Limitations

1. **Small dataset.** 100 reviews across 5 courses is enough for a demo but too small for statistically reliable conclusions. Production systems would need thousands of reviews per course.

2. **VADER is lexicon-based.** It can misclassify sarcasm ("Oh great, another useless assignment"), negations in complex sentences, and domain-specific jargon. It has no understanding of context.

3. **Keyword topic matching has no disambiguation.** The word "hard" triggers Course Difficulty regardless of whether the student means the course is hard or the textbook cover is hard.

4. **No user authentication.** Anyone with the URL can see all reviews. A production system would need role-based access (students vs. faculty vs. administrators).

5. **Static CSV.** Reviews cannot be added or updated through the UI. Production would connect to a database or university LMS API.

6. **No temporal trend analysis per topic.** The trend chart shows overall sentiment over time but does not break down which topics drove changes each semester.

---

## Future Improvements

| Improvement | Why it matters |
|-------------|---------------|
| **Transformer models (BERT, RoBERTa)** | Context-aware sentiment; handles negations, sarcasm, and nuance far better than VADER |
| **Larger real datasets** | Statistical significance; trend detection; per-demographic breakdowns |
| **LDA / BERTopic topic modelling** | Data-driven topic discovery instead of hand-coded keyword lists |
| **Real university review integrations** | Connect to Coursicle, RateMyProfessors API, or university LMS (Canvas, Blackboard) |
| **Semester-over-semester topic trends** | Track whether "Grading Clarity" complaints increased after a course restructuring |
| **Student vs. Faculty view modes** | Faculty see aggregated anonymous data; students see guidance on course selection |
| **Multilingual support** | Extend to reviews written in languages other than English |
| **Streaming cloud pipeline** | Replace CSV with Kafka → Spark Streaming → BigQuery for real-time ingestion at scale |

---

## 1-Minute Demo Script

> *Use this script when presenting the app live.*

---

**[0:00 — 0:10]  Hook**
> "Every semester, students leave hundreds of course reviews — but nobody reads them all. This app uses machine learning to read them for you."

**[0:10 — 0:20]  Overview & KPIs**
> "The Overview section shows four key metrics: total reviews, average rating, average sentiment score from VADER, and the most common theme across all reviews. Right now we can see [read the KPI values]."

**[0:20 — 0:30]  Charts**
> "The sentiment donut shows that [X]% of reviews are positive. The topic bar shows that [top topic] dominates — meaning students care most about [topic]. The course comparison chart lets us benchmark ISEM 564 against other courses side by side."

**[0:30 — 0:40]  Course Summary**
> "Here's the most powerful feature — a plain-English paragraph generated entirely by the NLP pipeline. [Read the ISEM 564 summary aloud]. No human wrote this — it's produced deterministically from the data."

**[0:40 — 0:50]  Live Analyzer**
> "Finally, let's test it live. I'll type a new review: *'The workload was heavy but the cloud labs were incredibly practical and directly applicable to my job.'* [Click Analyze.] VADER scores it as [label], compound score [value], and it correctly tags Workload and Practical Usefulness."

**[0:50 — 1:00]  Close**
> "This is a fully local app — no API keys, no paid services. Deploy it to Streamlit Cloud for free in under five minutes. The same pipeline could scale to thousands of reviews using Spark and BigQuery, which is exactly where ISEM 564 comes in."

---

*Built for ISEM 564 — Cloud Computing, Big Data Applications and Machine Learning*
