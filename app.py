from flask import Flask, render_template_string, request
import PyPDF2
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import io

app = Flask(__name__)

# Load model once at startup
model = SentenceTransformer('all-MiniLM-L6-v2')

# --- DATABASE (Expanded with Unique Emojis) ---
TECH_DB = ["python", "sql", "java", "javascript", "aws", "azure", "docker", "kubernetes", "react", "tableau", "excel", "git", "machine learning", "data analysis", "html", "css", "mongodb", "power bi", "tensorflow", "pytorch", "flask", "django"]
PORTALS = [
    ('LinkedIn', 'https://www.linkedin.com/jobs/', '💼'),
    ('Naukri', 'https://www.naukri.com/', '🇮🇳'),
    ('Indeed', 'https://www.indeed.com/', '🔍'),
    ('GitHub Jobs', 'https://github.com/about/careers', '🐙'),
    ('HackerRank', 'https://www.hackerrank.com/jobs/', '💻'),
    ('Wellfound', 'https://wellfound.com/jobs', '🦄'),
    ('Glassdoor', 'https://www.glassdoor.com/Job/index.htm', '🏢'),
    ('SimplyHired', 'https://www.simplyhired.com/', '📑'),
    ('CareerBuilder', 'https://www.careerbuilder.com/', '🏗️'),
    ('ZipRecruiter', 'https://www.ziprecruiter.com/', '⚡'),
    ('Monster', 'https://www.monster.com/', '👹'),
    ('FlexJobs', 'https://www.flexjobs.com/', '🏠')
]

# --- RESULT UI ---
RESULT_UI = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Detailed Analysis</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root { --neon-blue: #00d2ff; --bg: #050505; }
        body { background: var(--bg); color: #e2e8f0; font-family: 'Segoe UI', sans-serif; padding: 40px; min-height: 100vh; }
        .glass-panel { background: rgba(255, 255, 255, 0.03); border: 2px solid rgba(0, 210, 255, 0.2); border-radius: 24px; padding: 40px; }
        .highlight-box { border: 2px solid var(--neon-blue); padding: 25px; border-radius: 15px; background: rgba(0, 210, 255, 0.05); height: 100%; }
        .score-val { font-size: 5rem; font-weight: 900; color: #00d2ff; line-height: 1; }
        .skill-tag { background: rgba(0, 210, 255, 0.1); border: 1px solid #00d2ff; color: #fff; padding: 5px 12px; border-radius: 5px; margin: 4px; display: inline-block; font-size: 0.8rem; }
        .btn-learn { background: transparent; border: 1px solid #00d2ff; color: #00d2ff; width: 100%; margin-top: 10px; font-weight: bold; font-size: 0.8rem; text-decoration: none; display: block; text-align: center; padding: 8px; border-radius: 5px; }
        .btn-learn:hover { background: #00d2ff; color: #000; }
    </style>
</head>
<body>
    <div class="container-fluid glass-panel">
        <h2 class="text-center mb-5 fw-bold text-uppercase">📝 Resume Intelligence Report 🤖</h2>
        <div class="row g-4">
            <div class="col-lg-4 text-center">
                <div class="score-val">{{ best_score }}%</div>
                <div class="mt-2 fw-bold text-info">🎯 INTERVIEW PROBABILITY: {% if best_score > 70 %}⚡ HIGH{% elif best_score > 50 %}🔍 MODERATE{% else %}⚠️ LOW{% endif %}</div>
                <div class="mt-4 text-start p-3 rounded bg-dark border-start border-info border-4">
                    <h6 class="text-info fw-bold">🏆 AI BEST MATCH</h6>
                    <p class="small mb-0">JD #{{ best_index }} is your strongest match. We predict a <b>High interview probability</b> based on semantic similarity. ✨</p>
                </div>
            </div>
            <div class="col-lg-4">
                <div class="highlight-box">
                    <h6 class="text-info fw-bold mb-4 text-center">📊 ANALYSIS TRENDS</h6>
                    <div style="height: 250px;"><canvas id="matchChart"></canvas></div>
                </div>
            </div>
            <div class="col-lg-4">
                <div class="highlight-box d-flex flex-column">
                    <h6 class="text-info fw-bold mb-3">💡 LEARNING PATH</h6>
                    <div class="mb-3">
                        {% for gap in best_gaps[:6] %}
                            <span class="skill-tag">{{ gap|upper }}</span>
                        {% endfor %}
                    </div>
                    <div class="mt-auto">
                        <a href="https://www.coursera.org/search?query={{ best_gaps[0] if best_gaps else 'Tech' }}" target="_blank" class="btn btn-learn">🎓 Upskill on Coursera</a>
                        <a href="https://www.linkedin.com/jobs/search/?keywords={{ best_gaps[0] if best_gaps else 'Software' }}" target="_blank" class="btn btn-learn">💼 View Relevant Jobs</a>
                    </div>
                </div>
            </div>
        </div>
        <div class="text-center mt-5"><a href="/" class="btn btn-lg btn-info px-5 rounded-pill fw-bold">🚀 Return to Terminal</a></div>
    </div>
    <script>
        new Chart(document.getElementById('matchChart'), {
            type: 'bar',
            data: { labels: ['JD 1', 'JD 2', 'JD 3'], datasets: [{ data: {{ all_scores | tojson }}, backgroundColor: '#00d2ff', borderRadius: 8 }] },
            options: { maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 100, ticks: {color: '#fff'} }, x: { ticks: {color: '#fff'} } } }
        });
    </script>
</body>
</html>
"""

# --- MASTER UI (SPACE-FILLING LAYOUT) ---
MASTER_UI = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Resume Terminal</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body { background: #020617; color: #fff; font-family: 'Inter', sans-serif; height: 100vh; padding: 20px; overflow: hidden; }
        .panel { background: #0f172a; border: 1px solid #1e293b; border-radius: 16px; padding: 20px; display: flex; flex-direction: column; height: 100%; }
        .scroll { overflow-y: auto; flex: 1; scrollbar-width: none; }
        .form-control, .form-select { background: #020617; border: 1px solid #334155; color: #fff; margin-bottom: 15px; }
        .highlight-txt { color: #38bdf8; font-weight: 800; text-uppercase: true; letter-spacing: 1px; }
        .btn-analyze { background: #38bdf8; color: #000; font-weight: 800; padding: 16px; border-radius: 12px; width: 100%; border: none; margin-top: 10px; }
        .tip-card { background: rgba(56, 189, 248, 0.05); border-left: 3px solid #38bdf8; padding: 10px; margin-bottom: 8px; border-radius: 6px; font-size: 0.78rem; }
        .portal-btn { display: block; padding: 10px; background: rgba(56, 189, 248, 0.05); border: 1px solid #1e293b; border-radius: 10px; color: #38bdf8; text-decoration: none; margin-bottom: 8px; font-weight: bold; text-align: center; font-size: 0.82rem; transition: 0.3s; }
        .portal-btn:hover { background: #38bdf8; color: #000; }
    </style>
</head>
<body>
    <div class="row h-100 g-3">
        <div class="col-md-3">
            <div class="panel">
                <h6 class="text-info fw-bold mb-3 text-uppercase">🧠 AI INTELLIGENCE TIPS</h6>
                <div class="scroll">
                    <div class="tip-card">🤖 <b>Contextual Logic:</b> SBERT understands that "Java" and "Spring Boot" are linked.</div>
                    <div class="tip-card">📈 <b>Impact Metrics:</b> AI values numbers like "$2M revenue" or "50% faster."</div>
                    <div class="tip-card">💎 <b>Clean Formatting:</b> Simple layouts prevent AI parsing errors.</div>
                    <div class="tip-card">🎯 <b>Vector Mapping:</b> Your resume is mapped into a 384D vector space.</div>
                    <div class="tip-card">🚫 <b>No Stuffing:</b> Natural flow beats random keyword lists.</div>
                    <div class="tip-card">✨ <b>Action Verbs:</b> Use 'Engineered' or 'Architected' for higher scores.</div>
                    <div class="tip-card">📑 <b>PDF Stability:</b> PDF ensures fonts don't shift during AI reading.</div>
                    <div class="tip-card">🔗 <b>GitHub Proof:</b> Live links increase "trust" scores in AI filters.</div>
                    <div class="tip-card">🛠️ <b>Tool Matching:</b> Mention specific tools (Docker, AWS) for niche roles.</div>
                    <div class="tip-card">🌍 <b>Global Standards:</b> Our AI uses universal LinkedIn skill taxonomies.</div>
                </div>
            </div>
        </div>
        <div class="col-md-6">
            <div class="panel" style="border-top: 4px solid #38bdf8;">
                <h5 class="text-center text-info mb-4">🖥️ AI ANALYSIS TERMINAL</h5>
                <form action="/analyze" method="post" enctype="multipart/form-data" class="h-100 d-flex flex-column">
                    <div class="scroll px-1">
                        <label class="highlight-txt small">📤 UPLOAD RESUME (PDF)</label>
                        <input type="file" name="resume" class="form-control" required>
                        <label class="highlight-txt small mt-2">⚙️ ANALYSIS MODE</label>
                        <select id="jd_count" class="form-select" onchange="toggleJDs()">
                            <option value="1">Single JD Analysis 🎯</option>
                            <option value="2">Dual JD Comparison ⚖️</option>
                            <option value="3">Triple JD Benchmarking 🏆</option>
                        </select>
                        <div id="jd_area">
                            <textarea name="jd1" class="form-control" rows="4" placeholder="Enter Primary JD..." required></textarea>
                            <textarea name="jd2" id="jd2" class="form-control d-none" rows="3" placeholder="Enter Secondary JD..."></textarea>
                            <textarea name="jd3" id="jd3" class="form-control d-none" rows="3" placeholder="Enter Tertiary JD..."></textarea>
                        </div>
                    </div>
                    <button type="submit" class="btn-analyze">GENERATE INSIGHTS ⚡</button>
                </form>
            </div>
        </div>
        <div class="col-md-3">
            <div class="panel">
                <h6 class="text-info fw-bold mb-3 text-uppercase">🌐 GLOBAL JOB PORTALS</h6>
                <div class="scroll">
                    {% for name, link, emoji in portals %}
                    <a href="{{ link }}" target="_blank" class="portal-btn">{{ emoji }} {{ name }}</a>
                    {% endfor %}
                </div>
            </div>
        </div>
    </div>
    <script>
        function toggleJDs() {
            const count = document.getElementById('jd_count').value;
            document.getElementById('jd2').classList.toggle('d-none', count < 2);
            document.getElementById('jd3').classList.toggle('d-none', count < 3);
        }
    </script>
</body>
</html>
"""

def process_data(res_txt, jd_txt):
    found_jd = [s for s in TECH_DB if s in jd_txt.lower()]
    found_res = [s for s in TECH_DB if s in res_txt.lower()]
    gaps = sorted(list(set(found_jd) - set(found_res)))
    emb = model.encode([res_txt, jd_txt])
    score = int(cosine_similarity([emb[0]], [emb[1]])[0][0] * 100)
    return score, gaps

@app.route("/")
def home(): return render_template_string(MASTER_UI, portals=PORTALS)

@app.route("/analyze", methods=["POST"])
def analyze():
    f = request.files.get("resume")
    pdf = PyPDF2.PdfReader(io.BytesIO(f.read()))
    res_txt = "".join([p.extract_text() for p in pdf.pages])
    all_scores, all_gaps = [], []
    for i in range(1, 4):
        jd = request.form.get(f"jd{i}")
        if jd and len(jd.strip()) > 10:
            s, g = process_data(res_txt, jd)
            all_scores.append(s); all_gaps.append(g)
        else:
            all_scores.append(0); all_gaps.append([])
    best_score = max(all_scores)
    best_index = all_scores.index(best_score) + 1
    best_gaps = all_gaps[all_scores.index(best_score)]
    return render_template_string(RESULT_UI, best_score=best_score, best_index=best_index, best_gaps=best_gaps, all_scores=all_scores)

if __name__ == "__main__":
    app.run(debug=True, port=5001)