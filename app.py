import json
import time
from datetime import datetime

import streamlit as st

# Adjust this import if your module path differs
from slm_demo.live import run_live


# =========================
# Page config
# =========================
st.set_page_config(
    page_title="Enterprise Tool-Calling SLM Demo",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================
# Custom CSS
# =========================
st.markdown(
    """
    <style>
        .main {
            padding-top: 1.2rem;
        }

        .block-container {
            max-width: 1400px;
            padding-top: 1.0rem;
            padding-bottom: 3rem;
        }

        .hero {
            padding: 2rem 2rem 1.5rem 2rem;
            border-radius: 20px;
            background: linear-gradient(135deg, #0f172a 0%, #111827 35%, #1e3a8a 100%);
            color: white;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: 0 10px 30px rgba(0,0,0,0.18);
        }

        .hero h1 {
            margin: 0 0 0.4rem 0;
            font-size: 2.2rem;
        }

        .hero p {
            margin: 0.25rem 0;
            color: #dbeafe;
            font-size: 1.03rem;
        }

        .section-title {
            margin-top: 1rem;
            margin-bottom: 0.4rem;
            font-weight: 700;
            font-size: 1.3rem;
        }

        .story-card {
            background: #111827;
            color: white;
            border-radius: 18px;
            padding: 1.1rem 1.1rem 1rem 1.1rem;
            border: 1px solid rgba(255,255,255,0.06);
            height: 100%;
        }

        .story-card h4 {
            margin-top: 0;
            margin-bottom: 0.35rem;
            font-size: 1.05rem;
        }

        .story-card p {
            margin-bottom: 0;
            color: #d1d5db;
            font-size: 0.95rem;
            line-height: 1.45;
        }

        .metric-card {
            background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
            border-radius: 18px;
            padding: 1rem 1rem 0.85rem 1rem;
            border: 1px solid #e5e7eb;
            box-shadow: 0 6px 18px rgba(15,23,42,0.05);
        }

        .metric-label {
            color: #64748b;
            font-size: 0.88rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }

        .metric-value {
            font-size: 1.8rem;
            font-weight: 800;
            color: #0f172a;
            margin-bottom: 0.2rem;
        }

        .metric-sub {
            color: #475569;
            font-size: 0.9rem;
        }

        .panel {
            background: #ffffff;
            border-radius: 20px;
            padding: 1.1rem 1.1rem 1rem 1.1rem;
            border: 1px solid #e5e7eb;
            box-shadow: 0 6px 18px rgba(15,23,42,0.05);
        }

        .model-panel {
            background: #ffffff;
            border-radius: 18px;
            padding: 1rem;
            border: 1px solid #e5e7eb;
            box-shadow: 0 6px 18px rgba(15,23,42,0.05);
            min-height: 420px;
        }

        .model-title {
            font-size: 1.1rem;
            font-weight: 800;
            margin-bottom: 0.25rem;
        }

        .pill {
            display: inline-block;
            padding: 0.24rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            margin-right: 0.35rem;
            margin-bottom: 0.35rem;
        }

        .pill-blue {
            background: #dbeafe;
            color: #1d4ed8;
        }

        .pill-green {
            background: #dcfce7;
            color: #166534;
        }

        .pill-amber {
            background: #fef3c7;
            color: #92400e;
        }

        .pill-red {
            background: #fee2e2;
            color: #991b1b;
        }

        .json-box {
            background: #0f172a;
            color: #e5e7eb;
            padding: 0.9rem;
            border-radius: 14px;
            font-family: monospace;
            font-size: 0.85rem;
            overflow-x: auto;
            border: 1px solid rgba(255,255,255,0.06);
        }

        .footer-note {
            color: #64748b;
            font-size: 0.88rem;
            line-height: 1.5;
        }

        .divider-space {
            height: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================
# Constants
# =========================
BASELINE_MODEL_ID = "qwen-local"
FINETUNED_MODEL_ID = "qwen-toolcalling"

DEFAULT_PROMPT = "Get revenue for Spain for Q1."

BENCHMARKS = {
    "baseline_test_exact": 24.0,
    "finetuned_test_exact": 95.7,
    "baseline_unseen_exact": 35.0,
    "finetuned_unseen_exact": 50.0,
    "training_samples": 2400,
    "evaluation_samples": 420,
    "trainable_params_pct": 0.75,
    "base_model": "Qwen3.5-2B",
    "hardware": "RTX 4070 Laptop GPU (8 GB VRAM)",
}


# =========================
# Helper functions
# =========================
def metric_card(label: str, value: str, sub: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_json(data):
    formatted = json.dumps(data, indent=2, ensure_ascii=False)
    st.markdown(
        f'<div class="json-box"><pre style="margin:0;">{formatted}</pre></div>',
        unsafe_allow_html=True,
    )


def get_action_pill(action: str):
    if action == "call":
        return '<span class="pill pill-green">CALL</span>'
    if action == "clarify":
        return '<span class="pill pill-amber">CLARIFY</span>'
    if action == "abstain":
        return '<span class="pill pill-red">ABSTAIN</span>'
    return '<span class="pill pill-blue">UNKNOWN</span>'


def render_result_block(title: str, result: dict, model_caption: str):
    st.markdown(f'<div class="model-title">{title}</div>', unsafe_allow_html=True)
    st.caption(model_caption)

    decision = result.get("decision", {})
    usage = result.get("usage") or {}
    valid = result.get("valid", False)

    action = decision.get("action", "unknown")
    latency = result.get("latency_s", None)
    total_tokens = usage.get("total_tokens", None)
    reasoning_tokens = None
    if isinstance(usage.get("completion_tokens_details"), dict):
        reasoning_tokens = usage["completion_tokens_details"].get("reasoning_tokens")

    st.markdown(get_action_pill(action), unsafe_allow_html=True)
    st.markdown(
        f"""
        <span class="pill pill-blue">Valid: {"Yes" if valid else "No"}</span>
        <span class="pill pill-blue">Latency: {latency:.2f}s</span>
        <span class="pill pill-blue">Tokens: {total_tokens if total_tokens is not None else "n/a"}</span>
        <span class="pill pill-blue">Reasoning tokens: {reasoning_tokens if reasoning_tokens is not None else "n/a"}</span>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Parsed Decision**")
    render_json(decision)

    if result.get("tool_results"):
        st.markdown("**Tool Results**")
        render_json(result["tool_results"])

    with st.expander("Raw output"):
        st.code(result.get("raw_output", ""), language="json")

    if not valid and result.get("error"):
        st.error(result["error"])


def run_and_time(prompt: str, model_id: str):
    start = time.perf_counter()
    result = run_live(prompt, model_id)
    end = time.perf_counter()
    result["_wall_time_s"] = end - start
    return result


# =========================
# Sidebar
# =========================
with st.sidebar:
    st.title("⚙️ Demo Controls")
    st.markdown("Use the controls below to compare the **baseline** and **fine-tuned** local SLMs.")

    user_prompt = st.text_area(
        "User request",
        value=DEFAULT_PROMPT,
        height=120,
        help="Try supported tool-routing prompts, clarification cases, or abstention cases.",
    )

    run_both = st.button("▶ Run side-by-side comparison", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("### Models")
    st.write(f"**Baseline:** `{BASELINE_MODEL_ID}`")
    st.write(f"**Fine-tuned:** `{FINETUNED_MODEL_ID}`")

    st.markdown("---")
    st.markdown("### Suggested demo prompts")
    example_prompts = [
        "Get revenue for Spain for Q1.",
        "List customer T-C921 orders for 2024.",
        "Find stock of T-SKU-681 at T-WH-20.",
        "Two independent checks: Find stock of T-SKU-367 at T-WH-13. Then Search Sales documents for travel policy T-177.",
        "Book a flight to Spain.",
    ]
    for p in example_prompts:
        if st.button(p, use_container_width=True):
            st.session_state["quick_prompt"] = p

    if "quick_prompt" in st.session_state:
        user_prompt = st.session_state["quick_prompt"]

    st.markdown("---")
    st.caption("This demo compares **local-only inference** via LM Studio-backed models.")


# =========================
# Hero section
# =========================
st.markdown(
    f"""
    <div class="hero">
        <h1>Enterprise Tool-Calling with a Local Fine-Tuned SLM</h1>
        <p><b>Goal:</b> Show how a small local model can be transformed into a specialized enterprise tool router.</p>
        <p><b>Base model:</b> {BENCHMARKS["base_model"]} · <b>Method:</b> BF16 LoRA fine-tuning · <b>Hardware:</b> {BENCHMARKS["hardware"]}</p>
        <p><b>Business message:</b> Private, local, low-cost agentic inference with a measurable quality uplift.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================
# KPI row
# =========================
k1, k2, k3, k4 = st.columns(4)
with k1:
    metric_card("Known tools accuracy", "24.0% → 95.7%", "+71.7 percentage points after LoRA")
with k2:
    metric_card("Unseen tools accuracy", "35.0% → 50.0%", "Partial generalization improvement")
with k3:
    metric_card("Training data", "2,400", "Synthetic tool-calling examples")
with k4:
    metric_card("Trainable parameters", "0.75%", "Only LoRA adapters updated")


st.markdown('<div class="section-title">1. Project Story</div>', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(
        """
        <div class="story-card">
            <h4>Problem</h4>
            <p>Generic small local LLMs are affordable and private, but their enterprise tool-routing quality is often too weak for reliable agentic workflows.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        """
        <div class="story-card">
            <h4>Approach</h4>
            <p>We created a synthetic benchmark for tool-calling behavior: tool selection, argument extraction, clarification, abstention, and multi-tool orchestration.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        """
        <div class="story-card">
            <h4>Training</h4>
            <p>We fine-tuned Qwen3.5-2B locally using BF16 LoRA on a laptop GPU, updating only 0.75% of the total parameters.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        """
        <div class="story-card">
            <h4>Outcome</h4>
            <p>The fine-tuned model became a specialized tool router: much stronger on known tools, more structured, and clearly better than the baseline.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-title">2. Live Side-by-Side Demo</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="panel">
        Enter a request and compare the behavior of the <b>baseline model</b> and the <b>fine-tuned model</b>.
        Focus on:
        <ul>
            <li>Does the model choose the correct action?</li>
            <li>Does it ask for clarification when required?</li>
            <li>Does it abstain on unsupported tasks?</li>
            <li>Does it extract tool arguments correctly?</li>
        </ul>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
st.text_area("Current request", value=user_prompt, height=100, key="display_prompt", disabled=True)

if run_both:
    with st.spinner("Running both models..."):
        baseline_result = run_and_time(user_prompt, BASELINE_MODEL_ID)
        finetuned_result = run_and_time(user_prompt, FINETUNED_MODEL_ID)

    st.session_state["baseline_result"] = baseline_result
    st.session_state["finetuned_result"] = finetuned_result
    st.session_state["last_prompt"] = user_prompt
    st.session_state["run_timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

if "baseline_result" in st.session_state and "finetuned_result" in st.session_state:
    st.info(
        f"Last run: {st.session_state.get('run_timestamp', 'n/a')} | Prompt: {st.session_state.get('last_prompt', '')}"
    )

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="model-panel">', unsafe_allow_html=True)
        render_result_block(
            "Baseline Model",
            st.session_state["baseline_result"],
            "Generic local SLM before specialization",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown('<div class="model-panel">', unsafe_allow_html=True)
        render_result_block(
            "Fine-Tuned Model",
            st.session_state["finetuned_result"],
            "LoRA-specialized local SLM for enterprise tool calling",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">3. Interpretation</div>', unsafe_allow_html=True)

    b = st.session_state["baseline_result"]
    f = st.session_state["finetuned_result"]

    b_action = (b.get("decision") or {}).get("action", "unknown")
    f_action = (f.get("decision") or {}).get("action", "unknown")

    colx, coly, colz = st.columns(3)
    with colx:
        metric_card("Baseline action", b_action.upper(), "Decision type chosen by the base model")
    with coly:
        metric_card("Fine-tuned action", f_action.upper(), "Decision type chosen by the specialized model")
    with colz:
        delta = (b.get("latency_s", 0) - f.get("latency_s", 0))
        metric_card("Latency difference", f"{delta:+.2f}s", "Baseline minus fine-tuned")

    st.markdown(
        """
        <div class="footer-note">
            <b>Reading tip:</b> In a live demo, explain not only whether the model is correct, but also
            <i>why</i> the answer matters. A better enterprise tool router should behave safely:
            <b>call when appropriate, clarify when necessary, and abstain when unsupported.</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-title">4. Evaluation Results</div>', unsafe_allow_html=True)

r1, r2 = st.columns(2)
with r1:
    st.markdown(
        """
        <div class="panel">
            <h4 style="margin-top:0;">Known Tools Benchmark</h4>
            <p><b>Before:</b> 24.0% exact match</p>
            <p><b>After LoRA:</b> 95.7% exact match</p>
            <p><b>Interpretation:</b> The model became highly reliable on the enterprise tool schemas it was trained for.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with r2:
    st.markdown(
        """
        <div class="panel">
            <h4 style="margin-top:0;">Unseen Tools Benchmark</h4>
            <p><b>Before:</b> 35.0% exact match</p>
            <p><b>After LoRA:</b> 50.0% exact match</p>
            <p><b>Interpretation:</b> Some generalization improved, but unseen-tool safety remains a limitation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### Key Takeaways")
t1, t2, t3 = st.columns(3)

with t1:
    st.markdown(
        """
        <div class="panel">
            <h4 style="margin-top:0;">What worked well</h4>
            <ul>
                <li>Massive uplift on known tools</li>
                <li>Reliable structured outputs</li>
                <li>Local training and inference on a laptop GPU</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with t2:
    st.markdown(
        """
        <div class="panel">
            <h4 style="margin-top:0;">What remains challenging</h4>
            <ul>
                <li>Clarification on unseen tools</li>
                <li>Abstention on unsupported actions</li>
                <li>Semantic safety beyond schema validation</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with t3:
    st.markdown(
        """
        <div class="panel">
            <h4 style="margin-top:0;">Business relevance</h4>
            <ul>
                <li>Private local deployment</li>
                <li>Lower cost than large hosted models</li>
                <li>Strong fit for controlled agentic workflows</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-title">5. Technical Architecture</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="panel">
        <b>Pipeline:</b><br><br>
        <b>Benchmark design</b> → synthetic JSONL dataset → <b>LoRA fine-tuning</b> on Qwen3.5-2B →
        BF16 evaluation → optional GGUF export → local inference via LM Studio →
        Streamlit front-end for live comparison and storytelling.
        <br><br>
        <b>Key technologies:</b> Python, Streamlit, LM Studio, Unsloth, PEFT/LoRA, PyTorch, local GPU inference.
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
st.markdown(
    """
    <div class="footer-note">
        <b>Important note:</b> The benchmark is synthetic and should not be interpreted as proof of general enterprise readiness.
        It is a controlled demo showing the value of <b>local specialization</b> for a defined tool-calling task.
    </div>
    """,
    unsafe_allow_html=True,
)