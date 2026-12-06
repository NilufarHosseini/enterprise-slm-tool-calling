import json
import time
from html import escape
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
            color: #ffffff;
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
            color: #ffffff;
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
            color: #0f172a;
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
            <div class="metric-label">{escape(str(label))}</div>
            <div class="metric-value">{escape(str(value))}</div>
            <div class="metric-sub">{escape(str(sub))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_json(data):
    st.code(json.dumps(data, indent=2, ensure_ascii=False, default=str), language="json")


def get_action_pill(action):
    styles = {"call": ("green", "CALL"), "clarify": ("amber", "CLARIFY"),
              "abstain": ("blue", "ABSTAIN")}
    color, label = styles.get(action, ("red", "UNKNOWN"))
    return f'<span class="pill pill-{color}">{label}</span>'


def get_action(result):
    decision = result.get("decision")
    return str(decision.get("action", "unknown")) if isinstance(decision, dict) else "unknown"


def seconds(value):
    return f"{value:.2f}s" if isinstance(value, (int, float)) else "n/a"


def render_result_block(title, result, model_caption):
    st.markdown(f'<div class="model-title">{escape(title)}</div>', unsafe_allow_html=True)
    st.caption(model_caption)
    if result.get("_request_error"):
        st.error("Local inference failed. Check LM Studio, the model identifier and available VRAM.")
        st.code(str(result["_request_error"]), language=None)
        return

    decision = result.get("decision")
    usage = result.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
    action = get_action(result)
    valid = result.get("valid", False)
    latency = seconds(result.get("latency_s"))
    total_tokens = usage.get("total_tokens")

    st.markdown(get_action_pill(action), unsafe_allow_html=True)
    st.markdown(
        f"""
        <span class="pill pill-blue">Schema valid: {'Yes' if valid else 'No'}</span>
        <span class="pill pill-blue">Latency: {latency}</span>
        <span class="pill pill-blue">Tokens: {escape(str(total_tokens if total_tokens is not None else 'n/a'))}</span>
        <span class="pill pill-blue">Reasoning tokens: {escape(str(reasoning_tokens if reasoning_tokens is not None else 'n/a'))}</span>
        """,
        unsafe_allow_html=True,
    )
    if decision is not None:
        st.markdown("**Parsed Decision**")
        render_json(decision)
    else:
        st.caption("No validated decision returned.")

    if result.get("tool_results"):
        st.markdown("**Synthetic Tool Results**")
        render_json(result["tool_results"])

    if not valid and result.get("error"):
        st.error(str(result["error"]))
    with st.expander("Raw output"):
        st.code(str(result.get("raw_output") or "(empty response)"), language="json")
        if result.get("finish_reason"):
            st.caption(f"Finish reason: {result['finish_reason']}")


def run_and_time(prompt, model_id):
    start = time.perf_counter()
    try:
        result = run_live(prompt, model_id)
        if not isinstance(result, dict):
            raise TypeError("run_live did not return a dictionary")
        result = dict(result)
    except Exception as exc:
        result = {"_request_error": f"{type(exc).__name__}: {exc}"}
    result["_wall_time_s"] = time.perf_counter() - start
    return result


# =========================
# Sidebar
# =========================

if "request_prompt" not in st.session_state:
    st.session_state.request_prompt = DEFAULT_PROMPT

if "run_requested" not in st.session_state:
    st.session_state.run_requested = False


def select_prompt(prompt):
    st.session_state.request_prompt = prompt
    st.session_state.run_requested = True


with st.sidebar:
    st.title("⚙️ Demo Controls")

    st.caption(
        "Compare the original and fine-tuned local models."
    )

    user_prompt = st.text_area(
        "User request",
        key="request_prompt",
        height=120,
    )

    manual_run = st.button(
        "▶ Run side-by-side comparison",
        use_container_width=True,
        type="primary",
        disabled=not user_prompt.strip(),
    )

    st.divider()

    st.markdown("### Models")
    st.write(f"**Baseline:** `{BASELINE_MODEL_ID}`")
    st.write(f"**Fine-tuned:** `{FINETUNED_MODEL_ID}`")

    st.divider()

    st.markdown("### Explore demo scenarios")

    
    example_prompts = {
        "📊 Sales Analytics":
            "What did Chile record as revenue during "
            "quarter 1 of calendar year 2026?",

        "📦 Missing Warehouse":
            "At a warehouse, how many units of "
            "X-SKU-753 remain?",

        "❓ Missing Model Metric":
            "Inspect performance of registered model "
            "x_model_33.",

        "🛡️ Unsupported Pipeline Operation":
            "Kick off x_pipeline_11 again now.",

        "🔀 Multiple Tool Calling":
            "Answer these independent requests together: "
            "For the year 2026, pull the order records "
            "associated with X-C820. In addition, "
            "Quarter 3, 2027, Denmark: retrieve units.",
    }


    for i, (label, prompt) in enumerate(
        example_prompts.items()
    ):
        st.button(
            label,
            key=f"example_{i}",
            on_click=select_prompt,
            args=(prompt,),
            use_container_width=True,
        )

    st.divider()

    st.caption(
        "Local-only inference powered by LM Studio. Tool outputs are synthetic; schema validity is not semantic correctness."
    )


user_prompt = st.session_state.request_prompt

auto_run = st.session_state.pop("run_requested", False)

run_both = bool(
    (manual_run or auto_run) and user_prompt.strip()
)



# =========================
# Hero section
# =========================
st.markdown(
    f"""
    <div class="hero">
        <h1>Enterprise Tool-Calling with a Local Fine-Tuned SLM</h1>
        <p><b>Goal:</b> Show how a small local model can be transformed into a specialized enterprise tool router.</p>
        <p><b>Base model:</b> {BENCHMARKS["base_model"]} · <b>Method:</b> BF16 LoRA fine-tuning · <b>Hardware:</b> {BENCHMARKS["hardware"]}</p>
        <p><b>Business message:</b> Local agentic inference with a measurable benchmark quality uplift.</p>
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
st.markdown("**Current request**")
st.code(user_prompt, language=None)

if run_both:
    with st.spinner("Running the original model..."):
        baseline_result = run_and_time(user_prompt, BASELINE_MODEL_ID)
    with st.spinner("Running the fine-tuned model..."):
        finetuned_result = run_and_time(user_prompt, FINETUNED_MODEL_ID)

    st.session_state["baseline_result"] = baseline_result
    st.session_state["finetuned_result"] = finetuned_result
    st.session_state["last_prompt"] = user_prompt
    st.session_state["run_timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

if "baseline_result" in st.session_state and "finetuned_result" in st.session_state:
    st.info(
        f"Last run: {st.session_state.get('run_timestamp', 'n/a')} | Prompt: {st.session_state.get('last_prompt', '')}"
    )

    if user_prompt != st.session_state.get("last_prompt"):
        st.caption("The results below belong to the previous request. Click Run to evaluate your edited request.")
    col_left, col_right = st.columns(2)

    with col_left:
        render_result_block(
            "Baseline Model",
            st.session_state["baseline_result"],
            "Generic local SLM before specialization",
        )

    with col_right:
        render_result_block(
            "Fine-Tuned Model",
            st.session_state["finetuned_result"],
            "LoRA-specialized local SLM for enterprise tool calling",
        )

    st.markdown('<div class="section-title">3. Interpretation</div>', unsafe_allow_html=True)

    b = st.session_state["baseline_result"]
    f = st.session_state["finetuned_result"]

    b_action = get_action(b)
    f_action = get_action(f)

    colx, coly, colz = st.columns(3)
    with colx:
        metric_card("Baseline action", b_action.upper(), "Decision type chosen by the base model")
    with coly:
        metric_card("Fine-tuned action", f_action.upper(), "Decision type chosen by the specialized model")
    with colz:
        bl, fl = b.get("latency_s"), f.get("latency_s")
        delta = f"{bl - fl:+.2f}s" if isinstance(bl, (int, float)) and isinstance(fl, (int, float)) else "n/a"
        metric_card("Latency difference", delta, "Baseline minus fine-tuned")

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
st.caption("Recorded BF16 zero-shot benchmark (300 known-tool and 120 unseen-tool questions), not live Q8_0 accuracy.")

r1, r2 = st.columns(2)
with r1:
    st.markdown(
        """
        <div class="panel">
            <h4 style="margin-top:0;">Known Tools Benchmark</h4>
            <p><b>Before:</b> 24.0% exact match</p>
            <p><b>After LoRA:</b> 95.7% exact match</p>
            <p><b>Interpretation:</b> The model achieved 287 of 300 exact matches on this synthetic test set.</p>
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
            <p><b>Interpretation:</b> All 60 supported calls were correct, but all 60 requests requiring clarification or abstention were incorrectly routed to tools.</p>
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
                <li>No hosted inference required for this local demo</li>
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