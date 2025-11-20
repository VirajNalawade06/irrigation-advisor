import os
from dotenv import load_dotenv

# Load environment variables early so installed packages (crewai) pick them up
load_dotenv()

# Force CrewAI to use Gemini 2.5 Flash by default (reads GEMINI_API_KEY from .env)
# Prefer the stable `gemini-2.5-flash` model instead of the preview name.
os.environ.setdefault("MODEL", "gemini/gemini-2.5-flash")

import streamlit as st
import requests
from crewai import Agent, Crew
from crewai.llm import LLM
import matplotlib.pyplot as plt
from crewai.task import Task

# --- Custom styling for a cleaner, attractive UI ---
st.markdown(
    """
    <style>
    .app-header {padding:12px 18px; border-radius:12px; background:linear-gradient(90deg,#f0f7ff,#ffffff); box-shadow:0 6px 18px rgba(20,40,80,0.06);}
    .hero-title {font-size:28px; font-weight:700; color:#0b3d91; margin-bottom:4px}
    .hero-sub {color:#4b5563; margin-top:0; margin-bottom:6px}
    .card {background:#ffffff; border-radius:10px; padding:16px; box-shadow:0 6px 18px rgba(20,40,80,0.04);}
    .muted {color:#6b7280}
    .agent-badge {display:inline-block; padding:6px 10px; background:#eef2ff; color:#1e40af; border-radius:999px; font-weight:600}
    .result-header {font-size:18px; font-weight:600; color:#0b3d91}
    </style>
    """,
    unsafe_allow_html=True,
)

# Read Gemini API key from environment (loaded from .env above)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ImportError(
        "GEMINI_API_KEY not found. Add GEMINI_API_KEY to your .env file."
    )

# List of candidate Gemini models to try. The app will let you detect which one works
# for your API/key and persist the chosen model to `.env`.
MODEL_CANDIDATES = [
    "gemini/gemini-2.5-flash",
    "gemini/gemini-2.5-flash-preview-04-17",
    "gemini/gemini-1.5-flash",
    "gemini/gemini-1.5-pro",
    "gemini/gemini-2.0-flash-001",
]

from dotenv import set_key, find_dotenv


def try_create_llm(model_name: str):
    """Try to create an LLM for `model_name`. Return (llm, error_str)."""
    try:
        os.environ["MODEL"] = model_name
        llm = LLM(model=model_name, temperature=0.7, api_key=GEMINI_API_KEY)
        return llm, None
    except Exception as e:
        return None, str(e)


def list_gemini_models(api_key: str) -> tuple[list[dict], str | None]:
    """Call Google GenAI ListModels (try v1 and v1beta) and return models list or error."""
    endpoints = [
        "https://generativelanguage.googleapis.com/v1/models",
        "https://generativelanguage.googleapis.com/v1beta/models",
    ]
    headers = {"Content-Type": "application/json"}
    for ep in endpoints:
        try:
            resp = requests.get(ep, params={"key": api_key}, headers=headers, timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                models = data.get("models") or data.get("model") or []
                # Normalize to list of dicts
                if isinstance(models, dict):
                    models = [models]
                return models, None
            else:
                # continue to next endpoint
                last_err = f"{ep} -> {resp.status_code}: {resp.text}"
        except Exception as e:
            last_err = str(e)
    return [], last_err


def detect_model_from_list(models: list[dict], candidates: list[str]) -> tuple[str | None, dict | None]:
    """Try to find a candidate model in the list that supports generateContent (or similar).
    Returns (model_name, model_info) or (None, None).
    """
    for m in models:
        name = m.get("name") or m.get("model") or ""
        # Check if model supports generateContent / generateText
        supported = m.get("supportedGenerationMethods") or m.get("supportedMethods") or m.get("supported_features") or []
        if isinstance(supported, str):
            supported = [supported]
        for cand in candidates:
            if cand in name:
                # prefer ones that mention generateContent
                if any("generatecontent" in s.lower() or "generate" in s.lower() for s in supported):
                    return name, m
                # if no supportedMethods info, still accept
                return name, m
    # fallback: try substring match of candidates
    for cand in candidates:
        for m in models:
            name = m.get("name") or ""
            if cand in name:
                return name, m
    return None, None


def persist_model_to_env(model_name: str) -> None:
    """Write MODEL to the .env file so future runs use the selected model."""
    env_path = find_dotenv()
    if not env_path:
        # create a .env in project root
        env_path = os.path.join(os.getcwd(), ".env")
        open(env_path, "a").close()
    try:
        set_key(env_path, "MODEL", model_name)
    except Exception:
        # fallback: append/replace manually
        lines = []
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
        except Exception:
            lines = []
        found = False
        for i, l in enumerate(lines):
            if l.strip().startswith("MODEL="):
                lines[i] = f"MODEL={model_name}\n"
                found = True
                break
        if not found:
            lines.append(f"MODEL={model_name}\n")
        with open(env_path, "w", encoding="utf-8") as f:
            f.writelines(lines)


def create_agents_and_crew(llm_instance):
    """Create Agent objects and a Crew using the provided LLM instance."""
    irrigation = Agent(
        role="Expert irrigation planner",
        goal="Calculate irrigation schedule based on crop type, soil, area, and weather",
        backstory="You are an experienced agricultural engineer specializing in irrigation.",
        llm=llm_instance,
    )

    soil = Agent(
        role="Soil and crop advisor",
        goal="Give recommendations on soil water retention, fertilization, and irrigation needs",
        backstory="Y" \
        "ou are a soil scientist advising vegetable farmers.",
        llm=llm_instance,
    )

    weather = Agent(
        role="Weather expert",
        goal="Analyze weather inputs to adjust irrigation recommendations",
        backstory="You are a meteorologist specializing in farming-related weather forecasts.",
        llm=llm_instance,
    )

    crew_obj = Crew(agents=[irrigation, soil, weather])
    return irrigation, soil, weather, crew_obj


# Sidebar removed — initialize LLM from the `MODEL` environment variable (or fallback)
preferred_model = os.environ.get("MODEL", "gemini/gemini-2.5-flash")
if "llm_instance" not in st.session_state:
    st.session_state.llm_instance = None
    st.session_state.crew_obj = None
    st.session_state.irrigation = None
    st.session_state.soil = None
    st.session_state.weather = None

if st.session_state.llm_instance is None:
    llm_try, llm_err = try_create_llm(preferred_model)
    if llm_try:
        st.session_state.llm_instance = llm_try
        # persist_model_to_env(preferred_model)  # keep .env unchanged
    else:
        st.warning(f"Could not initialize LLM for preferred model {preferred_model}: {llm_err}")

# Ensure agents and crew are created using the chosen llm
if st.session_state.llm_instance and st.session_state.crew_obj is None:
    try:
        (st.session_state.irrigation, st.session_state.soil, st.session_state.weather, st.session_state.crew_obj) = create_agents_and_crew(st.session_state.llm_instance)
    except Exception as e:
        st.error(f"Failed to create agents/crew: {e}")

# Expose local variables for the rest of the script to use
llm_instance = st.session_state.llm_instance
irrigation_planner = st.session_state.irrigation
soil_advisor = st.session_state.soil
weather_analyzer = st.session_state.weather
crew = st.session_state.crew_obj

# -----------------------------
# Ensure agents/crew exist. If they were created earlier via the sidebar flow
# they will be stored in session_state. Only create them now if a working
# `llm_instance` is available and session_state doesn't already have them.
if not (irrigation_planner and soil_advisor and weather_analyzer and crew):
    if llm_instance is None:
        st.warning("LLM not initialized yet. Use the sidebar to detect or select a working Gemini model.")
        # leave agents/crew as None until detection occurs
        irrigation_planner = irrigation_planner or None
        soil_advisor = soil_advisor or None
        weather_analyzer = weather_analyzer or None
        crew = crew or None
    else:
        try:
            irrigation_planner = irrigation_planner or Agent(
                role="Expert irrigation planner",
                goal="Calculate irrigation schedule based on crop type, soil, area, and weather",
                backstory="You are an experienced agricultural engineer specializing in irrigation.",
                llm=llm_instance,
            )

            soil_advisor = soil_advisor or Agent(
                role="Soil and crop advisor",
                goal="Give recommendations on soil water retention, fertilization, and irrigation needs",
                backstory="You are a soil scientist advising vegetable farmers.",
                llm=llm_instance,
            )

            weather_analyzer = weather_analyzer or Agent(
                role="Weather expert",
                goal="Analyze weather inputs to adjust irrigation recommendations",
                backstory="You are a meteorologist specializing in farming-related weather forecasts.",
                llm=llm_instance,
            )

            crew = crew or Crew(agents=[irrigation_planner, soil_advisor, weather_analyzer])
        except Exception as e:
            st.error(f"Failed to initialize agents/crew with selected LLM: {e}")

# -----------------------------
# Initialize Session State for Chat
# -----------------------------
if "conversation" not in st.session_state:
    st.session_state.conversation = []

# -----------------------------
# Streamlit UI
# -----------------------------
st.markdown(
        """
        <div class="app-header">
            <div style="display:flex; align-items:center; gap:12px">
                <div style="font-size:34px">💧</div>
                <div>
                    <div class="hero-title">Agent-based Water Management for Vegetable Farming</div>
                    <div class="hero-sub muted">Collaborative AI agents generate irrigation recommendations and visual schedules.</div>
                </div>
                <div style="margin-left:auto"> <span class="agent-badge">Agents</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
)
st.markdown(
    """
    This interactive tool helps farmers optimize water usage for vegetable crops.
    Provide a few farm details and get AI-powered irrigation recommendations.
    """
)

# --- User Inputs: attractive form layout ---
with st.form("input_form", clear_on_submit=False):
    form_cols = st.columns([2, 1])
    with form_cols[0]:
        crop = st.selectbox(
            "Crop Type",
            ["Tomato", "Cucumber", "Lettuce", "Spinach", "Carrot", "Other"],
            help="Choose the main crop grown on the plot.",
        )
        soil_type = st.selectbox(
            "Soil Type",
            ["Sandy", "Loamy", "Clay", "Silty"],
            help="Soil texture affects water retention and irrigation frequency.",
        )
        area = st.number_input("Farm Area (sq. meters)", min_value=1, value=100, step=1)

    with form_cols[1]:
        weather = st.text_input("Current Weather (optional)", "", help="E.g., sunny, light rain, hot and dry")
        st.markdown("<div class='card' style='text-align:center'>\n<strong class='muted'>Plot Area</strong><br><span style='font-size:20px'>" + f"{area}" + " sqm</span>\n</div>", unsafe_allow_html=True)

    submit_pressed = st.form_submit_button("Get Water Management Advice 💡")

    if submit_pressed:
        if not crop or area <= 0:
            st.warning("Please fill all fields correctly.")
        else:
            prompt = f"""
            Crop: {crop}
            Soil: {soil_type}
            Area: {area} sqm
            Weather: {weather}
            Provide detailed water management advice including:
            - Irrigation frequency
            - Water quantity per session
            - Soil management tips
            - Adjustments based on weather conditions
            """
            run_prompt = True
    else:
        run_prompt = False

    # If the form was submitted, run the agents and show results
    if run_prompt:
        # -----------------------------
        # Run agents and show polished output
        # -----------------------------
        with st.spinner("Generating recommendations from AI agents..."):
            crew_result = None
            try:
                if crew is None or not hasattr(crew, "kickoff"):
                    try:
                        crew = Crew(agents=[irrigation_planner, soil_advisor, weather_analyzer])
                    except Exception as e:
                        st.error(f"Failed to create Crew: {e}")

                if crew is not None and hasattr(crew, "kickoff"):
                    if not getattr(crew, "tasks", None):
                        try:
                            fallback_task = Task(
                                description=prompt,
                                expected_output="Detailed water management advice",
                                agent=irrigation_planner,
                            )
                            crew.tasks = [fallback_task]
                        except Exception as t_e:
                            st.warning(f"Failed to create fallback task: {t_e}")

                    try:
                        crew_result = crew.kickoff(inputs={"prompt": prompt})
                    except Exception as e:
                        st.warning(f"Crew kickoff failed: {e}")
                else:
                    st.info("Crew agents unavailable; skipping agent execution.")

            except Exception as e:
                st.error(f"Error during agent execution: {e}")

            # Present results (AI Agents) in a single styled card
            st.markdown("<div class='card' style='margin-top:12px'>", unsafe_allow_html=True)
            st.markdown("<div class='result-header'>Agent Recommendations</div>", unsafe_allow_html=True)
            if crew_result:
                try:
                    st.json(crew_result)
                except Exception:
                    st.write(crew_result)
            else:
                st.info("No agent outputs available.")
            st.markdown("</div>", unsafe_allow_html=True)

            st.success("Recommendations generated — review and adjust as needed.")

            # Add the exchange to history (only agents output is stored)
            st.session_state.conversation.append({
                "user": prompt,
                "ai_agents": crew_result,
            })

# -----------------------------
# Display Chat History
# -----------------------------
st.subheader("💬 Conversation History")
if not st.session_state.conversation:
    st.info("No conversations yet — ask for advice to generate recommendations.")
else:
    for idx, chat in enumerate(reversed(st.session_state.conversation)):
        with st.container():
            header_col, content_col = st.columns([1, 4])
            with header_col:
                st.markdown(f"**#{idx + 1}**")
            with content_col:
                st.markdown(f"**You:** {chat['user']}")
                with st.expander("AI Agents Output", expanded=False):
                    try:
                        st.json(chat.get('ai_agents'))
                    except Exception:
                        st.write(chat.get('ai_agents'))
        st.markdown("---")

# -----------------------------
# Optional: Graph Irrigation Schedule
# -----------------------------
st.subheader("📊 Irrigation Schedule Visualization")

# Example: Simulate weekly water requirement based on CrewAI output
if st.session_state.conversation:
    # For simplicity, generate dummy schedule based on area
    latest = st.session_state.conversation[-1]
    weekly_water = [area * 0.5, area * 0.6, area * 0.55, area * 0.5, area * 0.6, area * 0.55, area * 0.5]  # liters per day
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    fig, ax = plt.subplots(figsize=(8, 3))
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f7fbff')
    bars = ax.bar(days, weekly_water, color=['#4da6ff', '#66c2a5', '#4da6ff', '#66c2a5', '#4da6ff', '#66c2a5', '#4da6ff'])
    ax.set_ylabel("Water (liters)")
    ax.set_title(f"Recommended Irrigation Schedule for {crop}")
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    st.pyplot(fig)
