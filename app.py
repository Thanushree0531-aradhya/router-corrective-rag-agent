"""
Smart Multi-Domain Assistant — LangChain + Chroma Vector DB Edition
Router RAG + Corrective RAG agent, with REAL semantic retrieval via Chroma
(instead of the mock/keyword version in app.py)

Architecture:
  User Query
      |
      v
  [1] ROUTER  -----> LLM decides which knowledge domain to search
      |
      v
  [2] RETRIEVE -----> Chroma vector DB does SEMANTIC similarity search
      |                within that domain (real embeddings, not keyword match)
      v
  [3] EVALUATE -----> checks if retrieved chunks actually answer the question
      |
      | (good) --------------------------\
      | (bad)                             \
      v                                    v
  [3b] CORRECT -----> rewrite + re-retrieve   [4] SYNTHESIZE
      |                                        |
      v                                        v
  (loops back into SYNTHESIZE once corrected)  Final Answer

Note: LLM calls (router/evaluate/correct/synthesize) still use the Groq client
directly, NOT langchain_groq — this keeps the proven, already-tested LLM call
path unchanged and limits what could break to just the retrieval layer.
"""

import streamlit as st
from groq import Groq
import os
import json
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()  # reads GROQ_API_KEY from a local .env file

# ---------------------------------------------------------------------------
# 0. CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Smart Multi-Domain Assistant (LangChain + Chroma)", page_icon="🧠", layout="centered")

MODEL = "llama-3.1-8b-instant"
TOP_K = 2  # how many semantically closest chunks to retrieve per query

# ---------------------------------------------------------------------------
# 1. KNOWLEDGE BASE (same facts as app.py, now loaded into a real vector DB)
# ---------------------------------------------------------------------------
RAW_DOCS = {
    "hr_policy": [
        "Employees get 18 paid leave days per year and health insurance from day one of joining.",
        "Remote work is allowed up to 2 days per week for engineering roles, subject to manager approval.",
        "Performance reviews happen twice a year, in April and October.",
        "New employees go through a 3-month probation period before their role is confirmed.",
        "The company offers a learning stipend of up to 15,000 rupees per year for courses and certifications.",
        "Maternity leave is 26 weeks and paternity leave is 2 weeks, both fully paid.",
        "Employees can carry forward up to 10 unused leave days into the next calendar year.",
        "The standard notice period for resignation is 60 days for full-time employees.",
        "Employees are covered under group health insurance that also extends to immediate family members.",
        "The company observes a 5-day work week with core working hours from 10 AM to 6 PM.",
    ],
    "engineering": [
        "The AI Engineer role requires Python, LLM API experience, and a basic understanding of RAG architectures.",
        "Our backend services are built primarily in Python and deployed on containerized infrastructure.",
        "Code reviews are mandatory before merging to the main branch.",
        "A Bachelor's degree in Computer Science, IT, or a related field is required for engineering roles; a Master's is preferred but not mandatory.",
        "Engineers are expected to be comfortable with Git, REST APIs, and at least one cloud platform (AWS, GCP, or Azure).",
        "New engineering hires go through a 2-week onboarding bootcamp covering the codebase, tools, and internal APIs.",
        "The engineering team follows Agile sprints of 2 weeks, with daily standups and sprint retrospectives.",
        "Senior engineers are expected to mentor at least one junior engineer or intern.",
        "Engineers get access to internal GPU compute clusters for training and experimentation.",
        "The tech stack includes Python, FastAPI, Docker, Kubernetes, and PostgreSQL for most backend services.",
        "Engineers are encouraged to contribute to open-source projects during 'innovation Fridays', one Friday per month set aside for exploratory work.",
    ],
    "product": [
        "Rooman Technologies offers AI training programs and builds custom AI products for enterprise clients.",
        "Our flagship product suite focuses on AI-powered developer tools and enterprise assistants.",
        "New product releases follow a quarterly roadmap reviewed by the product council.",
        "The company serves clients across ed-tech, fintech, and enterprise SaaS sectors.",
        "Product feedback from clients is collected through quarterly review calls and an internal feedback portal.",
        "Rooman Technologies was founded with a focus on bridging the gap between AI research and practical enterprise adoption.",
        "The product team runs a beta testing program where select clients get early access to new features.",
        "Customer support for enterprise clients is available 24/5 with a dedicated account manager per client.",
    ],
    "compensation": [
        "AI Engineer compensation typically includes a fixed base salary plus an annual performance bonus of up to 15%.",
        "Salary reviews happen annually in March, aligned with the performance review cycle.",
        "Employees are eligible for Employee Stock Options (ESOPs) after completing one year with the company.",
        "Referral bonuses of 20,000 rupees are paid out when a referred candidate completes 6 months of employment.",
        "Relocation assistance is provided for candidates moving to Bengaluru from another city, covering up to one month of temporary accommodation.",
    ],
}

DOMAIN_DESCRIPTIONS = {
    "hr_policy": "Employee benefits, leave policy, remote work rules, performance reviews",
    "engineering": "Technical role requirements, tech stack, engineering practices",
    "product": "What the company builds, product roadmap, offerings",
    "compensation": "Salary structure, bonuses, ESOPs, referral and relocation policies",
}

# ---------------------------------------------------------------------------
# 2. VECTOR DB SETUP (cached so embeddings are computed once, not every rerun)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading embedding model and building vector index...")
def build_vectorstore():
    documents = [
        Document(page_content=text, metadata={"domain": domain})
        for domain, texts in RAW_DOCS.items()
        for text in texts
    ]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents, embeddings)
    return vectorstore


# ---------------------------------------------------------------------------
# 3. GROQ CLIENT HELPERS (unchanged from app.py — proven working path)
# ---------------------------------------------------------------------------

def get_client():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


def call_llm(client, system_prompt, user_prompt, json_mode=False):
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        **kwargs,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------------------------
# 4. AGENT STEPS
# ---------------------------------------------------------------------------

def route_query(client, query):
    """Step 1: Router RAG - decide which domain to search."""
    domains_text = "\n".join(f"- {k}: {v}" for k, v in DOMAIN_DESCRIPTIONS.items())
    system = (
        "You are a query router. Given a user question and a list of knowledge "
        "domains, respond ONLY with valid JSON: {\"domain\": \"<domain_key>\"}. "
        "Pick the single best matching domain key."
    )
    user = f"Domains:\n{domains_text}\n\nQuery: {query}"
    raw = call_llm(client, system, user, json_mode=True)
    try:
        return json.loads(raw)["domain"]
    except Exception:
        return "product"


def retrieve(vectorstore, domain, query):
    """Step 2: REAL semantic retrieval — vector similarity search within the routed domain."""
    results = vectorstore.similarity_search(
        query, k=TOP_K, filter={"domain": domain}
    )
    return [doc.page_content for doc in results]


def evaluate(client, query, retrieved_docs):
    """Step 3: Corrective RAG - check if retrieved chunks actually answer the query."""
    system = (
        "You are a strict evaluator. Given a question and retrieved context, decide if "
        "the context is SUFFICIENT to answer the question well. Respond ONLY with JSON: "
        '{"sufficient": true/false, "reason": "<short reason>"}'
    )
    user = f"Question: {query}\n\nRetrieved context:\n" + "\n".join(f"- {d}" for d in retrieved_docs)
    raw = call_llm(client, system, user, json_mode=True)
    try:
        return json.loads(raw)
    except Exception:
        return {"sufficient": True, "reason": "eval parse fallback"}


def correct_query(client, original_query, reason):
    """Step 3b: rewrite the query for a second retrieval attempt."""
    system = (
        "Rewrite the user's question to be more specific and retrievable, given why the "
        "first attempt failed. Respond with ONLY the rewritten question, nothing else."
    )
    user = f"Original question: {original_query}\nWhy it failed: {reason}"
    return call_llm(client, system, user).strip()


def synthesize(client, query, docs):
    """Step 4: final answer generation from the retrieved context."""
    system = (
        "Answer the user's question using ONLY the provided context. Be concise and direct. "
        "If the context still doesn't fully cover it, say what's missing."
    )
    user = f"Question: {query}\n\nContext:\n" + "\n".join(f"- {d}" for d in docs)
    return call_llm(client, system, user)


# ---------------------------------------------------------------------------
# 5. AGENT ORCHESTRATION
# ---------------------------------------------------------------------------

def run_agent(client, vectorstore, query, log):
    log.append("🧭 Routing query...")
    domain = route_query(client, query)
    log.append(f"   → routed to domain: **{domain}**")

    log.append(f"📄 Semantic search in '{domain}' (top {TOP_K})...")
    docs = retrieve(vectorstore, domain, query)

    log.append("🔎 Evaluating retrieved context...")
    eval_result = evaluate(client, query, docs)

    if not eval_result.get("sufficient", True):
        log.append(f"   ❌ Insufficient — {eval_result.get('reason', '')}")
        log.append("🔁 Correcting: rewriting query and re-retrieving...")
        new_query = correct_query(client, query, eval_result.get("reason", ""))
        log.append(f"   → rewritten query: \"{new_query}\"")

        new_domain = route_query(client, new_query)
        docs = retrieve(vectorstore, new_domain, new_query)
        log.append(f"   → re-retrieved from domain: **{new_domain}**")
    else:
        log.append("   ✅ Sufficient — proceeding to synthesis")

    log.append("✨ Synthesizing final answer...")
    answer = synthesize(client, query, docs)
    return answer, docs


# ---------------------------------------------------------------------------
# 6. STREAMLIT UI
# ---------------------------------------------------------------------------

st.title("🧠 Smart Multi-Domain Assistant")
st.caption("Router RAG + Corrective RAG — Groq (Llama) for reasoning, LangChain + Chroma for real vector retrieval")

with st.sidebar:
    st.subheader("Knowledge domains")
    for k, v in DOMAIN_DESCRIPTIONS.items():
        st.markdown(f"- **{k}**: {v}")
    st.markdown("---")
    if os.environ.get("GROQ_API_KEY"):
        st.success("API key loaded from .env ✅")
    else:
        st.error("No API key found — add GROQ_API_KEY to your .env file")
    st.markdown("---")
    st.caption("Embeddings: sentence-transformers/all-MiniLM-L6-v2 (local, free)\nVector store: Chroma (in-memory)")

query = st.text_input("Ask a question", placeholder="e.g. What does the AI Engineer role require, and what benefits do I get?")
run_btn = st.button("Run Agent", type="primary")

if run_btn:
    client = get_client()
    if not client:
        st.error("No GROQ_API_KEY found. Add it to your .env file and restart the app.")
    elif not query.strip():
        st.warning("Please enter a question.")
    else:
        vectorstore = build_vectorstore()  # cached after first call
        log = []
        log_placeholder = st.empty()
        with st.spinner("Agent working..."):
            answer, docs = run_agent(client, vectorstore, query, log)
            log_placeholder.markdown("\n\n".join(log))

        st.markdown("### ✅ Final Answer")
        st.success(answer)

        with st.expander("Retrieved context used (semantic top-k matches)"):
            for d in docs:
                st.markdown(f"- {d}")