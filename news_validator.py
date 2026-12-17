import os
from datetime import date
from claim_context import Context
from grounding import proposition

import streamlit as st

from app import LANGUAGES, MAX_LENGTH, TIME_RANGES, VerificationError, build_clients, verify
from retrieval import SearchCache
from ui import templates

# Page config — must be first Streamlit command
st.set_page_config(
    page_title="FakeBuster",
    page_icon="ui/favicon.png",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load external CSS
css_path = os.path.join(os.path.dirname(__file__), "ui", "styles.css")
with open(css_path, encoding="utf-8") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.markdown(templates.get("sidebar-monogram"), unsafe_allow_html=True)
    st.markdown(templates.get("sidebar-about-heading"), unsafe_allow_html=True)
    st.markdown(templates.get("sidebar-about-body"), unsafe_allow_html=True)
    st.markdown(templates.get("sidebar-how-heading"), unsafe_allow_html=True)
    st.markdown(templates.get("sidebar-how-body"), unsafe_allow_html=True)

# --- Masthead ---
st.markdown(templates.get("masthead"), unsafe_allow_html=True)
st.markdown(templates.get("tagline"), unsafe_allow_html=True)
st.markdown(templates.get("masthead-rule-thin"), unsafe_allow_html=True)


def set_example(text):
    st.session_state.claim = text


claim = st.text_area("Enter a news headline or claim to verify:", key="claim",
                     height=100, max_chars=MAX_LENGTH,
                     placeholder="Did India's Mars mission cost less than $100 million?")
dates = dict(zip(TIME_RANGES, ["Any Time", "Past Day", "Past Week", "Past Month", "Past Year"]))
depths = {"basic": "Quick Search", "advanced": "Deep Dive"}
languages = {"auto": "Auto-detect", **LANGUAGES}
a, b, c = st.columns(3)
time_range = a.selectbox("Time Range", list(dates), format_func=dates.get)
depth = b.selectbox("Search Depth", list(depths), format_func=depths.get,
                    help="Quick Search uses two parallel searches. Deep Dive uses up to three searches and two model calls.")
language = c.selectbox("Explanation Language", list(languages), format_func=languages.get)

target = st.radio("What should be checked?", ["content", "attribution"], horizontal=True,
                  format_func={"content": "Is the underlying claim accurate?",
                               "attribution": "Did this person say it?"}.get)

subject, introduction = proposition(claim.strip(), target)
if introduction:
    st.caption("The factual check will focus on this statement")
    st.text(subject)
elif target == "attribution":
    st.caption("This checks whether the speaker made the statement. Its factual accuracy is a separate question.")

# --- Example Claims ---
st.markdown(templates.get("section-header-examples"), unsafe_allow_html=True)
st.markdown(templates.get("section-rule"), unsafe_allow_html=True)

ex_col1, ex_col2, ex_col3 = st.columns([1, 1, 1])

with ex_col1:
    st.button(
        "PM Modi and 15 lakhs",
        on_click=set_example,
        args=["Is it true that PM Modi announced 15 lakhs to every Indian citizen?"],
        help="Check this popular claim"
    )

with ex_col2:
    st.button(
        "Rahul Gandhi's MP post",
        on_click=set_example,
        args=["Did Rahul Gandhi resign his MP post recently?"],
        help="Check this political claim"
    )

with ex_col3:
    st.button(
        "India's Mars mission",
        on_click=set_example,
        args=["Did India successfully send a spacecraft to Mars for less than $100 million?"],
        help="Check this space achievement claim"
    )


with st.expander("Claim context (optional)"):
    when = st.date_input("Date the claim was made", value=None, max_value=date.today(),
                         min_value=date(1900, 1, 1))
    speaker = st.text_input("Speaker or organization", max_chars=65)
    country = st.text_input("Country or region", max_chars=40)
    cutoff = st.toggle("Only use sources published by the claim date", disabled=not when,
                       help="Select Any Time above. Undated sources are excluded.")
if "search_cache" not in st.session_state:
    st.session_state.search_cache = SearchCache()
fresh = st.checkbox("Refresh search results", help="Clear this session’s five-minute search cache before checking.")
st.caption("Claims are sent to Tavily and Groq. Avoid sensitive information.")
if st.button("Verify This Claim", type="primary"):
    progress = st.empty()
    try:
        if not claim.strip():
            raise ValueError("Please enter a claim.")
        if fresh:
            st.session_state.search_cache = SearchCache()
        result = verify(claim, *build_clients(), depth=depth, time_range=time_range,
                        language=language, target=target, context=Context(when, speaker, country, bool(when and cutoff)),
                        cache=st.session_state.search_cache, status=progress.info)
    except (ValueError, VerificationError) as exc:
        st.error(str(exc))
    else:
        assessment = result.assessment
        st.caption("Statement attribution" if result.target == "attribution" else "Factual content")
        st.text(result.checked_claim)
        styles = {"TRUE": "verdict-true", "FALSE": "verdict-false",
                  "PARTIALLY TRUE": "verdict-partial", "INSUFFICIENT INFORMATION": "verdict-insufficient"}
        st.markdown(templates.get("verdict-banner", css_class=styles[assessment.verdict],
                                  verdict_value=assessment.verdict), unsafe_allow_html=True)
        if depth == "basic" and assessment.verdict == "INSUFFICIENT INFORMATION" and assessment.citations:
            st.caption("Deep Dive can check separate parts of a claim and show which parts have support.")
        for statement, item in result.parts or [("", assessment)]:
            if statement:
                st.text(f"{item.verdict} · {statement}")
            if item.evidence_gap:
                st.warning("The cited passages lack sufficient independent evidence for a verdict.")
            st.text(item.explanation)
            for citation in item.citations:
                source = result.sources[citation.source_id - 1]
                with st.container(border=True):
                    stance = "REPEATS CLAIM" if citation.basis == "REPETITION" else citation.stance
                    st.text(f"[{source.source_id}] {stance}  ·  {source.title}")
                    st.text(f"{citation.basis} · {citation.origin}")
                    st.text(citation.quote)
                    st.link_button("Open source", source.url)
        with st.expander("Search details"):
            for query in result.queries:
                st.text(query)
            st.caption(f"{result.cache_hits} cached searches · 5 minute lifetime")
        usage = "" if result.tokens is None else f" · {result.tokens} tokens"
        st.caption(f"{len(result.sources)} passages reviewed · {result.elapsed_seconds:.2f} s{usage}")
        st.caption("Automated assessment. Check the quoted passages and original sources before relying on it.")
    finally:
        progress.empty()

st.markdown(templates.get("footer"), unsafe_allow_html=True)
