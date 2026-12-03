"""Session-local translations for dashboard presentation, never experiment data."""

from eos.dashboard.translations import MESSAGES, COLUMN_LABELS, VALUE_LABELS, LEGACY_ERRORS


LANGUAGES = {"en": "English", "zh": "简体中文"}
LANGUAGE_KEY = "dashboard_language"


def language():
    """Read the current session on every render, including timed fragments."""
    import streamlit as st

    value = st.session_state.get(LANGUAGE_KEY, "en")
    return value if value in LANGUAGES else "en"


def translate(message, locale="en", *args, **kwargs):
    """Use English source text as the fallback and format after translation."""
    template = MESSAGES.get(message, message) if locale == "zh" else message
    return template.format(*args, **kwargs) if args or kwargs else template


def t(message, *args, **kwargs):
    return translate(message, language(), *args, **kwargs)


def translated_selectbox(label, options, *, key, **kwargs):
    """Resend the selected value so Streamlit refreshes its formatted text too."""
    import streamlit as st

    if key in st.session_state and st.session_state[key] in options:
        st.session_state[key] = st.session_state[key]
        kwargs['index'] = 0
    return st.selectbox(label, options, key=key, **kwargs)


def translated_radio(label, options, *, key, **kwargs):
    """Refresh radio option text while retaining the underlying selection."""
    import streamlit as st

    if key in st.session_state and st.session_state[key] in options:
        st.session_state[key] = st.session_state[key]
        kwargs['index'] = 0
    return st.radio(label, options, key=key, **kwargs)


def value_label(value):
    """Translate known enum values without changing identifiers or free text."""
    if isinstance(value, bool):
        return t("Yes" if value else "No")
    return t(VALUE_LABELS.get(value, value)) if isinstance(value, str) else value


def column_label(column):
    return t(COLUMN_LABELS.get(column, column)) if isinstance(column, str) else column


def error_text(error):
    text = str(error)
    return t(LEGACY_ERRORS.get(text, text))


def display_frame(data):
    """Return a localized copy, preserving cached rows and numeric values."""
    import pandas as pd

    frame = pd.DataFrame(data).copy()
    for column in frame.columns:
        if column in {"status", "Status", "split", "stage", "type", "Event", "Decision", "Experiment Type",
                      "reason", "source", "用量来源", "valid", "Validation Valid", "ci_method",
                      "Saved Schedule", "has_schedule", "hit_60s", "timeout", "timed_out"}:
            frame[column] = frame[column].map(value_label)
    return frame.rename(columns=column_label)


def artifact_label(artifact):
    call = artifact.get("llm_call")
    parts = [t("LLM call {}", call) if call is not None else t("Unknown call origin")]
    if artifact.get("generation") is not None:
        parts.append(t("Generation {}", artifact["generation"]))
    parts.append(str(artifact.get("artifact_id", t("Artifact"))))
    return " · ".join(parts)


def scene_messages():
    """Send the same catalog to the browser component, scoped to this session."""
    return {"language": language(), "messages": MESSAGES if language() == "zh" else {}}
