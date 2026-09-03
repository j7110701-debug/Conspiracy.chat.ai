import streamlit as st
import os
from typing import Generator

st.set_page_config(page_title="Conspiracy Chat AI - Hidden Truth Diver", page_icon="🕵️", layout="wide")

st.title("🎈 Conspiracy Chat AI")
st.write("Let's start building! For help and inspiration, head over to https://docs.streamlit.io/.")

# -----------------------
# Prompt utilities
# -----------------------

def prompts_dir() -> str:
    return "prompts"


def ensure_prompts_dir() -> None:
    d = prompts_dir()
    if not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def list_prompts() -> list[str]:
    ensure_prompts_dir()
    return sorted([f[:-4] for f in os.listdir(prompts_dir()) if f.endswith(".txt")])


def load_prompt(name: str) -> str:
    """Load a prompt from prompts/<name>.txt if it exists, otherwise return a default template."""
    path = f"{prompts_dir()}/{name}.txt"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return f"Topic: {name}"


def save_prompt(name: str, content: str) -> None:
    ensure_prompts_dir()
    path = f"{prompts_dir()}/{name}.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


# -----------------------
# LLM streaming helper
# -----------------------

def _extract_text_from_chunk(chunk) -> str:
    """Robust extraction of text from a streaming chunk returned by different SDKs."""
    if chunk is None:
        return ""
    # Common plain strings
    if isinstance(chunk, str):
        return chunk
    # If the chunk is a mapping with a content/text field
    if isinstance(chunk, dict):
        # Ollama-like: {'id':..., 'type':'response.create'..., 'content':'...'}
        for key in ("content", "text", "message", "output", "data"):
            if key in chunk and isinstance(chunk[key], str):
                return chunk[key]
        # Some SDKs yield {'choices': [{'delta': {'content': '...'}}]} or similar
        if "choices" in chunk and isinstance(chunk["choices"], (list, tuple)):
            texts = []
            for ch in chunk["choices"]:
                # delta.content or message.content
                if isinstance(ch, dict):
                    if "delta" in ch and isinstance(ch["delta"], dict):
                        delta = ch["delta"]
                        if "content" in delta:
                            texts.append(str(delta["content"]))
                    if "message" in ch and isinstance(ch["message"], dict):
                        msg = ch["message"]
                        if "content" in msg:
                            texts.append(str(msg["content"]))
            return "".join(texts)
        # Fallback to str()
        return str(chunk)
    # Any other type, coerce to str
    return str(chunk)


def get_llm_response(
    system_prompt: str,
    user_prompt: str,
    model_choice: str = "mistral",
    temperature: float = 0.7,
    openai_api_key: str | None = None,
) -> Generator[str, None, None]:
    """Try to stream responses from local Ollama, then OpenAI (if configured), otherwise yield a simple fallback response.

    This function yields chunks (strings) to allow streaming in the UI.
    """
    # Try Ollama (local) first
    try:
        import ollama  # type: ignore

        try:
            # If the Ollama daemon isn't available this will raise; fall back gracefully
            ollama.list()
            stream = ollama.chat(
                model=(model_choice if ("llama" in model_choice or "mistral" in model_choice) else "mistral"),
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": temperature},
                stream=True,
            )
            for chunk in stream:
                text = _extract_text_from_chunk(chunk)
                if text:
                    yield text
            return
        except Exception:
            # Fall through to next provider
            pass
    except Exception:
        # Ollama not installed or import failed
        pass

    # Try OpenAI next if API key provided
    try:
        if openai_api_key:
            import openai  # type: ignore

            openai.api_key = openai_api_key
            # Use ChatCompletion streaming API (compatible with openai-python 0.x/1.x variants)
            try:
                stream = openai.ChatCompletion.create(
                    model=(model_choice if model_choice else "gpt-4o"),
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    stream=True,
                )
                # Each event is a dict with choices[*].delta.content
                for event in stream:
                    # event may be bytes or dict depending on client; ensure dict
                    try:
                        chunk_text = ""
                        if isinstance(event, dict):
                            if "choices" in event:
                                for ch in event["choices"]:
                                    if isinstance(ch, dict):
                                        delta = ch.get("delta") or {}
                                        if isinstance(delta, dict) and "content" in delta:
                                            chunk_text += str(delta["content"])
                        else:
                            # fallback
                            chunk_text = _extract_text_from_chunk(event)
                        if chunk_text:
                            yield chunk_text
                    except Exception:
                        # ignore per-chunk parsing errors
                        continue
                return
            except Exception:
                # Fall through to fallback
                pass
    except Exception:
        # openai import failed or no key
        pass

    # Fallback: simple deterministic response (useful for local dev without model access)
    fallback = f"[Fallback response]\nSystem: {system_prompt}\nUser: {user_prompt}\n\n(This is a local fallback. Configure Ollama or provide an OpenAI API key in the sidebar.)"
    yield fallback


# -----------------------
# Session state helpers
# -----------------------
if "history" not in st.session_state:
    st.session_state.history: list[dict] = []  # each entry: {"role": "user"/"assistant", "content": str}


def append_history(role: str, content: str) -> None:
    st.session_state.history.append({"role": role, "content": content})


def clear_history() -> None:
    st.session_state.history = []


# -----------------------
# Utilities
# -----------------------

def safe_rerun() -> None:
    """Call Streamlit rerun safely across versions; fallback to st.stop() if rerun isn't available or fails."""
    try:
        if hasattr(st, "experimental_rerun"):
            try:
                st.experimental_rerun()
                return
            except Exception:
                # fallthrough to stop
                pass
        # final fallback
        try:
            st.stop()
        except Exception:
            # nothing else we can do
            return
    except Exception:
        return


# -----------------------
# UI
# -----------------------
def main():
    st.header("Hidden Truth Diver")

    # Sidebar: prompt management
    ensure_prompts_dir()
    available = list_prompts()
    prompt_name = st.sidebar.text_input("Prompt name", value=available[0] if available else "default")
    col_save, col_action = st.sidebar.columns([1, 1])
    system_prompt = st.sidebar.text_area("System prompt", value=load_prompt(prompt_name), height=220)

    with col_save:
        if st.sidebar.button("Save prompt"):
            try:
                save_prompt(prompt_name.strip() or "default", system_prompt)
                st.sidebar.success(f"Saved prompts/{prompt_name}.txt")
            except Exception as e:
                st.sidebar.error(f"Failed to save prompt: {e}")

    with col_action:
        if st.sidebar.button("Refresh prompts"):
            available = list_prompts()
            safe_rerun()

    st.sidebar.markdown("### Available prompts")
    for name in available:
        if st.sidebar.button(f"Load: {name}"):
            system_prompt = load_prompt(name)
            # update the text area (can't directly set return value), so rerun with new default
            st.session_state["__temp_load_prompt_name__"] = name
            safe_rerun()

    # OpenAI API key input (optional) - prefer env / secrets, fall back to sidebar entry
    st.sidebar.markdown("---")
    st.sidebar.markdown("#### Optional: OpenAI API key")
    env_key = os.environ.get("OPENAI_API_KEY")
    secret_key = None
    try:
        secret_key = st.secrets.get("openai", {}).get("api_key") if hasattr(st, "secrets") else None
    except Exception:
        secret_key = None
    openai_api_key = env_key or secret_key or st.sidebar.text_input("OpenAI API key", type="password")
    st.sidebar.markdown("Provide an API key to use OpenAI streaming. If left empty, the app will try Ollama first then fallback.")

    # Allow custom model string
    model_choice = st.sidebar.selectbox("Model", ["mistral", "llama2", "gpt-4o", "custom"], index=0)
    if model_choice == "custom":
        model_choice = st.sidebar.text_input("Custom model string", value="mistral")

    temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)

    # Main UI: conversation area
    col_main, col_right = st.columns([3, 1])
    with col_main:
        for i, msg in enumerate(st.session_state.history):
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                st.markdown(f"**You:** {content}")
            else:
                st.markdown(f"**Assistant:** {content}")

        # Use a form to avoid widget-backed session_state writes and reruns
        with st.form(key="chat_form"):
            user_input = st.text_area("Your question", height=150, key="form_user_input")
            submitted = st.form_submit_button("Send")

        # Clear outside the form to avoid double-submit behavior
        clear = st.button("Clear chat")
        if clear:
            clear_history()
            safe_rerun()

        if submitted:
            if not user_input or not user_input.strip():
                st.warning("Please enter a question before sending.")
            else:
                append_history("user", user_input.strip())
                # show a placeholder for streaming assistant response
                assistant_placeholder = st.empty()
                assistant_text = ""
                try:
                    for chunk in get_llm_response(system_prompt, user_input.strip(), model_choice, temperature, openai_api_key or None):
                        assistant_text += chunk
                        # update placeholder with formatted assistant text
                        assistant_placeholder.markdown(f"**Assistant:** {assistant_text}")
                    # finalize
                    append_history("assistant", assistant_text)
                except Exception as e:
                    st.error(f"Error while getting model response: {e}")
                    append_history("assistant", f"[Error] {e}")

                # We avoid assigning to widget-backed session_state keys; rely on form submission's rerun behavior.

    with col_right:
        st.markdown("## Controls")
        st.markdown("- Save prompts to disk from the sidebar.")
        st.markdown("- Use 'Refresh prompts' to reload saved prompts.")
        st.markdown("- The app will try Ollama first, then OpenAI (if API key provided), and use a fallback response otherwise.")
        st.markdown("### Debug")
        st.write(f"History length: {len(st.session_state.history)}")

    st.sidebar.markdown("---")
    st.sidebar.markdown("Built for debugging and iteration.")


if __name__ == "__main__":
    main()
