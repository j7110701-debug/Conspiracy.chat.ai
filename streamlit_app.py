import streamlit as st
import os

st.title("🎈 Conspiracy Chat AI")
st.write("Let's start building! For help and inspiration, head over to https://docs.streamlit.io/.")

st.set_page_config(page_title="Conspiracy Chat AI - Hidden Truth Diver", page_icon="🕵️", layout="wide")


def load_prompt(name: str) -> str:
    """Load a prompt from prompts/<name>.txt if it exists, otherwise return a default template."""
    path = f"prompts/{name}.txt"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return f"Topic: {name}"


def get_llm_response(system_prompt: str, user_prompt: str, model_choice: str = "mistral", temperature: float = 0.7):
    """Try to stream responses from local Ollama if available, otherwise yield a simple fallback response.

    This function yields chunks (strings) to allow streaming in the UI.
    """
    # Try Ollama (local) first
    try:
        import ollama

        try:
            # This may raise if Ollama daemon isn't available; we ignore and fall back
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
                # Ollama chat yields items that may be dicts or strings; normalize to string
                yield str(chunk)
            return
        except Exception:
            # Fall through to fallback
            pass
    except Exception:
        # Ollama not installed or import failed
        pass

    # Fallback: simple deterministic response (useful for local dev without model access)
    fallback = f"[Fallback response]\nSystem: {system_prompt}\nUser: {user_prompt}"
    yield fallback


def main():
    st.header("Hidden Truth Diver")

    prompt_name = st.sidebar.text_input("Prompt name", value="default")
    system_prompt = st.sidebar.text_area("System prompt", value=load_prompt(prompt_name), height=200)
    user_input = st.text_area("Your question", height=150)

    model_choice = st.sidebar.selectbox("Model", ["mistral", "llama2", "custom"], index=0)
    temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)

    if st.button("Send"):
        if not user_input.strip():
            st.warning("Please enter a question before sending.")
        else:
            placeholder = st.empty()
            full_response = ""
            for chunk in get_llm_response(system_prompt, user_input, model_choice, temperature):
                full_response += chunk
                placeholder.text(full_response)

    st.sidebar.markdown("---")
    st.sidebar.markdown("Built for debugging and iteration.")


if __name__ == "__main__":
    main()
