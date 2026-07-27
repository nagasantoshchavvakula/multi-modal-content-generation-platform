"""
Module 4: Streamlit Web Application
=====================================
Implement the Streamlit UI below.

Run with:
    streamlit run src/platform/app.py

The UI must have:
    1. A sidebar with a "Model" selector (CNN / RNN / Transformer)
    2. A main panel with model-specific controls
    3. A "Generate" button that calls the appropriate backend
    4. A results area that shows the generated output

The test suite will import this module and check that the page config and
the three generator functions exist and are callable.
"""

import streamlit as st
import requests
import base64
from PIL import Image
import io


# ---------------------------------------------------------------------------
# Page configuration — DO NOT REMOVE, the tests check for this call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Multi-Modal Content Generator",
    page_icon="🎨",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Helper: call the FastAPI backend
# ---------------------------------------------------------------------------
API_BASE = "http://localhost:8000"


def call_api(endpoint: str, payload: dict) -> dict:
    """POST to the FastAPI backend and return JSON. Show error on failure."""
    try:
        resp = requests.post(f"{API_BASE}{endpoint}", json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return {}


# ---------------------------------------------------------------------------
# Generator panels — implement each function below
# ---------------------------------------------------------------------------

def show_cnn_generator():
    """
    Render the CNN image generation panel.

    Must include:
        - A slider for noise_scale (0.0 to 1.0)
        - An optional number input for latent_seed
        - A "Generate Image" button
        - Display the returned image using st.image()

    Test checks:
        - Function exists and is callable
        - No unhandled exceptions when called in a test context
    """
    st.header("CNN Image Generator")
    st.markdown(
        "Generates image variations by sampling the CNN autoencoder's latent space."
    )
    # TODO: Add noise_scale slider
    # TODO: Add optional latent_seed number input
    # TODO: Add "Generate Image" button
    # TODO: On button click, call the /generate/image API and display the image
    # raise NotImplementedError("Implement show_cnn_generator()")
    # Noise scale slider
    noise_scale = st.slider(
        "Noise Scale",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.01,
    )

    # Optional latent seed
    latent_seed = st.number_input(
        "Latent Seed (optional)",
        value=0,
        step=1,
    )

    # Generate button
    if st.button("Generate Image"):

        payload = {
            "noise_scale": noise_scale,
            "latent_seed": int(latent_seed),
        }

        result = call_api("/generate/image", payload)

        if result:

            image_bytes = base64.b64decode(result["image_base64"])

            image = Image.open(io.BytesIO(image_bytes))

            st.image(image, caption=result["message"])


def show_rnn_generator():
    """
    Render the RNN text generation panel.

    Must include:
        - A text area for the seed prompt
        - A slider for max_length (10 to 500)
        - A slider for temperature (0.1 to 2.0)
        - A selectbox for model_type ("char_rnn" / "word_lstm")
        - A "Generate Text" button
        - Display the returned text using st.write() or st.text_area()

    Test checks:
        - Function exists and is callable
    """
    st.header("RNN Text Generator")
    st.markdown("Generates product descriptions using LSTM/GRU neural networks.")
    # TODO: Add seed prompt text area
    # TODO: Add max_length and temperature sliders
    # TODO: Add model_type selectbox
    # TODO: Add "Generate Text" button and display result
    # raise NotImplementedError("Implement show_rnn_generator()")
    # Prompt
    prompt = st.text_area(
        "Seed Prompt",
        value="This wireless headphone",
    )

    # Max length
    max_length = st.slider(
        "Max Length",
        min_value=10,
        max_value=500,
        value=100,
    )

    # Temperature
    temperature = st.slider(
        "Temperature",
        min_value=0.1,
        max_value=2.0,
        value=1.0,
        step=0.1,
    )

    # Model selection
    model_type = st.selectbox(
        "Model",
        ["char_rnn", "word_lstm"],
    )

    # Generate button
    if st.button("Generate Text"):

        payload = {
            "prompt": prompt,
            "max_length": max_length,
            "temperature": temperature,
            "model_type": model_type,
        }

        result = call_api("/generate/text", payload)

        if result:
            st.text_area(
                "Generated Text",
                result["generated_text"],
                height=200,
            )


def show_transformer_generator():
    """
    Render the Transformer content creation panel.

    Must include:
        - A text area for the prompt
        - A selectbox for task ("generate", "summarize", "classify", "few_shot")
        - A slider for max_tokens (10 to 500)
        - For few_shot task: an area to add example input/output pairs
        - A "Generate Content" button
        - Display the returned output

    Test checks:
        - Function exists and is callable
    """
    st.header("Transformer Content Creator")
    st.markdown(
        "Uses GPT-2, BERT, and T5 for advanced content generation and analysis."
    )
    # TODO: Add prompt text area
    # TODO: Add task selectbox with options: generate, summarize, classify, few_shot
    # TODO: Add max_tokens slider
    # TODO: Add few-shot examples input (shown only when task == "few_shot")
    # TODO: Add "Generate Content" button and display result
    # raise NotImplementedError("Implement show_transformer_generator()")
    # Prompt
    prompt = st.text_area(
        "Prompt",
        value="Generate a product description for wireless earbuds.",
    )

    # Task selection
    task = st.selectbox(
        "Task",
        ["generate", "summarize", "classify", "few_shot"],
    )

    # Max tokens
    max_tokens = st.slider(
        "Max Tokens",
        min_value=10,
        max_value=500,
        value=100,
    )

    examples = None

    # Few-shot examples
    if task == "few_shot":

        st.subheader("Few-shot Examples")

        example_input = st.text_area(
            "Example Input",
            key="example_input",
        )

        example_output = st.text_area(
            "Example Output",
            key="example_output",
        )

        if example_input and example_output:
            examples = [[example_input, example_output]]

    # Generate button
    if st.button("Generate Content"):

        payload = {
            "prompt": prompt,
            "task": task,
            "max_tokens": max_tokens,
            "examples": examples,
        }

        result = call_api("/generate/content", payload)

        if result:
            st.text_area(
                "Output",
                result["output"],
                height=200,
            )


# ---------------------------------------------------------------------------
# Main app layout
# ---------------------------------------------------------------------------

def main():
    st.title("Multi-Modal Content Generation Platform")
    st.markdown(
        "An integrated platform combining CNN, RNN, and Transformer models "
        "for creative content generation."
    )

    with st.sidebar:
        st.header("Model Selection")
        model_choice = st.selectbox(
            "Choose a generation model:",
            options=["CNN Image Generator", "RNN Text Generator", "Transformer Content Creator"],
        )
        st.markdown("---")
        st.info(
            "Make sure the FastAPI backend is running:\n\n"
            "`uvicorn src.platform.api:app --reload`"
        )

    if model_choice == "CNN Image Generator":
        show_cnn_generator()
    elif model_choice == "RNN Text Generator":
        show_rnn_generator()
    else:
        show_transformer_generator()


if __name__ == "__main__":
    main()
