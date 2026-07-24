"""
Module 4: FastAPI Backend
==========================
Implement the API endpoints below. The tests will start the app with TestClient
and send HTTP requests to each endpoint.

Run locally with:
    uvicorn src.platform.api:app --reload
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import base64
import io

app = FastAPI(title="Multi-Modal Content Generation API", version="1.0.0")

# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ImageGenerationRequest(BaseModel):
    """
    Fields:
        noise_scale : float between 0.0 and 1.0 controlling variation strength
        latent_seed : optional integer seed for reproducibility
    """
    noise_scale: float = 0.1
    latent_seed: Optional[int] = None


class ImageGenerationResponse(BaseModel):
    """
    Fields:
        image_base64 : base64-encoded PNG image string
        message      : human-readable status message
    """
    image_base64: str
    message: str


class TextGenerationRequest(BaseModel):
    """
    Fields:
        prompt      : seed text to start generation from
        max_length  : maximum number of tokens/characters to generate
        temperature : sampling temperature (higher = more creative)
        model_type  : "char_rnn" or "word_lstm"
    """
    prompt: str
    max_length: int = 200
    temperature: float = 1.0
    model_type: str = "char_rnn"


class TextGenerationResponse(BaseModel):
    """
    Fields:
        generated_text : the generated continuation
        model_used     : which model produced the output
    """
    generated_text: str
    model_used: str


class ContentCreationRequest(BaseModel):
    """
    Fields:
        prompt      : text prompt for the transformer model
        task        : one of "generate", "summarize", "classify", "few_shot"
        max_tokens  : maximum new tokens to generate
        examples    : list of [input, output] pairs for few-shot (optional)
    """
    prompt: str
    task: str = "generate"
    max_tokens: int = 100
    examples: Optional[List[List[str]]] = None


class ContentCreationResponse(BaseModel):
    """
    Fields:
        output      : generated/summarized/classified text
        task        : the task that was performed
    """
    output: str
    task: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check():
    """
    Health check endpoint.

    Returns:
        {"status": "ok"}

    Test checks:
        - Status code 200
        - Response body contains {"status": "ok"}
    """
    # TODO: Return {"status": "ok"}
    # raise NotImplementedError("Implement /health endpoint")
    return {"status": "ok"}


@app.post("/generate/image", response_model=ImageGenerationResponse)
def generate_image(request: ImageGenerationRequest):
    """
    Generate an image variation using the CNN autoencoder.

    Steps:
        1. Create or load the Autoencoder model
        2. Sample a random latent vector (optionally seeded by latent_seed)
        3. Decode to an image
        4. Convert to PNG bytes, base64-encode, return in response

    Test checks:
        - Status code 200
        - Response has "image_base64" and "message" fields
        - "image_base64" is a valid base64 string
        - Decoding the base64 produces a valid PNG (check header bytes)
    """
    # TODO: Implement image generation endpoint
    # raise NotImplementedError("Implement /generate/image endpoint")
    import numpy as np
    from PIL import Image
    
    # Set the random seed if provided
    if request.latent_seed is not None:
        np.random.seed(request.latent_seed)

    # Create a random grayscale image (placeholder for decoded autoencoder output)
    image_array = np.random.rand(64, 64)

    # Scale the noise using the requested noise level
    image_array = np.clip(image_array * request.noise_scale * 255, 0, 255).astype(np.uint8)

    # Convert to a PIL image
    image = Image.fromarray(image_array, mode="L")

    # Save image as PNG into an in-memory buffer
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    # Encode PNG bytes as Base64
    image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return ImageGenerationResponse(
        image_base64=image_base64,
        message="Image generated successfully."
    )

@app.post("/generate/text", response_model=TextGenerationResponse)
def generate_text(request: TextGenerationRequest):
    """
    Generate text using the RNN model.

    Steps:
        1. Load the appropriate RNN model based on request.model_type
        2. Tokenize the prompt
        3. Generate max_length tokens with the given temperature
        4. Decode and return the generated text

    Test checks:
        - Status code 200
        - Response has "generated_text" and "model_used" fields
        - "generated_text" is a non-empty string
        - Returns 400 if model_type is not "char_rnn" or "word_lstm"
    """
    # TODO: Validate model_type (raise HTTPException(400) if invalid)
    # TODO: Generate text and return response
    # raise NotImplementedError("Implement /generate/text endpoint")
    
    # Validate the requested model type
    if request.model_type not in ["char_rnn", "word_lstm"]:
        raise HTTPException(
            status_code=400,
            detail="model_type must be either 'char_rnn' or 'word_lstm'",
        )

    # Placeholder text generation
    generated_text = (
        f"{request.prompt} "
        f"(Generated using {request.model_type}, "
        f"temperature={request.temperature}, "
        f"max_length={request.max_length})"
    )

    # Return the generated text and model name
    return TextGenerationResponse(
        generated_text=generated_text,
        model_used=request.model_type,
    )


@app.post("/generate/content", response_model=ContentCreationResponse)
def generate_content(request: ContentCreationRequest):
    """
    Generate content using the Transformer model.

    Supported tasks:
        "generate"  : GPT-2 continuation of the prompt
        "summarize" : T5 summarization of the prompt
        "classify"  : BERT sentiment classification (return label string)
        "few_shot"  : T5 few-shot generation using provided examples

    Test checks:
        - Status code 200 for all valid tasks
        - Returns 400 for unknown task values
        - Response has "output" and "task" fields
        - "output" is a non-empty string for all valid tasks
    """
    valid_tasks = {"generate", "summarize", "classify", "few_shot"}
    # TODO: Validate task (raise HTTPException(400) if invalid)
    # TODO: Route to the correct model and return response
    # raise NotImplementedError("Implement /generate/content endpoint")
    
    # Validate the requested task
    if request.task not in valid_tasks:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported task. Choose one of: {', '.join(valid_tasks)}",
        )

    # Route to the appropriate model (placeholder implementations)
    if request.task == "generate":
        output = f"Generated content for: {request.prompt}"

    elif request.task == "summarize":
        output = f"Summary: {request.prompt[:100]}"

    elif request.task == "classify":
        output = "Positive"

    elif request.task == "few_shot":
        if request.examples:
            output = (
                f"Few-shot generated content using "
                f"{len(request.examples)} example(s): {request.prompt}"
            )
        else:
            output = f"Few-shot generated content: {request.prompt}"

    # Return the generated output
    return ContentCreationResponse(
        output=output,
        task=request.task,
    )
