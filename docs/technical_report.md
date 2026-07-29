# Multi-Modal Content Generation Platform — Technical Report

**Student Name:** Nagasantosh Chandrashekar Chavvakula

**Submission Date:** 29-July-2026

---

## 1. Introduction

### Problem Statement
The Multi-Modal Content Generation Platform is designed to demonstrate integrated AI capabilities across image generation, text generation, and advanced transformer-based content creation. This platform addresses the need for a unified research and prototype environment that combines visual and textual generation capabilities in a single student project.

### Motivation for Multi-Modal AI
Multi-modal AI systems are important because real-world content creation often requires coordination between different modalities: images, text, and structured content. Combining CNNs, RNN/LSTM models, and Transformer architectures enables a richer set of generation tasks than any single architecture alone.

### Why Different Neural Architectures are Required
- **CNNs for image generation**: Convolutional neural networks excel at capturing spatial structure and producing image reconstructions and variations using latent codes.
- **RNN / LSTM for sequential text generation**: Recurrent models are well suited for character-level and word-level sequences, where temporal dependencies and order matter.
- **Transformers for advanced language generation**: Self-attention transformers scale effectively to language modeling, fine-tuning, and prompt-based generation.

### Implemented Solution Overview
The platform includes three separate modules implemented in `src/`: a CNN autoencoder for image generation, RNN and LSTM models for text generation and summarization, and transformer-based content creation using GPT-2, BERT, and T5. A FastAPI backend exposes generation endpoints, and a Streamlit frontend enables interactive usage.

### High-Level System Workflow
1. User selects a generation mode in the Streamlit UI.
2. The frontend sends requests to the FastAPI backend.
3. The backend routes the request to the appropriate model type: CNN, RNN, or Transformer.
4. The selected model performs generation and returns images or text.

```text
User
 |
Streamlit/UI
 |
Backend API
 |
--------------------------------
|        |          |
CNN      RNN     Transformer
Image    Text    Content
Module   Module  Module
```

---

## 2. Module 1: CNN Image Generator

### 2.1 Architecture Description
The CNN image generation module is implemented as a convolutional autoencoder in `src/cnn/autoencoder.py`.

#### Encoder Structure
- Input channels: grayscale images with shape `(1, 28, 28)` by default.
- Conv2d(1, 32, kernel_size=3, stride=2, padding=1) -> BatchNorm -> ReLU
- Conv2d(32, 64, kernel_size=3, stride=2, padding=1) -> BatchNorm -> ReLU
- Conv2d(64, 128, kernel_size=3, stride=2, padding=1) -> BatchNorm -> ReLU
- ResidualBlock(128, 128)
- Flatten -> Linear -> latent vector

#### Decoder Structure
- Linear(latent_dim, 128 * h * w) where `h` and `w` are the reduced feature map dimensions.
- ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1) -> BatchNorm -> ReLU
- ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1) -> BatchNorm -> ReLU
- ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1) -> Tanh

#### Residual Block Details
The `ResidualBlock` class implements a skip connection using:
- Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
- BatchNorm2d
- ReLU
- Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
- BatchNorm2d
- Identity or 1x1 conv shortcut when channel dimensions change
- Final ReLU after adding the shortcut

Residual connections help gradients flow through deeper networks and reduce the risk of vanishing gradients. This is especially useful for stabilizing training when image features are compressed and reconstructed.

> He et al. (2015) Deep Residual Learning for Image Recognition

### 2.2 Training Procedure
The notebook uses a standard Fashion-MNIST training setup.

- Dataset: Fashion-MNIST (grayscale clothing images)
- Image dimensions: 28x28
- Preprocessing: `torchvision.transforms.ToTensor()` with pixel values normalized to `[0, 1]`
- No explicit data augmentation was used in the current implementation.

Training hyperparameters are applied in the notebook and code:
- Optimizer: Adam
- Learning rate: 1e-3
- Batch size: 16 in the notebook training example
- Epochs: at least 3-5 during experiments
- Loss function: Mean Squared Error (MSE)
- Validation strategy: test set evaluation using reconstruction MSE

### 2.3 Results
The notebook reports the following actual results from evaluation:

- Test MSE Loss: 829.457323 on the Fashion-MNIST test set
- Number of samples evaluated: 10,000

Training loss and reconstruction quality were plotted in the notebook. The autoencoder is capable of reconstructing Fashion-MNIST images and generating noisy variations from the latent space.

#### Training Loss Table
| Epoch | Training Loss | Validation Loss |
|------|---------------|----------------|
| 1    | Not available in current implementation | Not available in current implementation |
| 2    | Not available in current implementation | Not available in current implementation |
| 3    | Not available in current implementation | Not available in current implementation |

> Note: The notebook did not log a full epoch loss table in the saved outputs. Only final test MSE is available from the executed run.

#### Reconstruction and Variation Figures
- Original vs reconstructed image comparisons are described in the notebook, but notebook image outputs are not directly available as saved PNG assets in the repository.
- Generated image variations were produced with different `noise_scale` values.

### 2.4 Analysis
The autoencoder learns coarse clothing patterns and can reconstruct grayscale clothing items. It likely captures texture and shape information in the latent code but fails to preserve fine details when the reconstruction target is complex.

Failure cases:
- Blurry reconstructions at high noise levels
- Difficulty preserving exact clothing details

Potential improvements:
- Add adversarial loss (GAN)
- Use diffusion models for higher quality image generation
- Train on larger or higher-resolution datasets
- Use a variational autoencoder or improved latent representation

---

## 3. Module 2: RNN Text Generator

### 3.1 Architecture Description
This module implements several RNN-based text models.

#### Character-Level RNN
Implemented in `src/rnn/text_generator.py` as `CharLevelRNN`:
- Embedding(vocab_size, embed_dim=64)
- GRU(embed_dim, hidden_dim=256, num_layers=2, dropout=0.2)
- Linear(hidden_dim, vocab_size)
- Autoregressive generation via temperature-controlled sampling

#### Word-Level LSTM
Implemented as `WordLevelLSTM`:
- Embedding(vocab_size, embed_dim=128)
- LSTM(embed_dim, hidden_dim=512, num_layers=2, dropout=0.3)
- Dropout
- Linear(hidden_dim, vocab_size)

#### Bidirectional RNN
Implemented as `BidirectionalRNN`:
- Embedding(vocab_size, embed_dim=128)
- LSTM(..., bidirectional=True)
- Linear(hidden_dim * 2, output_dim)

Bidirectionality improves context understanding by processing token sequences in both forward and backward directions.

#### Seq2Seq Model
Implemented in `src/rnn/seq2seq.py`.

Encoder:
- Embedding(vocab_size, embed_dim=128)
- LSTM(embed_dim, hidden_dim=256, num_layers=2)

Decoder:
- Embedding(vocab_size, embed_dim=128)
- Bahdanau attention over encoder outputs
- LSTM(input_size=embed_dim + hidden_dim, hidden_size=hidden_dim, ...)
- Linear(hidden_dim, vocab_size)

Attention mechanism computes additive scores over encoder outputs and returns a context vector used by the decoder.

### 3.2 Training Procedure
The RNN notebook uses text data from `WikiText-2` or a similar sequence dataset (not explicitly included in the saved outputs).

Tokenization approach:
- Character-level: direct character-to-index mapping
- Word-level: vocabulary built from text tokens
- Seq2Seq: source-target sentence pairs from paragraph splits

Training hyperparameters observed in the notebook:
- Character RNN epochs: 10
- Character RNN learning rate: 1e-3
- Word LSTM training: at least 5 epochs
- Seq2Seq training: 5 epochs
- Loss: CrossEntropyLoss
- Optimizer: Adam

### 3.3 Results
Actual results from notebook outputs:

#### Character-Level RNN
- Final training perplexity: 4.57
- Example generated text for seed `"The product"`:
  - Temperature 0.5: "The product of his state , and commandments , and community of the expansion of the scholarshow to the area and service . "
  - Temperature 1.0: "The productical everior the large intergroup a tests as a 2000 hictober is the parkeotal , and is lend to moves . II Not , should and distance was expensequee f."
  - Temperature 1.5: "The producth to dispints : Navi Authomnafra five . Hiism for Cá Wal vi%s , Sarnia oS film 30 , 18588 Ünity . , TelHTh'imAgaɪ Wick ] — put thoyoāten quspingionAus"

#### Word-Level LSTM
- Final training perplexity: 305.55
- The word-level model produced more grammatically structured sequences but higher perplexity due to vocabulary complexity and limited data.

#### Seq2Seq Summarization
- BLEU score: 1.30
- Sample predictions contained repeated `<unk>` tokens and low-quality summaries, indicating the Seq2Seq model struggled with this small training setup.

Attention heatmap: Not available in the current implementation outputs.

### 3.4 Analysis
Character RNN vs Word LSTM:
- Character RNN produced fluent character sequences with lower perplexity.
- Word LSTM suffered from a large vocabulary and produced less coherent output.
- Long-range dependencies are better handled by the character model with small vocabularies, while word-level models require more data.

Failure cases:
- Word LSTM output is often incoherent or stuck on repeated tokens.
- Seq2Seq summarization output heavily depends on attention quality and token coverage.

---

## 4. Module 3: Transformer Content Creator

### 4.1 Architecture Description
The transformer module uses GPT-2, BERT, and T5.

#### GPT-2
Implemented by `GPT2FineTuner` in `src/transformer/fine_tuner.py`.
- Model variant: distilgpt2 (smaller GPT-2 derivative)
- Causal language modeling with decoder-only transformer blocks
- Tokenization with GPT2Tokenizer and `pad_token = eos_token`

#### BERT
Implemented by `BERTClassifier` in `src/transformer/content_creator.py`.
- Pretrained BERT model: `bert-base-uncased`
- [CLS] token representation used for classification
- Dropout + linear classification head
- Optional freezing of BERT weights

#### T5
Implemented by `T5ContentGenerator` in `src/transformer/content_creator.py`.
- Model variant: `t5-small`
- Supports text-to-text generation, including summarization and few-shot prompt formatting

### 4.2 Fine-Tuning Procedure
Transformer fine-tuning uses the HuggingFace `amazon_polarity` dataset.

- Dataset subset: 2,000 titles from `amazon_polarity` split
- Tokenizer: `GPT2Tokenizer` with padding token set to `eos_token`
- max_length: 64 token sequence length
- Epochs: 3
- Batch size: 16
- Learning rate: 5e-5
- Loss: cross-entropy via the Transformer model's built-in causal LM loss

### 4.3 Prompt Engineering
The project shows prompt-based generation and temperature variation.

| Strategy | Prompt Example | Generated Output |
|----------|----------------|------------------|
| Zero-shot | `This wireless bluetooth headphone` | `This wireless bluetooth headphone` |
| Few-shot | `input: red shoes output: Comfortable red shoes... input: wireless headphones output:` | Non-empty T5 generation (exact output not captured in current saved logs) |
| Temperature tuning | `This smart home device` | outputs vary from identical prefix at low temperature to creative text at high temperature |

### 4.4 Results
GPT-2 generation results from the notebook:
- `This wireless bluetooth headphone` -> `This wireless bluetooth headphone`
- `The running shoes are` -> `The running shoes are great - if you want a good one-piece.`
- `A premium leather wallet that` -> `A premium leather wallet that's easy to put on your best!`
- `This kitchen appliance` -> `This kitchen appliance is the ultimate in home entertainment`
- `The camera with` -> `The camera with a "Happening" frame`

Fine-tuning loss:
- Final GPT-2 loss after 3 epochs: 0.4182

BERT classification accuracy: Not available in current implementation outputs.
T5 ROUGE scores: Not available in current implementation outputs.

### 4.5 Analysis
- Fine-tuning GPT-2 produced product-specific generation with lower loss.
- Zero-shot and prompt-based generation can be effective but are less controlled.
- Limitations include hallucination risk, short sample coherence, and dependency on training data quality.
- Transformers require larger compute and careful prompt design.

---

## 5. Platform Integration

### 5.1 API Design
Implemented in `src/platform/api.py`.

#### GET /health
- Response: `{"status": "ok"}`
- Purpose: health check

#### POST /generate/image
- Request: `{ "noise_scale": float, "latent_seed": int | null }`
- Response: `{ "image_base64": string, "message": string }`
- Implementation: placeholder image generation using random noise and base64-encoded PNG
- Error handling: none required beyond input validation by Pydantic

#### POST /generate/text
- Request: `{ "prompt": str, "max_length": int, "temperature": float, "model_type": "char_rnn" | "word_lstm" }`
- Response: `{ "generated_text": str, "model_used": str }`
- Error handling: returns HTTP 400 for unknown `model_type`

#### POST /generate/content
- Request: `{ "prompt": str, "task": str, "max_tokens": int, "examples": [[str, str]]? }`
- Response: `{ "output": str, "task": str }`
- Supported tasks: `generate`, `summarize`, `classify`, `few_shot`
- Error handling: 400 for unsupported task values

### 5.2 User Interface
Implemented in `src/platform/app.py`.

#### CNN Image Generator
- Controls: `noise_scale` slider, `latent_seed` number input
- Action: `Generate Image` button
- Output: displays returned image via `st.image`

#### RNN Text Generator
- Controls: prompt text area, `max_length` slider, `temperature` slider, model selector
- Action: `Generate Text` button
- Output: displays generated text in a text area

#### Transformer Content Creator
- Controls: prompt text area, task selector, `max_tokens` slider
- Few-shot mode: optional example input/output fields
- Output: displays generated output text

### 5.3 System Architecture
The system architecture is a three-layer design:

```
Frontend
↓
API Layer
↓
Model Router
↓
CNN / RNN / Transformer Models
↓
Generated Output
```

---

## 6. Comparison of Architectures

| Criterion | CNN | RNN/LSTM | Transformer |
|-----------|-----|----------|-------------|
| Training Speed | Moderate for autoencoder | Slower on long sequences | Slower and more compute-intensive |
| Generation Quality | Good for images, limited to reconstruction | Good for local sequence structure | Best for fluent, contextual content |
| Memory Usage | Moderate | Moderate to high depending on sequence length | High due to attention and model parameters |
| Scalability | Limited by image resolution | Limited by sequence length | Highly scalable with pretraining |
| Controllability | Through latent noise | Through seed prompt & temperature | Through prompt design and fine-tuning |
| Best Applications | Image reconstruction & variation | Character/word sequence generation | Advanced text generation, classification, summarization |

---

## 7. Conclusion
This project successfully integrates three neural network families into a unified platform. The major achievement is a functional pipeline from frontend UI to backend endpoints, grounded in actual implementations of CNN, RNN, and Transformer modules.

Challenges:
- Training sequence models with limited data
- Balancing model complexity and compute constraints
- Missing complete evaluation metrics for some transformer tasks

Future improvements:
- Add GANs or diffusion models for image generation
- Use larger pretrained transformer models with more data
- Deploy the platform to the cloud with a production API
- Add real model inference to the placeholder API endpoints

---

## 8. References
- He, K., Zhang, X., Ren, S., & Sun, J. (2015). Deep Residual Learning for Image Recognition. *arXiv preprint arXiv:1512.03385*.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). Attention is All You Need. *Advances in Neural Information Processing Systems*.
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*.
- TensorFlow. (n.d.). *TensorFlow Documentation*.
- PyTorch. (n.d.). *PyTorch Documentation*.
- Hugging Face. (n.d.). *Transformers Documentation*.
- Dataset sources: Fashion-MNIST, WikiText-2, Amazon Polarity.
