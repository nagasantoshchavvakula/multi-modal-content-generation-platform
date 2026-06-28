[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/Ttv8RHdN)
[![Open in Visual Studio Code](https://classroom.github.com/assets/open-in-vscode-2e0aaae1b6195c2367325f4f02e2d04e9abb55f0b24a779b69b11b9e10269abc.svg)](https://classroom.github.com/online_ide?assignment_repo_id=24187964&assignment_repo_type=AssignmentRepo)
# Multi-Modal Content Generation Platform

> **GitHub Classroom Assignment — Month 4 Capstone Project**

---

## Assignment Overview

You will build an integrated AI platform that combines three neural network architectures to generate multi-modal content:

| Module | Architecture | Task | Weight |
|--------|-------------|------|--------|
| 1 | CNN (Autoencoder) | Image generation & reconstruction | 25% |
| 2 | RNN / LSTM | Text generation & summarization | 25% |
| 3 | Transformer (GPT-2 / BERT / T5) | Content creation & fine-tuning | 25% |
| 4 | Platform Integration | Unified API + Web UI | 15% |
| — | Innovation & Creativity | Novel features, creative solutions | 5% |
| — | Documentation & Demo | Technical report + video | 5% |

**Total: 100%**

---

## How to Pass This Assignment

You must complete **all four modules**. Each module has automated tests that must pass. Follow the steps below exactly.

### Step 1 — Accept the Assignment

Click the GitHub Classroom invitation link provided by your instructor. This creates your private repository.

### Step 2 — Clone Your Repository

```bash
git clone https://github.com/YOUR-ORG/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
```

### Step 3 — Set Up Your Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Step 4 — Work Through Each Module

Open the starter notebooks in order:

```
notebooks/module1_cnn_image_generator.ipynb
notebooks/module2_rnn_text_generator.ipynb
notebooks/module3_transformer_content_creator.ipynb
```

Each notebook has `# TODO` markers showing exactly what you need to implement. The corresponding source files in `src/` contain skeleton classes with `raise NotImplementedError` where your code goes.

### Step 5 — Run the Tests Locally

```bash
pytest tests/ -v
```

All tests must be **green** before you submit. You can run a single module's tests with:

```bash
pytest tests/test_cnn.py -v
pytest tests/test_rnn.py -v
pytest tests/test_transformer.py -v
pytest tests/test_platform.py -v
```

### Step 6 — Run the Platform

```bash
streamlit run src/platform/app.py
```

The web app must launch and display all three generation modes.

### Step 7 — Submit

Push all your work to your GitHub Classroom repository:

```bash
git add .
git commit -m "Complete multi-modal platform implementation"
git push
```

GitHub Actions will run the automated tests. You can see the results under the **Actions** tab. A green checkmark means you passed the automated checks.

---

## Repository Structure

```
.
├── notebooks/
│   ├── module1_cnn_image_generator.ipynb       <- Work here first
│   ├── module2_rnn_text_generator.ipynb        <- Work here second
│   └── module3_transformer_content_creator.ipynb  <- Work here third
├── src/
│   ├── cnn/
│   │   ├── autoencoder.py     <- Implement CNN encoder/decoder
│   │   └── trainer.py         <- Implement training loop
│   ├── rnn/
│   │   ├── text_generator.py  <- Implement LSTM/GRU models
│   │   └── seq2seq.py         <- Implement seq2seq for summarization
│   ├── transformer/
│   │   ├── fine_tuner.py      <- Implement GPT-2 fine-tuning
│   │   └── content_creator.py <- Implement BERT + T5 tasks
│   └── platform/
│       ├── api.py             <- Implement FastAPI endpoints
│       └── app.py             <- Implement Streamlit UI
├── tests/
│   ├── test_cnn.py            <- Automated CNN tests
│   ├── test_rnn.py            <- Automated RNN tests
│   ├── test_transformer.py    <- Automated Transformer tests
│   └── test_platform.py       <- Automated platform tests
├── data/                      <- Put datasets here (not committed)
├── models/                    <- Trained model checkpoints go here
├── docs/
│   └── documentation_template.md
├── requirements.txt
└── .github/workflows/tests.yml
```

---

## Datasets

| Module | Dataset | Source |
|--------|---------|--------|
| CNN | Fashion-MNIST | Auto-downloaded via `torchvision` |
| RNN | WikiText-2 | Auto-downloaded via `torchtext` / HuggingFace |
| Transformer | HuggingFace `amazon_polarity` | Auto-downloaded via `datasets` |

The starter code in each notebook handles dataset downloading automatically.

---

## Grading Checklist

Before submitting, verify each item:

### Module 1 — CNN
- [ ] `ConvEncoder` class implemented with at least 3 conv layers
- [ ] `ConvDecoder` class implemented with transposed conv layers
- [ ] `ResidualBlock` class with skip connections
- [ ] `Autoencoder` forward pass returns reconstructed image of same shape
- [ ] Training loop runs for at least 5 epochs without crashing
- [ ] Reconstruction loss decreases over training
- [ ] Image variations generated from latent space perturbation

### Module 2 — RNN
- [ ] `CharLevelRNN` implemented (character-level generation)
- [ ] `WordLevelLSTM` implemented with configurable layers
- [ ] `BidirectionalRNN` implemented for encoding
- [ ] `Seq2SeqModel` with encoder/decoder for summarization
- [ ] Text generation samples are coherent after training
- [ ] Perplexity and BLEU score evaluation implemented

### Module 3 — Transformer
- [ ] GPT-2 fine-tuning pipeline implemented
- [ ] `BERTClassifier` implemented for sentiment analysis
- [ ] T5 text-to-text generation pipeline implemented
- [ ] At least 3 prompt engineering examples demonstrated
- [ ] Few-shot learning example implemented
- [ ] Generation quality metrics computed

### Module 4 — Platform
- [ ] FastAPI with `/generate/image`, `/generate/text`, `/generate/content` endpoints
- [ ] Streamlit app with model selector and parameter controls
- [ ] All three generation modes functional in the UI
- [ ] Quality evaluation metrics displayed in UI

---

## Academic Integrity

- Write your own code. You may reference documentation and tutorials but must implement the solutions yourself.
- Cite any external code you adapt in comments with the source URL.
- Do not copy from classmates. Automated similarity checking is in place.

---

## Getting Help

- Post questions in the course discussion board (not in DMs).
- Office hours: see course schedule.
- Check the `docs/documentation_template.md` for report formatting guidance.
