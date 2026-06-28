"""
Test Suite — Module 3: Transformer Content Creator
====================================================
Run: pytest tests/test_transformer.py -v

These tests download small HuggingFace models (distilgpt2, t5-small,
bert-base-uncased). They will take a few minutes on the first run while
the models download. Subsequent runs use the local cache.

HOW TO PASS:
    Implement every class marked # TODO in:
        src/transformer/fine_tuner.py
        src/transformer/content_creator.py
"""

import pytest
import torch

from src.transformer.fine_tuner import ProductDescriptionDataset, GPT2FineTuner
from src.transformer.content_creator import BERTClassifier, T5ContentGenerator

# ---------------------------------------------------------------------------
# ProductDescriptionDataset tests
# ---------------------------------------------------------------------------

SAMPLE_TEXTS = [
    "Elegant blue dress perfect for summer evenings.",
    "High-performance running shoes with cushioned sole.",
    "Wireless noise-cancelling headphones, 30-hour battery.",
    "Stainless steel water bottle, keeps drinks cold 24 hours.",
]


class TestProductDescriptionDataset:
    @pytest.fixture
    def dataset(self):
        from transformers import GPT2Tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
        tokenizer.pad_token = tokenizer.eos_token
        return ProductDescriptionDataset(SAMPLE_TEXTS, tokenizer, max_length=32)

    def test_length(self, dataset):
        """len(dataset) must equal the number of input texts."""
        assert len(dataset) == len(SAMPLE_TEXTS), (
            f"Expected len={len(SAMPLE_TEXTS)}, got {len(dataset)}."
        )

    def test_item_is_dict(self, dataset):
        """__getitem__ must return a dict."""
        item = dataset[0]
        assert isinstance(item, dict), f"Expected dict, got {type(item)}."

    def test_item_has_required_keys(self, dataset):
        """Item dict must contain 'input_ids', 'attention_mask', 'labels'."""
        item = dataset[0]
        for key in ("input_ids", "attention_mask", "labels"):
            assert key in item, f"Missing key '{key}' in dataset item."

    def test_input_ids_shape(self, dataset):
        """input_ids must be a 1-D tensor of length max_length."""
        item = dataset[0]
        assert item["input_ids"].shape == (32,), (
            f"Expected input_ids shape (32,), got {item['input_ids'].shape}."
        )

    def test_labels_equal_input_ids(self, dataset):
        """For causal LM, labels must be the same as input_ids."""
        item = dataset[0]
        assert torch.equal(item["input_ids"], item["labels"]), (
            "labels must be identical to input_ids for causal language modelling."
        )


# ---------------------------------------------------------------------------
# GPT2FineTuner tests
# ---------------------------------------------------------------------------

class TestGPT2FineTuner:
    @pytest.fixture(scope="class")
    def fine_tuner(self):
        return GPT2FineTuner(model_name="distilgpt2", device="cpu")

    def test_instantiation(self, fine_tuner):
        """GPT2FineTuner must be instantiable without error."""
        assert fine_tuner is not None

    def test_generate_returns_string(self, fine_tuner):
        """generate() must return a non-empty string."""
        result = fine_tuner.generate("This product is", max_new_tokens=20)
        assert isinstance(result, str) and len(result) > 0, (
            f"generate() returned empty or non-string result: {repr(result)}."
        )

    def test_generate_extends_prompt(self, fine_tuner):
        """Generated text must differ from the prompt (model added tokens)."""
        prompt = "Blue running shoes"
        result = fine_tuner.generate(prompt, max_new_tokens=15)
        assert result != prompt, (
            "generate() returned the prompt unchanged. "
            "Make sure you're returning only the generated portion."
        )

    def test_fine_tune_returns_losses(self, fine_tuner):
        """fine_tune() must return a list of length == epochs."""
        from transformers import GPT2Tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
        tokenizer.pad_token = tokenizer.eos_token
        dataset = ProductDescriptionDataset(SAMPLE_TEXTS, tokenizer, max_length=32)
        losses = fine_tuner.fine_tune(dataset, epochs=2, batch_size=2)
        assert len(losses) == 2, f"Expected 2 loss values, got {len(losses)}."

    def test_fine_tune_losses_are_finite(self, fine_tuner):
        """All epoch losses must be finite (no NaN / Inf)."""
        from transformers import GPT2Tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
        tokenizer.pad_token = tokenizer.eos_token
        dataset = ProductDescriptionDataset(SAMPLE_TEXTS, tokenizer, max_length=32)
        losses = fine_tuner.fine_tune(dataset, epochs=1, batch_size=2)
        for i, loss in enumerate(losses):
            assert loss == loss and loss < float("inf"), (
                f"Epoch {i} loss is not finite: {loss}."
            )


# ---------------------------------------------------------------------------
# BERTClassifier tests
# ---------------------------------------------------------------------------

class TestBERTClassifier:
    @pytest.fixture(scope="class")
    def classifier(self):
        return BERTClassifier(num_classes=2, model_name="bert-base-uncased", freeze_bert=True)

    @pytest.fixture(scope="class")
    def tokenizer(self):
        return BERTClassifier.get_tokenizer("bert-base-uncased")

    def test_instantiation(self, classifier):
        """BERTClassifier must instantiate without error."""
        assert classifier is not None

    def test_forward_shape(self, classifier, tokenizer):
        """forward() must return logits of shape (batch, num_classes)."""
        texts = ["I love this product!", "Terrible quality, avoid."]
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=32)
        logits = classifier(enc["input_ids"], enc["attention_mask"])
        assert logits.shape == (2, 2), (
            f"Expected logits shape (2, 2), got {logits.shape}."
        )

    def test_bert_frozen(self, classifier):
        """When freeze_bert=True, BERT parameters must not require grad."""
        for name, param in classifier.named_parameters():
            if "bert" in name:
                assert not param.requires_grad, (
                    f"BERT parameter '{name}' should be frozen (requires_grad=False)."
                )

    def test_get_tokenizer_returns_tokenizer(self):
        """get_tokenizer() must return a BertTokenizer instance."""
        from transformers import BertTokenizer
        tok = BERTClassifier.get_tokenizer()
        assert isinstance(tok, BertTokenizer)


# ---------------------------------------------------------------------------
# T5ContentGenerator tests
# ---------------------------------------------------------------------------

class TestT5ContentGenerator:
    @pytest.fixture(scope="class")
    def generator(self):
        return T5ContentGenerator(model_name="t5-small", device="cpu")

    def test_instantiation(self, generator):
        """T5ContentGenerator must instantiate without error."""
        assert generator is not None

    def test_generate_returns_string(self, generator):
        """generate() must return a non-empty string."""
        result = generator.generate("summarize: The product is excellent.", max_new_tokens=20)
        assert isinstance(result, str) and len(result) > 0, (
            f"generate() returned: {repr(result)}"
        )

    def test_batch_generate_length(self, generator):
        """batch_generate() must return a list of the same length as prompts."""
        prompts = [
            "summarize: Great product, fast delivery.",
            "generate product description: shoes, red, leather",
        ]
        results = generator.batch_generate(prompts, max_new_tokens=20)
        assert len(results) == len(prompts), (
            f"Expected {len(prompts)} outputs, got {len(results)}."
        )

    def test_batch_generate_all_strings(self, generator):
        """Every element in batch_generate() output must be a non-empty string."""
        prompts = ["summarize: Good item.", "summarize: Bad item."]
        results = generator.batch_generate(prompts, max_new_tokens=15)
        for i, r in enumerate(results):
            assert isinstance(r, str) and len(r) > 0, (
                f"Output {i} is empty or not a string: {repr(r)}"
            )

    def test_few_shot_generate_returns_string(self, generator):
        """few_shot_generate() must return a non-empty string."""
        examples = [
            ("red running shoes", "Comfortable red running shoes for athletes."),
            ("blue water bottle", "Durable blue water bottle keeps drinks cold."),
        ]
        result = generator.few_shot_generate(
            examples, "wireless headphones", max_new_tokens=20
        )
        assert isinstance(result, str) and len(result) > 0, (
            f"few_shot_generate() returned: {repr(result)}"
        )
