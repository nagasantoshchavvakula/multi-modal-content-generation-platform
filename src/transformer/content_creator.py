"""
Module 3: BERT Classifier + T5 Text-to-Text Generation
=========================================================
Implement the two classes below. Each docstring specifies what the tests check.
"""

import torch
import torch.nn as nn
from transformers import (
    BertTokenizer,
    BertModel,
    T5ForConditionalGeneration,
    T5Tokenizer,
)
from typing import List, Dict, Tuple


class BERTClassifier(nn.Module):
    """
    Sentiment / topic classifier built on top of a frozen BERT encoder.

    Architecture:
        BertModel (pretrained, weights frozen by default)
        Dropout(dropout)
        Linear(768, num_classes)

    The [CLS] token representation (index 0 of the last hidden state)
    is used as the sentence representation for classification.

    Args:
        num_classes  : number of output classes (e.g., 2 for positive/negative)
        model_name   : HuggingFace BERT model ID (default "bert-base-uncased")
        dropout      : dropout probability (default 0.3)
        freeze_bert  : if True, freeze all BERT weights (default True)

    Test checks:
        - Can be instantiated without error
        - forward(input_ids, attention_mask) returns logits of shape (batch, num_classes)
        - When freeze_bert=True, BERT parameters have requires_grad=False
    """

    def __init__(
        self,
        num_classes: int = 2,
        model_name: str = "bert-base-uncased",
        dropout: float = 0.3,
        freeze_bert: bool = True,
    ):
        super().__init__()
        # TODO: Load BertModel, optionally freeze its parameters
        # TODO: Define dropout and classifier linear layer
        # raise NotImplementedError("Implement BERTClassifier.__init__")
        
        # Load pretrained BERT model
        self.bert = BertModel.from_pretrained(model_name)
        
        # Freeze BERT parameters if required
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Classification layer (BERT hidden size = 768)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # TODO: Pass through BERT, extract [CLS] token, apply dropout, classify
        # raise NotImplementedError("Implement BERTClassifier.forward")
        
        # Pass inputs through BERT
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Extract the [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # Apply dropout
        cls_output = self.dropout(cls_output) 
        
        # Compute classification logits
        logits = self.classifier(cls_output)
        
        return logits

    @staticmethod
    def get_tokenizer(model_name: str = "bert-base-uncased") -> BertTokenizer:
        """Return a BertTokenizer for the given model."""
        # TODO: Load and return the tokenizer
        # raise NotImplementedError("Implement BERTClassifier.get_tokenizer")
        
        return BertTokenizer.from_pretrained(model_name)

class T5ContentGenerator:
    """
    Text-to-text generation wrapper around T5 / BART.

    Supports tasks like:
        - "summarize: <text>"
        - "generate product description: <keywords>"
        - "translate English to French: <text>"

    Args:
        model_name : HuggingFace model ID (default "t5-small")
        device     : "cpu" or "cuda"

    Test checks:
        - Can be instantiated without error
        - generate(prompt, max_new_tokens=30) returns a non-empty string
        - batch_generate(prompts) returns a list of the same length as prompts
    """

    def __init__(self, model_name: str = "t5-small", device: str = "cpu"):
        # TODO: Load T5Tokenizer and T5ForConditionalGeneration
        # TODO: Move model to device and set to eval mode
        # raise NotImplementedError("Implement T5ContentGenerator.__init__")
        
        # Store device
        self.device = torch.device(device)
        
        # Load tokenizer and model
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        
        # Move model to device
        self.model.to(self.device)
        
        #set model to evaluation mode
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        num_beams: int = 4,
        early_stopping: bool = True,
    ) -> str:
        """
        Generate text from a single prompt string.

        Test checks:
            - Returns a non-empty string
        """
        # TODO: Tokenize prompt, call model.generate(), decode output
        # raise NotImplementedError("Implement T5ContentGenerator.generate")
            # Tokenize the input prompt
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True
        ).to(self.device)

        # Generate output tokens
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                early_stopping=early_stopping,
            )

        # Decode and return generated text
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def batch_generate(
        self,
        prompts: List[str],
        max_new_tokens: int = 100,
        num_beams: int = 4,
    ) -> List[str]:
        """
        Generate text for a list of prompts.

        Test checks:
            - Returns a list of strings with the same length as `prompts`
        """
        # TODO: Batch tokenize, generate, decode all outputs
        # raise NotImplementedError("Implement T5ContentGenerator.batch_generate")
            # Batch tokenize the prompts
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.device)

        # Generate outputs
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )

        # Decode all generated sequences
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

    def few_shot_generate(
        self,
        examples: List[Tuple[str, str]],
        query: str,
        max_new_tokens: int = 100,
    ) -> str:
        """
        Few-shot generation: prepend input-output examples to the query.

        Format the prompt as:
            "input: <ex1_in> output: <ex1_out> input: <ex2_in> output: <ex2_out> input: <query> output:"

        Args:
            examples : list of (input, output) demonstration pairs
            query    : the actual query to generate for

        Test checks:
            - Returns a non-empty string
            - Internally constructs a prompt that contains the examples
        """
        # TODO: Build the few-shot prompt, call self.generate()
        # raise NotImplementedError("Implement T5ContentGenerator.few_shot_generate")
            # Build the few-shot prompt
        prompt = ""
        for example_input, example_output in examples:
            prompt += f"input: {example_input} output: {example_output} "

        prompt += f"input: {query} output:"

        # Generate and return the result
        return self.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
