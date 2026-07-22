"""
Module 3: Transformer Fine-Tuning
===================================
Implement the GPT-2 fine-tuning pipeline below.
The tests will check that your classes can be instantiated and run forward passes.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from typing import List, Dict, Optional


class ProductDescriptionDataset(Dataset):
    """
    PyTorch Dataset for product description texts.

    Tokenizes each text with the GPT-2 tokenizer and prepares
    input_ids / attention_mask pairs for causal language modeling.

    Args:
        texts     : list of raw product description strings
        tokenizer : GPT2Tokenizer instance
        max_length: maximum token length (default 128); truncate/pad to this

    The __getitem__ method must return a dict:
        {
            "input_ids"     : LongTensor of shape (max_length,),
            "attention_mask": LongTensor of shape (max_length,),
            "labels"        : LongTensor of shape (max_length,)  # same as input_ids
        }

    Test checks:
        - len(dataset) == len(texts)
        - dataset[0] is a dict with keys "input_ids", "attention_mask", "labels"
        - All tensors have shape (max_length,)
    """

    def __init__(self, texts: List[str], tokenizer: GPT2Tokenizer, max_length: int = 128):
        # TODO: Store arguments, tokenize all texts, store encodings
        # raise NotImplementedError("Implement ProductDescriptionDataset.__init__")
            # Store arguments
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Tokenize all texts
        self.encodings = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        # TODO: Return number of samples
        # raise NotImplementedError("Implement ProductDescriptionDataset.__len__")
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # TODO: Return dict with input_ids, attention_mask, labels for index idx
        # raise NotImplementedError("Implement ProductDescriptionDataset.__getitem__")
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.encodings["input_ids"][idx].clone(),
        }


class GPT2FineTuner:
    """
    Fine-tuning wrapper for GPT-2 / DistilGPT-2.

    Args:
        model_name   : HuggingFace model ID, e.g. "distilgpt2" or "gpt2"
        learning_rate: optimizer learning rate (default 5e-5)
        device       : "cpu" or "cuda"

    Test checks:
        - Can be instantiated without error
        - fine_tune(dataset, epochs=1) runs without crashing and returns
          a list of epoch losses
        - generate(prompt, max_new_tokens=20) returns a non-empty string
    """

    def __init__(
        self,
        model_name: str = "distilgpt2",
        learning_rate: float = 5e-5,
        device: str = "cpu",
    ):
        # TODO: Load tokenizer and model from HuggingFace
        # TODO: Add padding token: tokenizer.pad_token = tokenizer.eos_token
        # TODO: Move model to device
        # TODO: Set up AdamW optimizer
        # raise NotImplementedError("Implement GPT2FineTuner.__init__")
        from torch.optim import AdamW
        # Store device
        self.device = device

        # Load tokenizer and model
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)

        # Add padding token
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

        # Move model to device
        self.model.to(self.device)

        # Set up optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
        )

    def fine_tune(
        self,
        dataset: ProductDescriptionDataset,
        epochs: int = 3,
        batch_size: int = 8,
    ) -> List[float]:
        """
        Fine-tune the model on the given dataset.

        Requirements:
            - Use DataLoader with the given batch_size and shuffle=True
            - Train for `epochs` epochs
            - Return a list of average loss values, one per epoch

        Test checks:
            - Returns list of length == epochs
            - All loss values are finite floats
        """
        # TODO: Create DataLoader, run training loop, return epoch losses
        # raise NotImplementedError("Implement GPT2FineTuner.fine_tune")
        
        # Create a DataLoader to iterate over the dataset in shuffled batches
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Set the model to training mode
        self.model.train()

        # Store the average loss for each epoch
        epoch_losses = []

        # Train for the specified number of epochs
        for _ in range(epochs):
            total_loss = 0.0

            # Process each batch
            for batch in dataloader:
                # Move inputs to the selected device
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                # Forward pass with labels for causal language modeling
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids,
                )

                # Compute training loss
                loss = outputs.loss

                # Clear previous gradients
                self.optimizer.zero_grad()

                # Backpropagation
                loss.backward()

                # Update model parameters
                self.optimizer.step()

                # Accumulate batch loss
                total_loss += loss.item()

            # Store the average loss for this epoch
            epoch_losses.append(total_loss / len(dataloader))

        # Return the loss history
        return epoch_losses

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        do_sample: bool = True,
    ) -> str:
        """
        Generate text continuing from `prompt`.

        Requirements:
            - Tokenize prompt
            - Call model.generate() with appropriate parameters
            - Decode and return the generated text (excluding the prompt)

        Test checks:
            - Returns a non-empty string
            - Output is different from prompt
        """
        # TODO: Tokenize, generate, decode, return generated portion only
        # raise NotImplementedError("Implement GPT2FineTuner.generate")
        
        # Tokenize the input prompt and move it to the selected device
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # Generate new tokens
        outputs = self.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        # Decode only the newly generated tokens (excluding the prompt)
        generated_text = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        return generated_text

    def save(self, path: str) -> None:
        """Save model and tokenizer to `path`."""
        # TODO: model.save_pretrained(path), tokenizer.save_pretrained(path)
        # raise NotImplementedError("Implement GPT2FineTuner.save")
        # Save the fine-tuned model
        self.model.save_pretrained(path)

        # Save the tokenizer
        self.tokenizer.save_pretrained(path)

    def load(self, path: str) -> None:
        """Load model and tokenizer from `path`."""
        # TODO: Load model and tokenizer from path
        # raise NotImplementedError("Implement GPT2FineTuner.load")
        
        # Load the tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained(path)

        # Load the fine-tuned model
        self.model = GPT2LMHeadModel.from_pretrained(path)

        # Move the model to the selected device
        self.model.to(self.device)

        # Ensure the padding token is set
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
