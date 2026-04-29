import re
import io
import ast
import random
import torch
import numpy as np

from PIL import Image
from transformers import BertTokenizer


# ---------  handling caption --------------
def clean_text(text: str) -> str:
    """
    Clean caption text for NLP processing.

    Steps:
        1. Lowercase conversion
        2. Remove special characters
        3. Normalize whitespace

    :param text: Raw caption text.
    :return:
        str: Cleaned text.
    """
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


class CaptionTokenize:
    """
    Caption tokenizer wrapper for image captioning tasks.

    This class encapsulates a BERT tokenizer and provides a unified interface
    for preprocessing and tokenizing caption text. It supports:
        - Text cleaning
        - Adding <start> and <end> tokens
        - Padding and truncation to fixed length

    Designed for Transformer-based captioning models.
    """
    def __init__(
            self,
            pretrained_name='bert-base-uncased',
            max_len=32,
            add_special_tokens=True
    ):
        """
        Initialize tokenizer.

        :param pretrained_name: Name of pretrained tokenizer
                (e.g., 'bert-base-uncased').
        :param max_len: Maximum sequence length for tokenization.
        :param add_special_tokens: Whether to add custom special tokens
                (<start>, <end>) into tokenizer vocabulary.
        """
        # Load pretrained BERT tokenizer
        tokenizer = BertTokenizer.from_pretrained(pretrained_name)

        # Optionally add special tokens for captioning
        if add_special_tokens:
            special_tokens_dict = {
                "bos_token": "<start>",
                "eos_token": "<end>",
            }
            tokenizer.add_special_tokens(special_tokens_dict)

        self.tokenizer = tokenizer
        self.max_len = max_len

    def __call__(self, text):
        """
        Process and tokenize a caption.

        Steps:
            1. Clean raw text
            2. Add <start> and <end> tokens
            3. Convert text to token IDs
            4. Apply padding and truncation

        :param text: Raw input caption.

        :return:
            dict: Tokenized output containing:
            - input_ids (Tensor): Token IDs of shape (1, max_len)
            - attention_mask (Tensor): Attention mask of shape (1, max_len)
        """
        text = clean_text(text)
        text = f'<start> {text} <end>'

        return self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_len,
            return_tensors='pt',
            add_special_tokens=False
        )

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def load_caption(caption_str):
    """
    Load and randomly sample a caption from multiple annotations.

    RSICD dataset provides multiple captions per image,
    so one is randomly selected during training.

    :param caption_str: String representation of caption list.

    :return:
        str: Cleaned caption text with special token (<start>, <end>).
    """
    try:
        captions = ast.literal_eval(caption_str.replace('\n', ','))
        if isinstance(captions, str):
            captions = [captions]
        caption = random.choice(captions)
        caption = clean_text(caption)
        return caption
    except Exception as e:
        raise ValueError(f'[Caption Loading Error] {e}')


# ---------  handling image --------------
def load_image(image_str):
    """
    Load image stored as byte string in dataset.

    :param image_str: String representation of dict containing image bytes.

    :return:
        torch.Tensor: Image tensor in shape (3, H, W), normalized to [0,1].
    """
    try:
        image_bytes = ast.literal_eval(image_str)['bytes']
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return image

    except Exception as e:
        raise ValueError(f'[Image Loading Error] {e}')
