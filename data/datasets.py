import pandas as pd
from torch.utils.data import Dataset
from data.preprocess import load_image, load_caption, CaptionTokenize


class RSICDDataset(Dataset):
    """
    RSICD Dataset for Image Captioning / Vision-Language Tasks

    This dataset loads RSICD image-caption pairs and prepares them
    for transformer-based models (e.g., VLM, captioning decoder).
    """

    def __init__(
            self,
            df_path,
            tokenizer_name='bert-base-uncased',
            max_len=32,
            transform=None,
            image_key='image',
            caption_key='captions'
    ):
        """
        Initialize dataset.

        :param df_path: Path to dataset CSV file.
        :param tokenizer_name: Name of pretrained tokenizer
                (e.g., 'bert-base-uncased').
        :param max_len: Maximum caption length after tokenization.
        :param transform: Image transformation pipeline.
        :param image_key: Column name for image data in CSV.
        :param caption_key: Column name for captions in CSV.
        """
        self.df = pd.read_csv(df_path)
        self.tokenizer = CaptionTokenize(
            tokenizer_name,
            max_len
        )
        self.transform = transform
        self.image_key = image_key
        self.caption_key = caption_key

    def __len__(self):
        """
        Return dataset size.

        :return:
            int: Number of samples in dataset.
        """
        return len(self.df)

    def __getitem__(self, idx):
        """
        Get one training sample.

        This function performs:
            1. Image loading
            2. Image transform
            3. Caption sampling
            4. Tokenization

        :param idx: Index of sample.
        :return:
            dict: {
                "image": Tensor (3, H, W),
                "input_ids": Tensor (L,),
                "attention_mask": Tensor (L,)
            }
        """
        row = self.df.iloc[idx]
        # image
        image_str = row[self.image_key]
        image = load_image(image_str)

        # transform
        if self.transform:
            image = self.transform(image)

        # caption
        caption_str = row[self.caption_key]
        caption = load_caption(caption_str)

        # tokenize
        tokens = self.tokenizer(caption)

        return {
            'image': image,
            'input_ids': tokens['input_ids'].squeeze(0),
            'attention_mask': tokens['attention_mask'].squeeze(0),
            'caption_text': caption
        }


if __name__ == '__main__':
    train_path = './raw/RSICD_Image_Caption/train.csv'
    dataset = RSICDDataset(train_path)
    sample = dataset[0]
    print(sample.keys())
    print('-'*20)
    img = sample['image']
    print(img.shape)
    print(img.dtype)
    print(img.min(), img.max())
    print('-' * 20)
    ids = sample['input_ids']
    print(ids.shape)
    print(ids[:10])
    decode_str = dataset.tokenizer.decode(ids)
    print(sample['caption_text'])
    print(decode_str)

