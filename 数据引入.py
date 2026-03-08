import pandas as pd
import numpy as np
from transformers import BertTokenizer
from torch.utils.data import Dataset, DataLoader
import torch

SAMPLE_SIZE = 3960
TRAIN_YEARS = (2013, 2019)
TEST_YEARS = (2020, 2022)
INDUSTRY_EXCLUDE = ['J']
RISK_LABEL_CUTOFF = 3


def load_csmar_data():
    raw_data = pd.DataFrame({
        'company_id': np.arange(1, 5281),
        'year': np.random.randint(2013, 2023, 5280),
        'industry': np.random.choice(
            ['C', 'I', 'F', 'G', 'K', 'L', 'M', 'J'],
            p=[0.4, 0.15, 0.1, 0.08, 0.07, 0.06, 0.04, 0.1],
            size=5280
        ),
        'report_text': [f"report_text_{i}" for i in range(5280)],
        'is_risk': np.random.choice([0, 1], p=[0.7, 0.3], size=5280)
    })

    filtered_data = raw_data[~raw_data['industry'].isin(INDUSTRY_EXCLUDE)]

    risk_firms = filtered_data[filtered_data['is_risk'] == 1]
    normal_firms = filtered_data[filtered_data['is_risk'] == 0]
    sampled_normal = normal_firms.sample(n=2 * len(risk_firms), random_state=42)

    final_data = pd.concat([risk_firms, sampled_normal])
    return final_data


class AnnualReportDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len=256):
        self.data = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        report_text = str(self.data.iloc[idx]['report_text'])
        label = self.data.iloc[idx]['is_risk']
        year = self.data.iloc[idx]['year']

        encoding = self.tokenizer.encode_plus(
            report_text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long),
            'year': torch.tensor(year, dtype=torch.int),
            'text_length': torch.tensor(len(report_text), dtype=torch.int)
        }


if __name__ == "__main__":
    csmar_data = load_csmar_data()

    train_data = csmar_data[csmar_data['year'].between(*TRAIN_YEARS)]
    test_data = csmar_data[csmar_data['year'].between(*TEST_YEARS)]

    tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')

    train_dataset = AnnualReportDataset(train_data, tokenizer)
    test_dataset = AnnualReportDataset(test_data, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    sample_batch = next(iter(train_loader))
