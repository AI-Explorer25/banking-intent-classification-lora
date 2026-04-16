# Banking Intent Classification with TF-IDF, MLP, and DistilRoBERTa + LoRA

This project builds and compares two approaches for **banking intent classification** on the Banking77 dataset:

1. a traditional machine learning baseline using **TF-IDF + MLP**
2. a transformer-based model using **DistilRoBERTa fine-tuned with LoRA**

The goal of the project is not only to achieve strong intent classification performance, but also to show the full workflow of a modern NLP project: data exploration, preprocessing, model training, evaluation, comparison, and safer inference.

## Project Structure

```text
banking-intent-classification-lora/
├── datasets/
│   ├── banking77_train.csv
│   └── banking77_test.csv
├── finetuned_distilroberta_lora_model/
├── notebooks/
│   └── banking_classification_BERT.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

## What this project does

- Loads the Banking77 intent classification dataset
- Cleans and prepares the training and test data
- Explores class balance, sample text, and text length patterns
- Trains a **TF-IDF + MLP** baseline model
- Fine-tunes **DistilRoBERTa** using **LoRA**
- Compares the two models using:
  - Accuracy
  - Macro F1
  - Weighted F1
  - Per-class precision, recall, and F1
- Adds reusable utilities for safer inference and privacy-aware text handling

## Dataset

This project uses the **Banking77** dataset, a multi-class intent classification dataset made up of short banking-related user queries.

The dataset includes two CSV files:

- `datasets/banking77_train.csv`
- `datasets/banking77_test.csv`

Each row contains:
- a text query
- a target intent category

## Models Used

### 1. TF-IDF + MLP Baseline
A strong classical baseline was built using:
- TF-IDF vectorization
- a multilayer perceptron classifier

This model provides a useful comparison point because it is fast, simple, and easy to interpret.

### 2. DistilRoBERTa + LoRA
The advanced model uses:
- `DistilRoBERTa` as the base transformer
- `LoRA` for parameter-efficient fine-tuning

This approach fine-tunes only a small percentage of model parameters while still capturing much richer language context than a standard bag-of-words style model.

## Results Summary

The transformer model achieved better overall performance than the baseline.

### TF-IDF + MLP
- Accuracy: around 0.89
- Macro F1: around 0.89
- Weighted F1: around 0.89

### DistilRoBERTa + LoRA
- Accuracy: around 0.92
- Macro F1: around 0.92
- Weighted F1: around 0.92

The transformer model performed especially well on more context-heavy intents such as:
- `card_not_working`
- `balance_not_updated_after_bank_transfer`
- `top_up_failed`
- `pending_transfer`

Some simpler intents showed smaller gains or slight declines, which is normal when comparing a contextual transformer model with a strong baseline.

## Key Insights

- Traditional ML models can still be surprisingly strong on text classification tasks.
- Transformer models are better at understanding context, ambiguity, and wording differences.
- LoRA makes fine-tuning large models much more efficient.
- Per-class evaluation is important because overall accuracy can hide meaningful differences between intents.
- Privacy-aware inference utilities are useful when working with user-facing text systems.

## How to Run the Project

### 1. Create and activate the environment

```bash
conda create -n banking_intent_env python=3.11 -y
conda activate banking_intent_env
pip install -r requirements.txt
```

### 2. Open Jupyter

```bash
jupyter notebook
```

### 3. Run the notebook

Open:

```text
notebooks/banking_classification_BERT.ipynb
```

Then run the notebook from top to bottom.

## Notes on Reproducibility

The included `requirements.txt` was generated from the working environment used for the project. It is intended to help reproduce the notebook setup as closely as possible.

For best results:
- use the same Python version
- install dependencies into a fresh environment
- keep the dataset files in the `datasets/` folder
- keep the saved model folder in the repository if you want to load the fine-tuned model without retraining

## Saved Model

The folder `finetuned_distilroberta_lora_model/` contains the saved final fine-tuned model artifacts. This allows the trained transformer model to be loaded later without repeating the full training process.

## Files to Ignore

The repository is configured to ignore temporary or unnecessary files such as:
- notebook checkpoints
- Python cache files
- training outputs
- large intermediate artifacts

This keeps the repository clean and easier to navigate.

## Acknowledgements

- Banking77 dataset
- Hugging Face Transformers
- PEFT / LoRA
- PyTorch
- scikit-learn
- pandas
- NumPy

## Final Note

This project demonstrates a complete NLP workflow, from raw data to model comparison and deployment-aware utilities, using both classical machine learning and modern transformer fine-tuning.
- PyTorch
