# Engineer Neural Networks Portfolio Project

This project is a banking intent classification pipeline built on the **Banking77** dataset. It compares a traditional machine learning baseline against a fine-tuned transformer model with LoRA, while also including dataset exploration, evaluation, and privacy-aware inference utilities.

## Project Structure

    engineer-neural-networks-portfolio-project/
    ├── datasets/
    │   ├── banking77_train.csv
    │   └── banking77_test.csv
    ├── notebooks/
    │   └── banking_classification_BERT_solution_enhanced.ipynb
    ├── finetuned_distilroberta_lora_model/
    ├── banking_lora_results/
    ├── requirements.txt
    ├── README.md
    └── .gitignore

## What the project does

- Loads and explores the Banking77 intent classification dataset
- Visualizes class balance, text lengths, and word patterns
- Trains a TF-IDF + MLP baseline model
- Fine-tunes DistilRoBERTa with LoRA
- Compares both models using:
  - Accuracy
  - Macro F1
  - Weighted F1
  - Per-class precision, recall, and F1
- Includes reusable utilities for safer inference and PII redaction

## Results Summary

The transformer model outperformed the MLP baseline overall.

- TF-IDF + MLP
  - Accuracy: ~0.89
  - Macro F1: ~0.89

- DistilRoBERTa + LoRA
  - Accuracy: ~0.92
  - Macro F1: ~0.92

The largest gains came on context-heavy and ambiguous intents such as:
- `card_not_working`
- `balance_not_updated_after_bank_transfer`
- `top_up_failed`
- `pending_transfer`

Some simpler intents showed smaller gains or slight declines, which is normal when comparing a contextual transformer model against a strong baseline.

## Setup

Create and activate the environment:

    conda create -n banking_intent_env python=3.11 -y
    conda activate banking_intent_env
    pip install -r requirements.txt

Then open Jupyter:

    jupyter notebook

## How to run

1. Open the notebook in the `notebooks/` folder.
2. Run the data loading and preprocessing cells.
3. Train the baseline model.
4. Train the LoRA transformer model.
5. Review the per-class comparison and final summary.

## Notes

- The dataset paths are set relative to the notebook location.
- Large training checkpoint folders are not committed to keep the repository clean.
- If the final model folder is included, it may need Git LFS depending on file size.

## Reproducibility

The `requirements.txt` file was generated from the working environment to make the project easier to reproduce. Install the dependencies in a fresh environment before running the notebook.

## Acknowledgements

- Banking77 dataset
- Hugging Face Transformers
- PEFT / LoRA
- scikit-learn
- PyTorch