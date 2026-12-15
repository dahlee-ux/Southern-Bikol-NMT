# Low-Resource Neural Machine Translation for Southern Catanduanes Bikol

## Project Overview
This project develops a low-resource Neural Machine Translation system that translates Southern Catanduanes Bikol into English using a fine-tuned NLLB-200 model and LoRA.

## Language Direction
- Source: Southern Catanduanes Bikol (`bcl_Latn`)
- Target: English (`eng_Latn`)

## Base Model
`facebook/nllb-200-distilled-600M`

## Fine-Tuning Method
- Parameter-Efficient Fine-Tuning (PEFT)
- LoRA rank: 8
- LoRA alpha: 16
- Target modules: q_proj and v_proj
- Dropout: 0.05
- Learning rate: 3e-4
- Epochs: 15

## Dataset
The parallel corpus contains 1,500 Southern Bikol-English sentence pairs.

Dataset splits:
- Training: 1,054
- Validation: 223
- Testing: 223

## Evaluation
The model was evaluated using:
- BLEU
- chrF++
- TER

The project also includes a 50-example manual error analysis and a latency benchmark.

## Project Structure
```text
project/
├── app/
│   ├── main.py
│   └── static/
│       └── index.html
├── data/
│   ├── cleaned_southern_bikol_corpus.csv
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── models/
│   └── southern-bikol-lora-adapter/
├── results/
│   ├── evaluation_metrics_comparison.csv
│   ├── latency_benchmark.csv
│   ├── training_validation_loss.png
│   ├── appendix_A_error_analysis_50.csv
│   └── all_223_test_predictions.csv
├── train.py
├── main.py
└── README.md
