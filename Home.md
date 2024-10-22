Welcome to the fin-llm wiki!


### Tasks

| Name                     | Train dataset                        | Test dataset                                     |
| ------------------------ | ------------------------------------ | ------------------------------------------------ |
| Sentiment Analysis       | FinGPT/fingpt-sentiment-train        | fpb, fiqa, tfns, nwgi                            |
| Named Entity Recognition | FinGPT/fingpt-ner-cls (train split)  | FinGPT/fingpt-ner-cls (test split)               |
| Headline classification  | FinGPT/fingpt-headline (train split) | FinGPT/fingpt-headline (test split)              |
| XBRL Analytics           | TBD                                  | Eval data from COLING-2025-Regulations-Challenge |
| Certificate Question     | TBD                                  | Eval data from COLING-2025-Regulations-Challenge |

- fpb: takala/financial_phrasebank
- fiqa: pauri32/fiqa-2018
- ngwi: oliverwang15/news_with_gpt_instructions
- zeroshot/twitter-financial-news-sentiment

### Models 

| Name                                  | # of parameters |
| ------------------------------------- | --------------- |
| meta-llama/Llama-3.1-8B-Instruct      | 8B              |
| mistralai/Mistral-Small-Instruct-2409 | 22B             |
| CohereForAI/c4ai-command-r-08-2024    | 35B             |
| state-spaces/mamba-2.8b-hf            | 2.8B            |


### LoRA variants
| Name | Type | 
|--- |--- |
| Lora | base |
| QLoRA | Parameter Quantization | 
| LoftQ | Parameter Quantization | 
| AdaLoRA | SVD-Based Methods |

