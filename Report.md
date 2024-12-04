# Finetuning Financial Large Language Models with Quantized Low-Rank Adaptation

## Abstract

Finetuned large language models (LLMs) have shown remarkable performance in financial tasks, such as sentiment analysis and information retrieval. Due to privacy concerns, finetuning and deploying Financial LLMs (FinLLMs) locally are crucial for institutions. However, finetuning FinLLMs poses challenges including GPU memory constraints and long input sequences. In this paper, we employ quantized low-rank adaptation (QLoRA) to finetune FinLLMs, which leverage low-rank matrix decomposition and quantization techniques to significantly reduce computational requirements while maintaining high model performance. We also employ data and pipeline parallelism to enable local finetuning using cost-effective, widely accessible GPUs. Experiments on financial datasets demonstrate that our method achieves substantial improvements in accuracy, GPU memory usage, and time efficiency, underscoring the potential of low-rank methods for scalable and resource-efficient LLM finetuning.


## Introduction

Large language models (LLMs) have demonstrated exceptional capabilities in various applications, such as finance, healthcare, scientific discovery, etc. Finetuning these models to domain-specific datasets further enhances their performance and improves their applicability to specialized tasks. In the financial domain, finetuned LLMs demonstrate substantial potential for tasks such as sentiment analysis, named-entity recognition, and knowledge extraction from financial documents.

FinGPT applied low-rank adaptation techniques for finetuning quantized LLMs in financial contexts, which displayed noticeable improvement over the base model, while having substantial memory reduction and training speedup.  XBRL agent evaluated the potential of LLMs' capabilities on analyzing XBRL reports. The use of Retrieval-Augmented Generation (RAG) and tools-calling techniques on XBRL-related tasks demonstrated significant improvement in task accuracy.

Due to sensitive data and regulatory constraints, finetuning and inference of LLMs within local environments remain critical requirements for financial institutions. Furthermore, the ability to create personalized and customized LLMs, finetuned for specific tasks, is essential for maximizing the utility of these models in financial applications. 

**Challenges** Existing FinLLMs face the following challenges: 

* **Inefficient finetuning:** Financial tasks are often complex and require precise adaptation to large domain-specific data, which can involve extensive parameter updates and prolonged training times.  
* **Resource-constrained local devices:** Finetuning and deploying large language models on resource-constrained local devices, such as consumer GPUs, can be challenging due to their memory and computational limitations. 


Building upon prior research, we demonstrate that state-of-the-art LLMs can be finetuned for diverse financial tasks locally and cost-effectively using widely accessible GPUs, achieving notable improvements over baseline models.  Our main contributions can be summarized as follows: 

1. We employ Quantized Low-Rank Adaptation (QLoRA) to alleviate memory requirements and allow more efficient finetuning. Using the low-rank structure reduces the number of trainable parameters required for finetuning, and quantization compresses the model size, further limiting GPU memory consumption. 

2. We employ distributed data parallelism (DDP) and pipeline parallelism to leverage multiple GPUs effectively. DDP distributes training data across GPUs to accelerate finetuning, while pipeline parallelism partitions the model at the layer level to optimize memory usage during inference. Together, these strategies enable more efficient fintuning and inference for FinLLMs.

3. We conduct extensive experiments on diverse financial datasets. Models finetuned with QLoRA exhibit up to a 48% average increase in accuracy compared to baseline models, which validates the effectiveness of low-rank adaptation and quantization in addressing the unique challenges of FinLLMs. 



## Finetuning LLMs with Quantized Low-rank Adaptation (QLoRA)

### Quantized Low-rank Adaptation

Low-rank adaptation (LoRA) is a parameter-efficient finetuning method that preserves the pretrained transformer model weights and introduces a smaller set of trainable weights, which are expressed using low-rank decomposition.

In LoRA, the update weights are assumed to follow the low-rank decompositions $\Delta W = BA$, where $A \in \mathbb{R}^{r \times n}$ and $B \in \mathbb{R}^{n \times r}$ are trainable parameters, $W_0 \in \mathbb{R}^{n \times n}$ is the pretrained weights. Note that $n$ can be large, e.g., $4096$ and the rank $r \ll n$, say $r = 4, 8$, or $16$. As an example, setting $n = 4096$ and $r=8$, $W_0$ has about $16$ million parameters, while  $A$ and $B$ together have $65536$ parameters, which is about 0.039\% the size of $W_0$.

During the finetuning stage, the forward pass is:
$y = W_0 x + \Delta W x = W_0 x + BAx$,
where $W_0$ denotes the pretrained weights.

During the inference stage, $A$ and $B$ will be added back to $W_0$, resulting in matrix $W$ with the size of $W_0$, such that 
$W = W_0 + BA$,
$y = Wx$.
Therefore, it does not introduce additional costs to the inference process.

Quantized LoRA (QLoRA) further reduces memory usage by using 8-bit or 4-bit quantization. During finetuning, all weights of the pre-trained model are quantized to 8-bit or 4-bit. Weights will be dynamically dequantized back to 16 bit when performing computation with the input sequence $x$ and the adaptor matrix $A$ and $B$, which remain in $16$-bit precision throughout the process. 


| Quantization | Llama 3.1-8B | Llama 3.1-70B |
|---|---|---|
| 16-bit | 15.0 GB | 131.5 GB |
| 8-bit | 8.6 GB | 68.5 GB |
| 4-bit | 5.6 GB | 37.8 GB |

## High-Performance Optimizations on GPUs

### Optimizing Finetuning Process

To accelerate the finetuning process and leverage the computational power of multiple GPUs, we employed Distributed Data Parallel (DDP), which distributes the training data across multiple GPUs. DDP launches one process per GPU, where each process gets its own copy of the model and optimizer. Each process then receives different inputs, and the gradients are computed and synchronized across all GPUs to accelerate training. 

We also opted to use  Brain Floating Point (BF16) during finetuning. BF16 offers a range of values the same as FP32 and easy conversion to/from FP32. Studies showed that BF16 can achieve similar results as FP32 while having significant speedup and memory savings. 

We used 0/1 Adam optimizer, a modified version of the Adam optimizer that linearizes each Adam step and allows utilizing 1-bit compression for faster convergence speed, while offering reduced data volume and higher training throughput. 

### Optimizing Inference Process

Inference on larger models like Llama 3.1 70B requires substantial GPU memory usage, particularly when using higher precision like 8-bit or 16-bit. We employ pipeline parallelism, where the model is partitioned at the layer level and distributed across multiple GPUs; each GPU process computes different micro-batches with different parts of the model concurrently.

Table 1 illustrates GPU memory usage achieved through quantization and pipeline parallelism during inference with a batch size of 1. For Llama 3.1-8B, memory usage decreases by 43% with 8-bit quantization and 63% with 4-bit quantization compared to the original 16-bit. Similarly, for Llama 3.1-70B, the memory requirement reduces from 131.5 GB (16-bit, requiring 3 GPUs) to 68.5 GB (8-bit, 2 GPUs) and further to 37.8 GB (4-bit, 1 GPU). These reductions demonstrate the practical benefits of quantization in enabling resource-efficient inference for large-scale models.


## Experiments

### Experimental Setup

**Hardware Configurations.** The experiments were conducted on a server equipped with four 16-core AMD EPYC 7313 CPUs, 1 TB of RAM, and four NVIDIA RTX A6000 GPUs, each featuring 48 GB of dedicated GPU memory.

### Financial Applications

For classification tasks, our study focuses on three financial language processing tasks: Sentiment Analysis (SA), Named Entity Recognition (NER), and news headline classification. 

1. Sentiment Analysis (SA) entails analyzing financial text, such as news articles or tweets, to assign sentiment labels (e.g., positive, negative, or neutral). 
2. Named Entity Recognition (NER) is designed to identify and classify critical entities within financial texts, including organizations, locations, and individuals. 
3. News headline classification involves categorizing headlines according to predefined criteria or questions, facilitating the automated organization and analysis of financial news. 


For Question-Answering (QA) tasks, we focus on eXtensible Business Reporting Language (XBRL) data extraction. XBRL is a standardized format designed for the exchange of financial information. Although XBRL documents are based on structured XML (eXtensible Markup Language), their inherent complexity presents challenges that can be addressed using the capabilities of LLMs to extract key information, thereby facilitating financial reporting and analysis. In this study, we aim to finetune LLMs to accurately extract both numerical and textual information from XBRL files.

### Base Models
We choose **Llama 3.1-8B Instruct** and **Llama 3.1-70B Instruct** models as base models.  

### Datasets

| Dataset Name | Type | Train/Test Examples |
|---|---|---|
| FPB | Classification | 1,200 / 3,600 |
| FiQA SA  | Classification | 961 / 150 |
| TFNS | Classification | 9,540 / 2,390 |
| NWGI | Classification | 16,200 / 4,050 |
| Headline | Classification | 82,200 / 20,500 |
| NER | Classification | 13,500 / 3,500 |
| XBRL Tags | QA | 375 / 164 |
| XBRL Values | QA | 846 / 154 |


#### Sentiment Analysis

The following datasets all consist of input texts and sentiment labels such as "neutral", "positive", or "negative". 

* **Financial phrasebank (FPB)** contains sentences extracted from financial news and reports. These sentences are annotated with sentiment labels. We manually created the train/test split.
* **Financial question-answering Sentiment Analysis (FiQA SA)** is another sentiment analysis dataset with the same labels as FPB from microblog headlines and financial news.
* **Twitter financial news sentiment (TFNS)** comprises annotated tweets related to financial news  labeled with sentiment categories.
* **News with GPT instruction (NWGI)** comprises samples with seven labels ranging from “strong negative” to “strong positive”. We map the seven labels back to three for simplicity and consistency with other SA datasets.


#### Headline classification
The Headline dataset classifies headlines based on various questions into two classes: "yes" and "no".


#### Named entity recognition (NER)
The NER dataset annotates one entity per sentence, categorized into one of three classes: "location", "person", and "organization"

#### XBRL

The XBRL dataset comprises questions and answers derived from XBRL filings from 2019 to 2023 for Dow Jones 30 companies. Each example includes a question, a text segment from an XBRL file containing the answer, and the ground truth generated using an XBRL file extraction library. From this dataset, we selected the following two tasks:

* **XBRL tag extraction**: This task involves extracting a specific XBRL tag from a large XBRL raw text segment given a natural language description of the tag.
* **XBRL value extraction**: This task focuses on extracting a numeric value from the raw XBRL text segment given a natural language description of the value. 


To allow better instruction following for the base model, we use one-shot prompting by providing an example question and answer.

### Implementation Details

#### Finetuning
We employed distinct finetuning strategies based on the nature of the tasks:
* **Classification Tasks**:  Single-task fine-tuning.
* **XBRL Question Answering**: Multi-task fine-tuning.


All fine-tuning experiments used the 0/1 Adam optimizer:
* Learning rate: 1e-4
* LoRA alpha: 32
* LoRA dropout: 0.1
* Llama 3.1 8B: LoRA rank 4 with 4-bit quantization and rank 8 with 8-bit quantization.
* Llama 3.1 70B: LoRA rank 4 with 4-bit quantization.

Batch Size and Epochs:
* **Classification Tasks:**
    * Llama 3.1 8B: Batch size 16, gradient accumulation step 1, 4 epochs.
    * Llama 3.1 70B: Batch size 4, gradient accumulation step 4, 4 epochs.
* **XBRL Tasks:**
    * Llama 3.1 8B: Batch size 2, gradient accumulation step 2, 1 epoch.


#### Inference
We use 8-bit quantized inference for all evaluations.

### Performance Metrics
* **Accuracy**: Ratio of correct answers to total queries.
* **Weighted F1 score**: Weighted average of F1 scores for each class.
* **Batch size**: Batch size per GPU during finetuning.
* **GPU memory usage**: Total GPU memory used during training.
* **GPU hours**: Total training time * number of GPUs.
* **Adapter size**: Size of the LoRA adapter file.
* **Inference Speed**: Seconds to process an example.



### Results and Analysis

The finetuned Llama 3.1 8B shows noticeable accuracy improvements over its base model and even surpasses the Llama 3.1 70B base model.  Even with lower quantization (4-bit) and rank 4, the finetuned Llama 3.1 8B performs comparably to its 8-bit, rank 8 version while using less memory. The fine-tuned 70B model demonstrates practical usability with 4-bit quantization, showing the feasibility of using larger LLMs for complex financial tasks in resource-constrained environments. All finetuning can be done on a single 48GB GPU, though it takes longer.


## Result Tables

**Table 3: Accuracy on classification and XBRL extraction tasks.**

| Model | FPB | FIQA | TFNS | NWGI | NER | Headline | Tags | Values |
|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct (base) | 0.6873 | 0.4655 | 0.6997 | 0.4658 | 0.4889 | 0.4534 | 0.7937 | 0.5526 |
| Llama-3.1-70B-Instruct (base) | 0.7450 | 0.4727 | 0.6842 | 0.7993 | 0.4628 | 0.7168 | 0.8902 | 0.8766 |
| Llama-3.1-8B-Instruct-4bits-r4 | **0.8630** | 0.7309 | **0.8827** | 0.8095 | 0.9663 | **0.8803** | **0.9500** | 0.9605 |
| Llama-3.1-8B-Instruct-8bits-r8 | 0.8284 | **0.8036** | 0.8405 | **0.8396** | 0.9805 | 0.8466 | 0.9437 | **0.9736** |
| Llama-3.1-70B-Instruct-4bits-r4 | - | - | - | - | **0.9888** | - | - | - |


**Table 4: Weighted F1 score on all classification tasks.**

| Model | FPB | FIQA | TFNS | NWGI | NER | Headline |
|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct (Base) | 0.6768 | 0.5571 | 0.6834 | 0.4117 | 0.5686 | 0.5576 |
| Llama-3.1-70B-Instruct (Base) | 0.7363 | 0.5645 | 0.6864 | 0.7993 | 0.4539 | 0.7294 |
| Llama-3.1-8B-Instruct-4bits-r4 | **0.8600** | 0.7811 | **0.8824** | 0.8029 | 0.9664 | **0.8864** |
| Llama-3.1-8B-Instruct-8bits-r8 | 0.8302 | **0.8177** | 0.8436 | **0.8492** | 0.9806 | 0.8520 |
| Llama-3.1-70B-Instruct-4bits-r4 | - | - | - | - | **0.9887** | - |


**Table 5: Finetuning and inference performance on one classification task (NER).**

| Model | Batch size | GPU memory (GB) | GPU hours | Adapter size (MB) | Time per example (s) |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct-4bits-r4 | 16 x 4 | 83.6 | 0.77 x 4 | 4.5 | 0.1 |
| Llama-3.1-8B-Instruct-8bits-r8 | 16 x 4 | 96.7 | 0.90 x 4 | 9.0 | 0.1 |
| Llama-3.1-70B-Instruct-4bits-r4 | 4 x 4 | 184.3 | 3.50 x 4 | 21.3 | 0.9 |


**Table 6: Finetuning and inference performance on XBRL.**

| Model | Batch size | GPU memory (GB) | GPU hours | Adapter size (MB) | Time per Example (s) |
|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct-4bits-r4 | 2 x 4 | 139.2 | 0.44 x 4 | 4.5 | 1.9 |
| Llama-3.1-8B-Instruct-8bits-r8 | 2 x 4 | 152.2 | 0.48 x 4 | 9.0 | 1.9 |



## Conclusion and Future work

This study demonstrates the effectiveness of Quantized LoRA (QLoRA) for finetuning large language models (LLMs) on a range of financial tasks.  We finetuned Llama 3.1 8B and 70B models, achieving up to 48% average accuracy improvements over base models. These gains are achievable with four GPUs and under 20 hours of training per task, making local finetuning and deployment feasible for financial institutions. Future work includes exploring multi-task finetuning for classification and expanding XBRL-related tasks, like formula calculations.