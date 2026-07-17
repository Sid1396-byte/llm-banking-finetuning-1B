# 🏦 Banking AI: JSON Intent Router (Fine-tuning, Eval & vLLM)

This repository contains an end-to-end Machine Learning Engineering pipeline that fine-tunes a 1B parameter LLaMA 3.2 model to act as a structured Banking Routing AI. It takes raw customer service messages and outputs strictly validated JSON containing the primary intent, urgency level, and human-routing requirements.

## 🚀 Project Pipeline

This project is broken down into three distinct phases:

### 1. Fine-Tuning (`01_finetuning_unsloth.ipynb`)
*   **Model:** `unsloth/Llama-3.2-1B-Instruct-bnb-4bit` fine-tuned via LoRA PEFT.
*   **Dataset:** Synthetically structured 8,993 JSON training rows from the `mteb/banking77` dataset.
*   **Insight:** The model successfully achieved 100% adherence to strict JSON formatting without rigid grammar constraints. However, root cause analysis revealed that the 1B capacity bottleneck combined with unbalanced dataset labels caused "Urgency Blindness" on edge-case intents.
*   **Hub:** The final production-ready model is hosted at `vinayak1396/banking-json-1b`.

### 2. Inference Optimization (`02_vllm_inference_optimization.ipynb`)
*   **The Test:** A 500-prompt stress test utilizing unevenly sized banking queries to simulate real-world production traffic.
*   **The Results:** `vLLM` achieved a **4.2x speedup** over native Hugging Face parallel batching (94.54 req/sec vs 22.73 req/sec). 
*   **Why vLLM Wins:** 
    1. **The Padding Penalty:** Hugging Face forces padding on uneven prompts, wasting GPU compute cycles on zeroes. vLLM's *PagedAttention* completely eliminates this.
    2. **Continuous Processing:** vLLM dynamically schedules and ejects tokens fluidly, whereas HF static batching must wait for the absolute slowest request in a block to finish.

### 3. LLM-as-a-Judge Evaluation (`03_deepeval_metrics.ipynb`)
*   **Traditional Metrics:** Achieved **93.00% Accuracy** but only **40.02% Macro F1**. This proves the model easily handles common questions (e.g., "What is my balance?") but panics and misclassifies rare edge cases (e.g., "My card was stolen!").
*   **DeepEval Framework:** Implemented `gemini-3.1-flash-lite` as an LLM judge to evaluate two specific metrics:
    *   `JsonCorrectnessMetric`: Validating strict structural outputs against a Pydantic schema.
    *   `ExtractedIntentMatchMetric`: Evaluating contextual classification logic.
*   **Future Work:** The dataset requires synthetic oversampling to balance underrepresented emergency intents prior to the next training run.

## 🛠️ Tech Stack
*   **Training:** Unsloth, PyTorch, TRL, PEFT, Hugging Face Transformers
*   **Inference:** vLLM (PagedAttention, Continuous Batching)
*   **Evaluation:** DeepEval, Gemini API, Scikit-learn
