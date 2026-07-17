# 🏦 Banking AI: JSON Intent Router (Fine-tuning, vLLM Optimization & DeepEval)

This repository contains an end-to-end Machine Learning Engineering pipeline that fine-tunes a 1B parameter model (`unsloth/Llama-3.2-1B-Instruct-bnb-4bit`) to act as a strict Banking Routing AI[cite: 1]. The model consumes raw customer service messages and outputs strictly validated JSON containing the `primary_intent`, `urgency_level`, and `requires_human_routing` flags[cite: 1].

This project goes beyond simple fine-tuning by addressing real-world MLOps challenges, including bypassing Colab memory/pickling crashes, stress-testing Hugging Face pipelines against vLLM for production inference, and evaluating the model using both traditional scikit-learn metrics and LLM-as-a-Judge (DeepEval) frameworks[cite: 1, 2, 3].

---

## 🚀 Phase 1: Data Engineering & Fine-Tuning

### The Goal & Approach
The base Llama-3.2-1B model suffers from "alignment tax"—it responds conversationally and actively refuses to help with prompts like "Someone just stole my purse" due to safety guardrails[cite: 1]. The goal was to force the model to output purely programmatic JSON[cite: 1]. 

Using the `mteb/banking77` dataset, I synthesized 8,993 perfect JSON training rows, programmatically adding routing logic (e.g., flagging "stolen" or "fraud" as high urgency/human routing)[cite: 1]. 

### Engineering Fix: The `pickle` / `SFTConfig` Crash
While training with Unsloth on Google Colab, a known issue causes the entire run to crash during backup saving[cite: 1]. Colab and Unsloth conflict over the `SFTConfig` class in the background, confusing the `pickle` module[cite: 1]. 
* **The Fix:** I completely bypassed the pickling bug by setting `save_strategy = "no"` during the 2-epoch run, and subsequently saved the final production-ready model directly to safetensors (`model.save_pretrained_merged`)[cite: 1].

### Fine-Tuning Analysis (Pros & Cons)
After training with LoRA (Rank=16, Alpha=16), the 1B model was evaluated[cite: 1]:
* **The Pros:** 
  * **Perfect Syntax:** 100% adherence to strict JSON formatting without needing rigid grammar constraints[cite: 1].
  * **Guardrail Removal:** Successfully overcame the base model's conversational refusals[cite: 1].
  * **Taxonomy Mastery:** Absorbed the highly specific 77-class labels[cite: 1].
* **The Cons (Root Causes):**
  * **Urgency Blindness:** Biased toward defaulting to "medium" urgency and "false" routing for critical financial crises[cite: 1].
  * **Keyword Snagging:** Lacked deep semantic understanding (e.g., mapping a 500 server crash to a user permission issue just because it saw "send money")[cite: 1].
* **Why it happened:** The 1B parameter capacity is a bottleneck for multi-task logic (Intent + Urgency + Routing)[cite: 1]. When confused, it falls back on statistical cushioning, defaulting to the most common words in the unbalanced dataset[cite: 1].

---

## 🚀 Phase 2: Production Inference & Scaling (HF vs. vLLM)

To prove production viability, I benchmarked standard Hugging Face pipeline inference against `vLLM` using 500 highly uneven synthetic banking prompts to simulate real-world asynchronous traffic[cite: 2]. 

### 🏆 The Reality at Scale (500 Prompts)
| Framework Serving Setup | Total Time (500) | Throughput (req/sec) |
| :--- | :--- | :--- |
| **HuggingFace (Optimized Chunks of 32)** | 22.00s | 22.73 |
| **vLLM Engine (Continuous Serving)** | 5.29s | 94.54 |

### 💡 Deep Dive: Why vLLM Crushed Hugging Face at Scale
When processing just 5 prompts, HuggingFace tricking us into thinking it was faster was an illusion caused by two factors: **lack of prompt variance** and **engine initialization overhead**[cite: 2]. Once subjected to a real-world production workload (500 requests), vLLM pulled ahead by a staggering **4.1x speedup**[cite: 2].

Here is the technical breakdown of why this happens:

* **Continuous vs. Static Batching:** HuggingFace utilizes *Static Batching*[cite: 2]. It processes requests in rigid matrices and cannot return any text until the absolute slowest, longest response in the entire batch completes generation[cite: 2]. The GPU blocks are held hostage by the longest sequence[cite: 2]. vLLM utilizes *Continuous Batching*, operating dynamically at the token level[cite: 2]. The millisecond a sequence hits its termination token, vLLM ejects it and instantly slides a new request into that GPU slot[cite: 2].
* **The Padding Tax:** Standard Transformers require uniform rectangular tensors[cite: 2]. In our 500-prompt test, requests had highly uneven lengths[cite: 2]. HuggingFace forces shorter sentences to match the longest one by padding them with thousands of useless zeros—forcing the GPU to waste precious compute cycles multiplying emptiness[cite: 2]. vLLM’s **PagedAttention** handles memory dynamically like virtual RAM, completely eliminating the need for padding[cite: 2].
* **Initialization Overhead:** vLLM acts like a heavy-duty production server[cite: 2]. Setting up its advanced KV-cache memory manager and PagedAttention routing tables takes a moment of baseline overhead[cite: 2]. For 5 prompts, the setup cost outweighs the run[cite: 2]. For 500 prompts, that initial investment pays off exponentially[cite: 2].

> **Production Takeaway:** Standard HuggingFace pipeline inference is entirely acceptable for offline, single-batch processing of uniform data (like localized dataset evaluation)[cite: 2]. However, for multi-user, asynchronous live applications handling uneven customer queries, **vLLM is an absolute requirement** to prevent infrastructure choking and massive GPU compute waste[cite: 2].

---

## 🚀 Phase 3: Model Evaluation & LLM-as-a-Judge

Testing multi-task generation requires evaluating both statistical accuracy and schema adherence[cite: 3].

### Traditional Metrics (`scikit-learn`)
* **Accuracy:** 93.00%[cite: 3]
* **Macro F1:** 40.02%[cite: 3]
* **Weighted F1:** 96.05%[cite: 3]

**Insight:** A 93% accuracy paired with a 40% Macro F1 highlights the dataset's severe imbalance[cite: 3]. The model perfectly handles common intents (e.g., 90 people asking "What is my balance?") but panics and misclassifies rare intents (e.g., 10 people saying "My card was stolen")[cite: 3]. It did not have enough parameters to memorize edge cases in 2 epochs[cite: 3].

### DeepEval Framework (`gemini-3.1-flash-lite`)
To validate the structural integrity of the generation, I utilized `deepeval` backed by a Gemini API judge[cite: 3]:
1. **`JsonCorrectnessMetric`:** Verified that the output was strictly valid JSON conforming to the Pydantic `BankingIntentSchema`[cite: 3]. Achieved a **100% Pass Rate**[cite: 3].
2. **`ExtractedIntentMatchMetric`:** A custom local metric that parsed the JSON and verified the extracted intent against the dataset ground truth[cite: 3]. 

### Next Steps & Improvements
To resolve the 40% Macro F1 drop and Urgency Blindness, the next iteration of training requires **Dataset Balancing**[cite: 3]. By synthetically oversampling underrepresented "high emergency" edge cases in the training data, the model will learn to distinguish complex categories rather than relying on statistical cushioning[cite: 1, 3].

---

## 🛠️ Tech Stack
* **Fine-Tuning:** Unsloth, PyTorch, PEFT (LoRA), Hugging Face Transformers, Datasets[cite: 1]
* **Inference Optimization:** vLLM (PagedAttention, Continuous Batching)[cite: 2]
* **Evaluation:** DeepEval, Google GenAI (`gemini-3.1-flash-lite`), Scikit-learn, Pydantic[cite: 3]
