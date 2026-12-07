# Build a Large Language Model (From Scratch)

> **Flat layout:** this repository has no subfolders. Every file name carries its original path joined with `__` (for example `ch04__01_main-chapter-code__gpt.py`, `pkg__llms_from_scratch__ch04.py`). Treat it as a readable, browsable code and notebook collection. To run the code as a package, restore the folders from the names.


This repository contains the code for developing, pretraining, and finetuning a GPT-like LLM and is the official code repository for the book [Build a Large Language Model (From Scratch)](https://amzn.to/4fqvn0D).

<br>
<br>

<a href="https://amzn.to/4fqvn0D"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/cover.jpg?123" width="250px"></a>

<br>

In [*Build a Large Language Model (From Scratch)*](http://mng.bz/orYv), you'll learn and understand how large language models (LLMs) work from the inside out by coding them from the ground up, step by step. In this book, I'll guide you through creating your own LLM, explaining each stage with clear text, diagrams, and examples.

The method described in this book for training and developing your own small-but-functional model for educational purposes mirrors the approach used in creating large-scale foundational models such as those behind ChatGPT. In addition, this book includes code for loading the weights of larger pretrained models for finetuning.

- Link to the official [source code repository](https://github.com/rasbt/LLMs-from-scratch)
- [Link to the book at Manning (the publisher's website)](http://mng.bz/orYv)
- [Link to the book page on Amazon.com](https://www.amazon.com/gp/product/1633437167)
- ISBN 9781633437166

<a href="http://mng.bz/orYv#reviews"><img src="https://sebastianraschka.com//images/LLMs-from-scratch-images/other/reviews.png" width="220px"></a>


<br>
<br>

To download a copy of this repository, click on the [Download ZIP](https://github.com/rasbt/LLMs-from-scratch/archive/refs/heads/main.zip) button or execute the following command in your terminal:

```bash
git clone --depth 1 https://github.com/rasbt/LLMs-from-scratch.git
```

<br>

(If you downloaded the code bundle from the Manning website, please consider visiting the official code repository on GitHub at [https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) for the latest updates.)

<br>
<br>


# Table of Contents

Please note that this `README.md` file is a Markdown (`.md`) file. If you have downloaded this code bundle from the Manning website and are viewing it on your local computer, I recommend using a Markdown editor or previewer for proper viewing. If you haven't installed a Markdown editor yet, [Ghostwriter](https://ghostwriter.kde.org) is a good free option.

You can alternatively view this and other files on GitHub at [https://github.com/rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) in your browser, which renders Markdown automatically.

<br>
<br>


> **Tip:**
> If you're seeking guidance on installing Python and Python packages and setting up your code environment, I suggest reading the [README.md](setup__README.md) file located in the [setup](setup__README.md) directory.

<br>
<br>

[![Code tests Linux](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-linux-uv.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-linux-uv.yml)
[![Code tests Windows](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-windows-uv-pip.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-windows-uv-pip.yml)
[![Code tests macOS](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-macos-uv.yml/badge.svg)](https://github.com/rasbt/LLMs-from-scratch/actions/workflows/basic-tests-macos-uv.yml)

- [Troubleshooting Guide](troubleshooting.md)


| Chapter Title                                              | Main Code (for Quick Access)                                                                                                    | All Code + Supplementary      |
|------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------|-------------------------------|
| [Setup recommendations](setup__README.md) <br/>[How to best read this book](https://sebastianraschka.com/blog/2025/reading-books.html)                            | -                                                                                                                               | -                             |
| Ch 1: Understanding Large Language Models                  | No code                                                                                                                         | -                             |
| Ch 2: Working with Text Data                               | - [ch02.ipynb](ch02__01_main-chapter-code__ch02.ipynb)<br/>- [dataloader.ipynb](ch02__01_main-chapter-code__dataloader.ipynb) (summary)<br/>- [exercise-solutions.ipynb](ch02__01_main-chapter-code__exercise-solutions.ipynb)               | [./ch02](ch02__README.md)            |
| Ch 3: Coding Attention Mechanisms                          | - [ch03.ipynb](ch03__01_main-chapter-code__ch03.ipynb)<br/>- [multihead-attention.ipynb](ch03__01_main-chapter-code__multihead-attention.ipynb) (summary) <br/>- [exercise-solutions.ipynb](ch03__01_main-chapter-code__exercise-solutions.ipynb)| [./ch03](ch03__README.md)             |
| Ch 4: Implementing a GPT Model from Scratch                | - [ch04.ipynb](ch04__01_main-chapter-code__ch04.ipynb)<br/>- [gpt.py](ch04__01_main-chapter-code__gpt.py) (summary)<br/>- [exercise-solutions.ipynb](ch04__01_main-chapter-code__exercise-solutions.ipynb) | [./ch04](ch04__README.md)           |
| Ch 5: Pretraining on Unlabeled Data                        | - [ch05.ipynb](ch05__01_main-chapter-code__ch05.ipynb)<br/>- [gpt_train.py](ch05__01_main-chapter-code__gpt_train.py) (summary) <br/>- [gpt_generate.py](ch05__01_main-chapter-code__gpt_generate.py) (summary) <br/>- [exercise-solutions.ipynb](ch05__01_main-chapter-code__exercise-solutions.ipynb) | [./ch05](ch05__README.md)              |
| Ch 6: Finetuning for Text Classification                   | - [ch06.ipynb](ch06__01_main-chapter-code__ch06.ipynb)  <br/>- [gpt_class_finetune.py](ch06__01_main-chapter-code__gpt_class_finetune.py)  <br/>- [exercise-solutions.ipynb](ch06__01_main-chapter-code__exercise-solutions.ipynb) | [./ch06](ch06__README.md)              |
| Ch 7: Finetuning to Follow Instructions                    | - [ch07.ipynb](ch07__01_main-chapter-code__ch07.ipynb)<br/>- [gpt_instruction_finetuning.py](ch07__01_main-chapter-code__gpt_instruction_finetuning.py) (summary)<br/>- [ollama_evaluate.py](ch07__01_main-chapter-code__ollama_evaluate.py) (summary)<br/>- [exercise-solutions.ipynb](ch07__01_main-chapter-code__exercise-solutions.ipynb) | [./ch07](ch07__README.md)  |
| Appendix A: Introduction to PyTorch                        | - [code-part1.ipynb](appendix-A__01_main-chapter-code__code-part1.ipynb)<br/>- [code-part2.ipynb](appendix-A__01_main-chapter-code__code-part2.ipynb)<br/>- [DDP-script.py](appendix-A__01_main-chapter-code__DDP-script.py)<br/>- [exercise-solutions.ipynb](appendix-A__01_main-chapter-code__exercise-solutions.ipynb) | [./appendix-A](appendix-A__README.md) |
| Appendix B: References and Further Reading                 | No code                                                                                                                         | [./appendix-B](appendix-B__README.md) |
| Appendix C: Exercise Solutions                             | - [list of exercise solutions](appendix-C__README.md)                                                                 | [./appendix-C](appendix-C__README.md) |
| Appendix D: Adding Bells and Whistles to the Training Loop | - [appendix-D.ipynb](appendix-D__01_main-chapter-code__appendix-D.ipynb)                                                          | [./appendix-D](appendix-D__README.md)  |
| Appendix E: Parameter-efficient Finetuning with LoRA       | - [appendix-E.ipynb](appendix-E__01_main-chapter-code__appendix-E.ipynb)                                                          | [./appendix-E](appendix-E__README.md) |

<br>
&nbsp;

The mental model below summarizes the contents covered in this book.

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/mental-model.jpg" width="650px">


<br>
&nbsp;

## Prerequisites

The most important prerequisite is a strong foundation in Python programming.
With this knowledge, you will be well prepared to explore the fascinating world of LLMs
and understand the concepts and code examples presented in this book.

If you have some experience with deep neural networks, you may find certain concepts more familiar, as LLMs are built upon these architectures.

This book uses PyTorch to implement the code from scratch without using any external LLM libraries. While proficiency in PyTorch is not a prerequisite, familiarity with PyTorch basics is certainly useful. If you are new to PyTorch, Appendix A provides a concise introduction to PyTorch. Alternatively, you may find my book, [PyTorch in One Hour: From Tensors to Training Neural Networks on Multiple GPUs](https://sebastianraschka.com/teaching/pytorch-1h/), helpful for learning about the essentials.



<br>
&nbsp;

## Hardware Requirements

The code in the main chapters of this book is designed to run on conventional laptops within a reasonable timeframe and does not require specialized hardware. This approach ensures that a wide audience can engage with the material. Additionally, the code automatically utilizes GPUs if they are available. (Please see the [setup](https://github.com/rasbt/LLMs-from-scratch/blob/main/setup/README.md) doc for additional recommendations.)


&nbsp;
## Video Course

[A 17-hour and 15-minute companion video course](https://www.manning.com/livevideo/master-and-build-large-language-models) where I code through each chapter of the book. The course is organized into chapters and sections that mirror the book's structure so that it can be used as a standalone alternative to the book or complementary code-along resource.

<a href="https://www.manning.com/livevideo/master-and-build-large-language-models"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/video-screenshot.webp?123" width="350px"></a>


&nbsp;


## Companion Book / Sequel

[*Build A Reasoning Model (From Scratch)*](https://mng.bz/lZ5B), while a standalone book, can be considered as a sequel to *Build A Large Language Model (From Scratch)*.

It starts with a pretrained model and implements different reasoning approaches, including inference-time scaling, reinforcement learning, and distillation, to improve the model's reasoning capabilities.

Similar to *Build A Large Language Model (From Scratch)*, [*Build A Reasoning Model (From Scratch)*](https://mng.bz/lZ5B) takes a hands-on approach implementing these methods from scratch.

<a href="https://mng.bz/lZ5B"><img src="https://sebastianraschka.com/images/reasoning-from-scratch-images/cover.webp?123" width="120px"></a>

- [Amazon link](https://amzn.to/4aAKiFY)
- [Manning link](https://mng.bz/lZ5B)
- [GitHub repository](https://github.com/rasbt/reasoning-from-scratch)

<br>

&nbsp;
## Exercises

Each chapter of the book includes several exercises. The solutions are summarized in Appendix C, and the corresponding code notebooks are available in the main chapter folders of this repository (for example,  [./ch02/01_main-chapter-code/exercise-solutions.ipynb](ch02__01_main-chapter-code__exercise-solutions.ipynb).

In addition to the code exercises, you can download a free 170-page PDF titled  [Test Yourself On Build a Large Language Model (From Scratch)](https://www.manning.com/books/test-yourself-on-build-a-large-language-model-from-scratch) from the Manning website. It contains approximately 30 quiz questions and solutions per chapter to help you test your understanding.

<a href="https://www.manning.com/books/test-yourself-on-build-a-large-language-model-from-scratch"><img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/test-yourself-cover.jpg?123" width="150px"></a>

&nbsp;
## Bonus Material

Several folders contain optional materials as a bonus for interested readers:
- **Setup**
  - [Python Setup Tips](setup__01_optional-python-setup-preferences__README.md)
  - [Installing Python Packages and Libraries Used in This Book](setup__02_installing-python-libraries__README.md)
  - [Docker Environment Setup Guide](setup__03_optional-docker-environment__README.md)

- **Chapter 2: Working With Text Data**
  - [Byte Pair Encoding (BPE) Tokenizer From Scratch](ch02__05_bpe-from-scratch__bpe-from-scratch-simple.ipynb)
  - [Comparing Various Byte Pair Encoding (BPE) Implementations](ch02__02_bonus_bytepair-encoder__README.md)
  - [Understanding the Difference Between Embedding Layers and Linear Layers](ch02__03_bonus_embedding-vs-matmul__README.md)
  - [Dataloader Intuition With Simple Numbers](ch02__04_bonus_dataloader-intuition__README.md)
  - [BPE From Scratch](ch02__05_bpe-from-scratch__README.md)
  - [SimpleTokenizerV3 variant](ch02__06_bonus_simple-tokenizer-v3__README.md)

- **Chapter 3: Coding Attention Mechanisms**
  - [Comparing Efficient Multi-Head Attention Implementations](ch03__02_bonus_efficient-multihead-attention__mha-implementations.ipynb)
  - [Understanding PyTorch Buffers](ch03__03_understanding-buffers__understanding-buffers.ipynb)

- **Chapter 4: Implementing a GPT Model From Scratch**
  - [FLOPs Analysis](ch04__02_performance-analysis__flops-analysis.ipynb)
  - [KV Cache](ch04__03_kv-cache__README.md)
  - [Attention Alternatives](ch04__README.md#attention-alternatives)
    - [Grouped-Query Attention](ch04__04_gqa__README.md)
    - [Multi-Head Latent Attention](ch04__05_mla__README.md)
    - [Sliding Window Attention](ch04__06_swa__README.md)
    - [Gated DeltaNet](ch04__08_deltanet__README.md)
    - [DeepSeek Sparse Attention (DSA)](ch04__09_dsa__README.md)
    - [Cross-Layer KV Sharing](ch04__10_kv-sharing__README.md)
  - [Mixture-of-Experts (MoE)](ch04__07_moe__README.md)

- **Chapter 5: Pretraining on Unlabeled Data**
  - [Alternative Weight Loading Methods](ch05__02_alternative_weight_loading__README.md)
  - [Pretraining GPT on the Project Gutenberg Dataset](ch05__03_bonus_pretraining_on_gutenberg__README.md)
  - [Adding Bells and Whistles to the Training Loop](ch05__04_learning_rate_schedulers__README.md)
  - [Discrepancies between CPU and MPS Devices](ch05__19_cpu_mps_differences__README.md)
  - [Decoding and Sampling Strategies](ch05__20_sampling-strategies__README.md)
  - [Speculative Decoding](ch05__21_speculative-decoding__README.md)
  - [Weight Quantization Basics](ch05__22_quantization__README.md)
  - [Toy LM Demo (sampling + speculative decoding + quantization)](ch05__23_toy-lm-demo__README.md)
  - [Polyglot Sampling (20 languages, 8 verified)](ch05__24_polyglot-sampling__README.md)
  - [Bonus Tour Notebook](ch05__25_bonus-tour__README.md)
  - [Optimizing Hyperparameters for Pretraining](ch05__05_bonus_hparam_tuning__README.md)
  - [Building a User Interface to Interact With the Pretrained LLM](ch05__06_user_interface__README.md)
  - [Converting GPT to Llama](ch05__07_gpt_to_llama__README.md)
  - [Memory-efficient Model Weight Loading](ch05__08_memory_efficient_weight_loading__memory-efficient-state-dict.ipynb)
  - [Extending the Tiktoken BPE Tokenizer with New Tokens](ch05__09_extending-tokenizers__extend-tiktoken.ipynb)
  - [PyTorch Performance Tips for Faster LLM Training](ch05__10_llm-training-speed__README.md)
  - [LLM Architectures](ch05__README.md#llm-architectures-from-scratch)
    - [Llama 3.2 From Scratch](ch05__07_gpt_to_llama__standalone-llama32.ipynb)
    - [Qwen3 Dense and Mixture-of-Experts (MoE) From Scratch](ch05__11_qwen3__README.md)
    - [Gemma 3 From Scratch](ch05__12_gemma3__README.md)
    - [Olmo 3 From Scratch](ch05__13_olmo3__README.md)
    - [Tiny Aya From Scratch](ch05__15_tiny-aya__README.md)
    - [Qwen3.5 From Scratch](ch05__16_qwen3.5__README.md)
    - [Gemma 4 E2B and E4B From Scratch](ch05__17_gemma4__README.md)
  - [Chapter 5 with other LLMs as Drop-In Replacement (e.g., Llama 3, Qwen 3)](ch05__14_ch05_with_other_llms__README.md)
- **Chapter 6: Finetuning for classification**
  - [Additional Experiments Finetuning Different Layers and Using Larger Models](ch06__02_bonus_additional-experiments__README.md)
  - [Finetuning Different Models on the 50k IMDb Movie Review Dataset](ch06__03_bonus_imdb-classification__README.md)
  - [Building a User Interface to Interact With the GPT-based Spam Classifier](ch06__04_user_interface__README.md)
- **Chapter 7: Finetuning to follow instructions**
  - [Dataset Utilities for Finding Near Duplicates and Creating Passive Voice Entries](ch07__02_dataset-utilities__README.md)
  - [Evaluating Instruction Responses Using the OpenAI API and Ollama](ch07__03_model-evaluation__README.md)
  - [Generating a Dataset for Instruction Finetuning](ch07__05_dataset-generation__llama3-ollama.ipynb)
  - [Improving a Dataset for Instruction Finetuning](ch07__05_dataset-generation__reflection-gpt4.ipynb)
  - [Generating a Preference Dataset With Llama 3.1 70B and Ollama](ch07__04_preference-tuning-with-dpo__create-preference-data-ollama.ipynb)
  - [Direct Preference Optimization (DPO) for LLM Alignment](ch07__04_preference-tuning-with-dpo__dpo-from-scratch.ipynb)
  - [Building a User Interface to Interact With the Instruction-Finetuned GPT Model](ch07__06_user_interface__README.md)

More bonus material from the [Reasoning From Scratch](https://github.com/rasbt/reasoning-from-scratch) repository:

- **Qwen3 (From Scratch) Basics**
  - [Qwen3 Source Code Walkthrough](https://github.com/rasbt/reasoning-from-scratch/blob/main/chC/01_main-chapter-code/chC_main.ipynb)
  - [Optimized Qwen3](https://github.com/rasbt/reasoning-from-scratch/tree/main/ch02/03_optimized-LLM)

- **Evaluation**
  - [Verifier-Based Evaluation (MATH-500)](https://github.com/rasbt/reasoning-from-scratch/tree/main/ch03)
  - [Multiple-Choice Evaluation (MMLU)](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/02_mmlu)
  - [LLM Leaderboard Evaluation](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/03_leaderboards)
  - [LLM-as-a-Judge Evaluation](https://github.com/rasbt/reasoning-from-scratch/blob/main/chF/04_llm-judge)
- **Inference Scaling**
  - [Self-Consistency](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch04/01_main-chapter-code/ch04_main.ipynb)
  - [Self-Refinement](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch05/01_main-chapter-code/ch05_main.ipynb)

- **Reinforcement Learning** (RL)
  - [RLVR with GRPO From Scratch](https://github.com/rasbt/reasoning-from-scratch/blob/main/ch06/01_main-chapter-code/ch06_main.ipynb)


<br>
&nbsp;

## 3D Diagrams Gallery

All diagrams are rotating 3D GIFs. This repository is flat (no subfolders), so every file name starts with its original folder path, for example `diagrams__gifs__01_embedding_space.gif`.


### 360° Rotating Diagrams (core LLM concepts) (10)

<table>
<tr><td align="center"><img src="diagrams__gifs__01_embedding_space.gif" width="380" alt="Token embedding space (illustrative clusters)"><br><sub>Token embedding space (illustrative clusters)</sub></td><td align="center"><img src="diagrams__gifs__02_attention_bars.gif" width="380" alt="Causal self-attention weights as 3D bars"><br><sub>Causal self-attention weights as 3D bars</sub></td></tr>
<tr><td align="center"><img src="diagrams__gifs__03_positional_encoding.gif" width="380" alt="Sinusoidal positional-encoding surface"><br><sub>Sinusoidal positional-encoding surface</sub></td><td align="center"><img src="diagrams__gifs__04_loss_landscape.gif" width="380" alt="Loss landscape with a gradient-descent path"><br><sub>Loss landscape with a gradient-descent path</sub></td></tr>
<tr><td align="center"><img src="diagrams__gifs__05_softmax_temperature.gif" width="380" alt="Softmax probabilities vs. temperature"><br><sub>Softmax probabilities vs. temperature</sub></td><td align="center"><img src="diagrams__gifs__06_kv_cache_layers.gif" width="380" alt="KV-cache memory vs. context length and layers"><br><sub>KV-cache memory vs. context length and layers</sub></td></tr>
<tr><td align="center"><img src="diagrams__gifs__07_gqa_memory.gif" width="380" alt="Grouped-query attention: KV heads vs. cache memory"><br><sub>Grouped-query attention: KV heads vs. cache memory</sub></td><td align="center"><img src="diagrams__gifs__08_parameter_scaling.gif" width="380" alt="Parameter-count scaling (layers x d_model)"><br><sub>Parameter-count scaling (layers x d_model)</sub></td></tr>
<tr><td align="center"><img src="diagrams__gifs__09_transformer_stack.gif" width="380" alt="Transformer block stack (12 layers)"><br><sub>Transformer block stack (12 layers)</sub></td><td align="center"><img src="diagrams__gifs__10_speculative_speedup.gif" width="380" alt="Speculative decoding: tokens per target pass"><br><sub>Speculative decoding: tokens per target pass</sub></td></tr>
</table>


### 3D Flow Charts (9)

<table>
<tr><td align="center"><img src="diagrams__flowcharts__01_gpt_forward.gif" width="380" alt="Gpt Forward"><br><sub>Gpt Forward</sub></td><td align="center"><img src="diagrams__flowcharts__02_transformer_block.gif" width="380" alt="3D flow chart of a transformer block"><br><sub>3D flow chart of a transformer block</sub></td></tr>
<tr><td align="center"><img src="diagrams__flowcharts__03_attention_pipeline.gif" width="380" alt="Attention Pipeline"><br><sub>Attention Pipeline</sub></td><td align="center"><img src="diagrams__flowcharts__04_pretrain_loop.gif" width="380" alt="3D flow chart of the pretraining loop"><br><sub>3D flow chart of the pretraining loop</sub></td></tr>
<tr><td align="center"><img src="diagrams__flowcharts__05_finetune_pipeline.gif" width="380" alt="Finetune Pipeline"><br><sub>Finetune Pipeline</sub></td><td align="center"><img src="diagrams__flowcharts__06_bpe_tokenizer.gif" width="380" alt="Bpe Tokenizer"><br><sub>Bpe Tokenizer</sub></td></tr>
<tr><td align="center"><img src="diagrams__flowcharts__07_kv_cache_decode.gif" width="380" alt="Kv Cache Decode"><br><sub>Kv Cache Decode</sub></td><td align="center"><img src="diagrams__flowcharts__08_reasoning_rl.gif" width="380" alt="Reasoning Rl"><br><sub>Reasoning Rl</sub></td></tr>
<tr><td align="center"><img src="diagrams__flowcharts__09_moe_routing.gif" width="380" alt="Moe Routing"><br><sub>Moe Routing</sub></td></tr>
</table>


### 3D Graphs (6)

<table>
<tr><td align="center"><img src="diagrams__graphs__01_chapter_deps.gif" width="380" alt="Chapter Deps"><br><sub>Chapter Deps</sub></td><td align="center"><img src="diagrams__graphs__02_attention_graph.gif" width="380" alt="3D causal attention graph"><br><sub>3D causal attention graph</sub></td></tr>
<tr><td align="center"><img src="diagrams__graphs__03_layer_graph.gif" width="380" alt="3D layered network graph"><br><sub>3D layered network graph</sub></td><td align="center"><img src="diagrams__graphs__04_model_family.gif" width="380" alt="Model Family"><br><sub>Model Family</sub></td></tr>
<tr><td align="center"><img src="diagrams__graphs__05_data_dag.gif" width="380" alt="Data Dag"><br><sub>Data Dag</sub></td><td align="center"><img src="diagrams__graphs__06_embedding_knn.gif" width="380" alt="Embedding Knn"><br><sub>Embedding Knn</sub></td></tr>
</table>


### Cinematic 3D Gallery (24)

<table>
<tr><td align="center"><img src="diagrams__cinematic__01_surface.gif" width="300" alt="Surface (ripple)"><br><sub>Surface (ripple)</sub></td><td align="center"><img src="diagrams__cinematic__02_wireframe.gif" width="300" alt="Wireframe (saddle)"><br><sub>Wireframe (saddle)</sub></td><td align="center"><img src="diagrams__cinematic__03_contour3d.gif" width="300" alt="Contour 3D"><br><sub>Contour 3D</sub></td></tr>
<tr><td align="center"><img src="diagrams__cinematic__04_contourf_proj.gif" width="300" alt="Surface + projected contours"><br><sub>Surface + projected contours</sub></td><td align="center"><img src="diagrams__cinematic__05_trisurf.gif" width="300" alt="Triangulated surface"><br><sub>Triangulated surface</sub></td><td align="center"><img src="diagrams__cinematic__06_bubble.gif" width="300" alt="Bubble scatter"><br><sub>Bubble scatter</sub></td></tr>
<tr><td align="center"><img src="diagrams__cinematic__07_bar3d.gif" width="300" alt="3D histogram (bars)"><br><sub>3D histogram (bars)</sub></td><td align="center"><img src="diagrams__cinematic__08_stem.gif" width="300" alt="3D stem"><br><sub>3D stem</sub></td><td align="center"><img src="diagrams__cinematic__09_helix.gif" width="300" alt="Helix + spiral"><br><sub>Helix + spiral</sub></td></tr>
<tr><td align="center"><img src="diagrams__cinematic__10_quiver.gif" width="300" alt="Vector field (quiver)"><br><sub>Vector field (quiver)</sub></td><td align="center"><img src="diagrams__cinematic__11_waterfall.gif" width="300" alt="Waterfall / ridgeline"><br><sub>Waterfall / ridgeline</sub></td><td align="center"><img src="diagrams__cinematic__12_voxels.gif" width="300" alt="Voxel sphere + cube"><br><sub>Voxel sphere + cube</sub></td></tr>
<tr><td align="center"><img src="diagrams__cinematic__13_torus.gif" width="300" alt="Torus"><br><sub>Torus</sub></td><td align="center"><img src="diagrams__cinematic__14_mobius.gif" width="300" alt="Mobius strip"><br><sub>Mobius strip</sub></td><td align="center"><img src="diagrams__cinematic__15_globe.gif" width="300" alt="Sphere / globe"><br><sub>Sphere / globe</sub></td></tr>
<tr><td align="center"><img src="diagrams__cinematic__16_lorenz.gif" width="300" alt="Lorenz attractor"><br><sub>Lorenz attractor</sub></td><td align="center"><img src="diagrams__cinematic__17_network.gif" width="300" alt="3D network graph"><br><sub>3D network graph</sub></td><td align="center"><img src="diagrams__cinematic__18_slices.gif" width="300" alt="Stacked heatmap slices"><br><sub>Stacked heatmap slices</sub></td></tr>
<tr><td align="center"><img src="diagrams__cinematic__19_vortex.gif" width="300" alt="Streamlines (vortex)"><br><sub>Streamlines (vortex)</sub></td><td align="center"><img src="diagrams__cinematic__20_interference.gif" width="300" alt="Wave interference"><br><sub>Wave interference</sub></td><td align="center"><img src="diagrams__cinematic__21_neural_net.gif" width="300" alt="Neural network (3D diagram)"><br><sub>Neural network (3D diagram)</sub></td></tr>
<tr><td align="center"><img src="diagrams__cinematic__22_dna.gif" width="300" alt="Double helix (DNA)"><br><sub>Double helix (DNA)</sub></td><td align="center"><img src="diagrams__cinematic__23_galaxy.gif" width="300" alt="Spiral galaxy"><br><sub>Spiral galaxy</sub></td><td align="center"><img src="diagrams__cinematic__24_gaussian_mix.gif" width="300" alt="Gaussian mixture density"><br><sub>Gaussian mixture density</sub></td></tr>
</table>


### 3D Mesh and Contour Gallery (20)

<table>
<tr><td align="center"><img src="diagrams__mesh_contour__01_icosphere.gif" width="300" alt="Icosphere mesh"><br><sub>Icosphere mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__02_terrain.gif" width="300" alt="Terrain triangulation mesh"><br><sub>Terrain triangulation mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__03_delaunay_ring.gif" width="300" alt="Delaunay disk mesh"><br><sub>Delaunay disk mesh</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__04_cylinder.gif" width="300" alt="Cylinder mesh"><br><sub>Cylinder mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__05_cone.gif" width="300" alt="Cone mesh"><br><sub>Cone mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__06_trefoil.gif" width="300" alt="Trefoil knot tube mesh"><br><sub>Trefoil knot tube mesh</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__07_klein.gif" width="300" alt="Klein bottle (figure-8) mesh"><br><sub>Klein bottle (figure-8) mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__08_enneper.gif" width="300" alt="Enneper surface mesh"><br><sub>Enneper surface mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__09_catenoid.gif" width="300" alt="Catenoid mesh"><br><sub>Catenoid mesh</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__10_seashell.gif" width="300" alt="Seashell mesh"><br><sub>Seashell mesh</sub></td><td align="center"><img src="diagrams__mesh_contour__11_himmelblau.gif" width="300" alt="Himmelblau contours"><br><sub>Himmelblau contours</sub></td><td align="center"><img src="diagrams__mesh_contour__12_three_walls.gif" width="300" alt="Contours projected on 3 walls"><br><sub>Contours projected on 3 walls</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__13_contourf_stack.gif" width="300" alt="Filled contour slices"><br><sub>Filled contour slices</sub></td><td align="center"><img src="diagrams__mesh_contour__14_topo.gif" width="300" alt="Topographic contour stack"><br><sub>Topographic contour stack</sub></td><td align="center"><img src="diagrams__mesh_contour__15_saddle.gif" width="300" alt="Saddle level sets"><br><sub>Saddle level sets</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__16_slices_field.gif" width="300" alt="Slices of a 3D scalar field"><br><sub>Slices of a 3D scalar field</sub></td><td align="center"><img src="diagrams__mesh_contour__17_radial.gif" width="300" alt="Radial contour rings"><br><sub>Radial contour rings</sub></td><td align="center"><img src="diagrams__mesh_contour__18_rosenbrock.gif" width="300" alt="Rosenbrock contours + descent path"><br><sub>Rosenbrock contours + descent path</sub></td></tr>
<tr><td align="center"><img src="diagrams__mesh_contour__19_torus_rings.gif" width="300" alt="Torus cross-section contours"><br><sub>Torus cross-section contours</sub></td><td align="center"><img src="diagrams__mesh_contour__20_side_projections.gif" width="300" alt="Ridge with side-wall contour fills"><br><sub>Ridge with side-wall contour fills</sub></td></tr>
</table>


### 3D Chart Types (21)

<table>
<tr><td align="center"><img src="diagrams__chart_types__01_pie3d.gif" width="300" alt="Pie3D"><br><sub>Pie3D</sub></td><td align="center"><img src="diagrams__chart_types__02_donut3d.gif" width="300" alt="Donut3D"><br><sub>Donut3D</sub></td><td align="center"><img src="diagrams__chart_types__03_histogram3d.gif" width="300" alt="Histogram3D"><br><sub>Histogram3D</sub></td></tr>
<tr><td align="center"><img src="diagrams__chart_types__04_scatter3d.gif" width="300" alt="Scatter3D"><br><sub>Scatter3D</sub></td><td align="center"><img src="diagrams__chart_types__05_line3d.gif" width="300" alt="Line3D"><br><sub>Line3D</sub></td><td align="center"><img src="diagrams__chart_types__06_area3d.gif" width="300" alt="Area3D"><br><sub>Area3D</sub></td></tr>
<tr><td align="center"><img src="diagrams__chart_types__07_radar3d.gif" width="300" alt="Radar3D"><br><sub>Radar3D</sub></td><td align="center"><img src="diagrams__chart_types__08_heatmap3d.gif" width="300" alt="Heatmap3D"><br><sub>Heatmap3D</sub></td><td align="center"><img src="diagrams__chart_types__09_candlestick3d.gif" width="300" alt="Candlestick3D"><br><sub>Candlestick3D</sub></td></tr>
<tr><td align="center"><img src="diagrams__chart_types__10_violin3d.gif" width="300" alt="Violin3D"><br><sub>Violin3D</sub></td><td align="center"><img src="diagrams__chart_types__11_polar_rose.gif" width="300" alt="Polar Rose"><br><sub>Polar Rose</sub></td><td align="center"><img src="diagrams__chart_types__12_polar_area.gif" width="300" alt="Polar Area"><br><sub>Polar Area</sub></td></tr>
<tr><td align="center"><img src="diagrams__chart_types__13_stacked_bar3d.gif" width="300" alt="Stacked Bar3D"><br><sub>Stacked Bar3D</sub></td><td align="center"><img src="diagrams__chart_types__14_ribbon3d.gif" width="300" alt="Ribbon3D"><br><sub>Ribbon3D</sub></td><td align="center"><img src="diagrams__chart_types__15_bubble_pack.gif" width="300" alt="Bubble Pack"><br><sub>Bubble Pack</sub></td></tr>
<tr><td align="center"><img src="diagrams__chart_types__16_treemap3d.gif" width="300" alt="Treemap3D"><br><sub>Treemap3D</sub></td><td align="center"><img src="diagrams__chart_types__17_sankey_flow.gif" width="300" alt="Sankey Flow"><br><sub>Sankey Flow</sub></td><td align="center"><img src="diagrams__chart_types__18_funnel3d.gif" width="300" alt="Funnel3D"><br><sub>Funnel3D</sub></td></tr>
<tr><td align="center"><img src="diagrams__chart_types__19_gauge_spiral.gif" width="300" alt="Gauge Spiral"><br><sub>Gauge Spiral</sub></td><td align="center"><img src="diagrams__chart_types__20_pca_embed.gif" width="300" alt="Pca Embed"><br><sub>Pca Embed</sub></td><td align="center"><img src="diagrams__chart_types__21_attention3d.gif" width="300" alt="Attention3D"><br><sub>Attention3D</sub></td></tr>
</table>


### Framework Pie and Donut Charts (4)

<table>
<tr><td align="center"><img src="diagrams__framework_pies__01_library_usage_pie.gif" width="380" alt="Library Usage Pie"><br><sub>Library Usage Pie</sub></td><td align="center"><img src="diagrams__framework_pies__02_library_usage_donut.gif" width="380" alt="Library Usage Donut"><br><sub>Library Usage Donut</sub></td></tr>
<tr><td align="center"><img src="diagrams__framework_pies__03_tensorflow_by_chapter.gif" width="380" alt="Tensorflow By Chapter"><br><sub>Tensorflow By Chapter</sub></td><td align="center"><img src="diagrams__framework_pies__04_model_params_donut.gif" width="380" alt="Model Params Donut"><br><sub>Model Params Donut</sub></td></tr>
</table>


Total: 94 diagrams.

Want to rotate the shapes yourself? Open [diagrams__interactive_viewer.html](diagrams__interactive_viewer.html) in any browser (single file, no external libraries).

Generator scripts are the `diagrams__generate_*.py` files; see [diagrams__README.md](diagrams__README.md) and [diagrams__ARCHITECTURE.md](diagrams__ARCHITECTURE.md).

Diagrams added by Harpreet Singh.

<br>
<br>

## Questions, Feedback, and Contributing to This Repository


I welcome all sorts of feedback, best shared via the [Manning Forum](https://livebook.manning.com/forum?product=raschka&page=1) or [GitHub Discussions](https://github.com/rasbt/LLMs-from-scratch/discussions). Likewise, if you have any questions or just want to bounce ideas off others, please don't hesitate to post these in the forum as well.

Please note that since this repository contains the code corresponding to a print book, I currently cannot accept contributions that would extend the contents of the main chapter code, as it would introduce deviations from the physical book. Keeping it consistent helps ensure a smooth experience for everyone.


&nbsp;
## Citation

If you find this book or code useful for your research, please consider citing it.

Chicago-style citation:

> Raschka, Sebastian. *Build A Large Language Model (From Scratch)*. Manning, 2024. ISBN: 978-1633437166.

BibTeX entry:

```
@book{build-llms-from-scratch-book,
  author       = {Sebastian Raschka},
  title        = {Build A Large Language Model (From Scratch)},
  publisher    = {Manning},
  year         = {2024},
  isbn         = {978-1633437166},
  url          = {https://www.manning.com/books/build-a-large-language-model-from-scratch},
  github       = {https://github.com/rasbt/LLMs-from-scratch}
}
```
