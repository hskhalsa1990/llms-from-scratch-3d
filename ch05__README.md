# Chapter 5: Pretraining on Unlabeled Data

&nbsp;
## Main Chapter Code

- [01_main-chapter-code](ch05__01_main-chapter-code__README.md) contains the main chapter code

&nbsp;
## Bonus Materials

- [02_alternative_weight_loading](ch05__02_alternative_weight_loading__README.md) contains code to load the GPT model weights from alternative places in case the model weights become unavailable from OpenAI
- [03_bonus_pretraining_on_gutenberg](ch05__03_bonus_pretraining_on_gutenberg__README.md) contains code to pretrain the LLM longer on the whole corpus of books from Project Gutenberg
- [04_learning_rate_schedulers](ch05__04_learning_rate_schedulers__README.md) contains code implementing a more sophisticated training function including learning rate schedulers and gradient clipping
- [05_bonus_hparam_tuning](ch05__05_bonus_hparam_tuning__README.md) contains an optional hyperparameter tuning script
- [06_user_interface](ch05__06_user_interface__README.md) implements an interactive user interface to interact with the pretrained LLM
- [08_memory_efficient_weight_loading](ch05__08_memory_efficient_weight_loading__README.md) contains a bonus notebook showing how to load model weights via PyTorch's `load_state_dict` method more efficiently
- [09_extending-tokenizers](ch05__09_extending-tokenizers__README.md) contains a from-scratch implementation of the GPT-2 BPE tokenizer
- [10_llm-training-speed](ch05__10_llm-training-speed__README.md) shows PyTorch performance tips to improve the LLM training speed
- [18_muon](ch05__18_muon__README.md) explains how to use the Muon optimizer with the GPT model training setup
- [19_cpu_mps_differences](ch05__19_cpu_mps_differences__README.md) collects examples where CPU and MPS devices behave differently
- [20_sampling-strategies](ch05__20_sampling-strategies__README.md) implements temperature, top-k, top-p, min-p, repetition penalty, and beam search in NumPy with tests
- [21_speculative-decoding](ch05__21_speculative-decoding__README.md) implements speculative decoding (draft + verify) in NumPy with tests
- [22_quantization](ch05__22_quantization__README.md) implements absmax, per-channel, and group-wise int4 weight quantization in NumPy with tests
- [23_toy-lm-demo](ch05__23_toy-lm-demo__README.md) ties sampling, speculative decoding, and quantization together on a tiny NumPy bigram LM
- [24_polyglot-sampling](ch05__24_polyglot-sampling__README.md) implements the same sampling algorithm (softmax, top-k, top-p) in 20 languages; 8 verified (Python, C, C++, Java, JavaScript, TypeScript, Perl, awk) and 12 untested ports
- [25_bonus-tour](ch05__25_bonus-tour__README.md) is a notebook walking through sampling, speculative decoding, quantization, the toy LM, and the polyglot example

&nbsp;
## LLM Architectures From Scratch

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/qwen/qwen-overview.webp">

&nbsp;


- [07_gpt_to_llama](ch05__07_gpt_to_llama__README.md) contains a step-by-step guide for converting a GPT architecture implementation to Llama 3.2 and loads pretrained weights from Meta AI
- [11_qwen3](ch05__11_qwen3__README.md) A from-scratch implementation of Qwen3 0.6B and Qwen3 30B-A3B (Mixture-of-Experts) including code to load the pretrained weights of the base, reasoning, and coding model variants
- [12_gemma3](ch05__12_gemma3__README.md) A from-scratch implementation of Gemma 3 270M and alternative with KV cache, including code to load the pretrained weights
- [13_olmo3](ch05__13_olmo3__README.md) A from-scratch implementation of Olmo 3 7B and 32B (Base, Instruct, and Think variants) and alternative with KV cache, including code to load the pretrained weights
- [17_gemma4](ch05__17_gemma4__README.md) A from-scratch implementation of the E2B and E4B dense variants of Gemma 4

&nbsp;
## Code-Along Video for This Chapter

<br>
<br>

[![Link to the video](https://img.youtube.com/vi/Zar2TJv-sE0/0.jpg)](https://www.youtube.com/watch?v=Zar2TJv-sE0)
