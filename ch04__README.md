# Chapter 4: Implementing a GPT Model from Scratch to Generate Text

&nbsp;
## Main Chapter Code

- [01_main-chapter-code](ch04__01_main-chapter-code__README.md) contains the main chapter code.

&nbsp;
## Bonus Materials

- [02_performance-analysis](ch04__02_performance-analysis__README.md) contains optional code analyzing the performance of the GPT model(s) implemented in the main chapter
- [03_kv-cache](ch04__03_kv-cache__README.md) implements a KV cache to speed up the text generation during inference
- [07_moe](ch04__07_moe__README.md) explanation and implementation of Mixture-of-Experts (MoE)
- [ch05/07_gpt_to_llama](ch05__07_gpt_to_llama__README.md) contains a step-by-step guide for converting a GPT architecture implementation to Llama 3.2 and loads pretrained weights from Meta AI (it might be interesting to look at alternative architectures after completing chapter 4, but you can also save that for after reading chapter 5)


&nbsp;
## Attention Alternatives

&nbsp;

<img src="https://sebastianraschka.com/images/LLMs-from-scratch-images/bonus/attention-alternatives/attention-alternatives.webp">

&nbsp;

- [04_gqa](ch04__04_gqa__README.md) contains an introduction to Grouped-Query Attention (GQA), which is used by most modern LLMs (Llama 4, gpt-oss, Qwen3, Gemma 3, and many more) as alternative to regular Multi-Head Attention (MHA)
- [05_mla](ch04__05_mla__README.md) contains an introduction to Multi-Head Latent Attention (MLA), which is used by DeepSeek V3, as alternative to regular Multi-Head Attention (MHA)
- [06_swa](ch04__06_swa__README.md) contains an introduction to Sliding Window Attention (SWA), which is used by Gemma 3 and others
- [08_deltanet](ch04__08_deltanet__README.md) explanation of Gated DeltaNet as a popular linear attention variant (used in Qwen3-Next and Kimi Linear)
- [10_kv-sharing](ch04__10_kv-sharing__README.md) contains an introduction to cross-layer KV sharing, which is used by Gemma 4 E2B and E4B to reduce KV-cache memory


&nbsp;
## More

In the video below, I provide a code-along session that covers some of the chapter contents as supplementary material.

<br>
<br>

[![Link to the video](https://img.youtube.com/vi/YSAkgEarBGE/0.jpg)](https://www.youtube.com/watch?v=YSAkgEarBGE)
