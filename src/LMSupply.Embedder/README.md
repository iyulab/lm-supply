# LMSupply.Embedder

Local text embedding for .NET with automatic model downloading.

## Features

- **Zero-config**: Models download automatically from HuggingFace
- **GPU Acceleration**: CUDA (NVIDIA), CoreML (macOS)
- **Cross-platform**: Windows, Linux, macOS
- **Simple API**: Just 2 lines of code to get started

## Quick Start

```csharp
using LMSupply.Embedder;

// Load the default model
await using var model = await LocalEmbedder.LoadAsync("default");

// Generate embeddings
float[] embedding = await model.EmbedAsync("Hello, world!");
Console.WriteLine($"Dimensions: {embedding.Length}");
```

## Query/Passage Embeddings

Some models (the E5 family, Nomic) are fine-tuned with a text-prefix convention — query embeddings
and document/passage embeddings need different prefixes for accurate retrieval, and text with no
retrieval role (similarity, clustering) takes a third. Every entry point applies the model's own
convention from its `EmbedderModelInfo` (a no-op for models that don't need one):

| Method | Prefix applied | E5 | Nomic |
|---|---|---|---|
| `EmbedAsync` | `DefaultPrefix` — similarity, clustering, features | `query: ` | `clustering: ` |
| `EmbedQueryAsync` | `QueryPrefix` — the search side of retrieval | `query: ` | `search_query: ` |
| `EmbedPassageAsync` | `PassagePrefix` — what retrieval searches | `passage: ` | `search_document: ` |
| `EmbedRawAsync` | none — the text as given, for text that already carries its instruction | | |

```csharp
await using var model = await LocalEmbedder.LoadAsync("multilingual-e5-base");

float[] queryEmbedding = await model.EmbedQueryAsync("what is the capital of France?");
float[] passageEmbedding = await model.EmbedPassageAsync("Paris is the capital of France.");
```

Batch and Matryoshka-truncated (`dimensions:`) overloads exist for all four. A model loaded by
repository id takes these from `config_sentence_transformers.json` (`prompts` and
`default_prompt_name`), as sentence-transformers does.

## Available Models

Four standard aliases (`LocalEmbedder.LoadAsync("default")`, etc.) plus a longer list of models
loadable by their explicit short name (`LocalEmbedder.LoadAsync("multilingual-e5-base")`).

### Aliases

| Alias | Model | Dimensions | Prefix | Description |
|-------|-------|------------|--------|-------------|
| `default` | BAAI/bge-m3 | 1024 | — | 568M params, 100+ languages, 8K context, SOTA multilingual |
| `entry` | intfloat/multilingual-e5-small | 384 | query/passage | 118M params, 100+ languages, lightweight |
| `basic` | BAAI/bge-m3 | 1024 | — | The same model as `default` |
| `multilingual-e5-large` | intfloat/multilingual-e5-large | 1024 | query/passage | 560M params, 100+ languages, retrieval on par with bge-m3 in Korean, ahead of it on English scientific text (512-token context limit — use `default` for long documents); holds no rung |

The alias `embeddinggemma-2` loads Google's EmbeddingGemma 2 as a GGUF build (Apache-2.0; 768 dimensions, Matryoshka 128/256/512; ~560MB against ~2.2GB for `default`) and runs a llama-server process. It applies the model's own prompts — `task: search result | query: ` to a query and `title: none | text: ` to a passage (`EmbedQueryAsync` / `EmbedPassageAsync`) — and ranks worse without them. `default` and the other aliases keep resolving to ONNX, so a caller that did not ask for llama-server never gets one.

### Explicit models (by short name)

| Model | Dimensions | Prefix | Description |
|-------|------------|--------|-------------|
| `nomic-embed-text-v1.5` | 768 (Matryoshka 64–768) | search_query/search_document | 137M params, English-first, 8K context |
| `all-mpnet-base-v2` | 768 | — | 110M params, legacy quality model, English |
| `bge-base-en-v1.5` | 768 | query instruction | 110M params, excellent quality, English |
| `bge-large-en-v1.5` | 1024 | query instruction | 335M params, highest accuracy BGE, English |
| `e5-small-v2` | 384 | query/passage | 33M params, English |
| `e5-base-v2` | 768 | query/passage | 110M params, excellent retrieval, English |
| `multilingual-e5-small` | 384 | query/passage | 118M params, 100+ languages, compact |
| `multilingual-e5-base` | 768 | query/passage | 278M params, 100+ languages, quality |
| `multilingual-e5-large` | 1024 | query/passage | 560M params, 100+ languages, retrieval on par with bge-m3 in Korean, ahead of it on English scientific text |
| `gte-large-en-v1.5` | 1024 | — | 434M params, 8K context, highest accuracy GTE |

"Prefix" marks models fine-tuned with a prefix convention (see
[Query/Passage Embeddings](#querypassage-embeddings) above): "query instruction" means only the
retrieval query takes one (BGE English v1.5: `Represent this sentence for searching relevant passages: `,
applied by `EmbedQueryAsync`); `—` means the model needs no prefix and
`EmbedAsync`/`EmbedQueryAsync`/`EmbedPassageAsync` embed its text as given.

## GPU Acceleration

Do not add ONNX Runtime packages (`Microsoft.ML.OnnxRuntime*`): LMSupply provisions the runtime itself, and a
second copy conflicts with it. `ExecutionProvider.Auto` uses CUDA when the driver supports CUDA 13 and the CUDA 13
runtime and cuDNN 9 are installed on the machine (ONNX Runtime 1.30 is built for CUDA 13), CoreML on macOS, and the CPU otherwise. On Windows with an AMD or Intel GPU, ONNX
sessions run on the CPU (DirectML was removed in 0.67.0). See
[GPU acceleration](https://github.com/iyulab/lm-supply#gpu-acceleration).
