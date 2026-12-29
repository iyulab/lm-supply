# LMSupply.Reranker

Local semantic reranking for .NET with cross-encoder models.

## Features

- **Zero-config**: Models download automatically from HuggingFace
- **GPU Acceleration**: CUDA (NVIDIA), CoreML (macOS)
- **Cross-platform**: Windows, Linux, macOS
- **RAG Integration**: Perfect for improving retrieval quality
- **Multi-Tokenizer Support**: Automatic detection of WordPiece, Unigram, BPE tokenizers

## Quick Start

```csharp
using LMSupply.Reranker;

// Load the default model
await using var reranker = await LocalReranker.LoadAsync("default");

// Rerank documents
var results = await reranker.RerankAsync(
    query: "What is machine learning?",
    documents: ["ML is a branch of AI...", "The weather is nice..."],
    topK: 5);

foreach (var result in results)
    Console.WriteLine($"{result.OriginalIndex}: {result.Score:F3}");
```

## Available Models

| Alias | Model | Size | Tokenizer | Description |
|-------|-------|------|-----------|-------------|
| `default` | MS MARCO MiniLM L6 | ~90MB | WordPiece | Best speed/quality balance |
| `entry` | MS MARCO TinyBERT | ~18MB | WordPiece | Ultra-fast, latency-critical |
| `balanced` | BGE Reranker Base | ~1.1GB | Unigram | Higher accuracy; trained on English and Chinese |
| `advanced` | BGE Reranker Large | ~2.2GB | Unigram | Highest accuracy; trained on English and Chinese |
| `multilingual` | BGE Reranker v2-m3 | ~2.3GB | Unigram | 8K context, 100+ languages |
| `multilingual-fast` | BGE Reranker v2-m3, GGUF Q4_K_M | ~440MB | (llama-server) | Same model as `multilingual`, quantized: a fraction of the download and CPU latency. Runs a llama-server process |

Sizes are what a load downloads (the ONNX exports are fp32; `multilingual:int8` loads the 571 MB build of that model). `multilingual-fast` additionally fetches the
llama-server binary on first use. Scores are on the same 0..1 scale on both routes, and
`LocalReranker.IsModelDownloadedAsync` / `DownloadModelAsync` work for every alias above.

For languages other than English and Chinese use `multilingual` or `multilingual-fast`: `balanced` and `advanced`
tokenize any language but were not trained on it, and on a Korean corpus `balanced` can rank worse than no
reranking at all.

## Tokenizer Auto-Detection

The reranker automatically detects the correct tokenizer type:

| Type | Detection | Example Models |
|------|-----------|----------------|
| WordPiece | `vocab.txt` | MS MARCO MiniLM, TinyBERT |
| Unigram | `tokenizer.json` (type: Unigram) | bge-reranker-base, XLM-RoBERTa |
| BPE | `tokenizer.json` (type: BPE) | Some multilingual models |

This ensures compatibility with virtually any cross-encoder model from HuggingFace.

## GPU Acceleration

Do not add ONNX Runtime packages (`Microsoft.ML.OnnxRuntime*`): LMSupply provisions the runtime itself, and a
second copy conflicts with it. `ExecutionProvider.Auto` uses CUDA when the driver supports CUDA 13 and the CUDA 13
runtime and cuDNN 9 are installed on the machine (ONNX Runtime 1.30 is built for CUDA 13), CoreML on macOS, and the CPU otherwise. On Windows with an AMD or Intel GPU, ONNX
sessions run on the CPU (DirectML was removed in 0.67.0). See
[GPU acceleration](https://github.com/iyulab/lm-supply#gpu-acceleration).

## Configuration

```csharp
using LMSupply;   // ExecutionProvider

var options = new RerankerOptions
{
    Provider = ExecutionProvider.Auto,  // GPU auto-detection
    MaxSequenceLength = 512,
    BatchSize = 32
};

var reranker = await LocalReranker.LoadAsync("default", options);
```

## Version History

### v0.8.9
- Fixed JSON parsing error for Unigram vocab Array format (tuple-like arrays `["token", score]`)

### v0.8.7
- Added automatic tokenizer type detection (WordPiece, Unigram, BPE)
- Fixed compatibility with bge-reranker-base and other Unigram-based models

### v0.8.6
- Fixed vocab parsing for Array vs Object format
