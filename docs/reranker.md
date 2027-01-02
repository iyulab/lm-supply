# LMSupply.Reranker

A lightweight, zero-configuration semantic reranking library for .NET using cross-encoder models.

Supports both **ONNX** models and **GGUF** models (via llama-server).

## Installation

```bash
dotnet add package LMSupply.Reranker
```

GPU acceleration is automatic — LMSupply detects your hardware and downloads appropriate runtime binaries on first use. No additional packages required.

## What is Reranking?

Reranking improves search quality by using a cross-encoder model to score the relevance of documents to a query. Unlike embedding-based retrieval (bi-encoder), cross-encoders see both the query and document together, producing more accurate relevance scores.

**Typical RAG Pipeline:**
1. **Retrieve** - Fast retrieval using embeddings (bi-encoder) → top 100 candidates
2. **Rerank** - Score candidates with cross-encoder → top 10 most relevant
3. **Generate** - Pass top results to LLM

## Basic Usage

```csharp
using LMSupply.Reranker;

// Load the default model
await using var reranker = await LocalReranker.LoadAsync("default");

// Rerank documents
var results = await reranker.RerankAsync(
    query: "What is machine learning?",
    documents: new[]
    {
        "Machine learning is a branch of AI that enables computers to learn from data.",
        "The weather forecast predicts rain tomorrow.",
        "Deep learning uses neural networks with many layers.",
        "Python is widely used for data science."
    },
    topK: 2  // Return top 2 results
);

foreach (var result in results)
{
    Console.WriteLine($"[{result.Score:F4}] #{result.OriginalIndex}: {result.Document}");
}
```

Output:
```
[0.9823] #0: Machine learning is a branch of AI that enables computers to learn from data.
[0.8456] #2: Deep learning uses neural networks with many layers.
```

## Available Models

| Alias | HuggingFace ID | Max Tokens | Size | Languages | Description |
|-------|---------------|------------|------|-----------|-------------|
| `default` | cross-encoder/ms-marco-MiniLM-L-6-v2 | 512 | ~90MB | English | Fast, good quality for English |
| `entry` | cross-encoder/ms-marco-TinyBERT-L-2-v2 | 512 | ~18MB | English | Ultra-fast |
| `ms-marco-l12` | cross-encoder/ms-marco-MiniLM-L-12-v2 | 512 | ~134MB | English | Higher accuracy than `default` |
| `balanced` | BAAI/bge-reranker-base | 512 | ~1.1GB | English, Chinese | Higher accuracy than `default` |
| `advanced` | BAAI/bge-reranker-large | 512 | ~2.2GB | English, Chinese | Highest accuracy (graph + external weights) |
| `multilingual` | onnx-community/bge-reranker-v2-m3-ONNX | 8192 | ~2.3GB | 100+ languages | Long context (ONNX export of BAAI/bge-reranker-v2-m3) |
| `multilingual-fast` | gguf:gpustack/bge-reranker-v2-m3-GGUF (Q4_K_M) | 8192 | ~440MB | 100+ languages | The same model, quantized, served by llama-server: a fraction of the download |
| `auto` | by hardware tier | | | | Low → `default` (English-only), Medium → `multilingual-fast` when a llama-server binary is already cached, otherwise `balanced`; High/Ultra → `multilingual` |

> **Non-English queries.** `default`, `entry` and `ms-marco-l12` are English-only cross-encoders: over a Korean query they
> score an unrelated Korean passage above an English passage that answers it. `balanced` and `advanced` tokenize any language
> but their model cards list English and Chinese as the training languages — on a Korean corpus `balanced` can rank worse
> than no reranking at all. For other languages or mixed-language corpora use `multilingual`
> or `multilingual-fast`.

Sizes are what a load downloads: the ONNX exports are fp32. `multilingual-fast` is the one alias that takes the GGUF route
(see below) — it runs a llama-server process and fetches that binary on first use, which is why `multilingual` never
resolves to it and `auto` does so only on a Medium host where that binary is **already** in the cache (from a generator
or embedder that used it, or an earlier `multilingual-fast` load): `auto` never downloads a server binary on its own.

`advanced` and `multilingual` keep their weights in a separate `onnx/model.onnx_data` file next to the graph; it is downloaded
with the model, and a cache that holds the graph without it is completed on the next load.

### A smaller build of an ONNX model

A repository can publish its graph at several precisions. Name one with `RerankerOptions.QuantizationHint` or after the alias:

```csharp
using LMSupply;
using LMSupply.Reranker;

// 571 MB instead of 2.3 GB, for a machine without a GPU
await using var small = await LocalReranker.LoadAsync("multilingual:int8");

// a repository id takes the option
await using var other = await LocalReranker.LoadAsync(
    "onnx-community/bge-reranker-v2-m3-ONNX", new RerankerOptions { QuantizationHint = "int8" });
```

The word is matched to the file name first (`q4f16`, `qint8_avx512_vnni`), then to its level (`int8`, `fp16`, `q4`). `DownloadModelAsync`,
`IsModelDownloadedAsync` and the download sizes follow it. `balanced` and `advanced` publish full precision only: a hint they have no
build for leaves the graph as it is and writes a trace warning; `GetModelInfo().OnnxFile` says which file was loaded.

You can also use any HuggingFace cross-encoder model by its full ID:

```csharp
// Use any cross-encoder from HuggingFace
var miniLm = await LocalReranker.LoadAsync("cross-encoder/ms-marco-MiniLM-L-12-v2");
var bgeLarge = await LocalReranker.LoadAsync("BAAI/bge-reranker-large");
```

### Download size before a load

`LocalReranker.GetDownloadSizeBytesAsync(modelId, options)` is what a first load of that id would fetch, read from the
repository listing without downloading — for a GGUF id the one file at the load's quantization, otherwise the graph and
the tokenizer files. `auto` resolves as the load would. A local path is 0.

```csharp
using LMSupply.Reranker;

long bytes = await LocalReranker.GetDownloadSizeBytesAsync("multilingual-fast");
```

### What a load would open — name and licence

`LocalReranker.Describe(modelId)` answers, without downloading or loading anything, what that id loads on this host: the
repository (`ResolvedId`), the backend (`ModelBackend.Onnx` or `ModelBackend.Gguf`), a `DisplayName` and the curated
`License` — for a GGUF build, the licence of the model it was quantized from. It follows a user alias, `auto` for this
host and the built-in GGUF aliases, as the load does; a repository the catalog does not know reports its own name and a
null licence.

```csharp
var d = LocalReranker.Describe("multilingual-fast");
// d.ResolvedId  = "gpustack/bge-reranker-v2-m3-GGUF", d.Backend = ModelBackend.Gguf
// d.DisplayName = "BGE Reranker v2 M3 (GGUF Q4_K_M)",  d.License = "Apache-2.0"
```

## GGUF Models (via llama-server)

GGUF reranker models are auto-detected by repo name patterns (`-GGUF`, `_gguf`). LMSupply automatically downloads and manages llama-server binaries for GPU-accelerated inference.

When a GGUF repository contains multiple quantization files, LMSupply loads **`Q4_K_M`** when the repository offers it and it fits in memory — or the quantization you name in `RerankerOptions.QuantizationHint` (e.g. `"Q8_0"`). If that file is missing or does not fit, it falls back to the largest quantization that fits in available memory (VRAM + RAM).

**Scores are on one scale across backends.** llama-server's rank pooling returns a raw logit; LMSupply maps it through the same sigmoid the ONNX cross-encoder path uses, so `RankedResult.Score` is the documented 0..1 relevance whichever backend loaded the model, and a relevance threshold keeps its meaning when you switch between them.

```csharp
using LMSupply.Reranker;

// Load GGUF reranker model
await using var reranker = await LocalReranker.LoadAsync("gguf:gpustack/bge-reranker-v2-m3-GGUF");

// Usage is identical to ONNX models
var results = await reranker.RerankAsync(
    "What is machine learning?",
    new[] { "ML is a subset of AI...", "Weather is sunny today..." }
);
```

**Input length.** A GGUF model reads a query and one document together, up to the length its file was trained to, at most
8,192 tokens unless `RerankerOptions.MaxSequenceLength` asks for more. A longer document is cut at its end, as for an ONNX
model, and the other documents of the call are not touched. Memory grows with the length, so set a smaller `MaxSequenceLength` when your documents are short.

### Available GGUF Reranker Models

| Model Repository | Context | Best For |
|------------------|---------|----------|
| `gpustack/bge-reranker-v2-m3-GGUF` | 8K | Multilingual, long documents (Q4_K_M: 438 MB) |

Other cross-encoder GGUF repositories take the same route (for example
`gpustack/jina-reranker-v2-base-multilingual-GGUF`); the row above is the one this repository's tests load.

`LocalReranker.IsModelDownloadedAsync` and `DownloadModelAsync` accept these ids in every form `LoadAsync` does
(`gguf:org/repo`, a `*-GGUF` repository, a local `.gguf` path), so a download-consent gate works the same
for a GGUF model as for an ONNX alias:

```csharp
const string model = "gguf:gpustack/bge-reranker-v2-m3-GGUF";
if (!await LocalReranker.IsModelDownloadedAsync(model))
    await LocalReranker.DownloadModelAsync(model, progress: progress);   // outside any user-facing call

await using var reranker = await LocalReranker.LoadAsync(
    model, new RerankerOptions { DisableAutoDownload = true });          // never fetches
```

### GGUF vs ONNX for Reranking

| Feature | ONNX | GGUF |
|---------|------|------|
| GPU Support | CUDA, CoreML | CUDA, Metal, Vulkan |
| Quantization | FP32/FP16/INT8 | Q4/Q5/Q8/F16 |
| Context Length | Model-dependent | Often longer (8K+) |
| Best For | Standard cross-encoders | Large context, quantized |

## Configuration Options

```csharp
var options = new RerankerOptions
{
    // Model to use
    ModelId = "default",

    // GPU/CPU execution provider
    Provider = ExecutionProvider.Auto,

    // Maximum tokens of a query and one document together. null = the model's own length (for a model outside the
    // table above: what its config.json and tokenizer_config.json say, else 512)
    MaxSequenceLength = 512,

    // Documents scored at once, counted in inputs of up to 512 tokens; longer ones run fewer at a time
    BatchSize = 32,

    // Inference threads. null = a thread per physical core; a number = that many threads.
    // Neither spin-waits between runs
    ThreadCount = null,

    // Read the local cache only: a model that is not cached throws ModelNotFoundException
    // instead of being downloaded, and no network request is made
    DisableAutoDownload = false,

    // Custom cache directory
    CacheDirectory = null
};

var reranker = await LocalReranker.LoadAsync("default", options);
```

## Scoring Without Sorting

Get raw relevance scores without sorting:

```csharp
float[] scores = await reranker.ScoreAsync(
    query: "machine learning",
    documents: documents
);

// scores[i] corresponds to documents[i]
for (int i = 0; i < scores.Length; i++)
{
    Console.WriteLine($"Document {i}: {scores[i]:F4}");
}
```

## Batch Reranking

Rerank multiple query-document sets efficiently:

```csharp
var queries = new[] { "query1", "query2" };
var documentSets = new[]
{
    new[] { "doc1a", "doc1b", "doc1c" },
    new[] { "doc2a", "doc2b" }
};

var batchResults = await reranker.RerankBatchAsync(
    queries: queries,
    documentSets: documentSets,
    topK: 2
);

// batchResults[0] = results for query1
// batchResults[1] = results for query2
```

## RAG Integration Example

```csharp
using LMSupply.Embedder;
using LMSupply.Reranker;

public class RagPipeline
{
    private readonly IEmbeddingModel _embedder;
    private readonly IRerankerModel _reranker;
    private readonly float[][] _documentEmbeddings;
    private readonly string[] _documents;

    public async Task<string[]> RetrieveAsync(string query, int topK = 5)
    {
        // Stage 1: Fast retrieval with embeddings
        var queryEmbedding = await _embedder.EmbedAsync(query);

        var candidates = _documents
            .Select((doc, i) => new
            {
                Document = doc,
                Index = i,
                Score = LocalEmbedder.CosineSimilarity(queryEmbedding, _documentEmbeddings[i])
            })
            .OrderByDescending(x => x.Score)
            .Take(20)  // Get top 20 candidates
            .ToArray();

        // Stage 2: Rerank with cross-encoder
        var reranked = await _reranker.RerankAsync(
            query: query,
            documents: candidates.Select(c => c.Document),
            topK: topK
        );

        return reranked.Select(r => r.Document).ToArray();
    }
}
```

## Score Interpretation

Scores are normalized between 0.0 and 1.0:

| Score Range | Interpretation |
|-------------|----------------|
| 0.9 - 1.0 | Highly relevant |
| 0.7 - 0.9 | Relevant |
| 0.5 - 0.7 | Somewhat relevant |
| 0.3 - 0.5 | Marginally relevant |
| 0.0 - 0.3 | Not relevant |

## Thread Safety

The `IRerankerModel` instance is thread-safe:

```csharp
await using var reranker = await LocalReranker.LoadAsync("default");

// Safe to use concurrently
await Task.WhenAll(
    Task.Run(() => reranker.RerankAsync("query1", docs1)),
    Task.Run(() => reranker.RerankAsync("query2", docs2))
);
```

## Warmup

Avoid cold-start latency:

```csharp
await using var reranker = await LocalReranker.LoadAsync("default");
await reranker.WarmupAsync();  // Pre-loads the model
```

## Model Information

```csharp
var info = reranker.GetModelInfo();
if (info != null)
{
    Console.WriteLine($"Model: {info.DisplayName}");
    Console.WriteLine($"Max Tokens: {info.MaxSequenceLength}");
    Console.WriteLine($"Size: {info.SizeMB:F0}MB");
    Console.WriteLine($"Multilingual: {info.IsMultilingual}");
}
```

## Performance Tips

1. **Limit candidate count** - Reranking is slower than embedding retrieval; use it on top ~20-100 candidates
2. **Adjust batch size** - On an accelerator, larger batches are faster but use more memory. On the CPU only inputs of similar length are scored together
3. **Use GPU acceleration** - Install ONNX Runtime GPU package for significant speedup
4. **Choose the right model**:
   - `entry` for latency-critical applications
   - `default` for balanced performance
   - `balanced` when accuracy is paramount
   - `multilingual` for non-English or mixed-language content
5. **Warmup before production** - Call `WarmupAsync()` to pre-load the model

## Supported Tokenizer Types

The reranker automatically detects and uses the appropriate tokenizer for each model:

| Type | Detection | Example Models |
|------|-----------|----------------|
| WordPiece | `vocab.txt` | MS MARCO MiniLM, TinyBERT |
| Unigram | `tokenizer.json` (type: Unigram) | bge-reranker-base, XLM-RoBERTa |
| BPE | `tokenizer.json` (type: BPE) | Some multilingual models |

This auto-detection ensures compatibility with a wide range of cross-encoder models from HuggingFace.

## Handling Long Documents

For documents longer than the model's max sequence length:

```csharp
// A document is cut at its end to what MaxSequenceLength leaves beside the query; the query is cut only when it takes more
// than half. What is past the cut is not read, so for long documents consider chunking:

string[] ChunkDocument(string document, int chunkSize = 500)
{
    var words = document.Split(' ');
    return words
        .Select((word, index) => new { word, index })
        .GroupBy(x => x.index / chunkSize)
        .Select(g => string.Join(' ', g.Select(x => x.word)))
        .ToArray();
}

// Rerank chunks and take the best score
var chunks = ChunkDocument(longDocument);
var scores = await reranker.ScoreAsync(query, chunks);
float bestScore = scores.Max();
```
