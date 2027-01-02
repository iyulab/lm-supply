# LMSupply

**Local Model Supply for .NET — on-demand AI inference**

[![CI](https://github.com/iyulab/lm-supply/actions/workflows/ci.yml/badge.svg)](https://github.com/iyulab/lm-supply/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<p align="center">
  <img src="images/1.png" width="49%" alt="LMSupply Console"/>
  <img src="images/2.png" width="49%" alt="LMSupply Console"/>
</p>
<p align="center">
  <img src="images/3.png" width="49%" alt="LMSupply Console"/>
  <img src="images/4.png" width="49%" alt="LMSupply Console"/>
</p>

> Start small. Download what you need. Run locally.

```csharp
// This is all you need. No setup. No configuration. No API keys.
await using var model = await LocalEmbedder.LoadAsync("auto");  // Hardware-optimized selection
float[] embedding = await model.EmbedAsync("Hello, world!");
```

Background article: [AI on your own computer, fitted to the machine](https://research.iyulab.com/en/technology/lm-supply/) ([한국어](https://research.iyulab.com/technology/lm-supply/)).

LMSupply is designed around three core principles:

### 🪶 Minimal Footprint
Your application ships with **zero bundled models**. The base package is tiny. Models, tokenizers, and runtime components are downloaded **only when first requested** and cached for reuse.

### ⚡ Lazy Everything
```
First run:  LoadAsync("default") → Downloads model → Caches → Runs inference
Next runs:  LoadAsync("default") → Uses cached model → Runs inference instantly
```
No pre-download scripts. No model management. Just use it.

### 🎯 Zero Boilerplate
Traditional approach (pseudocode):
```text
// ❌ Without LMSupply: 50+ lines of setup
var tokenizer = LoadTokenizer(modelPath);
var session = new InferenceSession(modelPath, sessionOptions);
var inputIds = tokenizer.Encode(text);
var attentionMask = CreateAttentionMask(inputIds);
var inputs = new List<NamedOnnxValue> { ... };
var outputs = session.Run(inputs);
var embeddings = PostProcess(outputs);
// ... error handling, pooling, normalization, cleanup ...
```

```csharp
// ✅ With LMSupply: 2 lines
await using var model = await LocalEmbedder.LoadAsync("default");
float[] embedding = await model.EmbedAsync("Hello, world!");
```

---

## Packages

| Package | Description | Status |
|---------|-------------|--------|
| [LMSupply.Embedder](docs/embedder.md) | Text → Vector embeddings (ONNX + GGUF; `Describe` — name, backend and licence of what an id loads) | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Embedder.svg)](https://www.nuget.org/packages/LMSupply.Embedder) |
| [LMSupply.Reranker](docs/reranker.md) | Semantic reranking for search (`GetDownloadSizeBytesAsync`; `Describe` — name, backend and licence of what an id loads, GGUF aliases included) | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Reranker.svg)](https://www.nuget.org/packages/LMSupply.Reranker) |
| [LMSupply.Decider](docs/decider.md) | Typed decisions from a local model — choice, yes/no and score questions about a state, with a probability for every answer | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Decider.svg)](https://www.nuget.org/packages/LMSupply.Decider) |
| [LMSupply.Generator](docs/generator.md) | Text generation & chat (ONNX + GGUF) | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Generator.svg)](https://www.nuget.org/packages/LMSupply.Generator) |
| [LMSupply.Captioner](docs/captioner.md) | Image → Text captioning (`default`/`basic` Florence-2 with brief/detailed/paragraph captions · `entry` ViT-GPT2; `GetDownloadSizeBytesAsync`) | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Captioner.svg)](https://www.nuget.org/packages/LMSupply.Captioner) |
| [LMSupply.Ocr](docs/ocr.md) | Document OCR (`GetDownloadSizeBytesAsync` per language) | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Ocr.svg)](https://www.nuget.org/packages/LMSupply.Ocr) |
| [LMSupply.Detector](docs/detector.md) | Object detection | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Detector.svg)](https://www.nuget.org/packages/LMSupply.Detector) |
| [LMSupply.Segmenter](docs/segmenter.md) | Image segmentation | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Segmenter.svg)](https://www.nuget.org/packages/LMSupply.Segmenter) |
| [LMSupply.Translator](docs/translator.md) | Neural machine translation | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Translator.svg)](https://www.nuget.org/packages/LMSupply.Translator) |
| [LMSupply.Transcriber](docs/transcriber.md) | Speech → Text (Whisper) | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Transcriber.svg)](https://www.nuget.org/packages/LMSupply.Transcriber) |
| [LMSupply.Synthesizer](docs/synthesizer.md) | Text → Speech (Piper) | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Synthesizer.svg)](https://www.nuget.org/packages/LMSupply.Synthesizer) |
| [LMSupply.Llama](docs/llama.md) | Shared llama-server management for GGUF | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Llama.svg)](https://www.nuget.org/packages/LMSupply.Llama) |
| LMSupply.Generator.Onnx | Optional ONNX Runtime GenAI backend for `LMSupply.Generator` (ONNX models such as Phi, CUDA). Not needed for GGUF. Enable with `OnnxGeneratorBackend.Register()` once at startup | [![NuGet](https://img.shields.io/nuget/v/LMSupply.Generator.Onnx.svg)](https://www.nuget.org/packages/LMSupply.Generator.Onnx) |
| LMSupply.ImageGenerator | Text → Image (Latent Consistency Models, 2–4 steps; CUDA / CoreML). Entry point: `LocalImageGenerator.LoadAsync("default")` | [![NuGet](https://img.shields.io/nuget/v/LMSupply.ImageGenerator.svg)](https://www.nuget.org/packages/LMSupply.ImageGenerator) |

Shared infrastructure, pulled in by the packages above — you do not reference these directly: **LMSupply.Core** (HuggingFace
download, cache, GPU execution providers), **LMSupply.Text.Core** (tokenization and vocabularies) and **LMSupply.Vision.Core**
(image loading and preprocessing for the captioner and OCR).

---

## Quick Start

### Text Embeddings

```csharp
using LMSupply.Embedder;
using LMSupply.Embedder.Utils; // EmbedderModelRegistry

// Use "auto" for hardware-optimized model selection
await using var model = await LocalEmbedder.LoadAsync("auto");

// Single text
float[] embedding = await model.EmbedAsync("Hello, world!");

// Batch processing
float[][] embeddings = await model.EmbedAsync(new[]
{
    "First document",
    "Second document",
    "Third document"
});

// Similarity
float similarity = LocalEmbedder.CosineSimilarity(embeddings[0], embeddings[1]);

// Store this next to the vectors: it changes when, and only when, a release changes
// the vectors this model id produces (then re-embed) — see docs/embedder.md
string revision = model.VectorSpaceRevision!;
// ...or before loading, from the cached files alone (null when that is not enough to know)
string? early = await LocalEmbedder.GetVectorSpaceRevisionAsync("default");
// A search index that embeds through EmbedPassageAsync/EmbedQueryAsync only keys on the retrieval revision,
// which a change to EmbedAsync's default prefix does not move
string retrieval = model.RetrievalVectorSpaceRevision!;

// GGUF models (via llama-server) - Auto-detected by repo name pattern
await using var ggufModel = await LocalEmbedder.LoadAsync("nomic-ai/nomic-embed-text-v1.5-GGUF");
float[] ggufEmbedding = await ggufModel.EmbedAsync("Hello from GGUF!");
// "<org>/<model>-GGUF" takes the base model's prompt prefixes from the catalog (0.72.1+)
float[] ggufQuery = await ggufModel.EmbedQueryAsync("what is GGUF?");   // "search_query: what is GGUF?"

// Models trained with prefixes (E5, Nomic): EmbedAsync applies the model's convention for text with no
// retrieval role ("query: " for E5, "clustering: " for Nomic); retrieval embeds each side with its own;
// EmbedRawAsync embeds the text exactly as given, for text that already carries its instruction
await using var e5 = await LocalEmbedder.LoadAsync("multilingual-e5-small");
float[] similar = await e5.EmbedAsync("a sentence to compare");        // "query: a sentence to compare"
float[] stored = await e5.EmbedPassageAsync("a document to index");    // "passage: a document to index"

// Before the first download: the model's files a first load would fetch (0 for a local path). A consent screen states
// the whole first run — model plus the native runtime — from EmbedderArtifacts(...).GetRemainingDownloadAsync(...).TotalBytes
long bytes = await LocalEmbedder.GetDownloadSizeBytesAsync("default");
// What that load would still fetch now: 0 once cached, the missing part of a partly cached model
long remaining = await LocalEmbedder.GetRemainingDownloadBytesAsync("default");
bool cached = await LocalEmbedder.IsModelDownloadedAsync("default");
string? license = EmbedderModelRegistry.Default.Resolve("default").License;   // "MIT"
```

Loads take an optional `IProgress<DownloadProgress>`. Each report carries bytes and file counts, `BytesPerSecond`,
`EstimatedRemaining` and the display strings `SpeedDisplay` and `EtaDisplay`. A host that downloads something itself
can report it in the same shape with `DownloadProgressTracker`: call `Start()`, then `CreateProgress(fileName,
bytesDownloaded, totalBytes)` on each chunk. It returns a `DownloadProgress` with a smoothed speed and an ETA.

Every built-in Embedder, Reranker, Captioner and OCR model carries the licence of its weights on its registry entry
(`EmbedderModelInfo` / `RerankerModelInfo` / `CaptionerModelInfo` `.License`; `OcrModelInfo.License` for a detection + recognition pair). For an ONNX conversion it is the licence
of the model it converts, which the conversion's own card often leaves out.

A loaded model is also a Microsoft.Extensions.AI `IEmbeddingGenerator<string, Embedding<float>>`, so a library that takes
the standard contract needs no adapter. The generator does not own the model. By default it applies the model's convention
for text with no retrieval role (as `EmbedAsync` does); for retrieval with a model trained with query/passage prefixes
(E5), use one generator per side:

```csharp
using LMSupply.Embedder;
using Microsoft.Extensions.AI;

await using var e5 = await LocalEmbedder.LoadAsync("multilingual-e5-small");
IEmbeddingGenerator<string, Embedding<float>> documents = e5.AsEmbeddingGenerator(EmbeddingTextKind.Passage);
IEmbeddingGenerator<string, Embedding<float>> queries = e5.AsEmbeddingGenerator(EmbeddingTextKind.Query);

var stored = await documents.GenerateAsync(["First document", "Second document"]);
var probe = await queries.GenerateAsync(["which document is first?"], new EmbeddingGenerationOptions { Dimensions = 256 });
```

### Semantic Reranking

```csharp
using LMSupply.Reranker;

await using var reranker = await LocalReranker.LoadAsync("default");

var results = await reranker.RerankAsync(
    query: "What is machine learning?",
    documents: new[]
    {
        "Machine learning is a subset of artificial intelligence...",
        "The weather today is sunny and warm...",
        "Deep learning uses neural networks..."
    },
    topK: 2
);

foreach (var result in results)
{
    Console.WriteLine($"[{result.Score:F4}] {result.Document}");
}
```

### Typed Decisions

```csharp
using LMSupply.Decider;

await using var decider = await LocalDecider.LoadAsync("ggml-org/gemma-4-E4B-it-GGUF");

var result = await decider.DecideAsync(
    "Customer message: I was charged twice for my order last week.",
    new Dictionary<string, DecisionQuestion>
    {
        ["route"] = DecisionQuestion.Choice("Which team should handle this?", ["billing", "shipping", "technical"], allowNone: true),
        ["angry"] = DecisionQuestion.YesNo("Is the customer angry?"),
    });

Console.WriteLine($"{result["route"].Choice} ({result["route"].Confidence:P0}), angry: {result["angry"].Probability:P0}");
```

Decisions that need arithmetic or several steps of reasoning are out of scope — use generation. See the [Decider Guide](docs/decider.md).

### Text Generation

```csharp
using LMSupply.Generator;
using LMSupply.Generator.Models;   // ChatMessage, GenerationOptions
using LMSupply.Llama.Server;       // LlamaServerPool

// GGUF models — native tool calling support via llama-server
await using var model = await LocalGenerator.LoadAsync("gguf:auto");  // Hardware-optimized (Qwen3 pool)

await foreach (var token in model.GenerateAsync("Hello, my name is"))
{
    Console.Write(token);
}

// Chat with tool calling support (--jinja enabled)
var messages = new[]
{
    ChatMessage.System("You are a helpful assistant."),
    ChatMessage.User("Explain quantum computing simply.")
};

await foreach (var token in model.GenerateChatAsync(messages))
{
    Console.Write(token);
}

// Why it ended, what it cost and how fast the server ran it (llama-server; reasoning tokens included)
var result = await model.GenerateChatCompleteResultAsync(messages);
Console.WriteLine($"{result.FinishReason} · {result.Usage.CompletionTokens} tokens · {result.Timings?.CompletionTokensPerSecond:F1} tok/s");

// Builder form
var generator = await TextGeneratorBuilder.Create()
    .WithDefaultModel()  // Hardware-aware: a GGUF model sized to the host (CUDA / Metal / Vulkan / CPU)
    .BuildAsync();

string response = await generator.GenerateCompleteAsync("What is machine learning?");

// Fallback chain — try candidates in order, load first that succeeds
await using var robust = await LocalGenerator.LoadWithFallbackChainAsync(
    ["gguf:phi-4-mini", "gguf:basic"],
    onFailure: (id, ex) => Console.WriteLine($"Skipped {id}: {ex.Message}"));

// Quality floor — prefer a specific model in 'auto' selection, fall back if unavailable
var options = new GeneratorOptions { PreferredAutoModelId = "gguf:phi-4-mini" };
await using var preferred = await LocalGenerator.LoadAsync("auto", options);

// Interactive use — when nothing fits VRAM, take the smallest model instead of the largest the RAM holds
await using var responsive = await LocalGenerator.LoadAsync(
    "auto", new GeneratorOptions { AutoSelectionGoal = AutoSelectionGoal.Responsive });

// Consent gate — ask only for what the load with the same id and options would still fetch on this host
// ("auto" resolved like the load); GetDownloadSizeBytesAsync is the model's first-run download without the runtime
// (llama-server, or the ONNX Runtime package) — GeneratorArtifacts(options).GetRemainingDownloadAsync(...).TotalBytes has both
var remaining = await LocalGenerator.GetRemainingDownloadBytesAsync("auto", options);
if (remaining > 0 && !AskUserToDownload(remaining))
    return;

// Switching GGUF models on one GPU — stop the servers no model uses (dispose the old model first)
await LlamaServerPool.Instance.ReleaseIdleAsync();
```

«Does this model run here?» for any GGUF model, not only the `auto` pool: `GgufModelRegistry.Evaluate(model)` (a catalog
entry from `GetAllModels()` / `Resolve(...)`, or a `GgufModelInfo` you describe) applies the rule `auto` uses and returns a
`ModelSelectionCandidate` — `Fits` = runs on the GPU, `FitsInSystemRam` only = runs from system memory (slower), neither =
too large here. `ModelSelectionResult` / `ModelSelectionCandidate` are a contract an app can show people; the overload
`Evaluate(model, availableVramBytes, systemRamBytes, contextLength)` judges against budgets you give.

A GGUF model that finds too little free GPU memory still loads under the default `Provider` (`Auto`): a generator with fewer GPU layers, then on the CPU; a reranker, embedder, translator or decider on the CPU. `IsGpuActive` and `ActiveProviders` say where it runs. With a GPU named in `Provider` it does not move to the CPU, and the load throws `InferenceBackendStartException`.

A GGUF model whose llama-server exits (killed, crashed, out of memory) gets a new server on its next call. The call that saw it die throws `InferenceBackendExitedException`, which carries the server's `ExitCode` and `RecentLog` (its last output lines). `LlamaServerProcess.RecentLog` is readable directly too.

Each llama-server LMSupply launches requires its own random key, so other processes and users on the same machine cannot call it; LMSupply's own requests carry it. A host that starts `LlamaServerProcess` itself and calls `Info.BaseUrl` sends `Authorization: Bearer <LlamaServerProcess.ApiKey>` (or sets `LlamaServerConfig.RequireApiKey = false`).

A loaded generator is also a Microsoft.Extensions.AI `IChatClient` (`generator.AsChatClient()`), so a pipeline built with
`ChatClientBuilder` or an agent framework uses a local model with no adapter of its own — tools, reasoning, images,
JSON output and usage included, whole or streamed. The client does not own the generator:

```csharp
using LMSupply.Generator;
using Microsoft.Extensions.AI;

await using var generator = await LocalGenerator.LoadAsync("gguf:gemma4-e4b");
IChatClient chat = generator.AsChatClient();

var answer = await chat.GetResponseAsync("Name three primary colours.", new ChatOptions { MaxOutputTokens = 100 });
```

### Translation

```csharp
using LMSupply.Translator;

await using var translator = await LocalTranslator.LoadAsync("ko-en");

// Translate Korean to English
var result = await translator.TranslateAsync("안녕하세요, 세계!");
Console.WriteLine(result.TranslatedText); // "Hello, world!"

// Batch translation
var results = await translator.TranslateBatchAsync(new[]
{
    "첫 번째 문장입니다.",
    "두 번째 문장입니다."
});
foreach (var r in results)
    Console.WriteLine(r.TranslatedText);
```

### Speech Recognition (Transcriber)

```csharp
using LMSupply.Transcriber;

await using var transcriber = await LocalTranscriber.LoadAsync("default");

// Transcribe audio file — WAV, MP3, or Opus in WebM/Ogg (what a browser's MediaRecorder writes), from a path,
// a Stream or a byte[]; MP4/AAC throws NotSupportedException
var result = await transcriber.TranscribeAsync("audio.wav");
Console.WriteLine(result.Text);
Console.WriteLine($"Language: {result.Language}");

// Leave out sentences written where nobody speaks, such as a closing line over the end music (voice activity detection, 2.2 MB)
// What was taken out is in clean.LeftOutSegments
var clean = await transcriber.TranscribeAsync("news.wav", new TranscribeOptions { SpeechOnly = true });

// Who said what: speaker labels per segment (local diarization)
var meeting = await transcriber.TranscribeAsync("meeting.wav", new TranscribeOptions { Diarize = true, MaxSpeakers = 5 });
foreach (var segment in meeting.Segments)
    Console.WriteLine($"{segment.Speaker}: {segment.Text}");
// MaxSpeakers bounds the estimate (attendees); NumSpeakers forces an exact count and splits a voice to reach it.
// The diarization models download on first use; to fetch them at an install step instead, load with
// new TranscriberOptions { PreloadDiarization = true }. LocalTranscriber.IsDiarizationDownloadedAsync() checks the cache.

// Who spoke when, without transcribing: speaker turns of a recording
await using var diarizer = await LocalSpeakerDiarizer.LoadAsync();
var turns = (await diarizer.DiarizeAsync("meeting.wav")).Turns;   // (Start, End, Speaker "S1", "S2", …)

// Where speech is, without transcribing: speech spans of a recording (Silero VAD, 2.2 MB, on the CPU)
await using var detector = await LocalVoiceActivityDetector.LoadAsync();
var speech = (await detector.DetectAsync("meeting.wav")).Segments;   // (Start, End) in seconds
// For a consent screen: LocalTranscriber.GetDownloadSizeBytesAsync(options) is the model's files that load downloads (the
// quantization it picks, plus the pair when PreloadDiarization is set) — TranscriberModelInfo.SizeBytes is the
// full-precision export's size — and new TranscriberArtifacts(options).GetRemainingDownloadAsync("default").TotalBytes adds
// the native runtime a first load also fetches; LocalTranscriber.IsModelDownloadedAsync(options) whether the model's files
// are already on disk.

// Streaming transcription
await foreach (var segment in transcriber.TranscribeStreamingAsync("audio.wav"))
{
    Console.WriteLine($"[{segment.Start:F2}s] {segment.Text}");
}
```

### Text-to-Speech (Synthesizer)

English and Korean text are spoken out of the box: the package turns them into the phonemes each voice was trained on,
with a built-in English phonemizer (a pronunciation dictionary and letter-to-sound rules) and a built-in Korean one (the
standard pronunciation's rules over the spelling), offline, with no extra download. The Chinese voice speaks phonemes,
or text through an `IPhonemizer` you supply; given text alone it throws `NotSupportedException` rather than producing
noise. `supertonic` reads text in 31 languages itself (`SynthesizeOptions.Language`) and is the clearest voice for Korean, at
several times the computing time.

```csharp
using LMSupply.Synthesizer;

await using var synthesizer = await LocalSynthesizer.LoadAsync("default");

var result = await synthesizer.SynthesizeAsync("The weather is beautiful today.");
await File.WriteAllBytesAsync("output.wav", result.ToWavBytes());

Console.WriteLine($"Duration: {result.DurationSeconds:F2}s");
Console.WriteLine($"Real-time factor: {result.RealTimeFactor:F1}x");
```

Phonemes of the voice's scheme can be passed directly, and a phonemizer you set replaces the built-in one for any voice;
the model asks it for the phonemes its voice declares (`PhonemeScheme`):

```csharp
using LMSupply.Synthesizer;

// Phonemes (eSpeak NG's IPA for this voice), one string per sentence
await using var synthesizer = await LocalSynthesizer.LoadAsync("default");
var result = await synthesizer.SynthesizePhonemesAsync(["ðə wˈɛðəɹ ɪz bjˈuːtifəl tədˈeɪ."]);

// Your own text-to-phoneme step, for a language the package does not cover
var options = new SynthesizerOptions { Phonemizer = new MyPhonemizer() };
await using var korean = await LocalSynthesizer.LoadAsync("korean", options);

sealed class MyPhonemizer : IPhonemizer
{
    public ValueTask<IReadOnlyList<string>> PhonemizeAsync(
        string text, PhonemeScheme scheme, CancellationToken cancellationToken = default)
    {
        // scheme.Type is "espeak" and scheme.Voice "ko" for the Korean voice. Return one string per sentence;
        // every code point is a phoneme, spaces and clause punctuation included.
        IReadOnlyList<string> sentences = [/* your text-to-phoneme step's output */];
        return new(sentences);
    }
}
```

---

## Available Models

*The catalogs are reviewed on a declared schedule, and every change to what an alias resolves to is a CHANGELOG line — see [docs/CATALOG.md](docs/CATALOG.md).*

### Embedder (ONNX)

| Alias | Model | Dims | Params | Context | Best For |
|-------|-------|------|--------|---------|----------|
| `default` | bge-m3 | 1024 | 568M | 8192 | SOTA multilingual, 100+ languages (v0.34+) |
| `basic` | bge-m3 | 1024 | 568M | 8192 | The same model as `default` |
| `entry` | multilingual-e5-small | 384 | 118M | 512 | Lightweight multilingual, low latency |
| `multilingual-e5-large` | multilingual-e5-large | 1024 | 560M | 512 | 100+ languages; retrieval on par with bge-m3 in Korean, ahead of it on English scientific text; holds no rung |

### Embedder (GGUF via llama-server)

GGUF models are auto-detected by `-GGUF` or `_gguf` in repo name, or `.gguf` file extension.

| Model Repository | Dims | Context | Best For |
|------------------|------|---------|----------|
| `nomic-ai/nomic-embed-text-v1.5-GGUF` | 768 | 8K | Long context, matryoshka |
| `BAAI/bge-small-en-v1.5-GGUF` | 384 | 512 | Compact and fast |
| `BAAI/bge-base-en-v1.5-GGUF` | 768 | 512 | Quality balance |
| `embeddinggemma-2` (alias; `ggml-org/embeddinggemma-2-GGUF`) | 768 | 8K | Multilingual retrieval at about a seventh of the download of `default` (~560MB); applies the model's own query and passage prompts |
| Any HuggingFace GGUF embedding repo | varies | varies | Custom models |

### Reranker (ONNX)

| Alias | Model | Params | Context | Best For |
|-------|-------|--------|---------|----------|
| `default` | ms-marco-MiniLM-L-6-v2 | 22M | 512 | Balanced speed/quality |
| `entry` | ms-marco-TinyBERT-L-2-v2 | 4.4M | 512 | Ultra-low latency |
| `basic` | ms-marco-MiniLM-L-6-v2 | 22M | 512 | The same model as `default` |
| `balanced` | bge-reranker-base | 278M | 512 | Higher accuracy |
| `advanced` | bge-reranker-large | 560M | 512 | Best accuracy |
| `multilingual` | bge-reranker-v2-m3 | 568M | 8192 | Long docs, 100+ languages |

`balanced` and `advanced` were trained on English and Chinese; for other languages use `multilingual` or `multilingual-fast`.

### Reranker (GGUF via llama-server)

The alias `multilingual-fast` loads bge-reranker-v2-m3 as a Q4_K_M GGUF (~440MB instead of ~2.3GB, and a fraction of the CPU latency).

GGUF reranker models are auto-detected by `-GGUF` or `_gguf` in repo name.

| Model Repository | Context | Best For |
|------------------|---------|----------|
| `gpustack/bge-reranker-v2-m3-GGUF` | 8K | Multilingual, long docs (Q4_K_M: 438 MB) |

Scores are on the same 0..1 scale as the ONNX route, and `LocalReranker.IsModelDownloadedAsync` /
`DownloadModelAsync` accept the same GGUF ids `LoadAsync` does. See the [Reranker Guide](docs/reranker.md).

### Generator

**Platform-based defaults** (`default` and `auto` delegate to this matrix):

| Platform | Selected backend | Selected model |
|----------|------------------|----------------|
| Windows + NVIDIA | GGUF (llama.cpp CUDA) | Qwen3 via `gguf:auto` (VRAM-aware) |
| Windows + AMD/Intel GPU (Arc, Radeon) | GGUF (llama.cpp Vulkan) | Qwen3 via `gguf:auto` (VRAM-aware) |
| Windows / Linux CPU-only / **integrated GPU** (Iris Xe, APU) | GGUF (llama.cpp CPU) | Qwen3 via `gguf:auto` (RAM-aware) |
| Linux + discrete GPU | GGUF (llama.cpp; CUDA on NVIDIA, CPU/ROCm on AMD) | Qwen3 via `gguf:auto` |
| macOS (Apple Silicon) | GGUF (llama.cpp Metal) | Qwen3 via `gguf:auto` |

> `LoadAsync("default")` and `LoadAsync("auto")` both route through this matrix. For explicit selection, use `gguf:*` aliases, ONNX aliases, or a direct HuggingFace repo ID.

**ONNX aliases** (explicit only — `auto`/`default` never select ONNX; CUDA or CPU). These need a reference to
`LMSupply.Generator.Onnx` and a one-time `OnnxGeneratorBackend.Register()` call (namespace `LMSupply.Generator.Onnx`)
before the first ONNX load:

| Alias | Model | Params | Context | License | Notes |
|-------|-------|--------|---------|---------|-------|
| `phi-4-mini` | Phi-4-mini-instruct | 3.8B | 16K | MIT | Smallest FC-capable ONNX model |
| `entry` | Phi-4-mini-instruct | 3.8B | 16K | MIT | Same as `phi-4-mini` |
| `advanced` | phi-4 | 14B | 16K | MIT | Best reasoning (also `phi-4`) |
| `phi-3.5-mini` | Phi-3.5-mini-instruct | 3.8B | 128K | MIT | Long context (legacy) |

**GGUF aliases** (via llama-server):

The registry centers on the Gemma 4 and Qwen3 series. `gguf:auto` (and `"default"`/`"auto"`, which follow the same rule) picks from the **qwen3 auto-pool** (entry/basic/balanced/advanced) the largest model that fits VRAM; when VRAM is insufficient, it picks the largest model that fits the system RAM budget (system RAM − 4 GB, at most half). With `GeneratorOptions.AutoSelectionGoal = Responsive`, it picks the smallest model on that path instead. Selection is based on the requested `MaxContextLength`. Setting `Provider = ExecutionProvider.Cpu` considers system RAM only and skips GPU detection. Use the Gemma 4 aliases by naming them explicitly or for hard-coded workloads.

**Gemma 4 aliases** (Apache 2.0, multimodal, native function calling; requires llama.cpp **b8672+**):

| Alias | Model | Params | Quant | Size | VRAM Target |
|-------|-------|--------|-------|------|-------------|
| `gguf:gemma4-e2b` | Gemma 4 E2B Instruct | 2.3B | Q4_K_M | ~3.1 GB | <4GB iGPU/mobile |
| `gguf:gemma4-e4b` | Gemma 4 E4B Instruct | 4.5B | Q4_0 | ~4.6 GB | 4-8GB |
| `gguf:gemma4-e4b-q8_0` | Gemma 4 E4B Instruct | 4.5B | Q8_0 | ~8.0 GB | 8-16GB (e.g. RTX 3060 12GB) |
| `gguf:gemma4-26b-a4b` | Gemma 4 26B A4B (MoE) | 26B (4B active) | Q4_0 | ~13.6 GB | 16-20GB |
| `gguf:gemma4-31b` | Gemma 4 31B Instruct | 31B | Q4_0 | ~16.8 GB | 20-48GB |

**Qwen3/3.5/3.6 aliases** (Apache 2.0, ChatML, thinking mode; `gguf:auto` pool):

| Alias | Model | Params | Quant | Size | VRAM Target | Notes |
|-------|-------|--------|-------|------|-------------|-------|
| `gguf:auto` | Hardware-optimized (qwen3 pool) | varies | varies | varies | Auto-select | |
| `gguf:entry` | Qwen 3.5 2B Instruct | 2B | Q4_K_M | ~1.3 GB | <3GB | |
| `gguf:basic` | Qwen 3.5 4B Instruct | 4B | Q4_K_M | ~3.0 GB | 4-6GB | thinking ON by default |
| `gguf:balanced` | Qwen 3.5 9B Instruct | 9B | Q4_K_M | ~5.7 GB | 6-10GB | |
| `gguf:advanced` | Qwen 3.6 35B A3B Instruct (IQ4_XS, MoE) | 35B (3B active) | IQ4_XS | ~17.7 GB | 20-24GB | thinking ON by default |
| `gguf:qwen3.6-35b-a3b-q4_k_m` | Qwen 3.6 35B A3B Instruct (Q4_K_M, MoE) | 35B (3B active) | Q4_K_M | ~22.1 GB | 24GB+ | thinking ON; auto-pool excluded |

**Other aliases:**

| Alias | Model | Params | Quant | Size | VRAM Target |
|-------|-------|--------|-------|------|-------------|
| `gguf:phi-4-mini` | Phi-4 Mini Instruct | 3.8B | Q4_K_M | ~2.5 GB | <4GB |
| `gguf:qwen2.5-7b` | Qwen 2.5 7B Instruct | 7.6B | Q4_K_M | ~4.7 GB | 6-8GB |
| `gguf:frontier` | Qwen 3.5 122B A10B (MoE, split) | 122B (10B active) | Q4_K_M | ~76.5 GB (3 shards) | 48GB+ server |

### Translator

| Alias | Direction | Model | Best For |
|-------|-----------|-------|----------|
| `default` | Korean → English | Index-Translate 2B (1.3 GB) | Same as `ko-en` |
| `ko-en` | Korean → English | Index-Translate 2B (1.3 GB) | Korean translation |
| `opus-mt-ko-en` | Korean → English | OPUS-MT (~450 MB) | A smaller download; loses numbers in text that holds many |
| `en-ko` | English → Korean | Index-Translate 2B (1.3 GB) | Translation into Korean |
| `index-translate-2b` | Many → many | Index-Translate 2B (1.3 GB) | Other pairs; set `TargetLanguage` |
| `ja-en` | Japanese → English | OPUS-MT | Japanese translation |
| `zh-en` | Chinese → English | OPUS-MT | Chinese translation |

### Transcriber (Whisper, Parakeet)

| Alias | Model | Params | Size | WER (published) | Best For |
|-------|-------|--------|------|-----|----------|
| `entry` | Whisper Tiny | 39M | ~150MB | 7.6% | Ultra-fast transcription |
| `default` (`basic`) | Whisper Base | 74M | ~290MB | 5.0% | Balanced speed/quality |
| `balanced` | Whisper Small | 244M | ~970MB | 3.4% | Higher accuracy |
| `medium` | Whisper Medium.en | 769M | ~3GB | 3.1% | English, word-level timestamps |
| `frontier` | Whisper Large V3 | 1.5B | ~6GB | — | Best accuracy |
| `turbo` (`advanced`) | Whisper Large V3 Turbo | 809M | ~3.2GB | — | Near-V3 quality, much faster |
| `distil` | Distil-Whisper Large V3 | 756M | ~3GB | — | Fast distilled model, English |
| `turbo-ko` | Whisper Large V3 Turbo (Korean fine-tune) | 809M | ~3.2GB | — | Korean speech |
| `english` | Whisper Base.en | 74M | ~290MB | 4.2% | English-optimized |
| `parakeet-tdt` | NVIDIA Parakeet TDT 0.6B v3 (int8, not Whisper) | 600M | ~670MB | — | Fast CPU transcription, 25 European languages; no translation |

WER is the word error rate on LibriSpeech test-clean (read English speech) that the
[Whisper paper](https://arxiv.org/abs/2212.04356) reports for the original weights with greedy decoding, which is how this
package decodes. It says nothing about other languages, and the quantized export a load downloads is not the one the paper
measured. A dash means the model's authors published no such figure.

### Synthesizer (Piper TTS)

| Alias | Voice | Language | Sample Rate | Voice license |
|-------|-------|----------|-------------|---------------|
| `default` | LJSpeech | en-US | 22050 Hz | Public domain |
| `lessac` | Lessac | en-US | 22050 Hz | Blizzard 2013 research (non-commercial) |
| `ryan` | Ryan | en-US | 16000 Hz | CC BY-NC-SA 4.0 |
| `amy` | Amy | en-US | 22050 Hz | Unspecified |
| `british` | Semaine | en-GB | 22050 Hz | CC BY-NC-SA 4.0 |
| `korean` | KSS | ko-KR | 22050 Hz | CC BY-NC-SA 4.0 |
| `chinese` | Huayan | zh-CN | 22050 Hz | Unknown |
| `supertonic` | Supertonic 3, ten speakers | 31 languages | 44100 Hz | OpenRAIL-M (commercial use allowed; some uses, medical advice among them, are not) |

Piper's code is MIT; each voice carries the license of its recordings (`SynthesizerModelInfo.License`), and most are
non-commercial. `default` is the one voice an application may ship without a license review.

---

## Adaptive Model Selection ("auto" mode)

Use `"auto"` to let LMSupply select the optimal model based on your hardware:

```csharp
// Hardware-optimized model selection
await using var embedder = await LocalEmbedder.LoadAsync("auto");
await using var generator = await LocalGenerator.LoadAsync("auto");      // GGUF on every host (same rule as "gguf:auto")
await using var reranker = await LocalReranker.LoadAsync("auto");
```

LMSupply detects your hardware and selects models accordingly:

### Embedder, Reranker and Generator

- **Embedder** — not tier-based: `LocalEmbedder.LoadAsync("auto")` selects the largest model whose estimated size fits the VRAM budget. Candidates (largest first, all multilingual like the default, so the budget never changes the languages the vectors serve): BGE-M3 (568M), multilingual-e5-large (560M), multilingual-e5-base (278M), multilingual-e5-small (118M). Falls back to multilingual-e5-small when nothing fits.
- **Generator** — `auto`/`default` never pick an ONNX model; they use the GGUF `gguf:auto` rule (see [GGUF Models](#gguf-models-via-ggufauto) below).
- **Reranker** — by hardware tier:

| Performance Tier | Hardware | Reranker (auto) |
|------------------|----------|-----------------|
| **Low** | CPU only or GPU <4GB | ms-marco-MiniLM-L-6-v2 (22M) |
| **Medium** | GPU 4-8GB, or CPU with 16GB+ RAM | bge-reranker-base (278M) — or `multilingual-fast` (GGUF bge-reranker-v2-m3) when a llama-server binary is already cached (`auto` never downloads one) |
| **High** | GPU 8-16GB | bge-reranker-v2-m3 (568M) |
| **Ultra** | GPU 16GB+ | bge-reranker-v2-m3 (568M) |

### GGUF Models (via `gguf:auto`)

`gguf:auto` selects from the **Qwen3 auto-pool** (`entry`, `basic`, `balanced`, `advanced`) based on VRAM. Models with `thinking-enabled-by-default` generate reasoning before the answer. Two independent controls:

- **`Thinking = ThinkingMode.Off`** — tells the model not to think at all (forwards `enable_thinking=false` to the chat template), so it answers directly and spends no tokens on reasoning. Best for latency/cost. `ThinkingMode.Auto` (default) keeps the model's own default; `ThinkingMode.On` forces it on.
- **`FilterReasoningTokens = true`** — lets the model think but strips the `<think>...</think>` block from the returned text (reasoning is still generated). Use when you want the reasoning to happen but not surface.

```csharp
// Direct answer, no reasoning tokens (chat path):
var opts = new GenerationOptions { Thinking = ThinkingMode.Off };
```

Low-end/quantized models (the `FallbackToSmallest` tier below) are prone to *degenerate run-on*. `GenerationOptions` exposes standard anti-repetition samplers (`DryMultiplier`, `RepeatLastN`, `NoRepeatNgramSize`) and `AdaptiveSamplingPolicy` restores a safe repetition-penalty floor for presets that ship it disabled (`Qwen3`/`Gemma4` use `RepetitionPenalty=1.0`). `MaxTokens` is a hard output cap enforced on both backends. See [docs/generator.md](docs/generator.md#anti-repetition-and-run-on-defense).

| Performance Tier | Free VRAM | Selected Model | Notes |
|------------------|-----------|----------------|-------|
| **Low** | CPU or <3GB | `gguf:entry` (Qwen 3.5 2B) | FallbackToSmallest |
| **Medium** | 4-6GB | `gguf:basic` (Qwen 3.5 4B) | thinking ON |
| **High** | 6-10GB | `gguf:balanced` (Qwen 3.5 9B) | |
| **Ultra** | 20-24GB | `gguf:advanced` (Qwen 3.6 35B MoE) | thinking ON |

#### Which models to offer on this machine

`GgufModelRegistry.Recommend()` answers it for the machine it runs on, so an application does not keep its own tier table:

```csharp
using LMSupply.Generator.Gguf;

var recommendation = GgufModelRegistry.Recommend();           // or Recommend(ExecutionProvider.Cpu, contextLength: 8192)
foreach (var model in recommendation.Models)                  // smallest first
{
    Console.WriteLine($"{model.Tier,-10} {model.DisplayName}  {(model.Judgement.Fits ? "runs on the GPU" : model.Judgement.FitsInSystemRam ? "runs from system memory" : "too large")}"
        + (model.IsAutomaticPick ? "  <- gguf:auto" : "") + (model.IsBestThatRunsWell ? "  <- best that runs well here" : ""));
}
```

The list is the catalog's ladder — `Fast`, `Default`, `Balanced`, `Quality` and `ExtraLarge`, tiers named in the library's words (show your own) — judged with the same rule automatic selection and the loader use. A model that does not fit stays in the list marked as too large. `IsSmallestUsable`, `IsAutomaticPick` and `IsBestThatRunsWell` mark the rungs worth highlighting: a small machine gets the same rung for the first and the last, a large one reaches `ExtraLarge`, and `gguf:auto` is always one of the rungs, so the list and the automatic pick never disagree. `CatalogRevision` changes when the catalog does (see [docs/CATALOG.md](docs/CATALOG.md)). `DisplayName` is a name for people without the quantization; the quantization is `Model.QuantizationType`.

#### A model that is not in the catalog

When a person types a Hugging Face repository id, `LocalGenerator.DescribeAsync(id)` shows the same facts as a listed row — and refuses a bad id before the download prompt:

```csharp
var probe = await LocalGenerator.DescribeAsync("unsloth/Qwen3.5-9B-GGUF");
switch (probe.Status)
{
    case ModelProbeStatus.Found:
        // probe.Description: name, backend (GGUF/ONNX), licence if the catalog knows it
        // probe.DownloadBytes: what a load downloads; probe.Judgement: runs on the GPU / from memory / too large (GGUF)
        break;
    case ModelProbeStatus.NotFound:         // no such repository (the Hub answers a private one the same way: set HF_TOKEN)
    case ModelProbeStatus.NoLoadableFiles:  // the repository exists, with no GGUF or ONNX model in it
    case ModelProbeStatus.Unreachable:      // could not check — not the same as "does not exist"
        break;
}
```

It reads one repository listing (the one the download that follows reuses) and downloads nothing. The verdict uses the same rule as the catalog rows, on the file the load would pick and its size; an ONNX model has no verdict, because its load does not use that rule.

> **Platform-based routing:** `LoadAsync("default")` and `LoadAsync("auto")` both select the model for the current host on the GGUF/llama.cpp backend — CUDA on NVIDIA, Metal on Apple Silicon, Vulkan on AMD/Intel GPUs, CPU otherwise (v0.67.0: the ONNX/DirectML branch for Windows discrete AMD/Intel GPUs is gone with the DirectML provider; those GPUs use Vulkan). Use `gguf:*` aliases or ONNX aliases for explicit control.

**Key benefits:**
- **Zero configuration** - Just use `"auto"`, no hardware research needed
- **Optimal performance** - Larger models on capable hardware
- **Graceful degradation** - Smaller models on limited hardware
- **Backward compatible** - The `"default"` alias keeps working; the size adjectives `"fast"`, `"quality"` and `"large"` are retired in favour of the rungs `entry`, `basic`, `balanced`, `advanced`, `frontier` (see the CHANGELOG)

---

## GPU Acceleration

GPU acceleration is **automatic for GGUF models** — LMSupply detects your hardware and downloads the
matching `llama-server` build *and* its CUDA runtime on first use, so a machine with only the NVIDIA driver
installed gets the GPU for generation, GGUF embedders and GGUF rerankers.

**ONNX sessions (the default embedder, reranker, OCR, Whisper transcriber, captioner, …) are different:**
LMSupply provisions the ONNX Runtime binaries, but the CUDA execution provider of ONNX Runtime (1.27 and later) is built for
**CUDA 13**: it also needs a driver that supports CUDA 13 and the **CUDA 13 runtime (cuBLAS) and cuDNN 9 for CUDA 13
installed on the machine** (`CUDA_PATH`), which LMSupply does not download. Without them
`ExecutionProvider.Auto` runs those sessions on **CPU** and says so once per process in `Trace`
(`CUDA skipped (missing: …)` / `Active=CPUExecutionProvider`). A driver-only NVIDIA laptop is the common
case — check `Trace` before assuming the GPU is in use.

```
Detection priority (ONNX sessions): CUDA (if the driver supports CUDA 13 and the CUDA 13 runtime is installed) → CoreML → CPU
Detection priority (GGUF/llama-server): CUDA → Metal → Vulkan → CPU, runtime bundled
```

> **DirectML removed (0.67.0).** ONNX Runtime 1.25+ ships no DirectML execution provider and the
> `Microsoft.ML.OnnxRuntime.DirectML` package line ends at 1.24.4, so no build of LMSupply on a
> current runtime can provision it. `ExecutionProvider.DirectML` was removed in 0.111.0; a
> setting that still holds it is refused with `NotSupportedException` on every path (ONNX session, GenAI,
> llama-server), and `Auto`
> no longer tries it — on a Windows machine without CUDA, ONNX sessions run on CPU and the library
> says so once per process in `Trace`. GGUF/llama-server paths still use the GPU through Vulkan
> (`LlamaBackendSelector`). A machine that had cached the 1.24.4 native from an older release was
> running a newer managed runtime against a 1.24.4 provider binary, which is not a supported
> combination; it moves to CPU for ONNX sessions on upgrade.

```csharp
// Auto-detect (default) - uses GPU if available, falls back to CPU
var auto = new EmbedderOptions { Provider = ExecutionProvider.Auto };

// Force specific provider
var cuda = new EmbedderOptions { Provider = ExecutionProvider.Cuda };     // NVIDIA
var coreMl = new EmbedderOptions { Provider = ExecutionProvider.CoreML }; // macOS
var intel = new EmbedderOptions { Provider = ExecutionProvider.OpenVino }; // Intel GPU (ONNX sessions)
var cpu = new EmbedderOptions { Provider = ExecutionProvider.Cpu };       // CPU only
```

`ExecutionProvider.OpenVino` runs ONNX sessions on an Intel GPU (Windows x64, Linux x64) through Intel's OpenVINO
execution provider, an ONNX Runtime plugin LMSupply downloads into the runtime cache on first use (about 120 MB).
`Auto` never picks it, and text generation refuses it. See [GPU Providers](docs/GPU_PROVIDERS.md#32-amd--intel-gpus).

`ExecutionProvider.Cpu` also keeps the GPU out of the process: the hardware probe (NVML, which loads the CUDA driver
library with it) runs only for a GPU or `Auto` choice, so a CPU load leaves the NVIDIA driver libraries unloaded.
`HardwareProfile.For(provider)` is the profile a load with that provider works with — for `Cpu`, system memory and a
CPU tier without a GPU probe. `ModelPreferences.ForProvider(provider)` ranks ONNX quantizations from that profile.

### Verify GPU Detection

```csharp
using LMSupply.Runtime;

// Quick summary (returns formatted string)
Console.WriteLine(EnvironmentDetector.GetEnvironmentSummary());

// Or access individual properties
var gpu = EnvironmentDetector.DetectGpu();
var provider = EnvironmentDetector.GetRecommendedProvider();

Console.WriteLine($"Provider: {provider}");
Console.WriteLine($"CUDA Available: {gpu.Vendor == GpuVendor.Nvidia && gpu.CudaDriverVersionMajor >= 11}");
Console.WriteLine($"Direct3D 12 GPU: {gpu.DirectMLSupported}"); // hardware only — drives Vulkan for llama-server, not an ONNX provider
```

### Troubleshooting GPU Issues

**Do NOT install ONNX Runtime packages manually.** LMSupply handles runtime binary management automatically via lazy downloading.

If you have conflicting packages installed, remove them:

```bash
dotnet remove package Microsoft.ML.OnnxRuntime
dotnet remove package Microsoft.ML.OnnxRuntime.Gpu
dotnet remove package Microsoft.ML.OnnxRuntime.DirectML
```

For NVIDIA CUDA support, ensure you have:
- NVIDIA GPU drivers installed (enough for GGUF models — the llama-server CUDA runtime is downloaded for you)
- For ONNX sessions: a driver that supports CUDA 13, and the CUDA 13 runtime and cuDNN 9 for CUDA 13 installed on the machine (see [GPU Acceleration](#gpu-acceleration)); LMSupply provisions the ONNX Runtime GPU build (cached under the provider key `cuda12`, which names the package slot, not the CUDA version — ONNX Runtime 1.27 and later is built for CUDA 13)

If inference behaves as though a different provider/version is active than the one you last
requested, check `RuntimeManager.Instance.ActuallyLoadedRuntimePath` — a native runtime binary
only ever loads once per process for a given library name, so a provider/version switch
requested *after* something else already loaded that library can silently not take effect. This
differs from `RuntimeManager.Instance.ActiveProvider`/`CurrentVersion`, which report what was
last *requested*, not necessarily what is actually resident.

To fail loudly on that conflict instead of silently keeping the resident binary, set
`RuntimeManagerOptions.FailOnRuntimeConflict = true`: `EnsureRuntimeAsync`/
`CheckAndApplyUpdateAsync` then throw `NativeLibraryConflictException` for the specific call that
would have conflicted, naming the requested and resident paths. This is opt-in and off by default
— it never unloads or replaces the already-loaded binary (native libraries are never unloaded
mid-process), it only decides whether the conflicting request fails instead of no-op'ing.

```csharp
using LMSupply.Runtime;

var manager = new RuntimeManager(new RuntimeManagerOptions { FailOnRuntimeConflict = true });
// Throws NativeLibraryConflictException if a prior EnsureRuntimeAsync call (in this process)
// already loaded a different binary under the same native library name.
await manager.EnsureRuntimeAsync("onnxruntime", provider: "cuda12");
```

In Auto mode (`provider: null`, the zero-config default), a conflict stops the provider
fallback chain immediately instead of being treated as "this provider failed, try the next
one" — every provider in the chain shares the same native library name, so it would conflict
identically on each attempt, and silently falling through could otherwise mask the very
conflict `FailOnRuntimeConflict` exists to surface.

---

## Logging & Diagnostics

LMSupply emits operational logs (model auto-selection, GPU layer offload decisions, VRAM warnings, runtime download progress) via `System.Diagnostics.Trace.TraceInformation` / `TraceWarning`. These do **not** automatically surface in `Microsoft.Extensions.Logging` (ILogger) pipelines — `Trace.*` writes to `Trace.Listeners`, which is a separate channel.

To surface LMSupply diagnostics in an ILogger sink (Serilog, Console logging, Application Insights, etc.), attach `LMSupplyTraceListener` at host startup:

```csharp
using System.Diagnostics;          // TraceEventType
using LMSupply.Diagnostics;
using Microsoft.Extensions.Logging;

var logger = loggerFactory.CreateLogger("LMSupply");
LMSupplyTraceListener.Attach((message, severity) =>
    logger.Log(severity switch
    {
        TraceEventType.Warning => LogLevel.Warning,
        TraceEventType.Error   => LogLevel.Error,
        _                      => LogLevel.Information
    }, message));
```

After attaching, the following diagnostic events become visible in your standard logging pipeline:

- Auto model selection (`[EmbedderModelRegistry] Auto-selecting model for VRAM: ...`)
- Llama-server GPU layer decisions (`[LlamaServerGeneratorModel] Auto partial offload: 18/32 layers on GPU` or `CPU-only fallback: 0/32 layers ...`)
- Runtime binary download progress
- VRAM budget warnings (when `LMSUPPLY_VRAM_BUDGET_MB` overrides take effect)

### VRAM Budget Override

LMSupply caps GPU model loading using `min(total × (1 - margin), free × 0.95)`. To override the computed budget with an absolute value (megabytes), set the environment variable **`LMSUPPLY_VRAM_BUDGET_MB`** before process start:

```bash
# Force 8 GB budget regardless of GPU free/total
LMSUPPLY_VRAM_BUDGET_MB=8000
```

When set to a positive integer, the override is applied **before any safety margin** and feeds into all VRAM-aware decisions: model auto-selection, GGUF quantization variant selection, llama-server GPU layer count, and context length capping. If the override results in 0 GPU layers (full CPU fallback), `LlamaOffloadTraceHelper` emits a `Trace.TraceWarning` with the VRAM figures and the override hint — attach `LMSupplyTraceListener` per the section above to surface it.

### Model auto-selection (VRAM- and RAM-aware)

`gguf:auto` picks the largest registered model that fits the available budget. Selection considers the GPU VRAM budget first; when no model fits VRAM it falls back to the **system RAM budget** (`min(total RAM − 4 GB, total RAM × 0.5)`) so a low-VRAM, high-RAM machine runs the largest model that fits RAM on CPU instead of dropping to the smallest. Only if neither budget fits does it fall back to the smallest model. `GeneratorOptions.AutoSelectionGoal = AutoSelectionGoal.Responsive` takes the smallest model on the RAM path instead (for interactive use on a host whose GPU cannot hold the model); a candidate that fits VRAM is chosen the same way under either goal. `AutoSelectionGoal.QuickStart` takes the model with the smallest download among those that fit (VRAM first, then RAM) for a first run that should start soon. The chosen path is reported by `ModelSelectionResult.Reason` (`Fits` → VRAM, `FitsInSystemRam` → CPU/RAM, `FallbackToSmallest`). Example: an integrated-GPU laptop with 32 GB RAM selects an ~8B+ model on CPU rather than a 2B fallback.

**Quantization-aware downscale (low-spec).** After the model family is chosen, the download step picks the quantization file that fits the *backend-consistent* memory budget (VRAM on a GPU backend, RAM on a CPU/integrated-GPU backend), with the model's KV cache for the requested `MaxContextLength` (each registered alias records its cache layout, `GgufModelInfo.KvCacheBytesPerToken`). A capable host keeps the registry's default quant (e.g. `Q4_K_M`); a tight-memory host **downscales to a smaller quant** (`Q4 → Q3 → Q2`) so it loads instead of OOMing on the default. If no quant fits, the smallest is used with a `Trace.TraceWarning` (OOM risk surfaced, not silent). An explicit GPU pin or `preferredQuantization` is honored as-is. A cached quant is reused only when it fits the budget.

**Which file was loaded.** `GetModelInfo()` describes the file the load opened, not the alias's default: `ModelId` names the loaded quantization (`gguf:gemma4-e4b-q8_0` loaded as Q4_0 reports `Gemma 4 E4B Instruct (Q4_0)`), `RequestedModelId` is the id you passed, `RequestedFile` / `LoadedFile` are the alias's default and the file opened, and `IsQuantizationSubstituted` says a smaller quant stood in — so a UI can show what runs and why.

**Simulating a low-spec / RAM-limited host.** Set `LMSUPPLY_SYSTEM_RAM_MB` to force the RAM budget below physical RAM (mirrors `LMSUPPLY_VRAM_BUDGET_MB` for VRAM). Use it to match a container/cgroup memory limit, or to exercise the downscale path on a high-RAM dev box:

```bash
LMSUPPLY_SYSTEM_RAM_MB=6000   # treat the host as having 6 GB RAM for model/quant selection
```

### Integrated-GPU / low-VRAM auto backend demotion

Under `ExecutionProvider.Auto` the llama-server backend is chosen by `LlamaBackendSelector` (shared by the generator, embedder, and reranker, so all three agree). Vendor decides the GPU backend (NVIDIA→CUDA, Apple→Metal, AMD→ROCm/Vulkan, modern Intel iGPU→Vulkan), but a **dedicated-VRAM backend is demoted to CPU when the VRAM budget is below `LlamaBackendSelector.MinVramForGpuOffloadBytes` (2 GB)** — at that point zero model layers would offload, so spinning up a GPU `llama-server` binary only pays initialization cost for no acceleration. This is the common case on integrated GPUs (e.g. Intel Iris Xe, where DXGI reports ~128 MB of dedicated VRAM for a shared-memory adapter): Auto now picks CPU directly instead of downloading/initializing Vulkan for a 0-layer offload. Metal is exempt (Apple Silicon uses unified memory). Set `LMSUPPLY_VRAM_BUDGET_MB` to override the budget and keep the GPU backend; an explicit GPU pin (`Cuda`/`CoreML`) is never demoted.

### Unusable-context CPU fallback (GGUF generator)

On a low-VRAM box the llama-server context can be clamped down to the 512-token floor — too small to be usable, which downstream consumers reject (chat bricks). How the generator handles this depends on `GeneratorOptions.Provider`:

- **`ExecutionProvider.Auto` (default)** — Auto promises a *working* provider, so when the GPU backend can only offer the floored context it **transparently falls back to CPU** (RAM-bound, no VRAM clamp), re-acquiring the CPU `llama-server` binary and keeping the full requested context. The switch emits a `Trace.TraceWarning` and is visible on the model (`IsGpuActive == false`). This matches the embedder's existing CUDA→CPU fallback chain.
- **Explicit GPU pin (`Cuda` / `CoreML`)** — no silent provider swap: the load **fails fast** with an `InvalidOperationException` naming the floored context and VRAM cause, so the unusable configuration surfaces honestly instead of bricking later. Pin `ExecutionProvider.Cpu` or free VRAM to proceed.

**How the context is sized** — with `MaxContextLength` unset, the model asks for its trained length (GGUF
`context_length`) up to 32,768; on the CPU backend that is bounded by half of system RAM after the weights (never below
4,096); a shorter context than requested is traced as a warning. A requested length is kept when the weights (the GGUF file size + 10%), a 512 MB
buffer and the KV cache for that context fit in the VRAM budget (a mixture of experts also keeps 1 GB back for its expert-activation scratch; with a partial
offload only the offloaded layers' weights and cache count); otherwise the context is reduced to what fits and
`AdjustedContextLength` reports it. This is the rule `gguf:auto` selects with and the layer fit uses, so a model it recommends is one the load runs on the GPU. The model's `MaxContextLength` is the context it was loaded with — what a request must
fit; the trained length is `GetModelInfo().GgufMetadata.ContextLength`. A request the server refuses as too long throws
`ContextLengthExceededException` with `TokenCount` and `MaxContextLength` from the server's refusal when it states them. The KV cache is sized from the file's attention metadata the way llama.cpp sizes it:
only layers that keep a cache count (hybrid models' recurrent layers and layers that share an earlier layer's cache do
not), each with its KV head count (grouped-query attention keeps far fewer KV heads than attention heads) and K/V head
dimensions, at the `--cache-type-k/-v` the server runs with; sliding-window layers add a fixed window instead of a
per-token cost. A file without that metadata falls back to a file-size estimate.

**Counting a request's prompt** — `CountTokensAsync(messages, options)` counts the prompt a chat request renders to,
with `options.Tools`, the tool choice and the thinking setting, as generation with the same options sends it. Tool
definitions often outweigh the messages (13 tools ≈ 1,600–2,100 tokens), so a request's fit against `MaxContextLength`
or an output budget is checked with this overload; `CountTokensAsync(messages)` counts the messages only. On GGUF the
server's own chat template renders the prompt (`/apply-template`) and the count equals the `prompt_tokens` the server
reports; on ONNX it is the prompt with the tool definitions generation injects. Generation trims old turns to fit the
context by the same count.

**VRAM-budget telemetry** — `GetModelInfo()` exposes the figures behind the decision so a consumer can classify *why* the context was floored (accurately-small VRAM vs an under-reported budget) without scraping log magic numbers:

| `GeneratorModelInfo` field | Meaning |
|---|---|
| `AdjustedContextLength` | The context sent to llama-server when memory (VRAM, or RAM for an unset length on CPU) reduced it below the requested length; null when the request was kept. |
| `ContextFlooredByVram` | `true` when the VRAM-derived estimate fell below the 512 floor (VRAM insufficient for a usable context) — a discrete signal, distinct from a legitimately small 512-token request. Set even when Auto then fell back to CPU. |
| `VramBudgetBytes` | `VramBudget.GetAvailableBytes` result (after the `LMSUPPLY_VRAM_BUDGET_MB` override + safety margin). Null on the CPU path, and when the load shared a running server (below). |
| `VramFreeBytes` / `VramTotalBytes` | GPU-reported free / total VRAM. Free memory is read when the load sizes its server (NVIDIA; other GPUs report the process-start reading), so a model in use is not counted as free. Null as for `VramBudgetBytes`. |

**A running server of the same model is shared.** Loading a model whose `llama-server` is still running (in use, or idle in
the pool after its last model was disposed) with a context it already holds shares that server — no new server, no
sizing. An idle server of the model with a smaller context is stopped before the new one is sized. Sizing a reload
against memory its own pooled server holds would give it a smaller context, or the CPU.

---

## Thread Safety & Batch Processing

All LMSupply models are **thread-safe** for concurrent inference. ONNX Runtime's `InferenceSession.Run()` is thread-safe by design.

```csharp
// Safe: Concurrent inference on the same model instance
await using var embedder = await LocalEmbedder.LoadAsync("default");

await Parallel.ForEachAsync(documents, async (doc, ct) =>
{
    var embedding = await embedder.EmbedAsync(doc, ct);
    // Process embedding...
});

// Or embed the whole batch in one call (EmbedAsync(IReadOnlyList<string>))
float[][] embeddings = await embedder.EmbedAsync(documents);
```

**Performance tips:**
- GPU inference: 2-4 concurrent operations typically optimal
- CPU inference: Match `MaxDegreeOfParallelism` to core count
- Prefer the batch overload `EmbedAsync(IReadOnlyList<string>)` over one call per text for better throughput

---

## Loading Models

LMSupply supports three ways to specify models:

### 1. Aliases (Recommended for beginners)

Use predefined aliases for quick access to popular models:

```csharp
await using var embedder = await LocalEmbedder.LoadAsync("default");       // bge-m3 (multilingual SOTA)
await using var fitted = await LocalGenerator.LoadAsync("gguf:auto");        // Hardware-optimized
await using var qwen = await LocalGenerator.LoadAsync("gguf:balanced"); // Qwen 3.5 9B
```

### 2. HuggingFace Repository ID (Full control)

Use any HuggingFace repository directly with `owner/repo-name` format:

```csharp
using LMSupply.Captioner;
using LMSupply.Detector;

// ONNX models - auto-discovers onnx/ subfolder
await using var embedder = await LocalEmbedder.LoadAsync("BAAI/bge-large-en-v1.5");
await using var reranker = await LocalReranker.LoadAsync("onnx-community/bge-reranker-v2-m3-ONNX");

// GGUF models - auto-detected by repo name pattern (-GGUF, _gguf)
await using var llama = await LocalGenerator.LoadAsync("bartowski/Llama-3.2-3B-Instruct-GGUF");
await using var coder = await LocalGenerator.LoadAsync("bartowski/Qwen2.5-Coder-7B-Instruct-GGUF");

// Vision models
await using var captioner = await LocalCaptioner.LoadAsync("Xenova/vit-gpt2-image-captioning"); // = "entry"; ViT-GPT2 and Florence-2 ("default") layouts are supported
await using var detector = await LocalDetector.LoadAsync("onnx-community/yolov8s");
```

The system automatically:
- Discovers ONNX files via HuggingFace API
- Detects subfolder structure (`onnx/`, `cpu/`, `cuda/`)
- Selects appropriate quantization variants (Q4_K_M for GGUF)
- Downloads required tokenizer and config files

### 3. Local Path

Use locally stored models:

```csharp
// ONNX model directory
await using var embedder = await LocalEmbedder.LoadAsync("/path/to/model-directory");

// GGUF file directly
await using var generator = await LocalGenerator.LoadAsync("/path/to/model.gguf");
```

For private HuggingFace repositories, set the `HF_TOKEN` environment variable.

Downloads and Hub requests go to `https://huggingface.co`, or to the URL in the `HF_ENDPOINT` environment variable
when it is set — the variable `huggingface_hub` reads — for a mirror or an internal hub on a network that cannot reach
huggingface.co. A model that is not cached and whose host cannot be reached at all (no connection, name resolution,
proxy, TLS, timeout) fails with `ModelHostUnreachableException` (a `ModelDownloadException`) carrying the `Host` —
for ONNX and GGUF models alike, and for the llama-server build (`api.github.com` or its download host) and the ONNX
Runtime packages (`api.nuget.org`) a first load may need;
a host that answered — a missing file, a refused request — still fails as before.

---

## Custom Model Aliases

Every built-in alias table below can be extended with your own aliases — either from a
config file (zero code) or programmatically.

**Config file** — `~/.lmsupply/aliases.json` (relocate with the `LMSUPPLY_ALIASES_FILE`
environment variable). Top-level keys are per-module domains; loading is fail-soft
(a typo or a conflict with a system alias is skipped with a Trace warning, never a crash):

```jsonc
{
  "generator": { "my-writer": "gguf:advanced" },
  "embedder":  { "my-embed": "BAAI/bge-m3" }
}
```

Domains: `generator`, `embedder`, `reranker`, `captioner`, `transcriber`, `translator`,
`synthesizer`, `segmenter`, `detector`, `imagegenerator`, `ocr-detection`, `ocr-recognition`.

```csharp
// Zero consumer code needed after the file exists:
await using var generator = await LocalGenerator.LoadAsync("my-writer");
```

**Programmatic** — each module exposes its registry; runtime registrations override
file entries (last write wins). Alias names may not shadow system aliases
(`default`, `auto`, ...) and may not contain `:` (reserved for variant qualifiers):

```csharp
LocalGenerator.Registry.RegisterAlias("my-writer", "gguf:advanced");
LocalEmbedder.Registry.RegisterAlias("my-embed", "BAAI/bge-m3");
```

## Model Caching

Models are cached following HuggingFace Hub conventions:

- **Default**: `~/.cache/huggingface/hub`
- **Environment variables**: `HF_HUB_CACHE`, `HF_HOME`, or `XDG_CACHE_HOME`
- **Manual override**: `new EmbedderOptions { CacheDirectory = "/path/to/cache" }`
- **One copy per machine**: leave `CacheDirectory` unset to share models — every app on the machine (and every other
  Hugging Face tool) then reads and writes the same cache, so a model is downloaded once. A per-app `CacheDirectory`
  gives that app its own copy of every model it uses; set `HF_HUB_CACHE` once instead when the shared location itself
  must move.
- **Shared with other Hugging Face tools**: the cache uses the hub *layout*, not just its location, so a model
  downloaded by LMSupply is found by `huggingface_hub` and the other way round:

  ```
  models--{org}--{name}/
    blobs/{id}                  file content; id = the SHA-256 of an LFS file, else its Git blob id (RepoFile.BlobId)
    refs/main                   the commit "main" resolved to (no trailing newline)
    snapshots/{commit}/{path}   relative link to ../../blobs/{id}
    .lmsupply/manifests/        LMSupply's own download records ({commit}.json, {commit}__{subfolder}.json)
    .lmsupply/listings/         LMSupply's cached repository file listing ({revision}.json, refreshed after a day)
  ```

  The hub root holds only this layout: LMSupply's records about a repository live in that repository's `.lmsupply/`,
  which Hugging Face tools do not read and delete together with the repository. (Versions before 0.112.0 kept listings
  in `.discovery-cache/` at the hub root, which `hf cache scan` reports as an invalid cache directory; it is removed
  when found.) A repository that was only listed — a download-size check that was not followed by a download — has a
  `.lmsupply/` and no `snapshots/`.

  A download resolves the revision to a commit (`/api/models/{repo}/revision/{revision}`; skipped when the revision
  already is a commit id) and fetches each file at that commit into `blobs/`, then links it into `snapshots/{commit}/`.
  Where links cannot be created (Windows without developer mode) the blob is moved into the snapshot instead — one
  copy on disk — and a blob that was already in the cache (another tool's) is reused without a request, and copied
  rather than moved. When the commit cannot be obtained (offline, an error, `DisableAutoDownload`), the download writes
  plain files to `snapshots/{revision}/` exactly as earlier versions did. GGUF models (Generator, Embedder, Reranker)
  are written the same way; the private trees earlier versions used for Embedder and Reranker GGUF files
  (`gguf-embeddings/`, `gguf-rerankers/`) and existing `snapshots/main/` directories are still read, and nothing is
  moved out of them. `IsModelDownloadedAsync`, the loaders and `CacheManager.ModelFileExists` look in every one of these
  places; `CacheManager.GetSnapshotDirectories` returns the snapshot directories looked in, in order.
- **Other tools' files are never modified.** A snapshot is LMSupply's own when LMSupply recorded a download into it
  (a manifest) or when it is named after a revision (`snapshots/main/`, which only LMSupply writes); any other snapshot
  is read only. `CacheManager.DeleteModel(cacheDir, repoId)` deletes only what LMSupply owns: its snapshots (in a
  commit snapshot shared with another tool, only the files its manifests list), the blobs that no remaining snapshot
  links to, the refs naming a removed snapshot, and `.lmsupply/`. The repository directory is removed only when it ends
  up empty. `CacheManager.GetTotalCacheSize` counts a linked blob once.
  `CacheManager.HasOwnFiles(cacheDir, repoId)` — and `CachedModelInfo.HasOwnFiles` on each row of
  `GetCachedModelsWithInfo` — says whether `DeleteModel` would delete anything, so a cache listing can offer Delete
  only on what LMSupply downloaded. `CachedModelInfo.DetectedType` reads a GGUF repository as `Generator` unless its
  name says embedder, reranker, transcriber or synthesizer.

**Reclaiming space.** A release that changes where a model's files are read from can leave the old copy
next to the new one (0.63.0 did — see the changelog). `CacheManager.FindReclaimable(cacheDir)` lists the
root copies whose byte-identical twin in a subfolder is what the loader reads; nothing else is ever
listed — never a link, and never a file in another tool's snapshot. `CacheManager.Reclaim(cacheDir, list)` deletes
them and returns the bytes freed:

```csharp
using LMSupply.Download;

var cacheDir = CacheManager.GetDefaultCacheDirectory();
var duplicates = CacheManager.FindReclaimable(cacheDir);          // dry run: RepoId, Path, Size, TwinPath, Reason
long freed = CacheManager.Reclaim(cacheDir, duplicates);           // re-checks each entry before deleting
```

### Offline / air-gapped use

Set `DisableAutoDownload = true` on a package's options to serve models from the cache only: a model
that is not cached throws `ModelNotFoundException`, and no network request is made — including for a
model cached long ago, whose repository file list is read from the cache rather than fetched again.
The same mode is available directly as `new HuggingFaceDownloader(cacheDir, localFilesOnly: true)` and
`new ModelPathResolver(cacheDir, localFilesOnly: true)` (the `local_files_only` mode of `huggingface_hub`).
Populate the cache once on a connected machine (e.g. `LocalReranker.DownloadModelAsync`) and copy it over.

A name that stands for no model at all — a typo, or an alias the catalog retired — throws `UnknownModelException`, which derives from
`ModelNotFoundException`; `IsModelDownloadedAsync` throws it too, where a model that is only not cached answers `false`. Offer a
download for the second and not for the first: catch `UnknownModelException` before `ModelNotFoundException`. Its `Replacement` says
which name took a retired alias's place.

`DisableAutoDownload` also covers the **llama-server** a GGUF model (Generator, Embedder, Reranker) runs on: the server comes
from the llama-server cache, an external `LlamaServerUpdateOptions.ServerBinaryPath` or a cached `PinnedVersion`; a server that
is not there throws `ModelNotFoundException` (`ModelId` `"llama-server"`), and no update check runs — not at load, not in the
background. A cached server older than a model needs is reported rather than updated. Download a GGUF model once with
downloads allowed and its server is cached with it.

It does not cover the native ONNX Runtime. ONNX models (Embedder, Reranker, Transcriber,
OCR, …) also need the native ONNX Runtime, which LMSupply provisions from nuget.org into its runtime cache on first
use. The package reference deliberately leaves the native files out, so they are not in your build output. To keep the
runtime off the network too, configure the process-wide runtime manager once, before the first model load:

```csharp
using LMSupply.Runtime;

RuntimeManager.Configure(new RuntimeManagerOptions
{
    // Ship the runtime with the app: the files of the Microsoft.ML.OnnxRuntime package's runtimes/<rid>/native folder.
    RuntimeDirectory = Path.Combine(AppContext.BaseDirectory, "ort-native"),

    // Or: use the runtime cache only, and throw on a cache miss instead of downloading.
    // DisableAutoDownload = true,

    // Optional: an exact version. It is never resolved from nuget.org and never auto-updated.
    // PinnedVersion = "1.31.0",
});
```

- **`RuntimeDirectory`**: the runtime is loaded from there, and nothing is looked up, downloaded or updated. The directory must
  hold every library the provider needs. A CPU-only bundle serves CPU, the Auto provider chain moves past GPU providers it
  cannot serve, and an explicit GPU request fails with the missing file named. Take the files from the
  `Microsoft.ML.OnnxRuntime` package (same version as the managed assembly LMSupply references) for each RID you ship.
- **Signed macOS apps**: an app signed with the hardened runtime and library validation (no `com.apple.security.cs.disable-library-validation` entitlement) refuses the ONNX Runtime LMSupply downloads into its cache at first use - Microsoft signed it, not your team - and every model load fails with «ONNX Runtime native library failed to load»; the message then carries the loader's text («code signature … not valid for use in process», «different Team IDs»). Ship the runtime with the app instead: put the files of the `Microsoft.ML.OnnxRuntime` package's `runtimes/osx-arm64/native` folder into your bundle, sign them with the app, and point `RuntimeDirectory` at that folder. Nothing is downloaded then.
- **`DisableAutoDownload`**: the runtime comes from the runtime cache (see *Non-HF Artifacts* below). A miss throws
  `ModelLoadException`, and no version lookup or background update check is made. Without a pin, an older cached version
  stands in when the expected one is absent (with a warning). With `PinnedVersion`, only that version is accepted.
- **`PinnedVersion`**: fixes the version even when the managed assembly's version cannot be read (trimming, Native AOT),
  which would otherwise fall back to the latest version on nuget.org.
- **The ONNX Runtime GenAI runtime** (the ONNX generator, `LMSupply.Generator.Onnx`) is always provisioned at exactly the
  version of the `Microsoft.ML.OnnxRuntimeGenAI` package your application resolved. No other cached copy stands in for it
  and no newer one is swapped in, because GenAI changes its native interface between 0.x versions. `PinnedVersion` names an
  ONNX Runtime version and does not apply to it. Packages with this property carry
  `RuntimePackageRegistry.PackageConfig.RequiresExactVersion`.

`Configure` throws once the runtime manager exists, which happens at the first model load. Call it at startup.

### Asking whether a model is ready, and downloading it on consent

A host that must not download before the user agrees asks each model package the same three questions through
`LMSupply.Lifecycle.IModelArtifacts` — `GeneratorArtifacts(options)`, `EmbedderArtifacts(options)`, `RerankerArtifacts(options)`,
`TranscriberArtifacts(options)`, `DiarizationArtifacts(options)` (the speaker-diarization pair, one id `"default"`),
`VoiceActivityArtifacts(options)` (the voice activity detector, one id `"default"`),
`CaptionerArtifacts(options)`, `OcrArtifacts(options)` (its id is a language code, as for
`LocalOcr.LoadForLanguageAsync`), `DetectorArtifacts(options)`, `SegmenterArtifacts(options)`, `TranslatorArtifacts(options)`, `SynthesizerArtifacts(options)`, `DeciderArtifacts(options)` and `ImageGeneratorArtifacts(options)`, built with the options
the later load will use:

```csharp
using LMSupply;
using LMSupply.Generator;
using LMSupply.Lifecycle;

IModelArtifacts generators = new GeneratorArtifacts(new GeneratorOptions { DisableAutoDownload = true });
var progress = new Progress<DownloadProgress>(p => Console.WriteLine($"{p.FileName} {p.PercentComplete:F0}%"));

if (!await generators.IsAvailableOfflineAsync("gguf:default"))      // weights and, for GGUF, llama-server cached?
{
    var remaining = await generators.GetRemainingDownloadAsync("gguf:default");    // for the consent prompt
    // remaining.ModelBytes, remaining.RuntimeBytes (null when it cannot be told), remaining.TotalBytes
    // ... after the user agrees:
    await generators.DownloadAsync("gguf:default", progress);       // weights + llama-server
}

await using var model = await LocalGenerator.LoadAsync("gguf:default", new GeneratorOptions { DisableAutoDownload = true });
```

«Available offline» is exactly what a load with `DisableAutoDownload` needs, so that load then makes no network request.
`GetRemainingDownloadAsync` states what `DownloadAsync` would fetch on this machine, model files and runtimes apart: for a
GGUF model the llama-server build and, for CUDA, its runtime companion (about 1.2 GB together on CUDA); for an ONNX model the
ONNX Runtime native package for the provider its session would use (about 160 MB for the CPU package of 1.31.0), and ONNX Runtime GenAI for an
ONNX generator — 0 once cached. Runtime bytes are null when the release listing or package feed cannot be read, or when a
load would not download the runtime (`RuntimeManagerOptions` disables it, or names a runtime directory that lacks it).
The speaker-diarization pair is a kind of its own (`"diarization"`), not part of the transcriber's — whatever
`PreloadDiarization` says — so «transcription available» and «speaker labels available» are two statuses, each with its own
consent and download. A host whose loads preload diarization treats the transcriber as ready when both kinds are.
`LocalGenerator.EstimateDownloadSizeBytes(id, options)` states a GGUF catalog model's download without any request, for a screen shown
before the person has asked for anything ([docs/generator.md](docs/generator.md)).
The figure a first-run consent screen states is `TotalBytes`: `GetDownloadSizeBytesAsync` and `GetRemainingDownloadBytesAsync` on the
`Local*` classes count the model's files only, so a screen built on them alone is short by the runtime (about 160 MB for the
ONNX Runtime CPU package).
A host that loads from a path rather than an id finds the path after the download from the cache alone — for example
`LocalGenerator.DownloadModelAsync(id, new GeneratorOptions { DisableAutoDownload = true })` returns it without a request.

A host that shows several models to a user keeps them in one `ModelLifecycle`: each model's status (`Missing`, `Downloading`
with progress, `Ready`, or `Failed` with the exception), a stream of every change for the UI, downloads that two callers share
and any caller can cancel (`CancelDownload` — partial files stay and resume), and delete by the id the host loads
(`DeleteAsync` — the files a load of that id opens; refused while that model downloads, and a download is refused while it
is being deleted). It never downloads on its own; a status read looks at the cache only.

A caller's token stops only that caller waiting; the download goes on for the others. A caller that started the download for
a surface that means «stop» when it goes away (a dialog) passes `DownloadWaitMode.CancelWhenAbandoned`: the download ends when
its last waiter leaves, unless a `DownloadWaitMode.KeepRunning` caller (the default — «download in the background») joined it.
The download counts its own waiters, so the host never reads the status to decide who may stop it (last lines of the example
below).

```csharp
using LMSupply.Captioner;
using LMSupply.Embedder;
using LMSupply.Generator;
using LMSupply.Lifecycle;
using LMSupply.Ocr;
using LMSupply.Reranker;
using LMSupply.Transcriber;

var models = new ModelLifecycle(
[
    new GeneratorArtifacts(), new EmbedderArtifacts(), new RerankerArtifacts(),
    new TranscriberArtifacts(), new DiarizationArtifacts(), new CaptionerArtifacts(), new OcrArtifacts(),
]);

var status = await models.GetStatusAsync("generator", "gguf:default");       // Missing / Downloading / Ready / Failed
_ = Task.Run(async () =>
{
    await foreach (var change in models.WatchAsync())
        Console.WriteLine($"{change.Kind} {change.ModelId}: {change.State} {change.Progress?.PercentComplete:F0}");
});

await models.DownloadAsync("generator", "gguf:default");                   // on the user's consent
await models.DeleteAsync("generator", "gguf:default");                     // the user removes it; status goes back to Missing

using var dialog = new CancellationTokenSource();                          // cancelled when the download dialog closes
await models.DownloadAsync("generator", "gguf:default", DownloadWaitMode.CancelWhenAbandoned, dialog.Token);
```

A `gguf:` registry alias deletes the file it loads on this host (every shard of a split model) — `gguf:gemma4-e4b` and
`gguf:gemma4-e4b-q8_0` are two quantizations of one repository, and deleting one keeps the other; any other id names one
model per repository and deletes LMSupply's files of it. A delete removes LMSupply's own files only — another tool's snapshot
in the shared cache, a local path and llama-server stay (a model still `Ready` after `DeleteAsync` loads from those). Without
a lifecycle, `LocalGenerator.DeleteModel(id, options)`, `LocalEmbedder.DeleteModel(id, options)`,
`LocalReranker.DeleteModel(id, options)`, `LocalTranscriber.DeleteModel(id, options)` and `LocalCaptioner.DeleteModel(id, options)`
resolve the id the way their `IsModelDownloadedAsync` does (OCR: `LocalOcr.DeleteLanguageModel(language, options)`
deletes that language's recognizer and keeps the detection model every language shares; languages of one script share a
recognizer) (a transcriber keeps the shared diarization pair) and call `CacheManager.DeleteModelFiles(cacheDir, repoId, files)` or `CacheManager.DeleteModel`. On Windows a file a running server has open cannot be deleted (`IOException`) — dispose the model
first.

### Behind a proxy

Every download LMSupply makes — models, ONNX runtime packages, llama-server builds — uses the .NET default proxy, so
the standard settings apply to all of them at once:

- **Environment**: `HTTPS_PROXY` / `HTTP_PROXY` (e.g. `http://user:password@proxy.internal:8080`) and `NO_PROXY`.
  On Windows the system proxy is used when these are unset.
- **In code**, before the first load:
  ```csharp
  using System.Net;

  HttpClient.DefaultProxy = new WebProxy("http://proxy.internal:8080")
  {
      Credentials = new NetworkCredential("user", "password")
  };
  ```

Model and ONNX runtime downloads retry transient failures (timeouts, 5xx, dropped connections) and resume an
interrupted file where it stopped.

**A download is checked against the hash its source publishes** as it arrives, and one that does not have it is
deleted and throws `DownloadIntegrityException` (a `ModelDownloadException`) with the expected and the actual hash:

| Download | Checked against |
|---|---|
| Model weights and other large files (Git LFS) from Hugging Face | the SHA-256 in the repository listing |
| llama-server builds and their CUDA runtime | the SHA-256 GitHub gives the release asset (`LlamaServerAsset.Sha256`) |
| ONNX Runtime and execution-provider packages | the SHA-512 in nuget.org's catalog |

Small files a repository keeps in Git itself (`config.json`, tokenizer files) are checked by length only, as is a file
whose source states no hash: a llama.cpp release from before June 2025, or a package whose catalog entry could not be
read. The check finds a damaged or rewritten download; it cannot find a file replaced at its source together with its
hash. To run only a build you have examined, pin it (`LlamaServerUpdateOptions.PinnedVersion`).

### Non-HF Artifacts (runtimes, llama-server builds)

Non-model artifacts — ONNX runtime packages and llama-server builds — are deliberately kept
*outside* the HuggingFace hub, under a single LMSupply root:

- **Default**: `%LOCALAPPDATA%/LMSupply/cache` (platform equivalent elsewhere)
- **Relocate everything**: set the `LMSUPPLY_CACHE_DIR` environment variable
  (read at first use — set it before the first model load). Moving or copying an existing cache to the new root
  keeps its llama-server builds and rollback history: the state file records builds by version and backend, not by
  path
- **Programmatic (llama-server)**: `new LlamaServerUpdateOptions { CacheDirectory = "..." }`
  when constructing `LlamaServerUpdateService` directly

Superseded llama-server builds are reclaimed automatically: after a successful update only the
active build plus `MaxVersionsToKeep` rollback candidates are kept, and orphaned build
directories from older LMSupply versions are swept by the background update check. If
`AutoDownloadUpdates` is disabled, the sweep runs on update activation only.

---

## Requirements

### Software
- .NET 10.0+
- Windows 10+, Linux, or macOS 11+

### Hardware (Recommended)

| Use Case | RAM | GPU VRAM | Notes |
|----------|-----|----------|-------|
| **Embeddings** | 4GB+ | Optional | CPU works fine for small models |
| **Reranking** | 8GB+ | 4GB+ | GPU recommended for large models |
| **Text Generation** | 16GB+ | 8GB+ | VRAM strongly recommended |
| **Speech (Whisper)** | 8GB+ | 4GB+ | GPU significantly faster |
| **Vision (Detection/Captioning)** | 8GB+ | 4GB+ | GPU recommended |

**Minimum for "auto" mode:**
- Any modern CPU with 8GB RAM
- For best experience: NVIDIA GPU with 8GB+ VRAM

---

## Documentation

### Getting Started
- [Model Lifecycle](docs/MODEL_LIFECYCLE.md) - Loading, using, and disposing models
- [GPU Providers](docs/GPU_PROVIDERS.md) - GPU acceleration and provider selection
- [Memory Requirements](docs/MEMORY_REQUIREMENTS.md) - Model memory requirements and OOM prevention
- [Troubleshooting](docs/TROUBLESHOOTING.md) - Common issues and solutions

### Text & Language
- [Embedder Guide](docs/embedder.md) - Text → Vector embeddings
- [Reranker Guide](docs/reranker.md) - Semantic reranking
- [Generator Guide](docs/generator.md) - Text generation & chat
- [Translator Guide](docs/translator.md) - Neural machine translation

### Vision
- [Captioner Guide](docs/captioner.md) - Image → Text captioning
- [OCR Guide](docs/ocr.md) - Document text recognition
- [Detector Guide](docs/detector.md) - Object detection
- [Segmenter Guide](docs/segmenter.md) - Image segmentation

### Audio
- [Transcriber Guide](docs/transcriber.md) - Speech → Text (Whisper)
- [Synthesizer Guide](docs/synthesizer.md) - Text → Speech (Piper)

---

## License

MIT License - see [LICENSE](LICENSE) for details.