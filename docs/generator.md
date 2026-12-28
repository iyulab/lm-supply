# LMSupply.Generator

Local text generation and chat with ONNX Runtime GenAI and GGUF (llama-server) support.

## Installation

```bash
dotnet add package LMSupply.Generator
```

## Quick Start

### Simple Text Generation

```csharp
using LMSupply.Generator;

// Using the builder pattern
var generator = await TextGeneratorBuilder.Create()
    .WithDefaultModel()        // Hardware-aware: a GGUF model sized to the host (CUDA / Metal / Vulkan / CPU)
    // Optional: the model and runtime downloads, reported as LocalGenerator.LoadAsync reports them
    .WithDownloadProgress(new Progress<DownloadProgress>(p => Console.WriteLine($"{p.Kind} {p.FileName}: {p.Phase}")))
    .BuildAsync();

// Generate text
string response = await generator.GenerateCompleteAsync("What is machine learning?");
Console.WriteLine(response);

await generator.DisposeAsync();
```

### Chat Completion

```csharp
using LMSupply.Generator;
using LMSupply.Generator.Models;

var generator = await TextGeneratorBuilder.Create()
    .WithDefaultModel()  // see "Default and auto selection" below
    .BuildAsync();

// Chat format
var messages = new[]
{
    new ChatMessage(ChatRole.System, "You are a helpful assistant."),
    new ChatMessage(ChatRole.User, "Explain quantum computing in simple terms.")
};

string response = await generator.GenerateChatCompleteAsync(messages);
Console.WriteLine(response);
```

`GenerateCompleteAsync` / `GenerateChatCompleteAsync` return the text only. When you need to know whether the
response was cut off at `GenerationOptions.MaxTokens` (a summary or rewrite you are about to store, say), use a
path that carries the finish reason: `GenerateCompleteResultAsync(prompt)` for a raw prompt and
`GenerateChatCompleteResultAsync(messages)` for chat (`GenerationResult.FinishReason`, 0.73.0+), `GenerateChatWithToolsAsync` (`ChatCompletionResult.FinishReason`, works
without tools) or the structured streams — `GenerateChatStreamAsync` for chat, `GenerateStreamAsync` for a raw prompt
(the last chunk's `FinishReason`). `"length"` means the model stopped
at the output limit or the context window; `"stop"` means it finished. Both backends report it (ONNX since 0.72.1).
Reaching the limit is data, not an error — you set the limit, you decide what a cut-off answer means:

```csharp
var result = await generator.GenerateCompleteResultAsync(prompt, new GenerationOptions { MaxTokens = 256 });
if (result.FinishReason == "length")
{
    // cut off: retry with a larger budget, or keep it marked as partial
}
```

On the llama-server backend, `GenerationResult`, `ChatCompletionResult` and the last chunk of `GenerateChatStreamAsync`
and `GenerateStreamAsync` also carry the server's own accounting (0.80.0+ for timings): `Usage` (prompt/completion tokens, reasoning included)
and `Timings` (`GenerationTimings`: `CompletionTokensPerSecond`, `PromptTokensPerSecond`, the two durations, and
`CachedPromptTokens`). Show the decode
speed from `Timings` rather than dividing tokens by wall-clock time: a reasoning model generates tokens the stream
never shows, and prompt tokens served from the cache are counted in `Usage` but not evaluated. Both are null on the
ONNX backend and when `MaxTokens` cuts the stream client-side.

```csharp
ChatStreamChunk? last = null;
await foreach (var chunk in generator.GenerateChatStreamAsync(messages))
{
    Console.Write(chunk.Text);
    last = chunk;
}
if (last?.Timings?.CompletionTokensPerSecond is { } rate)
    Console.WriteLine($" ({rate:F1} tok/s)");
```

Reading a long prompt can take minutes on a small machine before the first token. On the llama-server backend,
`GenerateChatStreamAsync` yields a chunk carrying only `PromptProgress` when the server starts reading the prompt and
after each batch it evaluates (512 tokens by default, `GeneratorOptions.LlamaOptions.BatchSize`), so a host that guards a turn
against a backend that has stopped can count any chunk as a sign of life, and can show how far the read has got.
`CachedTokens` were reused from the server's prompt cache and count as processed from the start. A request cut while
the prompt was being read leaves the batches already evaluated in that cache, so the same prompt sent again resumes
from them. `GenerateStreamAsync` does the same for a raw prompt (`TextStreamChunk.PromptProgress`). The ONNX backend
reads the prompt in one step and yields no such chunk.

```csharp
await foreach (var chunk in generator.GenerateChatStreamAsync(messages))
{
    if (chunk.PromptProgress is { } p)
        Console.Write($"\rreading {p.ProcessedTokens}/{p.TotalTokens}");
    else
        Console.Write(chunk.Text);
}
```

### Streaming Generation

```csharp
await foreach (var token in generator.GenerateAsync("Write a short story about a robot:"))
{
    Console.Write(token);
}
```

## Default and auto selection

`LocalGenerator.LoadAsync("default")` and `LocalGenerator.LoadAsync("auto")` both delegate to a hardware-aware selection:

| Platform | Backend | Model |
|----------|---------|-------|
| NVIDIA GPU (any OS) | GGUF (llama.cpp CUDA) | Qwen3 via `gguf:auto` (VRAM-aware) |
| Apple Silicon | GGUF (llama.cpp Metal) | Qwen3 via `gguf:auto` |
| CPU-only / integrated GPU (any OS) | GGUF (llama.cpp CPU) | Qwen3 via `gguf:auto` (RAM-aware) |
| Linux + discrete GPU | GGUF (llama.cpp) | Qwen3 via `gguf:auto` |
| Windows + AMD/Intel GPU (Arc, Radeon) | GGUF (llama.cpp Vulkan) | Qwen3 via `gguf:auto` (VRAM-aware) |

> v0.67.0: the ONNX (DirectML) row for Windows discrete AMD/Intel GPUs is gone — ONNX Runtime 1.25+ has no
> DirectML provider. `auto`/`default` is GGUF on every host; ONNX models are explicit-only (CUDA or CPU).
> `ExecutionProvider.OpenVino` (Intel GPU) serves ONNX sessions of the other modules, not text generation: both
> generation paths refuse it.

`gguf:auto` selects the largest Qwen3 model (`entry/basic/balanced/advanced` pool) that fits the
VRAM budget, or — when VRAM is insufficient — the largest that fits the system RAM budget (CPU): system RAM
less 4 GB, and at most half of system RAM (0.79.0 — before that a 32 GB host could get the ~18 GB `advanced`
by default; system memory is shared, a default must not take most of it). On an
integrated GPU the llama.cpp backend is CPU (see [llama.md](llama.md#backend-selection)). Every candidate is sized for
the load's `MaxContextLength` (unset = 4,096).

`GeneratorOptions.AutoSelectionGoal` decides the RAM path with `Quality` (default), which takes the largest model the RAM
budget holds, and `Responsive`, the smallest in the pool — for interactive use where a person waits for the answer on the CPU.
A candidate that fits VRAM is chosen the same way under either of those goals, so they are safe to set on every host.
`QuickStart` weighs the download instead: it takes the model with the smallest weights file among those that fit VRAM (or,
when none does, among those the RAM budget holds) — for a first run that should be working soon, where the other goals fetch
the largest model that fits. A load with `LlamaOptions.GpuLayerCount = 0` keeps every layer on the CPU, so it is chosen like `Provider = Cpu`.

`"default"`, `"auto"` and `"gguf:auto"` are one rule (0.76.0; before that `"default"`/`"auto"` never
considered system RAM). The rule reads the profile of the load's provider: with an explicit
`Provider = ExecutionProvider.Cpu` the selection uses system RAM alone — the VRAM budget and
`LMSUPPLY_VRAM_BUDGET_MB` do not apply — and the GPU is not probed.

After the family is chosen, the download step picks the **quantization that fits** the backend-consistent
budget: a capable host keeps the registry default quant (e.g. `Q4_K_M`), a tight-memory host downscales
(`Q4 → Q3 → Q2`) so it loads instead of OOMing; if nothing fits, the smallest is used with a warning.

### Explicit model selection

```csharp
// Pin a specific ONNX model (explicit only; CUDA or CPU)
await using var onnx = await LocalGenerator.LoadAsync("microsoft/Phi-4-mini-instruct-onnx");
await using var onnxAlias = await LocalGenerator.LoadAsync("phi-4-mini");

// Pin a specific GGUF model
await using var gguf = await LocalGenerator.LoadAsync("gguf:gemma4-e4b"); // Gemma 4 E4B
await using var ggufXL = await LocalGenerator.LoadAsync("gguf:gemma4-31b"); // Gemma 4 31B

// Let the hardware decide (GGUF, sized to the host)
await using var auto = await LocalGenerator.LoadAsync("auto");
await using var def  = await LocalGenerator.LoadAsync("default"); // same as "auto"
```

## Model Selection

### Preset Models

```csharp
// Default: the hardware-aware selection (see "Default and auto selection" above)
var builder = TextGeneratorBuilder.Create().WithDefaultModel();

// Or take a rung of the ONNX catalog's ladder (ModelTier)
builder.WithModel(ModelTier.Entry);      // Phi-4 Mini (smallest FC-capable)
builder.WithModel(ModelTier.Advanced);   // Phi-4
```

### HuggingFace Models

```csharp
// Use any ONNX model from HuggingFace
var builder = TextGeneratorBuilder.Create().WithHuggingFaceModel("microsoft/Phi-4-mini-instruct-onnx");
```

### Local Models

```csharp
// Use a local model directory
var builder = TextGeneratorBuilder.Create().WithModelPath("/models/my-model-onnx");
```

### Downloading ahead of time

`LocalGenerator.DownloadModelAsync` pulls exactly the files `LoadAsync` would open — same alias
resolution, same `default`/`auto` hardware selection, same quantization pick — and returns their
local path without loading the model, provisioning a runtime or starting llama-server. Use it from
an installer, a first-run screen or a CI cache-warming step; the later `LoadAsync` then downloads
nothing.

```csharp
var options = new GeneratorOptions { Provider = ExecutionProvider.Auto };
var path = await LocalGenerator.DownloadModelAsync("gguf:gemma4-e4b", options,
    progress: new Progress<DownloadProgress>(p => Console.WriteLine(p.Phase)));
// later, same id + options:
await using var model = await LocalGenerator.LoadAsync("gguf:gemma4-e4b", options);
```

Pass the same `Provider` both times: GGUF auto-quantization picks the file from the provider's
memory budget, so a different provider can warm a different file. Local paths are returned as-is.

`LocalGenerator.IsModelDownloadedAsync(modelId, options)` answers the question a consent gate asks —
would `LoadAsync` with this id and these options download anything? — from the cache alone (no
network, no runtime). It follows the same resolution, so it is about the *file the load opens*,
not the repository: `gguf:gemma4-e4b-q8_0` (Q8_0) is not downloaded just because
`gguf:gemma4-e4b`'s Q4_0 file from the same repository is. Every shard of a split model must be
cached. An ONNX model counts once a completed download of it is in the cache. `false` means the load
*may* download; the answer never errs toward `true`. An alias that does not exist (any more) throws `UnknownModelException`;
a bare name that is no alias is taken for a Hugging Face repository, so it answers `false`.

```csharp
if (!await LocalGenerator.IsModelDownloadedAsync("gguf:basic", options))
    await LocalGenerator.DownloadModelAsync("gguf:basic", options, progress);  // after consent
```

`LocalGenerator.GetDownloadSizeBytesAsync(modelId, options)` (0.93.0+) is the figure that consent
screen states: the bytes `DownloadModelAsync` (and so the first `LoadAsync`) fetches with the same id
and options into an empty cache — the weight files the load picks on this host, at the lengths the
repository lists. `"auto"`/`"default"` are the model the selection picks (goal, `MaxContextLength`
and `GpuLayerCount = 0` applied), a GGUF alias is the quantization the memory budget picks, and a
split model is every shard. It reads the repository listing once (cached for a day and reused by the
download) and downloads nothing; a local path is 0. The llama-server runtime a first GGUF load
provisions (once per host) is not counted. With `DisableAutoDownload` it answers from the cached
listing only and throws `ModelNotFoundException` without one.

```csharp
var options = new GeneratorOptions { MaxContextLength = 4096, AutoSelectionGoal = AutoSelectionGoal.Responsive };
long bytes = await LocalGenerator.GetDownloadSizeBytesAsync("auto", options);   // this device's first-run download
```

`LocalGenerator.EstimateDownloadSizeBytes(modelId, options)` (0.145.0+) states the same figure for a GGUF catalog model without
contacting the network, for a screen shown before the person has asked for anything. It picks the file as the load does, so on a
host where the default does not fit it is the smaller quantization's length; `GgufModelInfo.EstimatedSizeBytes` is always the
default file's. It answers `null` for a model the GGUF catalog does not list.

```csharp
long? bytes = LocalGenerator.EstimateDownloadSizeBytes("gguf:balanced", options);   // no request
```

### Which models to offer on this machine

`GgufModelRegistry.Recommend` (0.141.0+) lists the catalog's models for the machine it runs on, in order, so an application
does not keep a table of tiers and models that goes stale when an alias is repointed. The list is the catalog's *ladder* —
the entries that carry a `GgufModelInfo.Tier` (`ModelTier` `Entry`, `Basic`, `Balanced`, `Advanced`, `Frontier`, named like the rung aliases `gguf:entry` … `gguf:frontier`;
show your own words for them) — smallest first by the memory each holds at the context length, every rung judged with the rule
that automatic selection and the loader share.

```csharp
using LMSupply.Generator.Gguf;

ModelRecommendation recommendation = GgufModelRegistry.Recommend(ExecutionProvider.Auto, contextLength: 8192);
foreach (RecommendedModel rung in recommendation.Models)
{
    string verdict = rung.Judgement.Fits ? "runs on the GPU"
        : rung.Judgement.FitsInSystemRam ? "runs from system memory"
        : "too large";
    Console.WriteLine($"{rung.Tier,-10} {rung.DisplayName}  {verdict}"
        + (rung.IsAutomaticPick ? "  <- gguf:auto" : "")
        + (rung.IsBestThatRunsWell ? "  <- best that runs well" : ""));
}
```

- A rung that does not fit stays in the list (`Judgement.Fits` and `FitsInSystemRam` both false); hiding it is the application's choice.
- `IsSmallestUsable` and `IsBestThatRunsWell` mark the first rung that runs and the largest that runs on the GPU (from system memory when none
  does). On a small machine they are the same rung; on a large one `IsBestThatRunsWell` reaches `ExtraLarge`.
- `IsAutomaticPick` is the model `gguf:auto` picks for the same inputs: automatic selection draws from a smaller pool, which is part of the ladder,
  so the list and Auto never disagree. `goal` and `excludeKnownIssues` are the selection's own.
- `DisplayName` is a name for people without the quantization or a trailing note; the quantization is `Model.QuantizationType`.
- `Recommend(availableVramBytes, systemRamBytes, contextLength)` takes explicit budgets, for a test or for sizing a machine that is not this one.
- `recommendation.CatalogRevision` (also `GeneratorCatalog.Revision`) changes when the catalogs do — an alias repointed, a known-issue tag
  changed, a model retired or moved in or out of the automatic pool — so an application can tell "the catalog changed since I last looked"
  (see [CATALOG.md](CATALOG.md)).

No speed grade is part of an entry: a file-size bound does not hold for a mixture of experts, and measured speed is what `GenerationTimings` reports
after a load.

### Looking at a model id before a download

`LocalGenerator.DescribeAsync` (0.141.0+) answers "what is this id, how big is its download and does it run here" for a catalog alias, a Hugging Face
repository id a person typed, or a local path — without downloading or loading anything. It reads one repository listing, the one
`GetDownloadSizeBytesAsync` and the download that follows reuse.

```csharp
ModelProbe probe = await LocalGenerator.DescribeAsync("unsloth/Qwen3.5-9B-GGUF", options);
if (probe.Status == ModelProbeStatus.Found)
{
    Console.WriteLine($"{probe.Description!.DisplayName}: {probe.DownloadBytes / 1_000_000} MB, {(probe.Judgement!.Fits ? "runs on the GPU" : "does not fit the GPU")}");
}
else
{
    Console.WriteLine(probe.Detail);   // not found / nothing to load / could not check
}
```

| `Status` | Meaning |
|---|---|
| `Found` | The model exists and has files this library loads. `Description` has its name, backend (GGUF or ONNX) and the licence when the catalog knows the model; `DownloadBytes` is what a load downloads; `Judgement` is the GGUF fit verdict |
| `NotFound` | No such repository. The Hub answers an anonymous request for a private or gated repository the same way, so set `HF_TOKEN` for those |
| `NoLoadableFiles` | The repository exists but holds no GGUF file and no ONNX model |
| `Unreachable` | Could not check: the Hub cannot be reached or refuses, or downloads are disabled and the cache lacks the listing. This is never "does not exist" |

A catalog entry is judged as `GgufModelRegistry.Evaluate` judges it; for another GGUF repository the verdict uses the file the load would pick and its size,
so the KV cache is estimated from the file size (the model's layer and head counts are not read) and a mixture of experts is not recognized. An ONNX
model has no verdict (`Judgement` is null): its load does not use that rule. The name of a repository the catalog does not list is the repository's own
name without a `-GGUF` suffix, and its licence is null — a licence is never guessed.

## Microsoft.Extensions.AI

`generator.AsChatClient()` returns a `LocalChatClient`, an `IChatClient` over a loaded generator, so a library that takes
the standard contract — a pipeline built with `ChatClientBuilder`, `UseFunctionInvocation()` (both in the
`Microsoft.Extensions.AI` package), an agent framework — uses a local model with no adapter of its own. The client offers
tools to the model and returns the calls it asks for; running them is the caller's, or a function-invoking client's:

```csharp
using System.ComponentModel;
using LMSupply.Generator;
using Microsoft.Extensions.AI;

await using var generator = await LocalGenerator.LoadAsync("gguf:gemma4-e4b");
IChatClient chat = generator.AsChatClient();

var options = new ChatOptions { Tools = [AIFunctionFactory.Create(GetWeather)], MaxOutputTokens = 300 };
var response = await chat.GetResponseAsync("What is the weather in Busan?", options);

foreach (var call in response.Messages.SelectMany(m => m.Contents).OfType<FunctionCallContent>())
    Console.WriteLine($"{call.Name}({string.Join(", ", call.Arguments ?? new Dictionary<string, object?>())})");

[Description("Gets the current weather for a city.")]
static string GetWeather(string city) => $"sunny in {city}";
```

| Standard | In the library |
|---|---|
| `ChatOptions.Instructions` | a leading system message |
| Message roles; `TextContent`; `DataContent` / `UriContent` with an `image/*` type | the same roles; text; image parts (a model loaded with `ImageInput`) |
| `FunctionCallContent` / `FunctionResultContent` | an assistant message's tool calls / a tool message; a structured result is flattened to text, with a note naming what was left out |
| `MaxOutputTokens` | `MaxNewTokens` |
| `Temperature`, `TopP`, `TopK`, `FrequencyPenalty`, `PresencePenalty`, `Seed`, `StopSequences` | their namesakes |
| `Reasoning.Effort` | `None` → `ThinkingMode.Off`, any other effort → `On`, no reasoning options → the model's default |
| `Reasoning.Output = None` | the model's reasoning is not extracted or returned; otherwise it comes back as `TextReasoningContent` |
| `Tools` (every `AIFunctionDeclaration`) and `ToolMode` | `Tools` and `ToolChoice`; the client never invokes a tool itself |
| `ResponseFormat` JSON | `JsonSchema` — the given schema, or a JSON object (llama-server backend) |
| `RawRepresentationFactory` returning `GenerationOptions` | the starting options, with the standard ones applied over them: the way to set `RepetitionPenalty`, `MinP`, `Grammar`, … |
| `ModelId` | must be this model's id (any case), otherwise `ArgumentException` |

A response carries the model id, the finish reason (`Stop`, `ToolCalls`, `Length`) and, where the backend counts them
(llama-server; not ONNX), the usage with `CachedInputTokenCount` for prompt tokens served from the server's cache. A
streamed response yields text and reasoning as they arrive and the tool calls, assembled, with its final update, which
also carries the usage. `RawRepresentation` is the library's own result or chunk. A tool call the model wrote without a
function name is left out, one without an id is given a `call_…` id (a function-invoking client pairs each result with
its call by id), and arguments that are not a JSON object come back as no arguments.

`GetService` answers `ChatClientMetadata` (provider `"LMSupply"`) and the wrapped generator under any type it implements
— `GetService<IGeneratorModel>()` on a loaded model gives a token-budgeting layer the context window
(`MaxContextLength`). `Dispose()` does nothing — the generator belongs to whoever loaded it.

## Configuration Options

### Execution Provider

```csharp
var generator = await TextGeneratorBuilder.Create()
    .WithDefaultModel()
    .WithProvider(ExecutionProvider.Auto)      // Auto-detect best provider
    .WithProvider(ExecutionProvider.Cuda)      // NVIDIA GPU
    .WithProvider(ExecutionProvider.CoreML)    // macOS Apple Silicon
    .WithProvider(ExecutionProvider.Cpu)       // CPU only
    .BuildAsync();
```

### Generation Options

```csharp
var options = new GenerationOptions
{
    MaxTokens = 512,              // Maximum tokens to generate
    Temperature = 0.7f,           // Randomness (0.0 = deterministic)
    TopP = 0.9f,                  // Nucleus sampling
    TopK = 50,                    // Top-K sampling
    RepetitionPenalty = 1.1f,     // Discourage repetition
    DoSample = true               // Enable sampling (vs greedy)
};

string response = await generator.GenerateCompleteAsync(prompt, options);

// Or use presets
string creative = await generator.GenerateCompleteAsync(prompt, GenerationOptions.Creative);
string precise = await generator.GenerateCompleteAsync(prompt, GenerationOptions.Precise);
```

### Memory Management

```csharp
// Limit memory usage
var generator = await TextGeneratorBuilder.Create()
    .WithDefaultModel()
    .WithMemoryLimit(8.0)    // 8GB limit
    .BuildAsync();

// Or with detailed options
var memoryOptions = new MemoryAwareOptions
{
    MaxMemoryBytes = 8L * 1024 * 1024 * 1024,  // 8GB
    WarningThreshold = 0.80,                    // GC at 80%
    CriticalThreshold = 0.95,                   // Fail at 95%
    AutoGcOnWarning = true
};

var managed = await TextGeneratorBuilder.Create()
    .WithDefaultModel()
    .WithMemoryManagement(memoryOptions)
    .BuildAsync();
```

#### Switching GGUF models on one GPU

Each GGUF model runs in a llama-server process from a shared pool. When a model is disposed its
server stays pooled for a while (`LlamaServerPoolOptions.IdleTimeout`, 10 minutes) so loading the
same model again is fast — and on one GPU that idle server keeps its memory. Starting a server on a
GPU (for a generator, an embedder or a reranker) stops the idle servers of *other* models first, so
dispose the old model before loading the new one. A host that switches models (or wants the memory back now) can also stop every idle server:

```csharp
using LMSupply.Llama.Server;   // LlamaServerPool

await oldModel.DisposeAsync();
await LlamaServerPool.Instance.ReleaseIdleAsync();   // returns how many servers were stopped
await using var newModel = await LocalGenerator.LoadAsync("gguf:basic");
```

A server a live model is using is never stopped. Loading the new model *before* disposing the old one
still sizes it next to the old one: both run at once.

## Hardware Detection

```csharp
using LMSupply.Generator;

// Get hardware recommendations
var recommendation = HardwareDetector.GetRecommendation();

Console.WriteLine(recommendation.GetSummary());
// Output:
// Hardware: NVIDIA RTX 4090 (24.0GB)
// System Memory: 64.0GB
// Provider: Cuda
// Quantization: FP16
// Max Context: 16384
// Recommended Models: microsoft/Phi-4-mini-instruct-onnx, microsoft/phi-4-onnx

// Auto-select best provider
var provider = HardwareDetector.GetBestProvider();
```

## Speculative Decoding

Speed up generation by using a smaller draft model:

```csharp
using LMSupply.Generator;

// Create draft (small/fast) and target (large/accurate) models
var draftModel = await TextGeneratorBuilder.Create()
    .WithModel(ModelTier.Entry)
    .BuildAsync();

var targetModel = await TextGeneratorBuilder.Create()
    .WithModel(ModelTier.Advanced)
    .BuildAsync();

// Create speculative decoder
var decoder = SpeculativeDecoderBuilder.Create()
    .WithDraftModel(draftModel)
    .WithTargetModel(targetModel)
    .WithSpeculationLength(5)
    .WithAdaptiveSpeculation(true)
    .Build();

// Generate with speculative decoding
var result = await decoder.GenerateCompleteAsync("Explain neural networks:");

Console.WriteLine(result.Text);
Console.WriteLine(result.Stats.GetSummary());
// Output:
// Total Tokens: 256
// Draft/Accepted: 200/180 (90.0%)
// Target Tokens: 76
// Throughput: 45.2 tok/s
// Time: 5667ms
```

## Model Factory

For advanced scenarios with multiple models:

```csharp
using LMSupply.Generator;

using var factory = new OnnxGeneratorModelFactory();

// Check if model is available locally
if (!factory.IsModelAvailable("microsoft/Phi-4-mini-instruct-onnx"))
{
    // Download model
    await factory.DownloadModelAsync(
        "microsoft/Phi-4-mini-instruct-onnx",
        progress: new Progress<DownloadProgress>(p => Console.WriteLine($"Downloading {p.FileName}: {p.PercentComplete:F0}%"))
    );
}

// Load a model instance
await using var model = await factory.LoadAsync("microsoft/Phi-4-mini-instruct-onnx");

// List available models
foreach (var modelId in factory.GetAvailableModels())
{
    Console.WriteLine(modelId);
}
```

## Well-Known Models

| Alias | Model | Parameters | License |
|-------|-------|------------|---------|
| Default | the hardware-aware selection (`"default"`, see above) | — | — |
| Entry | Phi-4-mini-instruct | 3.8B | MIT |
| Advanced | phi-4 | 14B | MIT |

## Chat Formats

The library automatically detects chat format based on model ID:

| Format | Models |
|--------|--------|
| Phi-3 | Phi-3, Phi-3.5, Phi-4 (ONNX) |
| ChatML | Hermes 3, Qwen 3 (GGUF) |
| Mistral Nemo | Ministral, Mistral Nemo (GGUF) |

Or specify explicitly:

```csharp
var generator = await TextGeneratorBuilder.Create()
    .WithHuggingFaceModel("my-model")
    .WithChatFormat("phi3")   // phi3, llama3, chatml, gemma
    .BuildAsync();
```

## GPU Support

GPU acceleration is **automatic** — LMSupply detects your hardware and downloads appropriate runtime binaries on first use:

- **NVIDIA CUDA**: Automatically detected and used
- **AMD / Intel GPUs on Windows**: Vulkan on the GGUF/llama-server path (no ONNX provider on ONNX Runtime 1.25+)
- **macOS CoreML**: Apple Silicon optimization

No additional packages required. Use `ExecutionProvider.Auto` (default) or force specific provider in options.

## GGUF Model Support

GGUF models are loaded via [llama-server](https://github.com/ggml-org/llama.cpp) (llama.cpp HTTP server), providing access to the vast ecosystem of quantized models on HuggingFace. The llama-server binaries are automatically downloaded and managed.

### Quick Start with GGUF

```csharp
using LMSupply.Generator;

// Load a GGUF model using the "gguf:" prefix
await using var model = await LocalGenerator.LoadAsync("gguf:auto");  // Hardware-optimized (Qwen3 pool)

// Generate text
await foreach (var token in model.GenerateAsync("Hello, my name is"))
{
    Console.Write(token);
}
```

### GGUF Model Aliases

The registry has two primary tiers: **Gemma 4** (multimodal, Apache 2.0) for explicit use, and **Qwen3/3.5/3.6** as the `gguf:auto` selection pool.

**Gemma 4 aliases** — requires llama.cpp **b8672+** (auto-validated at load time):

| Alias | Model | Parameters | Quant | Weights | KV @ 4k | Total | Use Case |
|-------|-------|------------|-------|---------|---------|-------|----------|
| `gguf:gemma4-e2b` | Gemma 4 E2B Instruct | 2.3B | Q4_K_M | ~3.1 GB | ~36 MB | ~3.1 GB | 4-6GB VRAM, iGPU/mobile |
| `gguf:gemma4-e4b` | Gemma 4 E4B Instruct | 4.5B | Q4_0 | ~4.6 GB | ~104 MB | ~4.7 GB | 8GB VRAM |
| `gguf:gemma4-e4b-q8_0` | Gemma 4 E4B Instruct | 4.5B | Q8_0 | ~8.0 GB | ~104 MB | ~8.1 GB | 12GB VRAM (higher quality E4B) |
| `gguf:gemma4-26b-a4b` | Gemma 4 26B A4B (MoE) | 26B (4B active) | Q4_0 | ~13.6 GB | ~380 MB | ~14.0 GB | 16-20GB VRAM |
| `gguf:gemma4-31b` | Gemma 4 31B Instruct | 31B (Dense) | Q4_0 | ~16.8 GB | ~1.5 GB | ~18.3 GB | 20-48GB VRAM |

**Qwen3/3.5/3.6 aliases** — Apache 2.0, ChatML. `gguf:auto` selects from this pool:

| Alias | Model | Parameters | Quant | Weights | KV @ 4k | Total | Notes |
|-------|-------|------------|-------|---------|---------|-------|-------|
| `gguf:auto` | Hardware-optimized (qwen3 pool) | varies | varies | varies | varies | varies | Auto-select by VRAM |
| `gguf:entry` | Qwen 3.5 2B Instruct | 2B | Q4_K_M | ~1.3 GB | ~48 MB | ~1.3 GB | |
| `gguf:basic` | Qwen 3.5 4B Instruct | 4B | Q4_K_M | ~3.0 GB | ~128 MB | ~3.1 GB | thinking ON by default |
| `gguf:balanced` | Qwen 3.5 9B Instruct | 9B | Q4_K_M | ~5.7 GB | ~128 MB | ~5.8 GB | |
| `gguf:advanced` | Qwen 3.6 35B A3B (IQ4_XS, MoE) | 35B (3B active) | IQ4_XS | ~17.7 GB | ~80 MB | ~17.8 GB | thinking ON; auto-pool |
| `gguf:qwen3.6-35b-a3b-q4_k_m` | Qwen 3.6 35B A3B (Q4_K_M, MoE) | 35B (3B active) | Q4_K_M | ~22.1 GB | ~80 MB | ~22.2 GB | thinking ON; auto-pool excluded |

**Other aliases:**

| Alias | Model | Parameters | Quant | Size | Notes |
|-------|-------|------------|-------|------|-------|
| `gguf:phi-4-mini` | Phi-4 Mini Instruct | 3.8B | Q4_K_M | ~2.5 GB | Phi3 chat format; strong KO/EN |
| `gguf:qwen2.5-7b` | Qwen 2.5 7B Instruct | 7.6B | Q4_K_M | ~4.7 GB | ChatML; reliable tool calling |
| `gguf:frontier` | Qwen 3.5 122B A10B (MoE, split) | 122B (10B active) | Q4_K_M | ~76.5 GB (3 shards) | 96GB+ server |

> **KV cache footprint is included in auto-selection.** The `KV @ 4k` column shows the FP16 KV cache size at 4,096 tokens, from each file's
> attention layout (`GgufModelInfo.KvCacheBytesPerToken` — KV heads × K/V head dims over the layers that keep a cache, plus a fixed
> window for sliding-window layers). It grows linearly with the context: a dense-attention 8B model keeps 144 KiB per token (2.25 GB at 16k), the hybrid
> Qwen 3.5 4B and 9B only 32 KiB (0.5 GB at 16k). llama-server reserves the full `--ctx-size` KV cache at load time, so a model that fits in weights but not in weights + KV will OOM at runtime. Use `LlamaOptions.TypeK = TypeV = KvCacheQuantizationType.Q8_0` (or `Q4_0`) to halve/quarter KV memory at the cost of slight quality loss.

> **Split GGUF support**: `gguf:frontier` is distributed as 3 shards (`-00001-of-00003`, etc.) in a `Q4_K_M/` subfolder. The downloader automatically fetches all shards; llama-server auto-loads the remaining parts when given the first shard path.

#### Hardware-Optimized Selection (`gguf:auto`)

`gguf:auto` selects the largest model whose **weights + KV cache** fit in the available VRAM budget, judged by the rule the load itself applies (weights + 10%, a 512 MB headroom, and 1 GB more for a mixture of experts). Budget = `freeVRAM × (1 − safetyMargin)` where the safety margin is platform-aware:

| Platform | Safety margin | Reason |
|----------|---------------|--------|
| Windows + NVIDIA + total VRAM ≤ 6GB | 25% | Compositor + driver overhead is proportionally larger on small dedicated cards (e.g., RTX 4060 Laptop 4GB) |
| Everything else | 15% | Default for desktop / server / Apple Silicon / Linux |

The KV cache is sized for the context the load asks for (`GeneratorOptions.MaxContextLength`; unset = 4,096 for
selection, `GgufModelRegistry.DefaultBudgetContextLength`, FP16 — the loaded server then grows into the model's trained
length up to 32,768 as memory allows, see the README's «How the context is sized») — on an 8 GB GPU `gguf:auto` picks Qwen 3.5 9B at 4,096 tokens and Qwen 3.5 4B at
65,536, where the 9B's cache would not fit. The quantization choice before download is sized the same way.

Auto-selection pool: `entry`, `basic`, `balanced`, `advanced` (`qwen3.6-35b-a3b-q4_k_m` is excluded — exceeds 24 GB × 85% budget). Models with `ThinkingEnabledByDefault` generate reasoning before answering. To stop the model from thinking at all, set `Thinking = ThinkingMode.Off` (forwards `enable_thinking=false` to the chat template — no reasoning tokens generated). To let it think but hide the `<think>...</think>` block from the returned text, set `FilterReasoningTokens = true` (reasoning is still generated). `ThinkingMode.Auto` (default) preserves each model's built-in behavior.

| Free VRAM | Budget | Selected Model | Reason |
|-----------|--------|----------------|--------|
| 0 / CPU only / `Provider = Cpu` | 0 | the largest that fits min(system RAM − 4 GB, system RAM ÷ 2) (16–32 GB RAM → `gguf:balanced`, 64 GB → `gguf:advanced`); `gguf:entry` if none fits | FitsInSystemRam / FallbackToSmallest |
| 3 GB | ~2.55 GB | `gguf:entry` | Fits (~1.3 GB total) |
| 6 GB | ~5.1 GB | `gguf:basic` (Qwen 3.5 4B) | Fits (~4.25 GB); thinking ON |
| 10 GB | ~8.5 GB | `gguf:balanced` (Qwen 3.5 9B) | Fits (~5.8 GB) |
| 24 GB | ~20.4 GB | `gguf:advanced` (Qwen 3.6 35B MoE) | Fits (~19.0 GB); thinking ON |

> **Low-VRAM laptop guidance.** On Windows laptops with ≤4 GB NVIDIA VRAM (RTX 4050/4060 Laptop, etc.), no candidate may fit VRAM once the compositor and driver take their share. The auto path then picks the largest model that fits the system RAM budget (`FitsInSystemRam`; at most half of system RAM) and runs it mostly on the CPU — larger and slower than the GPU could run. For a fast small model on these hosts, set `AutoSelectionGoal = AutoSelectionGoal.Responsive` (it leaves hosts whose GPU holds a candidate unchanged, which naming `gguf:entry` does not) or prefer the ONNX path explicitly: `LocalGenerator.LoadAsync("phi-4-mini")` (CUDA or CPU). The selection and its reason are logged with the `[LocalGenerator.auto]` prefix to `Trace`.

```csharp
// Let LMSupply choose the optimal model for your hardware
await using var model = await LocalGenerator.LoadAsync("gguf:auto");
```

### Using HuggingFace GGUF Repositories

Load any GGUF model directly with `owner/repo-name` format:

```csharp
// Load from any GGUF repository (auto-detected by -GGUF suffix)
await using var model = await LocalGenerator.LoadAsync(
    "NousResearch/Hermes-3-Llama-3.1-8B-GGUF");

// Other popular repositories
await using var mistralNemo = await LocalGenerator.LoadAsync("bartowski/Mistral-Nemo-Instruct-2407-GGUF");
await using var qwen3 = await LocalGenerator.LoadAsync("unsloth/Qwen3-32B-GGUF");
await using var ministral = await LocalGenerator.LoadAsync("mistralai/Ministral-3-3B-Instruct-2512-GGUF");

// Specify a particular quantization file
// One specific file: download it by name, then load the path (GgufModelDownloader is in LMSupply.Generator.Gguf).
using var downloader = new GgufModelDownloader();
var path = await downloader.DownloadAsync("bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q5_K_M.gguf");
await using var pinned = await LocalGenerator.LoadFromPathAsync(path);
```

The system automatically:
- Detects GGUF repositories by `-GGUF` or `_gguf` suffix in repo name
- Selects the optimal quantization file based on available memory (VRAM + RAM), choosing the largest quantization that fits
- Downloads and caches the model for reuse

> **Hardware-aware selection:** LMSupply measures available VRAM and RAM, then picks the highest-quality quantization (e.g., Q8 over Q4) that fits in memory. To pin one file, download it by name with `GgufModelDownloader.DownloadAsync(repoId, filename)` and load the returned path (above).

> **Offline / consent boundary:** `new GeneratorOptions { DisableAutoDownload = true }` loads from the cache only — GGUF and ONNX alike. A model (or the quantization it would pick) that is not cached throws `ModelNotFoundException` before any runtime binary is fetched, and nothing is written to the cache. Warm the cache with `LocalGenerator.DownloadModelAsync` on the consenting call.

### GGUF Configuration Options

```csharp
var options = new GeneratorOptions
{
    // Context length (default: from model metadata)
    MaxContextLength = 4096
};

await using var model = await LocalGenerator.LoadAsync("gguf:gemma4-e4b", options);
```

### Advanced GGUF Options (LlamaOptions)

For fine-grained control over llama.cpp behavior:

```csharp
var options = new GeneratorOptions
{
    MaxContextLength = 8192,
    LlamaOptions = new LlamaOptions
    {
        // GPU layer offloading (-1 = all on GPU, 0 = CPU only, N = N layers)
        GpuLayerCount = -1,

        // Batch size for prompt processing (default: 512)
        BatchSize = 1024,

        // Physical batch size for memory control (must be <= BatchSize)
        UBatchSize = 512,

        // Enable Flash Attention for better performance (requires compatible GPU)
        FlashAttention = true,

        // KV cache quantization for memory savings
        TypeK = KvCacheQuantizationType.Q8_0,  // ~50% KV cache memory reduction
        TypeV = KvCacheQuantizationType.Q8_0,

        // Memory mapping for faster model loading
        UseMemoryMap = true,

        // Lock model in memory to prevent swapping
        UseMemoryLock = false,

        // RoPE frequency settings for context extension
        RopeFrequencyBase = null,
        RopeFrequencyScale = null,

        // Multi-GPU: select primary GPU (0-based index)
        MainGpu = 0,

        // CPU thread count (default: llama-server's physical-core detection; set explicitly
        // on VMs/containers that under-report topology, e.g. Environment.ProcessorCount)
        Threads = null,

        // Startup wait: stall window restarts on any process activity (stderr line, working-set
        // growth, CPU time); the absolute cap only bounds a start that never converges.
        // Defaults: 120 s stall / 10 min cap — see docs/llama.md "Startup wait".
        StartupStallTimeout = null,
        StartupTimeout = null
    }
};

await using var model = await LocalGenerator.LoadAsync("gguf:gemma4-26b-a4b", options);
```

#### KV Cache Quantization

Quantizing the KV (Key-Value) cache significantly reduces memory usage with minimal quality impact:

| Type | Memory Savings | Quality Impact |
|------|----------------|----------------|
| `F16` (default) | 0% | Best |
| `Q8_0` | ~50% | Minimal |
| `Q4_0` | ~75% | Noticeable on long contexts |
| `F32` | -100% (increases) | Identical to F16 |

```csharp
// Example: Large context with aggressive memory optimization
var options = new GeneratorOptions
{
    MaxContextLength = 32768,
    LlamaOptions = new LlamaOptions
    {
        TypeK = KvCacheQuantizationType.Q4_0,
        TypeV = KvCacheQuantizationType.Q4_0,
        BatchSize = 2048,
        UBatchSize = 256
    }
};
```

#### Automatic Hardware Optimization

If `LlamaOptions` is not specified, LMSupply automatically configures optimal settings:

```csharp
// LlamaOptions.GetOptimalForHardware() is called internally
var autoOptions = LlamaOptions.GetOptimalForHardware();
```

| Tier | BatchSize | UBatchSize | FlashAttention | TypeK/TypeV | GpuLayerCount |
|------|-----------|------------|----------------|-------------|---------------|
| Ultra | 4096 | 1024 | true on NVIDIA compute 7.0+ and Apple Silicon, else unset | Q8_0 | -1 (all GPU) |
| High | 2048 | 512 | true on NVIDIA compute 7.0+ and Apple Silicon, else unset | Q8_0 | -1 (all GPU) |
| Medium | 1024 | 512 | unset (llama-server decides) | Q4_0 | -1 (all GPU) |
| Low | 512 | 256 | unset (llama-server decides) | F16 | 0 (CPU only) |

### Performance Tuning Guide

#### Maximum Throughput

For highest tokens/second on capable hardware:

```csharp
var options = new GeneratorOptions
{
    LlamaOptions = new LlamaOptions
    {
        GpuLayerCount = -1,      // All layers on GPU
        BatchSize = 2048,         // Large batch for throughput
        UBatchSize = 512,         // Balanced physical batch
        FlashAttention = true,    // Faster attention computation
        UseMemoryMap = true       // Faster model loading
    }
};
```

#### Minimum Memory Footprint

For systems with limited VRAM:

```csharp
var options = new GeneratorOptions
{
    MaxContextLength = 4096,     // Limit context for memory
    LlamaOptions = new LlamaOptions
    {
        TypeK = KvCacheQuantizationType.Q4_0,  // Aggressive KV quantization
        TypeV = KvCacheQuantizationType.Q4_0,
        BatchSize = 256,          // Smaller batch size
        UBatchSize = 128
        // FlashAttention stays unset: a quantized V cache needs it, and false would turn it off
    }
};
```

#### Long Context Processing

For handling long documents (8K+ tokens):

```csharp
var options = new GeneratorOptions
{
    MaxContextLength = 32768,
    LlamaOptions = new LlamaOptions
    {
        TypeK = KvCacheQuantizationType.Q8_0,  // Balance memory/quality
        TypeV = KvCacheQuantizationType.Q8_0,
        BatchSize = 2048,
        UBatchSize = 512,
        RopeFrequencyBase = 1000000f  // For YaRN-scaled models
    }
};
```

#### CPU-Only Systems

For systems without GPU acceleration:

```csharp
var options = new GeneratorOptions
{
    Provider = ExecutionProvider.Cpu,
    LlamaOptions = new LlamaOptions
    {
        GpuLayerCount = 0,
        Threads = Environment.ProcessorCount,  // Use all CPU cores
        BatchSize = 512,
        UseMemoryMap = true,
        UseMemoryLock = true   // Prevent swapping (requires privileges)
    }
};
```

### Chat Generation with GGUF

```csharp
using LMSupply.Generator;
using LMSupply.Generator.Models;

await using var model = await LocalGenerator.LoadAsync("gguf:auto");

var messages = new[]
{
    ChatMessage.System("You are a helpful assistant."),
    ChatMessage.User("What is the capital of France?")
};

await foreach (var token in model.GenerateChatAsync(messages))
{
    Console.Write(token);
}
```

### Multimodal Content (Vision Models)

A GGUF vision model reads images through a second file, its image projector (`mmproj`). `ImageInput` downloads the one in
the model's repository and gives it to llama-server:

```csharp
using LMSupply.Generator;
using LMSupply.Generator.Models;

await using var model = await LocalGenerator.LoadAsync(
    "PaddlePaddle/PaddleOCR-VL-1.8-GGUF",
    new GeneratorOptions { ImageInput = true });

var page = Convert.ToBase64String(await File.ReadAllBytesAsync("page.png"));
var text = await model.GenerateChatCompleteAsync(
    [ChatMessage.UserWithImage("OCR:", $"data:image/png;base64,{page}")]);
```

- Of several projectors, the 16-bit one is taken, else the 8-bit one, else the smallest; `ImageProjectorFile` names one.
  For a local `.gguf` file, the projector beside it is used. `LlamaOptions.MultimodalProjector` gives a path instead.
- `GetDownloadSizeBytesAsync`, `IsModelDownloadedAsync` and `DescribeAsync` count the projector when `ImageInput` is set.
- A repository without a projector throws `ModelNotFoundException` at load. A model loaded without one, or an ONNX model,
  refuses a message with an image: `ImageInputNotSupportedException`, before anything is generated.
- An image's tokens are not counted before the request. One that does not fit the context throws
  `ContextLengthExceededException`, as a long text does; older turns are not dropped to make room for it.

Messages are built from parts:

```csharp
using LMSupply.Generator.Models;

// Convenience: text + single image
var msg = ChatMessage.UserWithImage(
    "What is in this image?",
    "data:image/jpeg;base64,/9j/4AAQSkZJRg...");

// Generic: arbitrary content parts
var multiPart = ChatMessage.UserWithContent(new ContentPart[]
{
    new TextContentPart("Compare these two images:"),
    new ImageContentPart { Url = "https://example.com/a.jpg" },
    new ImageContentPart { Url = "https://example.com/b.jpg" },
    new TextContentPart("Which has more cats?")
});

// IsMultimodal flag for inspection
if (msg.IsMultimodal) { /* contains at least one image */ }
```

**Backward compatibility**: `ChatMessage.User("hi")` works unchanged. `ContentParts` is null for text-only messages, and the `Content` field holds the text alone.

### Tool Calling with GGUF

GGUF models support native tool calling via the `--jinja` flag (enabled by default).

```csharp
// Tool calling is automatically available with GGUF models
await using var model = await LocalGenerator.LoadAsync("gguf:gemma4-e4b");  // Gemma 4 E4B (gemma4 formatter)

// Tool definitions use OpenAI-compatible format via llama-server
```

Tool calls arrive whole (`GenerateChatWithToolsAsync`) or streamed (`GenerateChatStreamAsync`, as `ChatToolCallDelta`s by
index). When llama-server parses a model's tool-call wrapper itself, its deltas are passed on; when a build leaves the
wrapper in the text (Gemma 4's `<|tool_call>…<tool_call|>`, ChatML's `<tool_call>`), the formatter's parser takes it
out of the text and emits the call.

> **Gemma 4 W1 advisory (v0.34.3+):** When loading any `gguf:gemma4-*` alias, a W1-level warning is emitted via `Trace.TraceWarning` at load time. Upstream llama.cpp PRs #21375 (chat-template/rope) and #21882 (instruction-following) are not yet in a stable release; tool-use with Korean instructional prompts and Q4_K_M quants may produce empty responses. Subscribe to `System.Diagnostics.Trace` listeners to receive this advisory. For production tool-calling workloads, `gguf:qwen2.5-7b` is a reliable alternative until the upstream PRs land.

> **Gemma 4 tool prompt injection:** `Gemma4ChatFormatter` automatically injects tool parameter hints as a system message, working around Gemma 4's tendency to emit empty tool arguments under llama-server's native Jinja template. The fragment content adapts to `GenerationOptions.Thinking`: when not `ThinkingMode.On` (default `Auto`), the full `Required parameters (MUST be provided): name (type)` block is injected; when `ThinkingMode.On`, only a compact per-tool required-params hint is injected (e.g. `search_knowledge: query (string)`) since the Jinja2 structured schema already covers full definitions, reducing system-prompt pressure on small models.

### Generation Options

```csharp
var genOptions = new GenerationOptions
{
    MaxTokens = 256,          // Maximum tokens to generate
    Temperature = 0.7f,        // Randomness (0.0 = deterministic)
    TopP = 0.9f,              // Nucleus sampling
    TopK = 40                  // Top-K sampling
};

await foreach (var token in model.GenerateAsync(prompt, genOptions))
{
    Console.Write(token);
}
```

#### Sampling Presets

`GenerationOptions` ships several static presets for common use cases:

| Preset | Temperature | TopP | TopK | MinP | RepetitionPenalty | Use Case |
|--------|-------------|------|------|------|-------------------|----------|
| `Default` | 0.7 | 0.9 | 50 | 0.05 | 1.1 | General purpose |
| `Creative` | 0.9 | 0.95 | 100 | 0.05 | 1.2 | Creative writing |
| `Precise` | 0.1 | 0.5 | 10 | 0.05 | 1.0 | Deterministic/factual |
| `Gemma4` | 1.0 | 0.95 | 64 | 0.05 | 1.0 | Gemma 4 models (Google recommended) |
| `Qwen3` | 0.6 | 0.95 | 20 | 0.0 | 1.0 | Qwen3 thinking mode (official recommendation) |

```csharp
// Use official Qwen3 sampling parameters for thinking mode
var options = GenerationOptions.Qwen3;
await foreach (var token in model.GenerateChatAsync(messages, options))
{
    Console.Write(token);
}

// Use Google's recommended params for Gemma 4 tool calling
await foreach (var token in model.GenerateChatAsync(messages, GenerationOptions.Gemma4))
{
    Console.Write(token);
}
```

> **Low-end caveat:** `Precise`, `Gemma4`, and `Qwen3` ship `RepetitionPenalty = 1.0`, which **disables**
> the primary repetition defense. That matches each vendor's full-precision recommendation, but on a
> low-end or heavily quantized model it raises the risk of degenerate run-on (the model ignores EOS and
> emits text up to the length cap). See **Anti-repetition and run-on defense** below to restore a safe floor.

#### Anti-repetition and run-on defense

Low-end and quantized models are prone to *degenerate run-on* — emitting plausible-but-aimless text to
the token limit instead of stopping. Beyond `RepetitionPenalty`/`FrequencyPenalty`/`PresencePenalty`,
`GenerationOptions` exposes the standard samplers that target this directly. All default to `null`
(= backend default), so leaving them unset changes nothing.

| Option | Wire key | Backend | Purpose |
|--------|----------|---------|---------|
| `DryMultiplier` | `dry_multiplier` | llama-server | DRY sampler strength (0 = off; ~0.8 enabled). Most effective run-on defense. |
| `DryBase` | `dry_base` | llama-server | DRY penalty growth base (default 1.75). |
| `DryAllowedLength` | `dry_allowed_length` | llama-server | Sequences up to this length are not penalized (default 2). |
| `DryPenaltyLastN` | `dry_penalty_last_n` | llama-server | DRY look-back window (-1 = context size). |
| `RepeatLastN` | `repeat_last_n` | llama-server | Window `RepetitionPenalty` considers (default 64). |
| `NoRepeatNgramSize` | `no_repeat_ngram_size` | ONNX only | Hard-blocks any n-gram of this size from recurring. |

> **Backend support differs.** DRY and `repeat_last_n` apply to the llama-server (GGUF) backend only;
> `no_repeat_ngram_size` applies to the ONNX backend only (llama-server does not support it). Options
> not supported by the active backend are omitted from the request rather than rejected.

```csharp
// Strong run-on defense on the GGUF/llama-server path
var options = new GenerationOptions
{
    DryMultiplier = 0.8f,   // enable DRY
    RepeatLastN = 256       // widen the repetition-penalty window
};
```

**Adaptive low-end safeguard.** `AdaptiveSamplingPolicy` is the single source of truth for the low-end-safe
anti-repetition floor. It is pure — it never changes behavior on its own; apply it where the user
expressed no explicit preference:

```csharp
// Raise a preset's disabled penalty (1.0) to the safe floor (1.1) only on a low-end/quantized model.
var opts = GenerationOptions.Qwen3;
opts.RepetitionPenalty = AdaptiveSamplingPolicy.ResolveRepetitionPenalty(opts.RepetitionPenalty, isLowEnd: true);
// isLowEnd=false leaves the value unchanged; it only ever raises, never lowers.
```

#### Output length safety

`MaxTokens` (default 512) is a hard cap on generated tokens enforced by **both** backends. `MaxNewTokens`,
when set, takes precedence as the output-only cap. A non-positive value is treated as *unset* (normalized
to the default), never as "unlimited" — generation can never be unbounded. The shared resolution is
`GenerationOptions.ResolveMaxOutputTokens()`.

#### Token log probabilities

`TopLogprobs` returns the log probability of each generated token (GGUF models). `0` returns each token's own value;
`n` adds the `n` most likely candidates at each position. To score a fixed set of answers from one generated token,
look up each answer's token id, ask for one token with thinking off, and renormalize over the answers:

```csharp
ChatMessage[] question =
[
    ChatMessage.User("Which planet is known as the Red Planet?\nA) Venus\nB) Mars\nC) Jupiter\nD) Saturn\nAnswer with a single letter."),
];

// Ids differ between models, and "B" and " B" are different tokens: ask the model.
var labels = new Dictionary<int, string>();
foreach (var label in new[] { "A", "B", "C", "D" })
{
    var ids = await model.TokenizeAsync(label);
    if (ids.Count == 1)
        labels[ids[0]] = label;
}

var result = await model.GenerateChatCompleteResultAsync(question, new GenerationOptions
{
    MaxTokens = 1,
    Thinking = ThinkingMode.Off,   // a reasoning model's first token is otherwise its reasoning
    TopLogprobs = 20,
});

var answers = result.Logprobs![0].TopLogprobs
    .Where(c => c.TokenId is { } id && labels.ContainsKey(id))
    .ToList();
var mass = answers.Sum(c => Math.Exp(c.Logprob));   // how much of the distribution the answers hold
foreach (var c in answers)
    Console.WriteLine($"{labels[c.TokenId!.Value]}: {Math.Exp(c.Logprob) / mass:P1}");
```

- **The values are taken before sampling.** They are the model's raw next-token distribution (a softmax over the
  logits): `Temperature`, `TopK`, `TopP`, `MinP`, the penalties, logit bias, `Grammar` and `JsonSchema` do not change
  them — they only decide which token is sampled — so the same prompt gives the same values whatever the seed. A
  grammar does not hide the tokens it forbids from the candidates; filter them yourself, as above.
- **Where they arrive.** `GenerationResult.Logprobs` (`GenerateCompleteResultAsync`, `GenerateChatCompleteResultAsync`),
  `ChatCompletionResult.Logprobs` (`GenerateChatWithToolsAsync`) and `ChatStreamChunk.Logprobs` (one chunk per token; a
  chunk can carry the values of a token whose text it does not show, such as reasoning). Every generated token is
  covered, reasoning included. A non-streamed chat response also lists the end-of-generation token (empty `Token`); a
  streamed one does not — llama-server reports it that way.
- **A label must be one token** to be read from one position. Single letters and `yes`/`no`/`true`/`false` are one
  token in common tokenizers; multi-digit numbers are not (`10` is `1`, `0`).
- **Answers outside the candidates** are not reported: ask for more candidates, or check how much of the distribution
  the answers hold (`mass` above) — a small mass means the model did not answer with a label.
- **Limits.** llama-server cannot combine log probabilities with `Tools` on a streamed completion, so that combination
  throws `ArgumentException` before the request is sent; `GenerateChatWithToolsAsync` (not streamed) returns them. The
  ONNX backend and `SpeculativeDecoder` throw `NotSupportedException` when `TopLogprobs` is set. A large `TopLogprobs`
  makes every response proportionally larger.

### Gemma 4 Thinking Mode (v0.34+)

Gemma 4 models support an **extended thinking** mode activated via `GenerationOptions.Thinking`. Google recommends this for E2B/E4B models when complex function calling is required:

```csharp
await using var model = await LocalGenerator.LoadAsync("gguf:gemma4-e4b");  // Gemma 4 E4B

var messages = new[]
{
    ChatMessage.System("You are a helpful assistant."),
    ChatMessage.User("Solve this step by step: 17 × 23")
};

var options = new GenerationOptions { Thinking = ThinkingMode.On };
await foreach (var token in model.GenerateChatAsync(messages, options))
{
    Console.Write(token);
}
```

When `Thinking = ThinkingMode.On`, LMSupply prepends `<|think|>` to the first system message before sending the request to llama-server. The server (b8994+) separates internal reasoning into a `reasoning_content` field. On the streaming text path LMSupply skips those tokens, so the caller only receives the final response; `GenerateChatStreamAsync` exposes them as `ChatStreamChunk.ReasoningDelta` when `ExtractReasoningTokens = true`, and its last chunk (the one with `FinishReason`) carries `ChatStreamChunk.Usage` — the server's token counts, reasoning included (0.79.0+; null on the ONNX path). The non-streaming `GenerateChatWithToolsAsync` (0.66.0+) always carries them as `ChatCompletionResult.Reasoning`, next to `ChatCompletionResult.Usage` (the server's `prompt_tokens` / `completion_tokens`), so a bridge can show or drop the reasoning itself — and an empty `Content` with `FinishReason == "length"` is explainable (the budget went to reasoning; see `ThinkingMode.Off` for a tight budget).

**Thinking + tool calling:** When `Thinking = ThinkingMode.On` and tools are provided, the Gemma 4 tool prompt fragment (see note above) is automatically reduced to compact required-params hints. This avoids doubling the tool schema (Jinja2 structured schema + text fragment) in the system prompt, which would increase context pressure on small models.

> `Gemma4ChatFormatter.GetThinkingToken()` returns `"<|think|>"` — used by orchestration layers that inject the thinking activation token programmatically.

> For DeepSeek R1's `<think>...</think>` tag format, see the section below.

### Reasoning Model Support (DeepSeek R1)

For reasoning models like DeepSeek R1 that output `<think>...</think>` tags:

```csharp
await using var model = await LocalGenerator.LoadAsync("unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF");

// Option 1: Filter reasoning tokens (only show final answer)
var options = new GenerationOptions
{
    FilterReasoningTokens = true
};

await foreach (var token in model.GenerateChatAsync(messages, options))
{
    Console.Write(token); // Reasoning content is filtered out
}

// Option 2: Extract reasoning separately
var result = await model.GenerateChatWithReasoningAsync(messages);
Console.WriteLine($"Answer: {result.Response}");
Console.WriteLine($"Reasoning: {result.Reasoning}");
```

Supported reasoning tag formats:
- `<think>...</think>` (DeepSeek R1)
- `<｜begin▁of▁thinking｜>...<｜end▁of▁thinking｜>` (DeepSeek native format)

### Supported Chat Formats

The library auto-detects chat format from model filenames:

| Format | Models | Notes |
|--------|--------|-------|
| Llama 3 | Llama-3, Llama-3.1, Llama-3.2, CodeLlama | |
| ChatML | Qwen, Yi, InternLM, OpenChat | |
| Gemma | Gemma, Gemma-2 | system → user mapping |
| **Gemma 4** | Gemma 4 (E2B/E4B/26B/31B) | **Native system role** (`<start_of_turn>system`) |
| Phi-3 | Phi-3, Phi-3.5, Phi-4 | |
| Mistral | Mistral, Mixtral | |
| EXAONE | EXAONE | |
| DeepSeek | DeepSeek, DeepSeek-R1 | |
| Vicuna | Vicuna | |
| Zephyr | Zephyr | |

The detector distinguishes Gemma 4 (e.g., `gemma-4-E4B-it-...gguf`) from earlier Gemma generations and routes them to `Gemma4ChatFormatter`, which preserves the system role natively instead of mapping it to user.

### Model Information

```csharp
await using var model = await LocalGenerator.LoadAsync("gguf:auto");

var info = model.GetModelInfo();

Console.WriteLine($"Model: {info.ModelId}");
Console.WriteLine($"Path: {info.ModelPath}");
Console.WriteLine($"Context: {info.MaxContextLength}");
Console.WriteLine($"Format: {info.ChatFormat}");
Console.WriteLine($"Provider: {info.ExecutionProvider}");  // "llama-server-Vulkan"

// Partial GPU offload stats (null when all layers fit in VRAM)
if (info.GpuLayers.HasValue)
{
    Console.WriteLine($"GPU layers: {info.GpuLayers}/{info.TotalLayers}");
    Console.WriteLine($"VRAM: {info.EstimatedVramBytes / 1_073_741_824.0:F1} GB");
    Console.WriteLine($"RAM:  {info.EstimatedRamBytes / 1_073_741_824.0:F1} GB");
}
```

### Speed compared with llama-server started by hand

The same file on the same llama-server binary: through `LocalGenerator`, and on a server started with only the model, the
context and `-ngl 99`, called over HTTP. Medians of 24 prompts, 128 tokens each, temperature 0, by turns (RTX 4060 Laptop
8 GB, Windows, llama-server b13368, 2026-12-24).

| Model | Path | First token | Tokens per second |
|---|---|---|---|
| Qwen3.5 4B `Q4_K_M` | `LocalGenerator` | 84 ms | 60.9 |
| | by hand, the same sampling values | 77 ms | 62.1 |
| | by hand, only the temperature set | 70 ms | 67.4 |
| Index-Translate 2B `Q4_K_M` | `LocalGenerator` | 56 ms | 112.3 |
| | by hand, the same sampling values | 39 ms | 117.4 |
| | by hand, only the temperature set | 38 ms | 138.1 |

- With the same sampling values `LocalGenerator` is 2 to 4% slower per token and 7 to 17 ms later with the first one.
- The larger part of the difference is the default `RepetitionPenalty = 1.1`, which llama-server applies to the whole
  vocabulary for every token; its own default is off. Set `RepetitionPenalty = 1.0f` when the model does not need it.

To measure your own model: `generator-direct` in [`benchmark/`](../benchmark/README.md).

### GGUF vs ONNX

| Feature | GGUF (llama-server) | ONNX (GenAI) |
|---------|---------------------|--------------|
| Model availability | Extensive | Limited |
| Quantization options | Many (Q2-Q8) | FP16, INT4 |
| Setup complexity | Simple | Simple |
| GPU support | CUDA, Vulkan, Metal, ROCm | CUDA, CoreML |
| Server pooling | Yes (reuses servers) | N/A |
| Memory efficiency | Good | Good |
| Inference speed | Fast | Fast |

## Known Issues

### Qwen3 Thinking Mode Enabled by Default

Several Qwen3/3.5/3.6 models (`gguf:basic`, `gguf:advanced`, `gguf:qwen3.6-35b-a3b-q4_k_m`) have thinking mode enabled by default, causing `<think>...</think>` blocks to appear in all responses. This is tagged with `GgufModelKnownIssues.ThinkingEnabledByDefault`.

To suppress think blocks, set `FilterReasoningTokens = true`:

```csharp
await using var model = await LocalGenerator.LoadAsync("gguf:basic");

var options = new GenerationOptions { FilterReasoningTokens = true };
await foreach (var token in model.GenerateChatAsync(messages, options))
{
    Console.Write(token); // Think blocks are filtered out
}
```

**A thinking model spends `MaxTokens` on its reasoning first.** The reasoning counts against the limit, and a reply that is cut while the model is still reasoning has no visible text: a short structured answer takes about 4,000 tokens with thinking on (measured on Qwen 3.5 4B and 9B), and with a `MaxTokens` of a few hundred the call returns an empty reply whose finish reason is `length`. Give a thinking model a limit that holds its reasoning and its answer, or turn thinking off (`Thinking = ThinkingMode.Off`) when the answer is short.

To check whether a model has this issue programmatically:

```csharp
using LMSupply.Generator.Gguf;

var info = GgufModelRegistry.Resolve("gguf:basic");
bool thinkingOn = info?.KnownIssues.Contains(GgufModelKnownIssues.ThinkingEnabledByDefault) == true;
```

### ONNX GenAI Memory Leak Warnings

When using ONNX models, you may see stderr warnings like:

```
OGA Error: 1 instances of struct Generators::Model were leaked.
OGA Error: 1 instances of struct Generators::Tokenizer were leaked.
```

**This is a known upstream issue** in Microsoft's ONNX Runtime GenAI library, historically most visible on the DirectML backend (no longer shipped). The warnings indicate internal resource tracking but **do not affect functionality**.

**Relevant upstream issues:**
- [microsoft/onnxruntime-genai#590](https://github.com/microsoft/onnxruntime-genai/issues/590) - Memory leak during back-to-back inferences
- [microsoft/onnxruntime-genai#1677](https://github.com/microsoft/onnxruntime-genai/issues/1677) - Memory Leak on CUDA

**Workarounds:**
1. The warnings can be safely ignored for most use cases
2. For long-running applications, consider periodic process restarts
3. GGUF models (via llama-server) do not exhibit this issue

**Status:** Tracking upstream fixes. LMSupply will update when OGA releases a fix.

## Requirements

- .NET 10.0+
- ONNX Runtime GenAI 0.7+ (for ONNX models)
- llama-server (auto-downloaded for GGUF models)
- Windows, Linux, or macOS

## License

MIT License
