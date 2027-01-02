# LMSupply.Llama

Shared llama-server management for GGUF model support in LMSupply.

## Overview

`LMSupply.Llama` provides centralized management of [llama-server](https://github.com/ggml-org/llama.cpp) for GGUF model support across LMSupply packages (Generator, Embedder, Reranker).

This package follows LMSupply's on-demand philosophy: native binaries are downloaded only when first needed, with automatic GPU backend detection and fallback.

## Architecture

LMSupply.Llama uses llama-server as a unified backend for all GGUF operations:

```
LMSupply.Llama/Server/
├── LlamaServerDownloader.cs   - Downloads binaries from GitHub releases
├── LlamaServerPool.cs         - Manages server instance pooling
├── LlamaServerProcess.cs      - Server process lifecycle management
├── LlamaServerClient.cs       - HTTP client for API calls
└── LlamaServerStateManager.cs - Server state and health tracking
```

### Server Modes

llama-server operates in different modes depending on the use case:

| Mode | Flag | Use Case | Consumer Package |
|------|------|----------|------------------|
| Generation | (default) | Text generation | LMSupply.Generator |
| Embedding | `--embedding` | Vector embeddings | LMSupply.Embedder |
| Reranking | `--embedding --pooling rank` | Document reranking | LMSupply.Reranker |

## Features

- **On-demand binary download**: Native binaries downloaded on first use from GitHub releases
- **Automatic backend selection**: Detects hardware and selects optimal GPU backend
- **Fallback chain**: a GPU backend the llama.cpp release has no build for is replaced by the Vulkan build, then by the CPU build. A GPU with too little free memory gets fewer layers, then the CPU
- **Cross-platform**: Windows, Linux, macOS (including Apple Silicon)
- **Server pooling**: Efficient server instance reuse across multiple requests
- **Mode-aware pooling**: Separate server instances for generation, embedding, and reranking
- **Server output kept for diagnosis**: `LlamaServerProcess.RecentLog` holds the last 200 lines the server wrote (stderr and stdout), still readable after it exits — read it with `ExitCode` when a server dies mid-request; `Info.StartupLog` is the complete log up to readiness
- **Keyed by default**: each launched server requires its own random key (`LlamaServerProcess.ApiKey`, passed through the environment, never the command line) and every request LMSupply sends carries it, so other processes and users on the same machine cannot call it. A host calling `Info.BaseUrl` with its own client sends `Authorization: Bearer <ApiKey>`; `LlamaServerConfig.RequireApiKey = false` turns it off
- **A dead server is named in the failure**: a request that fails because the server exited throws `InferenceBackendExitedException` (`ExitCode`, `RecentLog`) instead of a bare transport error
- **A server that cannot compute is replaced**: after `Compute error.` (`InferenceBackendException`; most often another process took the GPU's memory) the next call on the model stops the server and starts a new one, as it does for a server that exited

## Supported Backends

| Backend | Platform | Hardware |
|---------|----------|----------|
| `Cuda12/13` | Windows/Linux | NVIDIA GPU with CUDA 12.x/13.x |
| `Vulkan` | Windows/Linux | AMD/Intel/NVIDIA GPU |
| `Metal` | macOS | Apple Silicon (M1/M2/M3/M4) |
| `Hip` | Windows/Linux | AMD ROCm (llama.cpp releases carry no Linux build since b13469: Linux gets the Vulkan build) |
| `Cpu` | All | CPU with AVX2/AVX512 optimization |

## Backend Selection

Under `ExecutionProvider.Auto` the backend is chosen by `LlamaBackendSelector` (one shared
implementation used by the generator, embedder, and reranker). Vendor decides the GPU backend:

```
macOS (Apple):       Metal
NVIDIA GPU:          CUDA 12
AMD GPU:             Hip (Linux) / Vulkan (Windows)
Intel GPU:           Vulkan (modern: Iris/Arc/Xe/UHD)  |  CPU (legacy HD Graphics)
Other Direct3D 12 GPU: Vulkan
No GPU:              CPU
```

**VRAM-budget gate.** A dedicated-VRAM GPU backend is demoted to **CPU** when the VRAM budget is too
small for any meaningful offload (`< LlamaBackendSelector.MinVramForGpuOffloadBytes`, 2 GB) — this
avoids downloading/initializing a GPU binary that would offload zero layers. **Integrated GPUs**
(Intel Iris Xe, AMD APUs — detected via `GpuInfo.IsIntegrated`) are routed to CPU regardless of their
unreliable reported dedicated-VRAM size. Metal is exempt (Apple unified memory). An explicit GPU pin
(`Cuda`/`CoreML`) is honored and never demoted; set `LMSUPPLY_VRAM_BUDGET_MB` to force a
budget and keep a GPU backend on an integrated/low-VRAM machine.

## Usage

### Generator (Text Generation)

Generator GGUF models use llama-server in default generation mode:

```csharp
using LMSupply.Generator;

// llama-server is automatically downloaded and started
await using var model = await LocalGenerator.LoadAsync("gguf:default");

// Server pooling: same model reuses existing server instance
await using var model2 = await LocalGenerator.LoadAsync("gguf:default");

// Generate text
await foreach (var token in model.GenerateAsync("Hello!"))
{
    Console.Write(token);
}
```

### Embedder (Vector Embeddings)

Embedder GGUF models use llama-server with `--embedding` flag:

```csharp
using LMSupply.Embedder;

// llama-server is automatically started in embedding mode
await using var model = await LocalEmbedder.LoadAsync("nomic-ai/nomic-embed-text-v1.5-GGUF");

// Generate embeddings
float[] embedding = await model.EmbedAsync("Hello!");
float[][] embeddings = await model.EmbedAsync(new[] { "Text 1", "Text 2" });
```

### Reranker (Document Ranking)

Reranker GGUF models use llama-server with `--embedding --pooling rank`:

```csharp
using LMSupply.Reranker;

// llama-server is automatically started in reranking mode
await using var model = await LocalReranker.LoadAsync("gguf:gpustack/bge-reranker-v2-m3-GGUF");

// Rerank documents
var results = await model.RerankAsync(
    "What is machine learning?",
    new[] { "ML is a subset of AI...", "Weather is sunny today..." }
);
```

## Server Pooling

The llama-server backend uses intelligent server pooling:

- **Shared instances**: Same model + mode reuses existing server
- **Mode isolation**: Generation, embedding, and reranking use separate servers
- **Automatic cleanup**: Idle servers are stopped after timeout
- **Health monitoring**: Unhealthy servers are restarted
- **Resource management**: Memory-aware server allocation

Pool key format: `{modelPath}|{backend}|{contextSize}|{mode}`

## Advanced Configuration

### LlamaOptions (Generator)

`LlamaOptions` provides fine-grained control over llama-server behavior:

```csharp
using LMSupply.Generator;

var options = new GeneratorOptions
{
    LlamaOptions = new LlamaOptions
    {
        // GPU layers (-1 = all, 0 = CPU only)
        GpuLayerCount = -1,

        // KV cache quantization (reduces VRAM usage by 50-75%)
        TypeK = KvCacheQuantizationType.Q8_0,
        TypeV = KvCacheQuantizationType.Q8_0,

        // Memory options
        UseMemoryMap = true,
        UseMemoryLock = false,

        // Multi-GPU
        MainGpu = 0,

        // Performance
        FlashAttention = true,
        BatchSize = 2048,
        UBatchSize = 512,

        // Startup wait (see below) — both optional
        StartupStallTimeout = TimeSpan.FromMinutes(3),
        StartupTimeout = TimeSpan.FromMinutes(15),

        // Per-request limit (see below) — optional
        RequestTimeout = TimeSpan.FromMinutes(20)
    }
};

await using var model = await LocalGenerator.LoadAsync("gguf:default", options);
```

### Startup wait — progress-based, not a fixed deadline

How long a legitimate llama-server start takes depends on the model size and the disk: a 4 GB model
read through mmap from a cold page cache takes minutes on a shared CI runner or a laptop HDD, and the
process is busy the whole time. A fixed deadline cannot tell that from a hung process, so the wait
watches the process instead:

- **`StartupStallTimeout`** (default **120 s**) — the working limit. It restarts on any observable
  activity: a new stderr line, a new working-set high-water mark (pages being faulted in during the
  load), or CPU time consumed (context creation and warm-up). Only a process that shows none of the
  three for the whole window is declared stuck. stderr alone is not enough — the tensor load emits no
  line-delimited output, so the stream is silent for the entire read.
- **`StartupTimeout`** (default **10 min**) — the absolute cap, counted from launch regardless of
  activity. It only bounds a process that keeps showing activity without ever answering `/health`.
  Must be at least `StartupStallTimeout`.

Both are exposed on `LlamaOptions` for the generator and default from `LlamaServerConfig` for the
embedder and reranker. When the wait gives up, the exception says which limit fired and what the
process looked like (elapsed, seconds since the last activity, working set, CPU time) ahead of the
captured stderr.

### Request timeout — one completion, not the whole session

**`RequestTimeout`** (default **5 min**) bounds a single request to the running server: a whole
non-streamed completion — every round of a tool-calling loop is one — or a streamed one until the server starts
answering. The default is already above HttpClient's 100 s, but a CPU-only machine answering a tool round
whose prompt has grown with earlier tool results can take longer; raise it there, or pass
`Timeout.InfiniteTimeSpan` for no limit. Expiry throws `TaskCanceledException` with an inner
`TimeoutException`; your own cancellation token still throws a plain `OperationCanceledException`.

The limit belongs to the load that set it. Loads of the same model share one server process, and each
keeps its own limit. Setting only `RequestTimeout` (or any other single `LlamaOptions` property) keeps
the VRAM-based GPU offload fit: an unset `GpuLayerCount` means "all layers, as many as fit", the same
as `-1`.

`UseMemoryMap` / `UseMemoryLock` are passed as `--load-mode` (`mmap` | `none` | `mlock` = mmap + lock)
on llama-server b10105 and later, where the old `--mmap`/`--no-mmap`/`--mlock` flags are deprecated;
older builds, and binaries of unknown build (a consumer-provisioned path), keep the legacy flags.

`Threads` is left to llama-server's own detection by default — it counts physical cores and skips SMT
siblings and efficiency cores, which is the better choice on real hardware. A virtual machine can
under-report its topology (a 4-vCPU CI runner has been seen start with `n_threads = 1`); when you
know the host, set `Threads` explicitly, e.g. `Environment.ProcessorCount`.

### KV Cache Quantization

Quantizing the KV cache can significantly reduce VRAM usage:

| Type | Memory Savings | Quality Impact |
|------|----------------|----------------|
| `F16` (default) | 0% | None |
| `Q8_0` | ~50% | Minimal |
| `Q4_0` | ~75% | Noticeable |
| `F32` | -100% (doubles) | Maximum quality |

### Sampling Parameters

`GenerationOptions` provides comprehensive sampling control:

```csharp
var genOpts = new GenerationOptions
{
    Temperature = 0.7f,
    TopP = 0.9f,
    TopK = 50,
    MinP = 0.05f,
    RepetitionPenalty = 1.1f,
    FrequencyPenalty = 0.0f,
    PresencePenalty = 0.0f,
    Seed = 42
};

await foreach (var token in model.GenerateAsync("Hello!", genOpts))
{
    Console.Write(token);
}
```

### Grammar Constraints

Constrain output to match specific patterns:

```csharp
// GBNF grammar for yes/no answers
var options = new GenerationOptions
{
    Grammar = "root ::= (\"yes\" | \"no\")"
};

// JSON schema constraint
var jsonOptions = new GenerationOptions
{
    JsonSchema = """
    {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    }
    """
};
```

`JsonSchema` is a JSON **string**. It is parsed to an object and sent to llama-server via the
OpenAI-compatible `response_format` (chat endpoint) or the native root `json_schema` field (raw
completion) — never as a quoted string, which the server rejects with HTTP 400. Notes:

- **`Grammar` and `JsonSchema` are mutually exclusive.** llama-server rejects a request that carries
  both, so setting both throws `ArgumentException` at request time.
- An unparseable `JsonSchema` string throws `ArgumentException` (with the JSON error) instead of
  producing an opaque HTTP 400.
- The ONNX backend does not constrain output to the schema.

### Hardware-Optimized Defaults

`LlamaOptions.GetOptimalForHardware()` automatically configures based on your system:

| Hardware Tier | GPU Layers | Batch Size | KV Cache | Flash Attention |
|---------------|------------|------------|----------|-----------------|
| Ultra (32GB+ VRAM) | All | 4096 | Q8_0 | On (NVIDIA compute 7.0+, Apple Silicon); else server decides |
| High (12-32GB VRAM) | All | 2048 | Q8_0 | On (NVIDIA compute 7.0+, Apple Silicon); else server decides |
| Medium (6-12GB VRAM) | All | 1024 | Q4_0 | Server decides |
| Low (< 6GB or CPU) | 0 | 512 | F16 | Server decides |

"Server decides" leaves `FlashAttention` unset, so llama-server's `auto` chooses per device. `false` turns it off, which a quantized V cache cannot run without.

```csharp
var options = new GeneratorOptions
{
    LlamaOptions = LlamaOptions.GetOptimalForHardware()
};
```

## Consumer Packages

The following packages use LMSupply.Llama for GGUF support:

| Package | Server Mode | Use Case |
|---------|-------------|----------|
| **LMSupply.Generator** | Generation | GGUF language models (Llama, Qwen, etc.) |
| **LMSupply.Embedder** | Embedding | GGUF embedding models (nomic-embed, etc.) |
| **LMSupply.Reranker** | Reranking | GGUF reranker models (bge-reranker, etc.) |

## Troubleshooting

### Server download failed

- Check network access to GitHub releases
- **"GitHub API rate limit exhausted"**: the release lookup uses the GitHub API, which allows an unauthenticated
  client 60 requests an hour per IP address (a CI runner or a shared office address runs out). The message gives the
  reset time. Set `GITHUB_TOKEN` (or `GH_TOKEN`) to raise the limit — it is sent to the GitHub API only, never with the
  build download — or pin a build that is already in the cache (`LlamaServerUpdateOptions.PinnedVersion`).
- Verify cache directory permissions
- On a machine without network, pin a build already in the cache (`LlamaServerUpdateOptions.PinnedVersion`) or point
  at a binary you ship (`LlamaServerUpdateOptions.ServerBinaryPath`); neither looks for a newer build

### `llama-server bNNNN is below b8146, the oldest build no published llama.cpp security advisory affects`

A build older than `LlamaServerVersionRequirements.MinimumSecureBuild` is not run. When nothing is pinned and
downloads are allowed, the latest build replaces it on its own; this error comes when it cannot:

- a `PinnedVersion`, or a `ServerBinaryPath` whose build reads (or is declared) as older — pin or ship a newer build;
- a load with downloads disabled whose cached build is older — load once with downloads allowed (until then the server
  reads as not cached, so a check of what is available offline says no);
- downloads allowed, but the latest build could not be fetched (GitHub unreachable) — try again once it is;
- a rollback whose previous builds are all older — it fails rather than return to one.

`LlamaServerUpdateOptions.AllowVulnerableBuild = true` runs such a build anyway and traces a warning each time it is
acquired. A binary whose build cannot be read is run as before.

### Server won't start

- Check if port is already in use (servers use random available ports)
- Verify model file exists and is valid GGUF
- Check system logs for GPU driver issues

### `Gemma4Assistant requires ctx_other to be set` on load

This means a speculative-decoding draft/assistant companion file (an `mtp-*`-prefixed GGUF) was
loaded as the main model instead of a standalone chat model — those files are not usable on their
own and this specific architecture crashes llama.cpp's automatic memory fitting on load (a
confirmed, unresolved upstream bug: `ggml-org/llama.cpp#24343`). `GgufModelDownloader` excludes
`mmproj-*`/`mtp-*`/`dflash-*` companion files from selection (`IsCompanionFile`) as of v0.40.2 —
if you hit this on a registry alias, the registry's `DefaultFile` may not match what the backing
HuggingFace repo actually publishes; verify against the repo's file listing before reporting.

### GPU not detected

- Install appropriate GPU drivers
- For CUDA: Ensure NVIDIA drivers are installed
- For Vulkan: Install Vulkan runtime
- For Metal: macOS 11+ required

### Force CPU backend

```csharp
var options = new GeneratorOptions { Provider = ExecutionProvider.Cpu };
await using var model = await LocalGenerator.LoadAsync("gguf:default", options);
```

### Clear Cache

Delete cached binaries to force re-download:

```bash
# Windows
del /s /q %LOCALAPPDATA%\LMSupply\cache\llama-server

# Linux/macOS
rm -rf ~/.local/share/LMSupply/cache/llama-server
```

## Version Information

- **llama-server**: Downloaded from [llama.cpp GitHub releases](https://github.com/ggml-org/llama.cpp/releases)
- Binaries are versioned and cached by build number (tag format: `b<NNNN>`, e.g., `b8672`)
- **"Latest" resolution** (v0.58.0+): llama.cpp's stable line is its versioned releases (`vX.Y.Z`), whose
  single asset `nightly-tag.txt` names the build they were cut from; the per-commit `b<NNNN>` build
  releases carry the binaries and are marked prerelease. By default `LlamaServerDownloader` reads
  `releases/latest`, follows `nightly-tag.txt` to the build it names, and downloads that build. If the
  pointer is missing it falls back to the newest build release with assets. Set
  `LlamaServerUpdateOptions.IncludePrerelease = true` to follow the newest build release directly.
  Whichever path is taken, the resolved version is always a build tag — `PinnedVersion` may name either
  form (`"b10809"` or `"v0.4.0"`) and is normalized the same way.
- **When a newer build is picked up**: by default a load starts on the cached build and a newer one is
  downloaded in the background (`AutoDownloadUpdates`) for a later load. Set
  `LlamaServerUpdateOptions.UpdateOnWarmup = true` to have each load check first and start on the newest
  build — the load then waits for the check (each GitHub request bounded by `ApiTimeout`) and for any
  download. A pinned version or an external binary is never updated either way.

### Minimum Version Requirements

`LlamaServerVersionRequirements` validates that the installed llama-server is new enough for the model architecture being loaded. Requirements are keyed by chat format name and checked at model load time.

| Chat Format | Minimum Build | Reason |
|-------------|---------------|--------|
| `gemma4` | `b8672` | Native Gemma 4 architecture support (GGUF metadata auto-detect) |
| `decisions` | `b11361` | Native decision models: the `/v1/systemone` endpoint |
| `decisions-clef` | `b11371` | The `clef` decision model type |
| `decisions-nemotron` | `b13263` | The `nvidia-nemotron-decision` decision model type |
| `decisions-clef2` | `b13298` | The `clef2` architecture |

#### Auto-upgrade retry (v0.34.1+)

Before throwing, `LlamaServerGeneratorModel.CreateAsync` calls `CheckAndApplyUpdateAsync` automatically when the cached binary fails the minimum-build check. This means **you no longer need to manually delete the cache** in most cases:

1. LoadAsync detects cached version is too old via `LlamaServerVersionRequirements.MeetsMinimum(serverVersion, chatFormatName)`
2. `CheckAndApplyUpdateAsync` downloads the latest stable release and replaces the cached binary
3. `Validate` is then called on the new version — throws `InferenceBackendVersionException` (`ActualVersion`, `MinimumVersion`) only if the upgrade itself fails or the new version still doesn't meet the requirement

```
llama-server b7898 is too old for gemma4 models. Minimum required: b8672.
Without a pin the latest stable llama.cpp release is used, which can be older than that: set
LlamaServerUpdateOptions.PinnedVersion to b8672 or newer, or ServerBinaryPath to such a build.
```

The error message above is only reached if the auto-upgrade path also fails, or if the latest stable release is itself older than
the model needs: llama.cpp's stable releases trail its builds, so a model type added recently needs a pinned build for a while. Validation degrades gracefully — if the version string can't be parsed (non-standard builds), model loading proceeds without error.

**With a pinned version** (`GeneratorOptions.ServerUpdateOptions.PinnedVersion`, see [README](../src/LMSupply.Generator/README.md#pinning-or-pre-provisioning-the-llama-server-binary)), the auto-upgrade retry above is intentionally a no-op — a pin must never be silently exceeded. If the pinned build is too old for the model, load fails with the same error; the fix is to pin a newer build, not to delete the cache (deleting it just re-downloads the same pinned version).

#### Public API

`LlamaServerVersionRequirements` exposes four public members:

| Member | Description |
|--------|-------------|
| `ParseBuildNumber(string? version)` | Parses the build number from a version tag (e.g., `"b8672"` → `8672`). Returns `null` if unparseable. |
| `GetMinimumBuild(string chatFormatName)` | Returns the minimum build number for a given chat format name, or `null` if none required. |
| `MeetsMinimum(string? serverVersion, string chatFormatName)` | Returns `true` if the server version satisfies the minimum for the format. Returns `true` on unparseable version (graceful degradation). |
| `Validate(string? serverVersion, string chatFormatName)` | Throws `InvalidOperationException` if the version is too old; silently passes on unparseable version. |

```csharp
// Check programmatically before loading
bool ok = LlamaServerVersionRequirements.MeetsMinimum(serverVersion, "gemma4");
if (!ok)
{
    Console.WriteLine("Cached llama-server is too old; will auto-upgrade on next LoadAsync.");
}
```

## Split GGUF Downloads

Some large models are distributed as multiple shards using the `-NNNNN-of-NNNNN.gguf` naming convention (e.g., Qwen 3.5 122B comes as 3 parts in a `Q4_K_M/` subfolder). The `GgufModelDownloader` handles this automatically:

- Models in the registry declare `ShardCount` and point `DefaultFile` at the first shard
- All shards are fetched sequentially with progress reporting per shard
- llama-server is started with the first shard path and auto-loads the remaining parts from the same directory
