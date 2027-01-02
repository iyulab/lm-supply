# Troubleshooting Guide

Common issues and solutions when using LMSupply.

---

## 1. Installation Issues

### 1.1 Package Restore Fails

**Symptom:** NuGet restore fails with version conflicts.

**Solution:**
```bash
# Clear NuGet cache
dotnet nuget locals all --clear

# Restore again
dotnet restore
```

### 1.2 ONNX Runtime Conflicts

**Symptom:** DLL conflicts or "assembly not found" errors.

**Cause:** Multiple ONNX Runtime packages installed.

**Solution:**
```bash
# Remove conflicting packages
dotnet remove package Microsoft.ML.OnnxRuntime
dotnet remove package Microsoft.ML.OnnxRuntime.Gpu
dotnet remove package Microsoft.ML.OnnxRuntime.DirectML

# LMSupply manages ONNX Runtime automatically
```

---

## 2. Model Loading Issues

### 2.1 ModelNotFoundException

**Symptom:**
```
ModelNotFoundException: Model 'invalid-model' not found
```

**Causes:**
- A typo, or an alias that was retired: the exception is an `UnknownModelException`, and its `Replacement` is the name that took a retired alias's place
- Invalid HuggingFace ID
- The model is not cached and `DisableAutoDownload` is on

**Solution:**
```csharp
// Use built-in aliases
await LocalEmbedder.LoadAsync("default");  // or "entry", "basic", "auto"

// Or use full HuggingFace ID
await LocalEmbedder.LoadAsync("BAAI/bge-base-en-v1.5");
```

### 2.2 Download Failures

**Symptom:** Model download hangs or fails.

**Causes:**
- Network issues
- HuggingFace Hub unavailable
- Firewall blocking

**Solutions:**
```csharp
// 1. Use progress callback to monitor
var progress = new Progress<DownloadProgress>(p =>
    Console.WriteLine($"{p.OverallPercentComplete:F0}%"));

await LocalEmbedder.LoadAsync("default", progress: progress);

// 2. Set custom timeout via HttpClient
// (Advanced: Configure in custom cache directory)

// 3. Pre-download models
// Models are cached in the Hugging Face cache: HF_HUB_CACHE, else ~/.cache/huggingface/hub
```

**Interrupted downloads resume.** A download that stops part-way (network drop, process exit, sleep)
leaves a `<file>.part` in the cache; the next load continues from that offset with an HTTP range
request instead of starting over. A download is only accepted as the file when it is as long as the
server announced and as the repository listing says — a body that ends early is retried, and a cached
file whose length differs from the listing is discarded and fetched again. Where the source publishes a hash (model
weights, llama-server builds, runtime packages) the content must have it too: otherwise the file is deleted and the
load throws `DownloadIntegrityException` with both hashes. When that repeats, look for a proxy or a security product
that rewrites downloads. So a model that once failed
with `[ErrorCode:InvalidProtobuf] Load model from ... failed:Protobuf parsing failed.` repairs itself on
the next load. (Before 0.65.1 a truncated file could be accepted as complete; delete that model's
directory under the cache to recover.)

### 2.3 ModelLoadException

**Symptom:**
```
ModelLoadException: Failed to load model
```

**Causes:**
- Corrupt model files
- Incompatible ONNX version
- Missing dependencies

**Solutions:**
```bash
# 1. Delete that model's cache entry and load it again (the cache is shared with other Hugging Face tools,
#    so delete one model, not the whole folder; CacheManager.DeleteModel(cacheDir, "<org>/<name>") does the same)
rm -rf ~/.cache/huggingface/hub/models--<org>--<name>/

# 2. Check disk space
df -h ~/.cache/

# 3. Verify ONNX Runtime compatibility
```

---

## 3. GPU Issues

### 3.1 CUDA Not Detected

**Symptom:** Model runs on CPU despite NVIDIA GPU.

**Diagnostic:**
```csharp
var profile = HardwareProfile.Current;
Console.WriteLine($"GPU: {profile.GpuInfo.DeviceName}");
Console.WriteLine($"Vendor: {profile.GpuInfo.Vendor}");
Console.WriteLine($"VRAM: {profile.GpuMemoryGB:F1} GB");
Console.WriteLine($"Provider: {profile.RecommendedProvider}");
```

**Causes & Solutions:**

| Cause | Solution |
|-------|----------|
| Driver supports only CUDA 12 | ONNX Runtime's GPU build (1.27 and later) needs CUDA 13: update to a driver whose `nvidia-smi` shows «CUDA Version: 13.x» |
| CUDA 13 runtime or cuDNN 9 not installed | Install the CUDA 13 runtime (cuBLAS) and cuDNN 9 for CUDA 13 — LMSupply downloads ONNX Runtime, not these (GGUF models need neither) |
| Low VRAM | Need 4GB+ for CUDA selection |
| WSL2 | Ensure CUDA WSL support is enabled |

### 3.2 `NotSupportedException: The DirectML execution provider is not available`

**Cause:** a setting asks for DirectML (`"directml"`, or the value 2 that `ExecutionProvider.DirectML` had before it
was removed in 0.111.0). Since 0.67.0 no build can provision it — ONNX
Runtime 1.25+ ships no DirectML provider and the `Microsoft.ML.OnnxRuntime.DirectML` package line ends
at 1.24.4.

**Solutions:**
1. Use `ExecutionProvider.Auto` — CUDA / CoreML / CPU for ONNX sessions, Vulkan for llama-server on AMD/Intel GPUs —
   or `ExecutionProvider.OpenVino` for ONNX sessions on an Intel GPU
2. Or pin `ExecutionProvider.Cpu`

**Symptom:** ONNX-backed modules run on CPU on a Windows machine with an AMD/Intel GPU. This is
expected on 0.67.0+ under `Auto` (on an Intel GPU, select `ExecutionProvider.OpenVino` — see
[GPU_PROVIDERS.md](GPU_PROVIDERS.md#32-amd--intel-gpus)); the library says so once per process in `Trace`
(`[ExecutionProvider] A Direct3D 12 capable GPU was detected ... ONNX sessions run on CPU`).

### 3.3 Out of Memory (OOM)

**Symptom:**
```
OutOfMemoryException or CUDA out of memory
```

**Solutions:**
```csharp
// 1. Use "auto" for hardware-appropriate model
await LocalEmbedder.LoadAsync("auto");

// 2. Use smaller model explicitly
await LocalEmbedder.LoadAsync("entry");

// 3. Load models sequentially, not simultaneously
await using (var embedder = await LocalEmbedder.LoadAsync("default"))
{
    // Use embedder
}
// VRAM freed before loading next model

await using (var generator = await LocalGenerator.LoadAsync("auto"))
{
    // Use generator
}

// 4. Force CPU for large models
var options = new GeneratorOptions { Provider = ExecutionProvider.Cpu };
await LocalGenerator.LoadAsync("auto", options);
```

---

## 4. Inference Issues

### 4.1 Slow First Inference

**Symptom:** First call is much slower than subsequent calls.

**Cause:** JIT compilation and GPU kernel initialization.

**Solution:**
```csharp
await using var model = await LocalEmbedder.LoadAsync("default");

// Warmup before production use
await model.WarmupAsync();

// Now inference is fast
var result = await model.EmbedAsync("text");
```

### 4.2 InferenceException

**Symptom:**
```
InferenceException: Runtime inference error
```

**Causes:**
- Invalid input
- Model corruption
- Resource exhaustion

**Solutions:**
```csharp
async Task<float[]> EmbedWithRetryAsync(IEmbeddingModel model, string text)
{
    // 1. Validate input
    if (string.IsNullOrWhiteSpace(text))
        throw new ArgumentException("Text cannot be empty");

    // 2. Check input length
    var info = model.GetModelInfo();
    if (info is not null && text.Length > info.MaxSequenceLength * 4)  // Rough estimate
        Console.WriteLine("Warning: Text may be truncated");

    // 3. Implement retry with backoff: two retries, then the exception propagates
    for (var retryCount = 0; ; retryCount++)
    {
        try
        {
            return await model.EmbedAsync(text);
        }
        catch (InferenceException) when (retryCount < 2)
        {
            await Task.Delay(100 * (retryCount + 1));
        }
    }
}
```

---

## 5. Platform-Specific Issues

### 5.1 Linux

**CUDA on Linux:**
```bash
# Check NVIDIA driver
nvidia-smi

# Verify CUDA compatibility
# Driver 450+ required
```

**Library loading issues:**
```bash
# Add to LD_LIBRARY_PATH if needed
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### 5.2 macOS

**Apple Silicon (M1/M2/M3):**
- CoreML is used automatically
- Ensure macOS 11.0+
- Rosetta 2 may affect performance for x64 binaries

**Intel Mac:**
- CPU is primary provider
- AMD GPU may use CoreML

### 5.3 Windows

**Long path issues:**
```powershell
# Enable long paths (requires admin)
reg add "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v "LongPathsEnabled" /t REG_DWORD /d 1 /f
```

**Smart App Control or another application-control policy refuses llama-server:**
- The load throws `InferenceBackendStartException` with `Stage` `RefusedByPolicy` (exit code `-1058471934`, `0xC0E90002`, when the
  process was created first). The llama-server builds LMSupply downloads come from the llama.cpp releases, which are not code-signed.
- Try once more: a refusal from a reputation check can be momentary.
- On a managed machine, allow the files in the policy. An application can ship a signed llama-server and name it with
  `LlamaServerUpdateOptions.ServerBinaryPath`.

**llama-server ends at once with exit code `-1073741515` (`0xC0000135`):**
- The load throws `InferenceBackendStartException` with `Stage` `MissingRuntime`: Windows did not find a library the server needs.
  The llama.cpp builds for Windows need the Visual C++ runtime and do not carry it; a new Windows may not have it.
- Install the [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe)
  ([arm64](https://aka.ms/vs/17/release/vc_redist.arm64.exe)). It needs administrator rights.
- An application can carry the runtime instead: `msvcp140.dll`, `vcruntime140.dll` and `vcruntime140_1.dll` from the
  redistributable folder of Visual Studio, in the application's own folder (`AppContext.BaseDirectory`). The server searches that
  folder after its own and the system's.
- When the runtime is installed, a file of the build is gone: look in the virus scanner's quarantine, and delete the
  `llama-server` folder of the cache so the build is downloaded again.

**Antivirus interference:**
- Add cache directory to exclusions: `%USERPROFILE%\.cache\lm-supply`

---

## 6. Common Error Messages

| Error | Likely Cause | Quick Fix |
|-------|--------------|-----------|
| `ModelNotFoundException` | Invalid model ID | Use built-in alias |
| `ModelLoadException` | Corrupt/missing files | Clear cache |
| `InferenceException` | Runtime error | Check input, retry |
| `OutOfMemoryException` | Insufficient VRAM | Use smaller model |
| `DllNotFoundException` | Missing native lib | Reinstall package |
| `TimeoutException` | Network issue | Check connectivity |

---

## 7. Diagnostic Checklist

When reporting issues, collect this information:

```csharp
// Hardware info
var profile = HardwareProfile.Current;
Console.WriteLine($"OS: {Environment.OSVersion}");
Console.WriteLine($".NET: {Environment.Version}");
Console.WriteLine($"GPU: {profile.GpuInfo.DeviceName}");
Console.WriteLine($"GPU Vendor: {profile.GpuInfo.Vendor}");
Console.WriteLine($"GPU Memory: {profile.GpuMemoryGB:F1} GB");
Console.WriteLine($"System Memory: {profile.SystemMemoryGB:F1} GB");
Console.WriteLine($"Provider: {profile.RecommendedProvider}");
Console.WriteLine($"Tier: {profile.Tier}");
```

---

## 8. Getting Help

1. **Check this guide** for common solutions
2. **Search GitHub Issues**: [LMSupply Issues](https://github.com/iyulab/lm-supply/issues)
3. **Create new issue** with:
   - LMSupply version
   - .NET version
   - OS and hardware info
   - Minimal reproduction code
   - Full error message and stack trace
