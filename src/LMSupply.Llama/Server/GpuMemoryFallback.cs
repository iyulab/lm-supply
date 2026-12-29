using System.Diagnostics;
using LMSupply.Download;
using LMSupply.Exceptions;

namespace LMSupply.Llama.Server;

/// <summary>
/// Starts a model's server when the GPU has less free memory than the model needs — another program took it, or the
/// estimate was wrong. The start is tried again with less of the model on the GPU and, unless the caller asked for the
/// GPU by name, at the end on the CPU.
/// </summary>
internal static class GpuMemoryFallback
{
    /// <summary>
    /// Leases a server from the pool for <paramref name="config"/>; the lease's <see cref="ServerLease.Backend"/> says
    /// where it runs. See <see cref="StartAsync"/> for the retries.
    /// </summary>
    public static async Task<ServerLease> LeaseAsync(
        string serverPath,
        LlamaServerConfig config,
        LlamaServerBackend backend,
        ExecutionProvider provider,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
        => (await LeaseAsync(serverPath, config, backend, provider, layerCount: null, progress, cancellationToken).ConfigureAwait(false)).Lease;

    /// <summary>
    /// The same, stepping the GPU layers down from <paramref name="layerCount"/>, with the configuration the server
    /// was started with.
    /// </summary>
    public static Task<(ServerLease Lease, LlamaServerConfig Config)> LeaseAsync(
        string serverPath,
        LlamaServerConfig config,
        LlamaServerBackend backend,
        ExecutionProvider provider,
        int? layerCount,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        var reported = progress;
        return StartAsync(
            config,
            backend,
            provider,
            layerCount,
            (attempt, on) =>
            {
                // A retry is the same load: Loading is reported once.
                var report = reported;
                reported = null;
                return LlamaServerPool.Instance.LeaseAsync(serverPath, attempt, on, report, cancellationToken);
            },
            cancellationToken);
    }

    /// <summary>
    /// Runs <paramref name="start"/> until it does not run out of GPU memory. With a <paramref name="layerCount"/> the
    /// GPU layers go down by a quarter once and by half after that. Without one, and when no layer is left, the model
    /// runs on the CPU if <paramref name="provider"/> is <see cref="ExecutionProvider.Auto"/>; a GPU the caller named is
    /// not swapped for the CPU, so there the failure is thrown. A start on the CPU, and any other failure, is not tried again.
    /// </summary>
    internal static async Task<(TLease Lease, LlamaServerConfig Config)> StartAsync<TLease>(
        LlamaServerConfig config,
        LlamaServerBackend backend,
        ExecutionProvider provider,
        int? layerCount,
        Func<LlamaServerConfig, LlamaServerBackend, Task<TLease>> start,
        CancellationToken cancellationToken)
    {
        var steps = 0;
        while (true)
        {
            try
            {
                return (await start(config, backend).ConfigureAwait(false), config);
            }
            catch (Exception ex) when (backend != LlamaServerBackend.Cpu
                                       && !cancellationToken.IsCancellationRequested
                                       && IsOutOfGpuMemory(ex)
                                       && (provider == ExecutionProvider.Auto || NextLayers(config.GpuLayers, layerCount, steps) > 0))
            {
                var layers = NextLayers(config.GpuLayers, layerCount, steps++);
                Trace.TraceWarning(
                    $"[LlamaServer] The GPU has too little free memory for '{Path.GetFileName(config.ModelPath)}'; " +
                    (layers > 0 ? $"trying again with {layers} layers on it." : "running it on the CPU."));

                if (layers > 0)
                {
                    config = WithGpuLayers(config, layers);
                }
                else
                {
                    config = ForCpu(config);
                    backend = LlamaServerBackend.Cpu;
                }
            }
        }
    }

    /// <summary>The GPU layers of the next attempt; 0 for the CPU. A negative <paramref name="current"/> is every layer.</summary>
    internal static int NextLayers(int current, int? layerCount, int step)
    {
        if (layerCount is not { } all)
            return 0;

        var from = current < 0 ? all : Math.Min(current, all);
        return step == 0 ? from - Math.Max(1, from / 4) : from / 2;
    }

    /// <summary>
    /// Whether <paramref name="ex"/> is the GPU runtime out of memory: for a server that failed to start, in what it wrote
    /// while starting; otherwise in the message.
    /// </summary>
    internal static bool IsOutOfGpuMemory(Exception ex)
        => (ex is InferenceBackendStartException start && IsOutOfMemoryText(start.StartupLog)) || IsOutOfMemoryText(ex.Message);

    private static bool IsOutOfMemoryText(string text)
        => text.Contains("out of memory", StringComparison.OrdinalIgnoreCase)
           || text.Contains("CUDA_ERROR_OUT_OF_MEMORY", StringComparison.OrdinalIgnoreCase)
           || text.Contains("ErrorOutOfDeviceMemory", StringComparison.OrdinalIgnoreCase) // Vulkan
           || text.Contains("Could not allocate", StringComparison.Ordinal)
           || text.Contains("ggml_backend_cuda_buffer_type_alloc_buffer", StringComparison.Ordinal);

    /// <summary>
    /// <paramref name="source"/> with nothing on the GPU. No layers is not enough: a GPU build still keeps its compute
    /// buffers and an image projector there, so the devices are switched off. A draft model, which only makes
    /// generation faster, is left out: it would go to the GPU by itself.
    /// </summary>
    internal static LlamaServerConfig ForCpu(LlamaServerConfig source)
    {
        List<string> args = [.. source.AdditionalArgs ?? [], "--device", "none"];
        if (!string.IsNullOrEmpty(source.MultimodalProjector))
            args.Add("--no-mmproj-offload");

        return Copy(source, gpuLayers: 0, mainGpu: null, modelDraft: null, specType: source.ModelDraft is null ? source.SpecType : null, args);
    }

    /// <summary><paramref name="source"/> with another number of GPU layers.</summary>
    internal static LlamaServerConfig WithGpuLayers(LlamaServerConfig source, int gpuLayers)
        => Copy(source, gpuLayers, source.MainGpu, source.ModelDraft, source.SpecType, source.AdditionalArgs);

    // Every property is carried over; the clone completeness tests fail when a new one is not.
    private static LlamaServerConfig Copy(
        LlamaServerConfig source, int gpuLayers, int? mainGpu, string? modelDraft, string? specType, IReadOnlyList<string>? additionalArgs) => new()
    {
        ModelPath = source.ModelPath,
        Port = source.Port,
        ContextSize = source.ContextSize,
        GpuLayers = gpuLayers,
        BatchSize = source.BatchSize,
        UBatchSize = source.UBatchSize,
        Parallel = source.Parallel,
        PromptCacheLimitMiB = source.PromptCacheLimitMiB,
        FlashAttention = source.FlashAttention,
        CacheTypeK = source.CacheTypeK,
        CacheTypeV = source.CacheTypeV,
        UseMemoryMap = source.UseMemoryMap,
        UseMemoryLock = source.UseMemoryLock,
        MainGpu = mainGpu,
        RopeFreqBase = source.RopeFreqBase,
        RopeFreqScale = source.RopeFreqScale,
        SpecType = specType,
        ModelDraft = modelDraft,
        RopeScaling = source.RopeScaling,
        YarnOriginalContext = source.YarnOriginalContext,
        YarnExtensionFactor = source.YarnExtensionFactor,
        YarnAttentionFactor = source.YarnAttentionFactor,
        YarnBetaFast = source.YarnBetaFast,
        YarnBetaSlow = source.YarnBetaSlow,
        MultimodalProjector = source.MultimodalProjector,
        LoraPath = source.LoraPath,
        LoraScale = source.LoraScale,
        Mode = source.Mode,
        Pooling = source.Pooling,
        ServerVersion = source.ServerVersion,
        StartupTimeout = source.StartupTimeout,
        StartupStallTimeout = source.StartupStallTimeout,
        ShutdownTimeout = source.ShutdownTimeout,
        RequestTimeout = source.RequestTimeout,
        AdditionalArgs = additionalArgs,
        RequireApiKey = source.RequireApiKey,
        LaunchIdentity = source.LaunchIdentity
    };
}
