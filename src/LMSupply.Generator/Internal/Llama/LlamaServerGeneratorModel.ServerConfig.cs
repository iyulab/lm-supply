using LMSupply.Exceptions;
using System.Diagnostics;
using System.Globalization;
using LMSupply.Hardware;
using LMSupply.Llama.Server;
using LMSupply.Runtime;

namespace LMSupply.Generator.Internal.Llama;

internal sealed partial class LlamaServerGeneratorModel
{
    internal static int? ResolveAdjustedContextLength(int requestedContextLength, int effectiveContextLength)
        => effectiveContextLength != requestedContextLength ? effectiveContextLength : null;

    /// <summary>The most a context the caller did not choose asks for, whatever the model was trained to.</summary>
    internal const int DefaultContextCeiling = 32768;

    /// <summary>
    /// The context to ask llama-server for: the caller's <see cref="GeneratorOptions.MaxContextLength"/> when set;
    /// otherwise the model's trained length (GGUF <c>context_length</c>, 4096 when the file does not say) up to
    /// <see cref="DefaultContextCeiling"/>. Memory then bounds it on the backend used (VRAM on GPU, RAM on CPU).
    /// </summary>
    internal static int ResolveRequestedContextLength(int? explicitLength, int? trainedLength)
        => explicitLength ?? Math.Min(trainedLength is > 0 ? trainedLength.Value : 4096, DefaultContextCeiling);

    /// <summary>
    /// The largest context whose KV cache fits in half the machine's RAM after the weights, up to
    /// <paramref name="requestedContext"/> and never below 4096 (or the request, when smaller). Half, because RAM is
    /// shared with the host process and everything else on the machine; the KV cache is sized as llama.cpp sizes it
    /// when the file has attention metadata (<see cref="KvCacheGeometry"/>), else by a file-size heuristic.
    /// </summary>
    internal static int EstimateRamBoundContextLength(
        long modelFileSize,
        int requestedContext,
        GgufMetadata? ggufMetadata,
        string? cacheTypeK,
        string? cacheTypeV,
        int sequences,
        int ubatch,
        long systemMemoryBytes)
    {
        var floor = Math.Min(4096, requestedContext);
        if (systemMemoryBytes <= 0)
            return requestedContext;

        var budget = systemMemoryBytes / 2 - (long)(modelFileSize * 1.1);
        long kvBytesPerToken;
        var geometry = KvCacheGeometry.FromMetadata(ggufMetadata);
        if (geometry is not null)
        {
            budget -= geometry.SlidingWindowBytes(requestedContext, cacheTypeK, cacheTypeV, sequences, ubatch);
            kvBytesPerToken = geometry.BytesPerToken(cacheTypeK, cacheTypeV);
        }
        else
        {
            kvBytesPerToken = Core.Download.AvailableMemory.EstimateKvCacheBytes(modelFileSize, 1);
        }

        if (kvBytesPerToken <= 0)
            return requestedContext;

        var fits = budget <= 0 ? 0 : budget / kvBytesPerToken;
        return (int)Math.Clamp(fits, floor, requestedContext);
    }

    /// <summary>
    /// Fits the model's GPU layers to the VRAM budget of <paramref name="loadGpu"/>, the KV cache counted when the GGUF
    /// says enough to size it. A model that does not fit is offloaded partially, and the layers and estimates are
    /// returned as the load's sizing; one that fits keeps its options and no sizing.
    /// </summary>
    internal static (LlamaOptions Options, LoadSizing Sizing) FitGpuLayers(
        string modelPath,
        LlamaOptions llamaOpts,
        GgufMetadata? ggufMetadata,
        int contextLength,
        LlamaServerBackend backend,
        string? serverVersion,
        GeneratorOptions options,
        GpuInfo loadGpu)
    {
        var fileSize = CacheManager.GetContentLength(modelPath);
        var profile = Hardware.HardwareProfile.Current;
        // Use VramBudget so LMSUPPLY_VRAM_BUDGET_MB override + safety margins
        // flow into the offload decision. Raw EffectiveAvailableBytes ignored both.
        var budgetVram = VramBudget.GetAvailableBytes(loadGpu);
        var availableVram = budgetVram > 0 ? budgetVram : loadGpu.EffectiveAvailableBytes;
        var geometry = KvCacheGeometry.FromMetadata(ggufMetadata);
        var estimate = geometry is not null && ggufMetadata!.LayerCount is { } layerCount
            ? MemoryEstimator.EstimateForGgufWithKvCache(
                fileSize,
                geometry.TotalBytes(
                    contextLength,
                    ResolveKvCacheType(llamaOpts.TypeK, backend, serverVersion),
                    ResolveValueCacheType(llamaOpts.TypeV, llamaOpts.FlashAttention, backend, serverVersion),
                    Math.Max(1, options.MaxConcurrentRequests),
                    (int)(llamaOpts.UBatchSize ?? KvCacheGeometry.DefaultUBatch)),
                availableVram,
                profile.SystemMemoryBytes,
                layerCount,
                mixtureOfExperts: ggufMetadata!.ExpertCount > 1)
            : MemoryEstimator.EstimateForGguf(
                fileSize,
                contextLength,
                availableVramBytes: availableVram,
                availableRamBytes: profile.SystemMemoryBytes);

        if (estimate.CanFitInVram || estimate.RecommendedGpuLayers >= estimate.TotalLayers)
        {
            return (llamaOpts, LoadSizing.None);
        }

        // Severity-aware trace: TraceWarning for full CPU fallback (0 GPU layers),
        // TraceInformation for partial offload. See LlamaOffloadTraceHelper.
        LlamaOffloadTraceHelper.TraceOffloadDecision(
            estimate,
            freeVramBytes: loadGpu.FreeMemoryBytes ?? 0,
            totalVramBytes: loadGpu.TotalMemoryBytes ?? 0);
        return (
            CloneLlamaOptionsWithGpuLayers(llamaOpts, estimate.RecommendedGpuLayers),
            new LoadSizing(
                GpuLayers: estimate.RecommendedGpuLayers,
                TotalLayers: estimate.TotalLayers,
                EstimatedVramBytes: estimate.EstimatedVramBytes,
                EstimatedRamBytes: estimate.EstimatedRamBytes));
    }

    /// <summary>The projector file this load gives the server: the caller's own path, else the one found for <see cref="GeneratorOptions.ImageInput"/>.</summary>
    internal static string? ImageProjectorPath(GeneratorOptions options)
        => options.LlamaOptions?.MultimodalProjector is { Length: > 0 } path ? path : options.ResolvedImageProjector;

    /// <summary>
    /// The configuration a server for this load starts with. Rejects a draft-model speculative decoding without a draft
    /// model, and YaRN scaling without the original training context.
    /// </summary>
    internal static LlamaServerConfig BuildServerConfig(
        string modelPath,
        int contextLength,
        LlamaOptions llamaOpts,
        LlamaServerBackend backend,
        string? serverVersion,
        GeneratorOptions options,
        GgufMetadata? ggufMetadata,
        string? launchIdentity = null)
    {
        // Build additional arguments
        var additionalArgs = BuildAdditionalArgs(llamaOpts, ggufMetadata?.Architecture);

        // Validate speculative decoding configuration
        if (llamaOpts.SpeculativeDecoding == SpeculativeDecodingMode.DraftModel
            && string.IsNullOrEmpty(llamaOpts.DraftModelPath))
        {
            throw new ArgumentException(
                "SpeculativeDecoding = DraftModel requires DraftModelPath to be set.", nameof(options));
        }

        // Validate YaRN configuration
        if (llamaOpts.RopeScaling == RopeScalingMode.YaRN && !llamaOpts.YarnOriginalContext.HasValue)
        {
            throw new ArgumentException(
                "RopeScaling = YaRN requires YarnOriginalContext to be set (original training context size, e.g., 4096).", nameof(options));
        }

        return new LlamaServerConfig
        {
            ModelPath = modelPath,
            Port = 0, // Auto-assign
            ContextSize = contextLength,
            GpuLayers = llamaOpts.GpuLayerCount ?? (backend == LlamaServerBackend.Cpu ? 0 : -1),
            BatchSize = (int)(llamaOpts.BatchSize ?? 512),
            UBatchSize = llamaOpts.UBatchSize.HasValue ? (int)llamaOpts.UBatchSize.Value : null,
            Parallel = Math.Max(1, options.MaxConcurrentRequests),
            PromptCacheLimitMiB = ResolvePromptCacheLimit(
                options.PromptCacheLimitMiB,
                additionalArgs,
                Environment.GetEnvironmentVariable(PromptCacheLimitEnvVar),
                HardwareProfile.Current.SystemMemoryBytes),
            FlashAttention = llamaOpts.FlashAttention,
            // Phase 1: KV cache quantization
            CacheTypeK = ResolveKvCacheType(llamaOpts.TypeK, backend, serverVersion),
            CacheTypeV = ResolveValueCacheType(llamaOpts.TypeV, llamaOpts.FlashAttention, backend, serverVersion),
            // Phase 1: Memory options
            UseMemoryMap = llamaOpts.UseMemoryMap,
            UseMemoryLock = llamaOpts.UseMemoryLock,
            // Phase 1: GPU options
            MainGpu = llamaOpts.MainGpu,
            // Phase 1: RoPE options
            RopeFreqBase = llamaOpts.RopeFrequencyBase,
            RopeFreqScale = llamaOpts.RopeFrequencyScale,
            // Speculative decoding
            SpecType = ResolveSpecType(llamaOpts.SpeculativeDecoding, serverVersion),
            ModelDraft = llamaOpts.SpeculativeDecoding == SpeculativeDecodingMode.DraftModel
                ? llamaOpts.DraftModelPath : null,
            // YaRN RoPE scaling
            RopeScaling         = MapRopeScaling(llamaOpts.RopeScaling),
            YarnOriginalContext  = llamaOpts.YarnOriginalContext,
            YarnExtensionFactor  = llamaOpts.YarnExtensionFactor,
            YarnAttentionFactor  = llamaOpts.YarnAttentionFactor,
            YarnBetaFast         = llamaOpts.YarnBetaFast,
            YarnBetaSlow         = llamaOpts.YarnBetaSlow,
            // Phase 3: Multimodal support
            MultimodalProjector = ImageProjectorPath(options),
            // Phase 3: LoRA support
            LoraPath = llamaOpts.LoraPath,
            LoraScale = llamaOpts.LoraScale,
            // Startup wait policy: the caller's values when given, otherwise LlamaServerConfig's
            // defaults (progress-based stall detection + a far-out absolute cap). No constant here —
            // the 120 s that used to live at this site (and in Embedder/Reranker) is what a cold
            // page-cache mmap load of a 4 GB model overran on a shared CI runner.
            ServerVersion = serverVersion,
            StartupTimeout = llamaOpts.StartupTimeout ?? LlamaServerConfig.DefaultStartupTimeout,
            StartupStallTimeout = llamaOpts.StartupStallTimeout ?? LlamaServerConfig.DefaultStartupStallTimeout,
            RequestTimeout = llamaOpts.RequestTimeout ?? LlamaServerConfig.DefaultRequestTimeout,
            ShutdownTimeout = TimeSpan.FromSeconds(10),
            AdditionalArgs = additionalArgs.Count > 0 ? additionalArgs : null,
            LaunchIdentity = launchIdentity
        };
    }

    /// <summary>llama-server's own variable for <c>--cache-ram</c>; the command line wins over it.</summary>
    private const string PromptCacheLimitEnvVar = "LLAMA_ARG_CACHE_RAM";

    /// <summary>llama-server's default prompt cache limit.</summary>
    private const int ServerDefaultPromptCacheLimitMiB = 8192;

    /// <summary>
    /// The <c>--cache-ram</c> value to start the server with, or null to pass none because the caller's raw arguments or
    /// environment already set it. llama-server's fixed 8 GiB is half the memory of a 16 GB machine, so the default here
    /// follows the machine.
    /// </summary>
    internal static int? ResolvePromptCacheLimit(
        int? requested, IReadOnlyList<string> additionalArgs, string? environmentValue, long systemMemoryBytes)
    {
        if (additionalArgs.Any(SetsPromptCacheLimit))
            return null;
        if (requested is not null)
            return requested;
        if (!string.IsNullOrEmpty(environmentValue))
            return null;

        return (int)Math.Min(ServerDefaultPromptCacheLimitMiB, systemMemoryBytes / 8 / (1024 * 1024));
    }

    // An entry may hold the flag alone or the flag and its value: the arguments are joined with spaces.
    private static bool SetsPromptCacheLimit(string argument) =>
        argument.Split([' ', '='], StringSplitOptions.RemoveEmptyEntries) is [var flag, ..]
        && flag is "--cache-ram" or "-cram";

    /// <summary>
    /// Resolves KV cache type to llama-server CLI string.
    /// Auto selects based on backend and server version.
    /// </summary>
    /// <summary>
    /// Builds the raw llama-server CLI argument list derived from <see cref="LlamaOptions"/>
    /// properties that don't map to a dedicated <see cref="LlamaServerConfig"/> field
    /// (currently just Threads), an architecture-gated workaround (see below), plus any
    /// caller-supplied <see cref="LlamaOptions.AdditionalArgs"/> passthrough appended after them.
    /// </summary>
    /// <param name="llamaOpts">The caller's llama.cpp options.</param>
    /// <param name="ggufArchitecture">
    /// The loaded model's <c>general.architecture</c> GGUF field, if read. Used only to gate the
    /// <c>gemma4_assistant</c> workaround below.
    /// </param>
    internal static List<string> BuildAdditionalArgs(LlamaOptions llamaOpts, string? ggufArchitecture = null)
    {
        var args = new List<string>();
        if (llamaOpts.Threads.HasValue)
        {
            args.Add("--threads");
            args.Add(llamaOpts.Threads.Value.ToString(CultureInfo.InvariantCulture));
        }

        // llama.cpp's automatic memory-fitting (-fit, on by default) throws "Gemma4Assistant
        // requires ctx_other to be set" for this architecture — a confirmed upstream bug
        // (ggml-org/llama.cpp#24343, fix pending as of PR #24590, unreleased as of this writing).
        // Disabling fitting is safe here specifically: lm-supply already sets ctx-size/gpu-layers/
        // batch-size explicitly (never relies on auto-fit to choose them) and has its own
        // OOM-retry fallback (see LoadAsync's lease-retry loop), so this narrows to just the one
        // architecture known to crash rather than disabling fitting universally.
        if (string.Equals(ggufArchitecture, "gemma4_assistant", StringComparison.OrdinalIgnoreCase))
        {
            args.Add("-fit");
            args.Add("off");
        }

        if (llamaOpts.AdditionalArgs is { Count: > 0 })
            args.AddRange(llamaOpts.AdditionalArgs);

        return args;
    }

    /// <summary>
    /// The V cache type, given whether Flash Attention is turned off. llama-server refuses to start with a quantized V
    /// cache and Flash Attention off, so with <paramref name="flashAttention"/> <c>false</c> an automatic type keeps
    /// V at f16 (the K cache can still be quantized), and an explicitly quantized type is rejected here, with the
    /// reason, instead of as a failed start.
    /// </summary>
    internal static string? ResolveValueCacheType(
        KvCacheQuantizationType type,
        bool? flashAttention,
        LlamaServerBackend backend,
        string? serverVersion)
    {
        if (flashAttention != false)
            return ResolveKvCacheType(type, backend, serverVersion);

        if (type == KvCacheQuantizationType.Auto)
            return null;

        var resolved = ResolveKvCacheType(type, backend, serverVersion);
        if (resolved is "q8_0" or "q4_0")
        {
            throw new InvalidOperationException(
                $"LlamaOptions.TypeV = {type} needs Flash Attention, and LlamaOptions.FlashAttention is false: " +
                "llama-server cannot quantize the V cache without it. Leave FlashAttention unset (or true), " +
                "or set TypeV to Auto or F16.");
        }

        return resolved;
    }

    /// <summary>
    /// The launch identity of a generation server (<see cref="LlamaServerConfig.LaunchIdentity"/>): every argument
    /// but the port and context when the caller gave <see cref="LlamaOptions"/>; otherwise only the arguments that
    /// come from <see cref="GeneratorOptions"/> (<c>--parallel</c>, <c>--cache-ram</c>), since the rest were sized to
    /// the host at that load.
    /// </summary>
    internal static string LaunchIdentity(LlamaServerConfig config, bool callerChoseLlamaOptions)
        => callerChoseLlamaOptions
            ? LlamaServerProcess.LaunchIdentityOf(config)
            : "auto " + LlamaServerProcess.LaunchIdentityOf(config, only: ["--parallel", "--cache-ram", "--mmproj"]);

    internal static string? ResolveKvCacheType(
        KvCacheQuantizationType type,
        LlamaServerBackend backend,
        string? serverVersion)
    {
        if (type == KvCacheQuantizationType.Auto)
            type = SelectAutoKvCache(backend, serverVersion);

        return type switch
        {
            KvCacheQuantizationType.Q8_0 => "q8_0",
            KvCacheQuantizationType.Q4_0 => "q4_0",
            KvCacheQuantizationType.F32  => "f32",
            _                            => null   // F16 = llama-server default
        };
    }

    private static KvCacheQuantizationType SelectAutoKvCache(LlamaServerBackend backend, string? serverVersion)
    {
        return backend switch
        {
            LlamaServerBackend.Cuda12 or LlamaServerBackend.Cuda13
                or LlamaServerBackend.Metal or LlamaServerBackend.Hip
                => KvCacheQuantizationType.Q8_0,
            LlamaServerBackend.Vulkan
                => IsFeatureSupported("kv-q8-vulkan", serverVersion)
                    ? KvCacheQuantizationType.Q8_0
                    : KvCacheQuantizationType.F16,
            _ => KvCacheQuantizationType.F16   // Cpu, Sycl
        };
    }

    /// <summary>
    /// Resolves speculative decoding mode to llama-server --spec-type value.
    /// </summary>
    internal static string? ResolveSpecType(
        SpeculativeDecodingMode mode,
        string? serverVersion)
    {
        // b8994+ renamed --spec-type ngram to ngram-simple.
        // Auto probes the newer name first, falls back to the old name for b8500-b8993.
        bool hasNgramSimple = IsFeatureSupported("spec-ngram-simple", serverVersion);
        bool hasNgram       = IsFeatureSupported("spec-ngram",        serverVersion);

        return mode switch
        {
            SpeculativeDecodingMode.None       => null,
            SpeculativeDecodingMode.Ngram      => hasNgramSimple ? "ngram-simple" : "ngram",
            SpeculativeDecodingMode.DraftModel => null,  // handled via ModelDraft
            SpeculativeDecodingMode.Auto       => hasNgramSimple ? "ngram-simple" :
                                                  hasNgram       ? "ngram"        : null,
            _ => null
        };
    }

    private static bool IsFeatureSupported(string featureKey, string? serverVersion)
    {
        var build = LlamaServerVersionRequirements.ParseBuildNumber(serverVersion);
        var minBuild = LlamaServerVersionRequirements.GetMinimumBuild(featureKey);
        return build.HasValue && minBuild.HasValue && build.Value >= minBuild.Value;
    }

    private static string? MapRopeScaling(RopeScalingMode mode) => mode switch
    {
        RopeScalingMode.Linear   => "linear",
        RopeScalingMode.YaRN    => "yarn",
        RopeScalingMode.LongRoPE => "longrope",
        _                        => null  // Default = passthrough
    };

    /// <summary>
    /// Estimates the maximum safe context length based on VRAM remaining after model weights.
    /// Returns the original requestedContext if it fits, otherwise a capped value.
    /// What the GPU holds beside the cache is judged by <see cref="GgufMemoryModel"/>, the rule automatic selection
    /// and the layer fit use too — including the fixed reserve of a mixture of experts for the expert-activation
    /// scratch llama.cpp pre-allocates independently of the KV cache.
    /// </summary>
    internal static int EstimateSafeContextLength(
        string modelPath,
        int requestedContext,
        int gpuLayerCount,
        GgufMetadata? ggufMetadata = null)
        => EstimateSafeContextLengthDetailed(modelPath, requestedContext, gpuLayerCount, ggufMetadata).Context;

    /// <summary>
    /// Same VRAM-aware context estimate as <see cref="EstimateSafeContextLength"/>, but also reports
    /// whether the estimate was floored — i.e. the raw VRAM-derived value fell below
    /// <see cref="UnusableContextFloorTokens"/> and was raised to that floor. <c>Floored == true</c>
    /// means VRAM is insufficient for a usable context (the brick signal), distinct from a
    /// legitimately small request. Returns <c>Floored == false</c> on the CPU path.
    /// </summary>
    /// <param name="modelPath">The GGUF file (its size stands in for the weights).</param>
    /// <param name="requestedContext">The context the caller asked for.</param>
    /// <param name="gpuLayerCount">GPU layers (0 = CPU, no VRAM constraint; -1 = all).</param>
    /// <param name="ggufMetadata">The file's metadata. With attention metadata the KV cache is sized as llama.cpp
    /// sizes it (<see cref="KvCacheGeometry"/>); without it a file-size heuristic stands in.</param>
    /// <param name="cacheTypeK">The <c>--cache-type-k</c> the server will run with (null = f16).</param>
    /// <param name="cacheTypeV">The <c>--cache-type-v</c> the server will run with (null = f16).</param>
    /// <param name="sequences">Parallel sequences (server slots) — sliding-window layers keep a window per sequence.</param>
    /// <param name="ubatch">The physical batch size — sliding-window layers keep one batch beyond the window.</param>
    /// <param name="gpu">The GPU as read for this load; <see cref="HardwareProfile.Current"/>'s when null.</param>
    internal static (int Context, bool Floored) EstimateSafeContextLengthDetailed(
        string modelPath,
        int requestedContext,
        int gpuLayerCount,
        GgufMetadata? ggufMetadata = null,
        string? cacheTypeK = null,
        string? cacheTypeV = null,
        int sequences = 1,
        int ubatch = KvCacheGeometry.DefaultUBatch,
        GpuInfo? gpu = null)
        => EstimateSafeContextLengthDetailed(
            CacheManager.GetContentLength(modelPath),
            requestedContext,
            gpuLayerCount,
            ggufMetadata,
            cacheTypeK,
            cacheTypeV,
            sequences,
            ubatch,
            gpu);

    /// <summary>The same estimate for a model file of <paramref name="modelFileSize"/> bytes.</summary>
    internal static (int Context, bool Floored) EstimateSafeContextLengthDetailed(
        long modelFileSize,
        int requestedContext,
        int gpuLayerCount,
        GgufMetadata? ggufMetadata = null,
        string? cacheTypeK = null,
        string? cacheTypeV = null,
        int sequences = 1,
        int ubatch = KvCacheGeometry.DefaultUBatch,
        GpuInfo? gpu = null)
    {
        gpu ??= Hardware.HardwareProfile.Current.GpuInfo;
        // Use VramBudget so context cap honors LMSUPPLY_VRAM_BUDGET_MB override + safety margins.
        var budgetVram = VramBudget.GetAvailableBytes(gpu);
        var availableVram = budgetVram > 0 ? budgetVram : (gpu.EffectiveAvailableBytes ?? 0);
        if (availableVram <= 0 || gpuLayerCount == 0)
            return (requestedContext, false); // CPU-only, no VRAM constraint

        // What the model holds on the GPU is judged by the one rule automatic selection and the layer fit use
        // too (GgufMemoryModel): the weights the offloaded layers hold, the headroom, and for a mixture of experts
        // its fixed reserve for expert-activation scratch and recurrent state.
        var gpuShare = GgufMemoryModel.GpuShare(gpuLayerCount, ggufMetadata?.LayerCount);
        var remainingVram = GgufMemoryModel.KvBudgetBytes(
            availableVram,
            modelFileSize,
            mixtureOfExperts: ggufMetadata?.ExpertCount > 1,
            gpuShare: gpuShare);

        // KV cache: from the file's attention metadata when it has it (layers that keep a cache × KV heads ×
        // K/V head dims × cache-type bytes, plus a fixed window for sliding-window layers); otherwise a
        // file-size heuristic, which assumes every attention head keeps K and V and so over-sizes
        // grouped-query models several times over.
        long kvBytesPerToken;
        var geometry = KvCacheGeometry.FromMetadata(ggufMetadata);
        if (geometry is not null)
        {
            remainingVram = Math.Max(0, remainingVram
                - (long)(geometry.SlidingWindowBytes(requestedContext, cacheTypeK, cacheTypeV, sequences, ubatch) * gpuShare));
            kvBytesPerToken = (long)Math.Ceiling(geometry.BytesPerToken(cacheTypeK, cacheTypeV) * gpuShare);
        }
        else
        {
            kvBytesPerToken = (long)Math.Ceiling(Core.Download.AvailableMemory.EstimateKvCacheBytes(modelFileSize, 1) * gpuShare);
        }

        if (kvBytesPerToken <= 0)
            return (requestedContext, false);

        var rawSafeContext = (int)(remainingVram / kvBytesPerToken);
        var floored = rawSafeContext < UnusableContextFloorTokens;
        var safeContext = Math.Max(UnusableContextFloorTokens, rawSafeContext); // minimum 512 tokens

        return (Math.Min(requestedContext, safeContext), floored);
    }

    /// <summary>
    /// The context-length floor (tokens) that <see cref="EstimateSafeContextLength"/> never goes below.
    /// A safe-context estimate at or below this floor that is also below the requested size means the
    /// GPU backend cannot offer a usable context (VRAM exhausted) — the brick threshold consumers reject.
    /// </summary>
    internal const int UnusableContextFloorTokens = 512;

    /// <summary>What to do when a GPU context estimate is clamped to an unusable floor.</summary>
    internal enum FlooredContextAction
    {
        /// <summary>Context is usable (or already CPU) — load as-is.</summary>
        Proceed,
        /// <summary>Provider was Auto: transparently fall back to CPU (RAM-bound, no VRAM clamp).</summary>
        FallBackToCpu,
        /// <summary>Provider was an explicit GPU pin: surface an error instead of silently loading 512.</summary>
        FailFast
    }

    /// <summary>
    /// The failure of a load on a GPU the caller pinned when its free memory leaves room only for the unusable floor
    /// (<see cref="FlooredContextAction.FailFast"/>).
    /// </summary>
    internal static InsufficientGpuMemoryException FlooredContextFailure(LlamaServerBackend backend, int safeContext, int requestedContext) =>
        new(
            $"[LlamaServerGeneratorModel] GPU backend '{backend}' can only provide a {safeContext}-token context " +
            $"(requested {requestedContext}) - VRAM is insufficient for a usable context. " +
            $"Pin ExecutionProvider.Cpu or free VRAM.",
            requestedContext,
            safeContext,
            backend.ToString());

    /// <summary>
    /// Decides how to recover when the VRAM-aware context estimate is floored to an unusable value.
    /// Pure function (no HW access) so the policy is unit-testable by passing a low <paramref name="safeContext"/>.
    /// </summary>
    /// <param name="requestedProvider">The provider the caller requested (<see cref="ExecutionProvider.Auto"/> by default).</param>
    /// <param name="backend">The GPU backend that was actually selected.</param>
    /// <param name="safeContext">Result of <see cref="EstimateSafeContextLength"/>.</param>
    /// <param name="requestedContext">The context length the caller asked for.</param>
    internal static FlooredContextAction DecideFlooredContextAction(
        ExecutionProvider requestedProvider,
        LlamaServerBackend backend,
        int safeContext,
        int requestedContext)
    {
        // Floored == GPU backend offered only the unusable floor, below what was requested.
        var floored = backend != LlamaServerBackend.Cpu
            && safeContext <= UnusableContextFloorTokens
            && safeContext < requestedContext;
        if (!floored)
            return FlooredContextAction.Proceed;

        // Auto promised a *working* provider — recover to CPU. An explicit GPU pin must fail honestly.
        return requestedProvider == ExecutionProvider.Auto
            ? FlooredContextAction.FallBackToCpu
            : FlooredContextAction.FailFast;
    }

    /// <summary>
    /// The llama options a load starts from: the caller's, or hardware-fitted defaults when none were
    /// given — with any <see cref="LlamaOptions.GpuOffloadRatio"/> already turned into a layer count,
    /// because everything after this point (the VRAM fit, the context estimate, the server launch) reads
    /// the count.
    /// </summary>
    /// <summary>
    /// Whether the GPU layer count is left to the VRAM fit: "all layers" on a GPU backend. Unset counts as
    /// -1, as it does for the context estimate and the server launch — a caller that passes
    /// <see cref="LlamaOptions"/> to change one knob (a timeout, the thread count) must not lose the fit and
    /// offload every layer regardless of VRAM.
    /// </summary>
    internal static bool NeedsVramFit(LlamaOptions opts, LlamaServerBackend backend) =>
        (opts.GpuLayerCount ?? -1) == -1 && backend != LlamaServerBackend.Cpu;

    internal static LlamaOptions ChooseLlamaOptions(GeneratorOptions options, string modelPath, GgufMetadata? ggufMetadata)
        => ResolveGpuOffloadRatio(
            options.LlamaOptions ?? GetVramAwareLlamaOptions(modelPath, ggufMetadata, options.Provider),
            ggufMetadata?.LayerCount);

    /// <summary>
    /// Turns <see cref="LlamaOptions.GpuOffloadRatio"/> into a layer count for this model, so the server
    /// launch — which takes a count — honours it (the ratio takes precedence over
    /// <see cref="LlamaOptions.GpuLayerCount"/>, as documented). Returns <paramref name="opts"/> unchanged
    /// when no ratio is set. 0 means no layers and 1 means all (-1, like an explicit
    /// <c>GpuLayerCount = -1</c>, so the VRAM fit may still reduce it); a ratio in between needs the model's
    /// layer count, and when the GGUF header does not carry one it cannot be applied — all layers are
    /// offloaded instead, with a warning.
    /// </summary>
    internal static LlamaOptions ResolveGpuOffloadRatio(LlamaOptions opts, int? totalLayers)
    {
        if (opts.GpuOffloadRatio is not { } ratio)
            return opts;

        if (float.IsNaN(ratio))
            throw new ArgumentException("LlamaOptions.GpuOffloadRatio must be a number from 0 to 1, not NaN.", nameof(opts));

        if (ratio > 0f && ratio < 1f && totalLayers is not > 0)
        {
            Trace.TraceWarning(
                $"[LlamaServerGeneratorModel] GpuOffloadRatio={ratio.ToString("0.##", CultureInfo.InvariantCulture)} " +
                "needs the model's layer count, which its GGUF header does not carry; offloading all layers instead.");
            return CloneLlamaOptionsWithGpuLayers(opts, gpuLayers: -1);
        }

        return CloneLlamaOptionsWithGpuLayers(opts, opts.GetEffectiveGpuLayerCount(totalLayers ?? 0));
    }

    /// <summary>
    /// Copies <paramref name="src"/> with GPU offload disabled (CPU-only). Used when Auto falls back
    /// to CPU after a floored GPU context — does not mutate the caller-supplied options object.
    /// </summary>
    internal static LlamaOptions CloneLlamaOptionsForCpuFallback(LlamaOptions src) =>
        CloneLlamaOptionsWithGpuLayers(src, gpuLayers: 0);

    /// <summary>
    /// Copies <paramref name="src"/> with <see cref="LlamaOptions.GpuLayerCount"/> replaced and
    /// <see cref="LlamaOptions.GpuOffloadRatio"/> cleared — by the time a count is chosen here the ratio has
    /// already been turned into one (<see cref="ResolveGpuOffloadRatio"/>), and a ratio left beside the new
    /// count would claim precedence over it.
    /// Every other property is carried over — the VRAM auto-tune and the CPU fallback both go
    /// through here, so a property added to <see cref="LlamaOptions"/> has one place to be copied,
    /// and <c>LlamaOptionsCloneCompletenessTests</c> fails when it is not.
    /// </summary>
    internal static LlamaOptions CloneLlamaOptionsWithGpuLayers(LlamaOptions src, int gpuLayers) => new()
    {
        GpuLayerCount = gpuLayers,
        GpuOffloadRatio = null,
        BatchSize = src.BatchSize,
        UBatchSize = src.UBatchSize,
        RopeFrequencyBase = src.RopeFrequencyBase,
        RopeFrequencyScale = src.RopeFrequencyScale,
        FlashAttention = src.FlashAttention,
        UseMemoryMap = src.UseMemoryMap,
        UseMemoryLock = src.UseMemoryLock,
        MainGpu = src.MainGpu,
        Threads = src.Threads,
        TypeK = src.TypeK,
        TypeV = src.TypeV,
        SpeculativeDecoding = src.SpeculativeDecoding,
        DraftModelPath = src.DraftModelPath,
        RopeScaling = src.RopeScaling,
        YarnOriginalContext = src.YarnOriginalContext,
        YarnExtensionFactor = src.YarnExtensionFactor,
        YarnAttentionFactor = src.YarnAttentionFactor,
        YarnBetaFast = src.YarnBetaFast,
        YarnBetaSlow = src.YarnBetaSlow,
        MultimodalProjector = src.MultimodalProjector,
        LoraPath = src.LoraPath,
        LoraScale = src.LoraScale,
        StartupTimeout = src.StartupTimeout,
        StartupStallTimeout = src.StartupStallTimeout,
        RequestTimeout = src.RequestTimeout,
        AdditionalArgs = src.AdditionalArgs,
    };

    /// <summary>
    /// Creates a copy of a LlamaServerConfig with a different GpuLayers value.
    /// </summary>
    /// <remarks>
    /// Every property except <see cref="LlamaServerConfig.GpuLayers"/> is carried over;
    /// <c>LlamaOptionsCloneCompletenessTests</c> fails when a new one is not. The OOM-retry clone
    /// silently dropped <see cref="LlamaServerConfig.RequestTimeout"/> before that test existed.
    /// </remarks>
    internal static LlamaServerConfig CloneConfigWithGpuLayers(LlamaServerConfig source, int gpuLayers) => new()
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
        MainGpu = source.MainGpu,
        RopeFreqBase = source.RopeFreqBase,
        RopeFreqScale = source.RopeFreqScale,
        SpecType            = source.SpecType,
        ModelDraft          = source.ModelDraft,
        RopeScaling         = source.RopeScaling,
        YarnOriginalContext = source.YarnOriginalContext,
        YarnExtensionFactor = source.YarnExtensionFactor,
        YarnAttentionFactor = source.YarnAttentionFactor,
        YarnBetaFast        = source.YarnBetaFast,
        YarnBetaSlow        = source.YarnBetaSlow,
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
        AdditionalArgs = source.AdditionalArgs,
        RequireApiKey = source.RequireApiKey,
        LaunchIdentity = source.LaunchIdentity
    };

    /// <summary>
    /// Checks if an exception is an out-of-memory error from the GPU runtime: for a server that failed to start, in what it
    /// wrote while starting; otherwise in the message.
    /// </summary>
    internal static bool IsOomError(Exception ex)
    {
        if (ex is LMSupply.Exceptions.InferenceBackendStartException start && IsOomText(start.StartupLog))
            return true;
        return IsOomText(ex.Message);
    }

    private static bool IsOomText(string msg)
    {
        return msg.Contains("out of memory", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("CUDA_ERROR_OUT_OF_MEMORY", StringComparison.OrdinalIgnoreCase)
            || msg.Contains("Could not allocate")
            || msg.Contains("ggml_backend_cuda_buffer_type_alloc_buffer");
    }

    /// <summary>
    /// Gets VRAM-aware LlamaOptions using actual model size and GPU information.
    /// Uses GgufModelInfo metadata when available, falls back to file-size estimation.
    /// </summary>
    private static LlamaOptions GetVramAwareLlamaOptions(string modelPath, GgufMetadata? ggufMetadata, ExecutionProvider provider)
    {
        // An explicit CPU provider offloads nothing, and must not probe the GPU to decide that.
        var gpu = Hardware.HardwareProfile.For(provider).GpuInfo;

        // Determine model size: prefer GGUF metadata, fall back to file size
        long modelSizeBytes;
        if (ggufMetadata is not null)
        {
            // Use file size as the most accurate measure of on-disk model weight size
            modelSizeBytes = CacheManager.GetContentLength(modelPath);
        }
        else
        {
            // No metadata: estimate from file size with runtime overhead factor
            var fileSize = CacheManager.GetContentLength(modelPath);
            modelSizeBytes = (long)(fileSize * 1.1); // ~10% runtime overhead
        }

        // Determine total layers from metadata or estimate from file size
        var totalLayers = ggufMetadata?.LayerCount ?? EstimateTotalLayers(CacheManager.GetContentLength(modelPath));

        return LlamaOptions.GetOptimalForHardware(gpu, modelSizeBytes, totalLayers);
    }

    /// <summary>
    /// Estimates total layer count from GGUF file size when metadata is not available.
    /// </summary>
    internal static int EstimateTotalLayers(long fileSizeBytes)
    {
        return fileSizeBytes switch
        {
            < 2L * 1024 * 1024 * 1024 => 22,
            < 5L * 1024 * 1024 * 1024 => 28,
            < 10L * 1024 * 1024 * 1024 => 32,
            _ => 40
        };
    }
}
