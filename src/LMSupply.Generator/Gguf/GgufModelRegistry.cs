using LMSupply.Hardware;
using LMSupply.Runtime;

namespace LMSupply.Generator.Gguf;

/// <summary>
/// Registry of well-known GGUF models with aliases for easy access.
/// Follows the same alias pattern as the ONNX ModelRegistry.
/// </summary>
public static class GgufModelRegistry
{
    private static readonly Dictionary<string, GgufModelInfo> _models = new(StringComparer.OrdinalIgnoreCase)
    {
        // ============================================================
        // Gemma 4-centered registry (Apache 2.0, multimodal, native function calling)
        // llama.cpp b8672+ supports Gemma 4 natively (auto-detected from GGUF metadata)
        // ============================================================

        // Fast: Gemma 4 E2B — smallest Gemma 4, fits 4GB iGPU/mobile (~3.1GB VRAM).
        // Q4_K_M is the only tier that fits 4GB VRAM (Q8_0=4.8GB, Q5_K_M=3.2GB w/ no KV margin).
        // Tool-call schema compliance at Q4_K_M is lower than on larger models — prefer gguf:gemma4-e4b
        // or above for agentic workloads. Auto-selection picks E2B only when E4B doesn't fit.
        ["gguf:gemma4-e2b"] = new GgufModelInfo
        {
            RepoId = "unsloth/gemma-4-E2B-it-GGUF",
            DisplayName = "Gemma 4 E2B Instruct",
            DefaultFile = "gemma-4-E2B-it-Q4_K_M.gguf",
            ChatFormat = "gemma4",
            ContextLength = 131072,
            ParameterCount = 2_300_000_000,
            EstimatedSizeBytes = 3_110_000_000L,
            QuantizationType = "Q4_K_M",
            KvCacheBytesPerToken = 6_144,
            SlidingWindowKvBytes = 12_582_912,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
            KnownIssues = [GgufModelKnownIssues.ToolUseUnreliableQ4, GgufModelKnownIssues.InstructionFollowingUnreliableQ4],
        },

        // Default: Gemma 4 E4B — best balance of size, speed, and quality
        // NOTE (2026-08-17): this repo never published a K-quant variant — only BF16/Q4_0/Q8_0
        // (plus mmproj-*/mtp-* companion files, both excluded from selection — see
        // GgufModelDownloader.IsMmprojFile/IsMtpFile). The registry's DefaultFile previously named
        // "gemma-4-E4B-it-Q4_K_M.gguf", which never existed upstream; on hosts where that mismatch
        // caused a size/quant fallback, the (then-unfiltered) mtp-* companion could be selected
        // instead of a real model and crash llama-server (ggml-org/llama.cpp#24343). Verified via
        // huggingface.co/ggml-org/gemma-4-E4B-it-GGUF file listing before changing this.
        ["gguf:gemma4-e4b"] = new GgufModelInfo
        {
            RepoId = "ggml-org/gemma-4-E4B-it-GGUF",
            DisplayName = "Gemma 4 E4B Instruct",
            DefaultFile = "gemma-4-E4B-it-Q4_0.gguf",
            ChatFormat = "gemma4",
            ContextLength = 131072,
            ParameterCount = 4_500_000_000,
            EstimatedSizeBytes = 4_590_807_392L,
            QuantizationType = "Q4_0",
            KvCacheBytesPerToken = 16_384,
            SlidingWindowKvBytes = 41_943_040,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
            KnownIssues = [GgufModelKnownIssues.ToolUseUnreliableQ4, GgufModelKnownIssues.InstructionFollowingUnreliableQ4],
        },

        // Balanced: Gemma 4 E4B Q8_0 — higher quality E4B for 10-12GB VRAM (RTX 3060 12GB, etc.)
        // Fills the gap between default (5.3GB) and quality (16.8GB)
        ["gguf:gemma4-e4b-q8_0"] = new GgufModelInfo
        {
            RepoId = "ggml-org/gemma-4-E4B-it-GGUF",
            DisplayName = "Gemma 4 E4B Instruct (Q8_0)",
            DefaultFile = "gemma-4-E4B-it-Q8_0.gguf",
            ChatFormat = "gemma4",
            ContextLength = 131072,
            ParameterCount = 4_500_000_000,
            EstimatedSizeBytes = 7_500_000_000L,
            QuantizationType = "Q8_0",
            KvCacheBytesPerToken = 16_384,
            SlidingWindowKvBytes = 41_943_040,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
            KnownIssues = [GgufModelKnownIssues.ToolUseUnreliableQ4, GgufModelKnownIssues.InstructionFollowingUnreliableQ4],
        },

        // Quality: Gemma 4 26B MoE — 31B-class performance with 4B active params
        // NOTE (2026-08-17): this repo also never published a K-quant — see gemma4-e4b's note
        // above for the shared root cause.
        ["gguf:gemma4-26b-a4b"] = new GgufModelInfo
        {
            RepoId = "ggml-org/gemma-4-26B-A4B-it-GGUF",
            DisplayName = "Gemma 4 26B A4B Instruct (MoE)",
            DefaultFile = "gemma-4-26B-A4B-it-Q4_0.gguf",
            ChatFormat = "gemma4",
            ContextLength = 262144,
            ParameterCount = 26_000_000_000,
            EstimatedSizeBytes = 14_618_145_824L,
            QuantizationType = "Q4_0",
            KvCacheBytesPerToken = 20_480,
            SlidingWindowKvBytes = 314_572_800,
            IsMixtureOfExperts = true,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
            KnownIssues = [GgufModelKnownIssues.ToolUseUnreliableQ4, GgufModelKnownIssues.InstructionFollowingUnreliableQ4],
        },

        // Large: Gemma 4 31B Dense — maximum quality single-GPU model
        // NOTE (2026-08-17): this repo also never published a K-quant — see gemma4-e4b's note
        // above for the shared root cause.
        ["gguf:gemma4-31b"] = new GgufModelInfo
        {
            RepoId = "ggml-org/gemma-4-31B-it-GGUF",
            DisplayName = "Gemma 4 31B Instruct",
            DefaultFile = "gemma-4-31B-it-Q4_0.gguf",
            ChatFormat = "gemma4",
            ContextLength = 262144,
            ParameterCount = 31_000_000_000,
            EstimatedSizeBytes = 17_992_313_088L,
            QuantizationType = "Q4_0",
            KvCacheBytesPerToken = 81_920,
            SlidingWindowKvBytes = 1_258_291_200,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
            KnownIssues = [GgufModelKnownIssues.ToolUseUnreliableQ4, GgufModelKnownIssues.InstructionFollowingUnreliableQ4],
        },

        // XLarge: Server-grade MoE model (split GGUF — 3 shards in Q4_K_M/ subfolder)
        ["gguf:frontier"] = new GgufModelInfo
        {
            Tier = ModelTier.Frontier,
            RepoId = "unsloth/Qwen3.5-122B-A10B-GGUF",
            DisplayName = "Qwen 3.5 122B A10B (MoE)",
            DefaultFile = "Q4_K_M/Qwen3.5-122B-A10B-Q4_K_M-00001-of-00003.gguf",
            ChatFormat = "chatml",
            ContextLength = 32768,
            ParameterCount = 122_000_000_000,
            EstimatedSizeBytes = 76_536_573_608L,
            QuantizationType = "Q4_K_M",
            KvCacheBytesPerToken = 24_576,
            ShardCount = 3,
            IsMixtureOfExperts = true,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
        },

        // ============================================================
        // Phi-4 Mini — MIT, strong multilingual (KO/EN), Phi3 chat format, 16K context
        // Preferred for Korean RAG workloads where Gemma 4 E2B shows silent floor at Q4_K_M.
        // GGUF repack via bartowski; matches the ONNX variant at microsoft/Phi-4-mini-instruct-onnx.
        // ============================================================

        // Phi-4-mini Q4_K_M: 3.8B params, ~2.4GB VRAM, best Korean per-GB below 5GB
        // NOTE (2026-08-17, one-time registry audit): RepoId/DefaultFile previously pointed at
        // "bartowski/Phi-4-mini-instruct-GGUF", which does not exist — bartowski's repo (and every
        // file inside it) carries the "microsoft_" prefix from the upstream model id
        // (microsoft/Phi-4-mini-instruct). Any download attempt against the old id would fail
        // outright (repo not found) rather than silently misselect, unlike the Gemma4 class of defect.
        // Verified via huggingface.co/api/models/bartowski/microsoft_Phi-4-mini-instruct-GGUF.
        ["gguf:phi-4-mini"] = new GgufModelInfo
        {
            RepoId = "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
            DisplayName = "Phi-4 Mini Instruct",
            DefaultFile = "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
            ChatFormat = "phi3",
            ContextLength = 16384,
            ParameterCount = 3_800_000_000,
            EstimatedSizeBytes = 2_393_600_000L,
            QuantizationType = "Q4_K_M",
            KvCacheBytesPerToken = 131_072,
            License = LicenseTier.MIT,
            LicenseName = "MIT",
        },

        // ============================================================
        // Qwen 2.5 — Apache 2.0, strong multilingual (KO/ZH/EN), ChatML, 32K context
        // Recommended default for Korean RAG workloads where Gemma 4 family shows silent floor
        // ============================================================

        // Qwen2.5-7B: Best KO/ZH multilingual quality per GB; 32K context; ~4.4GB VRAM
        ["gguf:qwen2.5-7b"] = new GgufModelInfo
        {
            RepoId = "bartowski/Qwen2.5-7B-Instruct-GGUF",
            DisplayName = "Qwen 2.5 7B Instruct",
            DefaultFile = "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            ChatFormat = "chatml",
            ContextLength = 32768,
            ParameterCount = 7_620_000_000,
            EstimatedSizeBytes = 4_682_024_960L,
            QuantizationType = "Q4_K_M",
            KvCacheBytesPerToken = 57_344,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
        },

        // ============================================================
        // Qwen3/3.5/3.6 tiers — Apache 2.0, ChatML, mix of GQA and MoE
        // auto-selection pool: entry/basic/balanced/advanced (qwen3.6-35b-a3b-q4_k_m excluded)
        // ============================================================

        // Entry: Qwen3.5-2B Q4_K_M — ~1.5GB model, ~2.25GB VRAM@4K, thinking OFF by default
        ["gguf:entry"] = new GgufModelInfo
        {
            Tier = ModelTier.Entry,
            RepoId = "unsloth/Qwen3.5-2B-GGUF",
            DisplayName = "Qwen 3.5 2B Instruct",
            DefaultFile = "Qwen3.5-2B-Q4_K_M.gguf",
            ChatFormat = "chatml",
            ContextLength = 262144,
            ParameterCount = 2_000_000_000,
            EstimatedSizeBytes = 1_500_000_000L,
            QuantizationType = "Q4_K_M",
            KvCacheBytesPerToken = 12_288,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
        },

        // Basic: Qwen3.5-4B Q4_K_M — ~3.0GB model, ~4.25GB VRAM@4K; thinking ON by default
        // Use FilterReasoningTokens=true if <think> blocks should not appear in output.
        ["gguf:basic"] = new GgufModelInfo
        {
            Tier = ModelTier.Basic,
            RepoId = "bartowski/Qwen_Qwen3.5-4B-GGUF",
            DisplayName = "Qwen 3.5 4B Instruct",
            DefaultFile = "Qwen_Qwen3.5-4B-Q4_K_M.gguf",
            ChatFormat = "chatml",
            ContextLength = 262144,
            ParameterCount = 4_000_000_000,
            EstimatedSizeBytes = 3_000_000_000L,
            QuantizationType = "Q4_K_M",
            KvCacheBytesPerToken = 32_768,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
            KnownIssues = [GgufModelKnownIssues.ThinkingEnabledByDefault],
        },

        // Balanced: Qwen3.5-9B Q4_K_M — ~5.7GB model, ~5.8GB VRAM@4K; thinking OFF unless the request turns it on
        // (the chat template adds an empty think block unless enable_thinking is true). Hybrid like the 4B: 32 layers,
        // every fourth one full attention with 4 KV heads of 256 — 8 × 4 × (256 + 256) × 2 bytes = 32 KiB per token.
        ["gguf:balanced"] = new GgufModelInfo
        {
            Tier = ModelTier.Balanced,
            RepoId = "unsloth/Qwen3.5-9B-GGUF",
            DisplayName = "Qwen 3.5 9B Instruct",
            DefaultFile = "Qwen3.5-9B-Q4_K_M.gguf",
            ChatFormat = "chatml",
            ContextLength = 262144,
            ParameterCount = 9_000_000_000,
            EstimatedSizeBytes = 5_700_000_000L,
            QuantizationType = "Q4_K_M",
            KvCacheBytesPerToken = 32_768,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
        },

        // Advanced: Qwen3.6-35B-A3B IQ4_XS — MoE 35B total / 3B active; ~17.7GB model, ~19GB VRAM@4K
        // Thinking ON by default; use FilterReasoningTokens=true to suppress <think> blocks.
        ["gguf:advanced"] = new GgufModelInfo
        {
            Tier = ModelTier.Advanced,
            RepoId = "unsloth/Qwen3.6-35B-A3B-GGUF",
            DisplayName = "Qwen 3.6 35B A3B Instruct (IQ4_XS)",
            DefaultFile = "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
            ChatFormat = "chatml",
            ContextLength = 131072,
            ParameterCount = 35_000_000_000,
            EstimatedSizeBytes = 17_700_000_000L,
            QuantizationType = "IQ4_XS",
            KvCacheBytesPerToken = 20_480,
            IsMixtureOfExperts = true,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
            KnownIssues = [GgufModelKnownIssues.ThinkingEnabledByDefault],
        },

        // Large: Qwen3.6-35B-A3B Q4_K_M — ~22.1GB model, ~23.35GB VRAM@4K
        // Excluded from auto pool: exceeds 24GB × 85% = 20.4 GB; use explicit alias only.
        ["gguf:qwen3.6-35b-a3b-q4_k_m"] = new GgufModelInfo
        {
            RepoId = "unsloth/Qwen3.6-35B-A3B-GGUF",
            DisplayName = "Qwen 3.6 35B A3B Instruct (Q4_K_M)",
            DefaultFile = "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
            ChatFormat = "chatml",
            ContextLength = 131072,
            ParameterCount = 35_000_000_000,
            EstimatedSizeBytes = 22_100_000_000L,
            QuantizationType = "Q4_K_M",
            KvCacheBytesPerToken = 20_480,
            License = LicenseTier.MIT,
            LicenseName = "Apache 2.0",
            KnownIssues = [GgufModelKnownIssues.ThinkingEnabledByDefault],
        },
    };

    private static readonly HashSet<string> _autoSelectionAliases =
        new(StringComparer.OrdinalIgnoreCase)
        {
            "gguf:entry",
            "gguf:basic",
            "gguf:balanced",
            "gguf:advanced",
            // qwen3.6-35b-a3b-q4_k_m excluded: 23.35 GB exceeds 24GB × 85% = 20.4 GB budget
        };

    /// <summary>
    /// Default context length used to estimate KV cache size when computing the VRAM budget.
    /// llama-server reserves the full <c>--ctx-size</c> KV cache at load time, so a model
    /// that exceeds this budget at this context will OOM. 4096 is conservative and matches
    /// the practical default for most chat workloads.
    /// </summary>
    public const int DefaultBudgetContextLength = 4096;

    /// <summary>
    /// System RAM reserved for the OS and other processes when computing the CPU fit budget.
    /// Equals the <c>ramOverhead</c> reservation in <see cref="MemoryEstimator.EstimateForGguf"/> (4 GB), but
    /// selection is stricter than that estimate on purpose: <see cref="SystemRamBudgetBytes"/> also caps the
    /// budget at <see cref="SystemRamModelShare"/> of system RAM, because a default pick must leave the machine
    /// usable while the estimate only answers whether an explicitly chosen model can load.
    /// </summary>
    public const long SystemRamReservedBytes = 4L * 1024 * 1024 * 1024;

    /// <summary>
    /// The largest share of system RAM an automatically selected model may occupy when it runs from RAM
    /// (nothing fits VRAM). Unlike VRAM, system memory is shared with the OS and every other application,
    /// so a default must not claim most of it: on a 32 GB host this keeps the pick at an 8B-class model
    /// instead of a ~20 GB one. A caller that wants the larger model names it.
    /// </summary>
    public const double SystemRamModelShare = 0.5;

    /// <summary>
    /// The RAM budget for automatic selection: system RAM less <see cref="SystemRamReservedBytes"/>,
    /// capped at <see cref="SystemRamModelShare"/> of system RAM.
    /// </summary>
    public static long SystemRamBudgetBytes(long systemRamBytes)
    {
        if (systemRamBytes <= SystemRamReservedBytes)
            return 0L;
        return Math.Min(systemRamBytes - SystemRamReservedBytes, (long)(systemRamBytes * SystemRamModelShare));
    }

    /// <summary>
    /// Resolves an alias to model information.
    /// Supports both "gguf:alias" format and plain "alias" format.
    /// </summary>
    /// <param name="aliasOrRepoId">The alias (e.g., "gguf:gemma4-e4b", "gemma4-e4b", "gguf:auto") or full repo ID.</param>
    /// <returns>Model information if found, null otherwise. The <see cref="GgufModelInfo.AliasName"/> is populated for registered aliases.</returns>
    public static GgufModelInfo? Resolve(string aliasOrRepoId)
        => Resolve(aliasOrRepoId, ExecutionProvider.Auto);

    /// <summary>
    /// Resolves an alias for a load with <paramref name="provider"/>: <c>"gguf:auto"</c> is selected with
    /// <see cref="GetAutoSelection(ExecutionProvider, int?, AutoSelectionGoal)"/>, the same rule as <c>"default"</c>/<c>"auto"</c>, sized for
    /// <paramref name="contextLength"/> (the load's <c>MaxContextLength</c>; null = <see cref="DefaultBudgetContextLength"/>).
    /// </summary>
    /// <param name="aliasOrRepoId">The alias or repository id.</param>
    /// <param name="provider">The provider the load asks for.</param>
    /// <param name="contextLength">The load's context; null = <see cref="DefaultBudgetContextLength"/>.</param>
    /// <param name="goal">What the auto selection optimizes for when nothing fits VRAM.</param>
    public static GgufModelInfo? Resolve(
        string aliasOrRepoId, ExecutionProvider provider, int? contextLength = null, AutoSelectionGoal goal = AutoSelectionGoal.Quality)
    {
        if (string.IsNullOrWhiteSpace(aliasOrRepoId))
            return null;

        // Handle "gguf:auto" alias - select optimal model based on hardware
        if (aliasOrRepoId.Equals("gguf:auto", StringComparison.OrdinalIgnoreCase))
            return GetAutoSelection(provider, contextLength, goal).Selected;

        // Try direct lookup with gguf: prefix
        if (_models.TryGetValue(aliasOrRepoId, out var info))
            return WithAlias(info, aliasOrRepoId);

        // Try with gguf: prefix added
        if (!aliasOrRepoId.StartsWith("gguf:", StringComparison.OrdinalIgnoreCase))
        {
            var prefixed = $"gguf:{aliasOrRepoId}";
            if (_models.TryGetValue(prefixed, out info))
                return WithAlias(info, prefixed);
        }

        return null;
    }

    private static GgufModelInfo WithAlias(GgufModelInfo info, string alias)
        => info with { AliasName = alias.ToLowerInvariant() };

    /// <summary>
    /// Gets the optimal GGUF model based on current hardware profile.
    /// Delegates to the VRAM-aware overload using the current GPU.
    /// </summary>
    public static GgufModelInfo GetAutoModel()
        => GetAutoSelection(
            HardwareProfile.Current.GpuInfo,
            HardwareProfile.Current.SystemMemoryBytes,
            DefaultBudgetContextLength,
            excludeKnownIssues: null).Selected;

    /// <summary>
    /// Gets the optimal GGUF model based on actual available VRAM, including KV cache footprint.
    /// Sorts candidates by total VRAM footprint (weights + KV @ default context) descending,
    /// selects largest that fits, falls back to smallest if nothing fits.
    /// </summary>
    public static GgufModelInfo GetAutoModel(GpuInfo gpu)
        => GetAutoSelection(gpu).Selected;

    /// <summary>
    /// Gets the set of aliases eligible for auto-selection via <see cref="GetAutoSelection(GpuInfo)"/>.
    /// </summary>
    public static IReadOnlySet<string> GetAutoSelectionAliases() => _autoSelectionAliases;

    /// <summary>
    /// Performs auto-selection and returns the full diagnostic <see cref="ModelSelectionResult"/>
    /// including budget breakdown, candidate list with fit info, and the selection reason.
    /// Uses <see cref="DefaultBudgetContextLength"/> for KV cache estimation.
    /// </summary>
    public static ModelSelectionResult GetAutoSelection(GpuInfo gpu)
        => GetAutoSelection(gpu, DefaultBudgetContextLength);

    /// <summary>
    /// Performs auto-selection with an explicit budget context length for KV cache estimation.
    /// </summary>
    public static ModelSelectionResult GetAutoSelection(GpuInfo gpu, int budgetContextLength)
        => GetAutoSelection(gpu, budgetContextLength, null);

    /// <summary>
    /// Performs auto-selection, optionally excluding models with specific known issues.
    /// Models whose <see cref="GgufModelInfo.KnownIssues"/> intersects <paramref name="excludeKnownIssues"/>
    /// are removed before selection. Pass <c>null</c> to include all models (same as the two-param overload).
    /// </summary>
    public static ModelSelectionResult GetAutoSelection(
        GpuInfo gpu,
        int budgetContextLength,
        IReadOnlyCollection<string>? excludeKnownIssues)
        // GPU-only overload: no RAM information, so RAM fallback is disabled (systemRamBytes = 0).
        => GetAutoSelection(gpu, systemRamBytes: 0, budgetContextLength, excludeKnownIssues);

    /// <summary>
    /// Performs auto-selection considering both the VRAM budget and the system RAM budget.
    /// Prefers the largest model that fits VRAM (full GPU); if none fits VRAM, picks the largest
    /// that fits system RAM (CPU / partial offload) so a low-VRAM, high-RAM machine is not stuck
    /// with the smallest model; otherwise falls back to the smallest. Pass <paramref name="systemRamBytes"/>
    /// = 0 to disable the RAM path (pure VRAM selection).
    /// </summary>
    public static ModelSelectionResult GetAutoSelection(
        GpuInfo gpu,
        long systemRamBytes,
        int budgetContextLength,
        IReadOnlyCollection<string>? excludeKnownIssues,
        AutoSelectionGoal goal = AutoSelectionGoal.Quality)
    {
        var safetyMargin = VramBudget.GetRecommendedSafetyMargin(gpu);
        var availableVram = VramBudget.GetAvailableBytes(gpu, safetyMargin);
        return Select(availableVram, safetyMargin, systemRamBytes, budgetContextLength, excludeKnownIssues, goal);
    }

    /// <summary>
    /// The selection behind <c>"default"</c>, <c>"auto"</c> and <c>"gguf:auto"</c> for a load with
    /// <paramref name="provider"/> — one rule for all three names. The profile is
    /// <see cref="HardwareProfile.For"/>: an explicit <see cref="ExecutionProvider.Cpu"/> selects from system
    /// memory alone (the VRAM budget, including <see cref="VramBudget.BudgetOverrideEnvVar"/>, does not apply to a
    /// load that ruled the GPU out) and never probes the GPU; any other provider selects from the detected GPU and
    /// falls back to system memory when no candidate fits VRAM.
    /// </summary>
    /// <param name="provider">The provider the load asks for.</param>
    /// <param name="contextLength">The context the load asks for — each candidate's KV cache is sized for it; null =
    /// <see cref="DefaultBudgetContextLength"/>.</param>
    /// <param name="goal">What to optimize for: when no candidate fits VRAM, the RAM pick; <see cref="AutoSelectionGoal.QuickStart"/> also the pick among those that fit.</param>
    public static ModelSelectionResult GetAutoSelection(
        ExecutionProvider provider, int? contextLength = null, AutoSelectionGoal goal = AutoSelectionGoal.Quality)
    {
        var profile = HardwareProfile.For(provider);
        var budgetContext = contextLength ?? DefaultBudgetContextLength;
        return provider == ExecutionProvider.Cpu
            ? Select(availableVram: 0, safetyMargin: 0, profile.SystemMemoryBytes, budgetContext, excludeKnownIssues: null, goal)
            : GetAutoSelection(profile.GpuInfo, profile.SystemMemoryBytes, budgetContext, excludeKnownIssues: null, goal);
    }

    /// <summary>
    /// Judges any GGUF model against this machine with the rule auto-selection applies to its pool — a catalog entry
    /// outside the pool (<see cref="GetAllModels"/>, <see cref="Resolve(string)"/>), or a model described by its own
    /// <see cref="GgufModelInfo"/> (parameter count, quantization or size). The budget is the one
    /// <see cref="GetAutoSelection(ExecutionProvider, int?, AutoSelectionGoal)"/> uses for <paramref name="provider"/>: an explicit
    /// <see cref="ExecutionProvider.Cpu"/> judges system memory alone; any other provider judges the detected GPU and system memory.
    /// </summary>
    /// <param name="model">The model to judge.</param>
    /// <param name="provider">The provider the load would ask for.</param>
    /// <param name="contextLength">The context the KV cache is sized for; null = <see cref="DefaultBudgetContextLength"/>.</param>
    public static ModelSelectionCandidate Evaluate(GgufModelInfo model, ExecutionProvider provider = ExecutionProvider.Auto, int? contextLength = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        var profile = HardwareProfile.For(provider);
        var availableVram = provider == ExecutionProvider.Cpu
            ? 0L
            : VramBudget.GetAvailableBytes(profile.GpuInfo, VramBudget.GetRecommendedSafetyMargin(profile.GpuInfo));
        return Evaluate(model, availableVram, profile.SystemMemoryBytes, contextLength ?? DefaultBudgetContextLength);
    }

    /// <summary>
    /// Judges <paramref name="model"/> against explicit budgets — the deterministic form of
    /// <see cref="Evaluate(GgufModelInfo, ExecutionProvider, int?)"/> (and of the per-candidate judgement in
    /// <see cref="GetAutoSelection(GpuInfo, long, int, IReadOnlyCollection{string}?, AutoSelectionGoal)"/>).
    /// </summary>
    /// <param name="model">The model to judge.</param>
    /// <param name="availableVramBytes">The VRAM budget (after the safety margin); 0 = no GPU.</param>
    /// <param name="systemRamBytes">Total system memory; the reserve (<see cref="SystemRamReservedBytes"/>) is taken off it. 0 = no RAM path.</param>
    /// <param name="contextLength">The context the KV cache is sized for.</param>
    public static ModelSelectionCandidate Evaluate(GgufModelInfo model, long availableVramBytes, long systemRamBytes, int contextLength)
    {
        ArgumentNullException.ThrowIfNull(model);
        return EvaluateCandidate(model, availableVramBytes, SystemRamBudgetBytes(systemRamBytes), contextLength);
    }

    /// <summary>
    /// The catalog's recommendation ladder judged against this machine: which models to offer, in what order, which one
    /// <c>gguf:auto</c> would pick, and which is the largest that runs well here. The ladder is the catalog entries that
    /// carry a <see cref="GgufModelInfo.Tier"/> — a pool wider than the one automatic selection draws from, so a machine with
    /// a great deal of memory reaches the upper tiers — and every rung is judged with the rule automatic selection and the
    /// loader share (<see cref="Evaluate(GgufModelInfo, ExecutionProvider, int?)"/>). A rung that does not fit stays in the
    /// list, marked by its <see cref="RecommendedModel.Judgement"/>; the application decides whether to show it.
    /// </summary>
    /// <param name="provider">The provider the load would ask for; an explicit <see cref="ExecutionProvider.Cpu"/> judges system memory alone.</param>
    /// <param name="contextLength">The context each KV cache is sized for; null = <see cref="DefaultBudgetContextLength"/>.</param>
    /// <param name="goal">What the automatic pick optimizes for (<see cref="RecommendedModel.IsAutomaticPick"/>).</param>
    /// <param name="excludeKnownIssues">Rungs whose <see cref="GgufModelInfo.KnownIssues"/> intersect these tags are left out of the ladder and of the automatic pick.</param>
    public static ModelRecommendation Recommend(
        ExecutionProvider provider = ExecutionProvider.Auto,
        int? contextLength = null,
        AutoSelectionGoal goal = AutoSelectionGoal.Quality,
        IReadOnlyCollection<string>? excludeKnownIssues = null)
    {
        var profile = HardwareProfile.For(provider);
        var safetyMargin = provider == ExecutionProvider.Cpu ? 0d : VramBudget.GetRecommendedSafetyMargin(profile.GpuInfo);
        var availableVram = provider == ExecutionProvider.Cpu ? 0L : VramBudget.GetAvailableBytes(profile.GpuInfo, safetyMargin);
        return RecommendCore(availableVram, safetyMargin, profile.SystemMemoryBytes, contextLength ?? DefaultBudgetContextLength, excludeKnownIssues, goal);
    }

    /// <summary>
    /// <see cref="Recommend(ExecutionProvider, int?, AutoSelectionGoal, IReadOnlyCollection{string}?)"/> against explicit
    /// budgets — the deterministic form, for tests and for sizing a machine that is not this one.
    /// </summary>
    /// <param name="availableVramBytes">The VRAM budget (after the safety margin); 0 = no GPU.</param>
    /// <param name="systemRamBytes">Total system memory; the reserve (<see cref="SystemRamReservedBytes"/>) is taken off it. 0 = no RAM path.</param>
    /// <param name="contextLength">The context each KV cache is sized for.</param>
    /// <param name="excludeKnownIssues">Rungs whose known issues intersect these tags are left out.</param>
    /// <param name="goal">What the automatic pick optimizes for.</param>
    public static ModelRecommendation Recommend(
        long availableVramBytes,
        long systemRamBytes,
        int contextLength,
        IReadOnlyCollection<string>? excludeKnownIssues = null,
        AutoSelectionGoal goal = AutoSelectionGoal.Quality)
        => RecommendCore(availableVramBytes, safetyMargin: 0d, systemRamBytes, contextLength, excludeKnownIssues, goal);

    private static ModelRecommendation RecommendCore(
        long availableVram,
        double safetyMargin,
        long systemRamBytes,
        int contextLength,
        IReadOnlyCollection<string>? excludeKnownIssues,
        AutoSelectionGoal goal)
    {
        var availableRam = SystemRamBudgetBytes(systemRamBytes);
        var automaticAlias = Select(availableVram, safetyMargin, systemRamBytes, contextLength, excludeKnownIssues, goal).Selected.AliasName;

        var rungs = _models
            .Where(kv => kv.Value.Tier is not null)
            .Where(kv => excludeKnownIssues is not { Count: > 0 } || !kv.Value.KnownIssues.Any(excludeKnownIssues.Contains))
            .Select(kv => (Alias: kv.Key, Tier: kv.Value.Tier!.Value, Judgement: EvaluateCandidate(WithAlias(kv.Value, kv.Key), availableVram, availableRam, contextLength)))
            .OrderBy(r => r.Judgement.TotalBytes)
            .ThenBy(r => r.Tier)
            .ToList();

        var smallestUsable = rungs.FindIndex(r => r.Judgement.Fits || r.Judgement.FitsInSystemRam);
        var best = rungs.FindLastIndex(r => r.Judgement.Fits);
        if (best < 0)
            best = rungs.FindLastIndex(r => r.Judgement.FitsInSystemRam);

        return new ModelRecommendation
        {
            Models = rungs
                .Select((r, i) => new RecommendedModel
                {
                    Alias = r.Alias,
                    Tier = r.Tier,
                    DisplayName = NameForPeople(r.Judgement.Model.DisplayName),
                    Judgement = r.Judgement,
                    IsAutomaticPick = string.Equals(r.Alias, automaticAlias, StringComparison.OrdinalIgnoreCase),
                    IsSmallestUsable = i == smallestUsable,
                    IsBestThatRunsWell = i == best,
                })
                .ToList(),
            AvailableVramBytes = availableVram,
            AvailableSystemRamBytes = availableRam,
            ContextLength = contextLength,
            Goal = goal,
            CatalogRevision = GeneratorCatalog.Revision,
        };
    }

    /// <summary>The display name without a trailing parenthetical — the quantization or a note such as "MoE", which are not a name.</summary>
    private static string NameForPeople(string displayName)
    {
        var open = displayName.LastIndexOf(" (", StringComparison.Ordinal);
        return open > 0 && displayName.EndsWith(')') ? displayName[..open] : displayName;
    }

    private static ModelSelectionResult Select(
        long availableVram,
        double safetyMargin,
        long systemRamBytes,
        int budgetContextLength,
        IReadOnlyCollection<string>? excludeKnownIssues,
        AutoSelectionGoal goal) =>
        Select(
            _models.Where(kv => _autoSelectionAliases.Contains(kv.Key)),
            () => WithAlias(_models["gguf:entry"], "gguf:entry"),
            availableVram, safetyMargin, systemRamBytes, budgetContextLength, excludeKnownIssues, goal);

    /// <summary>
    /// The selection rule over a given pool of (alias, model) pairs: the shipped pool for every caller, a made-up one for
    /// the tests, so the rule — largest fit, the KV cache counted, the RAM path, the fallback — is tested without the
    /// models the registry happens to ship this release. <paramref name="smallestFallback"/> answers when the pool is empty.
    /// </summary>
    internal static ModelSelectionResult Select(
        IEnumerable<KeyValuePair<string, GgufModelInfo>> pool,
        Func<GgufModelInfo> smallestFallback,
        long availableVram,
        double safetyMargin,
        long systemRamBytes,
        int budgetContextLength,
        IReadOnlyCollection<string>? excludeKnownIssues,
        AutoSelectionGoal goal)
    {
        var availableRam = SystemRamBudgetBytes(systemRamBytes);

        var eligible = excludeKnownIssues is { Count: > 0 }
            ? pool.Where(kv => !kv.Value.KnownIssues.Any(excludeKnownIssues.Contains))
            : pool;

        var candidates = eligible
            .Select(kv => EvaluateCandidate(WithAlias(kv.Value, kv.Key), availableVram, availableRam, budgetContextLength))
            .OrderByDescending(c => c.TotalBytes)
            .ToList();

        GgufModelInfo selected;
        ModelSelectionReason reason;

        // Candidates are ordered largest first (by what they hold in memory): the largest VRAM fit is the first one.
        // QuickStart weighs the download instead — the weights file, not the KV cache — and takes the smallest.
        var quickStart = goal == AutoSelectionGoal.QuickStart;
        var fittingVram = quickStart
            ? candidates.Where(c => c.Fits).MinBy(c => c.WeightsBytes)
            : candidates.FirstOrDefault(c => c.Fits);
        // Quality takes the largest RAM fit, Responsive the smallest.
        var fittingRam = quickStart
            ? candidates.Where(c => c.FitsInSystemRam).MinBy(c => c.WeightsBytes)
            : goal == AutoSelectionGoal.Responsive
                ? candidates.LastOrDefault(c => c.FitsInSystemRam)
                : candidates.FirstOrDefault(c => c.FitsInSystemRam);

        if (fittingVram is not null)
        {
            selected = fittingVram.Model;
            reason = ModelSelectionReason.Fits;
        }
        else if (fittingRam is not null)
        {
            // Nothing fits VRAM, but RAM can hold it — run on CPU/partial offload (the goal picks which).
            selected = fittingRam.Model;
            reason = ModelSelectionReason.FitsInSystemRam;
        }
        else
        {
            var smallest = candidates.LastOrDefault()?.Model
                ?? smallestFallback();
            selected = smallest;
            reason = ModelSelectionReason.FallbackToSmallest;
        }

        return new ModelSelectionResult
        {
            Selected = selected,
            Reason = reason,
            AvailableVramBytes = availableVram,
            AvailableSystemRamBytes = availableRam,
            SafetyMargin = safetyMargin,
            BudgetContextLength = budgetContextLength,
            Goal = goal,
            Candidates = candidates,
        };
    }

    private static ModelSelectionCandidate EvaluateCandidate(
        GgufModelInfo model, long availableVram, long availableRam, int budgetContextLength)
    {
        var weights = ModelMemoryEstimator.EstimateModelSizeBytes(
            model.ParameterCount,
            model.QuantizationType,
            model.EstimatedSizeBytes);

        // KV cache only computable when the entry carries its layout.
        long kvCache = model.EstimateKvCacheBytes(budgetContextLength) ?? 0L;

        // The GPU judgement is the loader's own (GgufMemoryModel): a model recommended here is one the load runs on
        // the GPU. System RAM keeps its own, stricter budget (the machine must stay usable beside the model).
        var total = weights + kvCache;
        return new ModelSelectionCandidate
        {
            Model = model,
            WeightsBytes = weights,
            KvCacheBytes = kvCache,
            Fits = GgufMemoryModel.Fits(availableVram, weights, kvCache, model.IsMixtureOfExperts),
            FitsInSystemRam = availableRam > 0 && total <= availableRam,
        };
    }

    /// <summary>
    /// Gets all registered GGUF models.
    /// </summary>
    public static IReadOnlyList<GgufModelInfo> GetAllModels() =>
        _models.Values.ToList();

    /// <summary>
    /// Gets GGUF models filtered by license tier.
    /// </summary>
    public static IReadOnlyList<GgufModelInfo> GetModelsByLicense(LicenseTier tier) =>
        _models.Values.Where(m => m.License == tier).ToList();

    /// <summary>
    /// Checks if a string is a known GGUF alias.
    /// Only matches "gguf:"-prefixed aliases (e.g., "gguf:gemma4-e4b", "gguf:gemma4-e2b", "gguf:auto").
    /// Plain aliases like "default" or "entry" are reserved for ONNX models.
    /// </summary>
    public static bool IsAlias(string value)
    {
        if (string.IsNullOrWhiteSpace(value))
            return false;

        // Only match if it starts with "gguf:" prefix
        // Plain aliases without prefix are reserved for ONNX ModelRegistry
        if (!value.StartsWith("gguf:", StringComparison.OrdinalIgnoreCase))
            return false;

        // Handle "gguf:auto" special alias
        if (value.Equals("gguf:auto", StringComparison.OrdinalIgnoreCase))
            return true;

        return _models.ContainsKey(value);
    }

    // COMPAT(remove-after: 0.150.0) — names retired in 0.145.0 when the tier aliases lost their model family and
    // generation. They load nothing; the hint only tells the person who typed one what replaced it.
    private static readonly Dictionary<string, string> _retiredAliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["gguf:qwen3-fast"] = "it is now 'gguf:entry'",
        ["gguf:qwen3-default"] = "it is now 'gguf:basic'",
        ["gguf:qwen3-balanced"] = "it is now 'gguf:balanced'",
        ["gguf:qwen3-quality"] = "it is now 'gguf:advanced'",
        ["gguf:qwen3-large"] = "it is now 'gguf:qwen3.6-35b-a3b-q4_k_m' (the same model, off the ladder)",
        ["gguf:xlarge"] = "it is now 'gguf:frontier'",
        ["gguf:gemma4-fast"] = "it is now 'gguf:gemma4-e2b' (named for the model; Gemma 4 is off the ladder)",
        ["gguf:gemma4-default"] = "it is now 'gguf:gemma4-e4b'",
        ["gguf:gemma4-balanced"] = "it is now 'gguf:gemma4-e4b-q8_0'",
        ["gguf:gemma4-quality"] = "it is now 'gguf:gemma4-26b-a4b'",
        ["gguf:gemma4-large"] = "it is now 'gguf:gemma4-31b'",
    };

    /// <summary>
    /// When <paramref name="alias"/> is a GGUF alias that was retired, the sentence that says what replaced it;
    /// otherwise <see langword="null"/>. The retired name never resolves — this is only for the error message.
    /// </summary>
    public static string? DescribeRetiredAlias(string? alias)
    {
        if (string.IsNullOrWhiteSpace(alias))
            return null;

        var key = alias.StartsWith("gguf:", StringComparison.OrdinalIgnoreCase) ? alias : $"gguf:{alias}";
        return _retiredAliases.TryGetValue(key, out var replacement)
            ? $"'{alias}' is no longer an alias; {replacement}."
            : null;
    }

    /// <summary>
    /// Gets the GGUF catalog's ladder: the occupied rungs, lowest first, each with the alias that names it
    /// (<c>gguf:entry</c> … <c>gguf:frontier</c>) and its model.
    /// </summary>
    public static IReadOnlyList<ModelTierEntry<GgufModelInfo>> GetTiers()
        => _models
            .Where(kv => kv.Value.Tier is not null)
            .OrderBy(kv => kv.Value.Tier)
            .Select(kv => new ModelTierEntry<GgufModelInfo>(kv.Value.Tier!.Value, kv.Key, WithAlias(kv.Value, kv.Key)))
            .ToList();

    /// <summary>
    /// Gets all available alias names including "gguf:auto".
    /// </summary>
    public static IReadOnlyList<string> GetAliases()
    {
        var aliases = new List<string> { "gguf:auto" };
        aliases.AddRange(_models.Keys);
        return aliases;
    }
}
