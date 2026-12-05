using System.Diagnostics;

namespace LMSupply.Embedder.Utils;

/// <summary>
/// Model registry for the Embedder domain.
/// </summary>
public sealed class EmbedderModelRegistry : ModelRegistryBase<EmbedderModelInfo>
{
    // COMPAT(remove-after: 0.150.0) — names retired in 0.145.0. They load nothing; the hint tells the
    // person who typed one what replaced it.
    private static readonly Dictionary<string, string> _retiredAliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["fast"] = "it is now 'entry'",
        ["quality"] = "it named the same model as 'default'; use 'basic' (or 'default')",
        ["large"] = "it is now 'multilingual-e5-large', a model name — no rung holds it",
    };

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, string> RetiredAliases => _retiredAliases;

    /// <summary>
    /// Auto-selection candidates sorted by size descending (largest first). All of them are multilingual like the default:
    /// the memory budget chooses the size, never the languages the vectors serve.
    /// </summary>
    internal static readonly EmbedderModelInfo[] AutoCandidates =
    [
        DefaultModels.BgeM3DefaultAlias,         // 568M params, 1024 dims, 8K context, 100+ langs
        DefaultModels.MultilingualE5Large,       // 560M params, 1024 dims
        DefaultModels.MultilingualE5Base,        // 278M params, 768 dims
        DefaultModels.MultilingualE5SmallAlias,  // 118M params, 384 dims
    ];

    /// <summary>
    /// Gets the default registry instance with built-in models.
    /// </summary>
    public static EmbedderModelRegistry Default { get; } = CreateDefault();

    /// <summary>
    /// Builds the default registry: built-in models plus the user's
    /// ~/.lmsupply/aliases.json "embedder" section (fail-soft).
    /// </summary>
    internal static EmbedderModelRegistry CreateDefault()
        => AliasConfiguration.ApplyDomain(new EmbedderModelRegistry(DefaultModels.All), AliasConfiguration.Domains.Embedder);

    /// <summary>
    /// Initializes a new registry with the specified system models.
    /// </summary>
    /// <param name="systemModels">Models to register as system defaults.</param>
    public EmbedderModelRegistry(IEnumerable<EmbedderModelInfo> systemModels)
        : base(systemModels) { }

    /// <summary>
    /// Gets the optimal model based on available VRAM.
    /// Selects the largest model that fits in available GPU memory,
    /// falling back to the smallest model if none fit.
    /// </summary>
    protected override EmbedderModelInfo GetAutoModel()
    {
        return SelectLargestFitting(AutoCandidates) with { AliasName = "auto" };
    }

    /// <summary>
    /// Creates a fallback model info for unknown model IDs (HuggingFace repos or local paths).
    /// </summary>
    protected override EmbedderModelInfo CreateFallbackModelInfo(string modelId)
    {
        Trace.TraceInformation($"[EmbedderModelRegistry] Creating fallback model info for: {modelId}");

        return new EmbedderModelInfo
        {
            RepoId = modelId,
            AliasName = modelId,
            Dimensions = 384,
            MaxSequenceLength = 512,
            PoolingMode = PoolingMode.Mean,
            DoLowerCase = false,
            Description = $"Custom model: {modelId}",
            Subfolder = "onnx"
        };
    }
}
