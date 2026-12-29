using System.Diagnostics;
using LMSupply.Download;
using LMSupply.Hardware;

namespace LMSupply.Reranker.Models;

/// <summary>
/// Model registry for the Reranker domain.
/// </summary>
public sealed class RerankerModelRegistry : ModelRegistryBase<RerankerModelInfo>
{
    // COMPAT(remove-after: 0.150.0) — names retired in 0.145.0. They load nothing; the hint tells the
    // person who typed one what replaced it.
    private static readonly Dictionary<string, string> _retiredAliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["fast"] = "it is now 'entry'",
        ["quality"] = "it is now 'balanced'",
        ["large"] = "it is now 'advanced'",
    };

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, string> RetiredAliases => _retiredAliases;

    /// <summary>
    /// Gets the default registry instance with built-in models.
    /// </summary>
    public static RerankerModelRegistry Default { get; } = CreateDefault();

    /// <summary>
    /// Builds the default registry: built-in models plus the user's
    /// ~/.lmsupply/aliases.json "reranker" section (fail-soft).
    /// </summary>
    internal static RerankerModelRegistry CreateDefault()
        => AliasConfiguration.ApplyDomain(new RerankerModelRegistry(RerankerModels.All), AliasConfiguration.Domains.Reranker);

    /// <summary>
    /// Initializes a new registry with the specified system models.
    /// </summary>
    /// <param name="systemModels">Models to register as system defaults.</param>
    public RerankerModelRegistry(IEnumerable<RerankerModelInfo> systemModels)
        : base(systemModels) { }

    /// <summary>
    /// Gets the optimal model based on current hardware profile.
    /// Uses PerformanceTier to select appropriate model size.
    /// </summary>
    /// <remarks>See <see cref="ForTier"/> for the mapping.</remarks>
    protected override RerankerModelInfo GetAutoModel()
    {
        var tier = HardwareProfile.Current.Tier;
        Trace.TraceInformation($"[RerankerModelRegistry] Auto-selecting model for tier: {tier}");

        return ForTier(tier) with { AliasName = "auto" };
    }

    /// <summary>
    /// The model <c>auto</c> resolves to on a hardware tier.
    /// </summary>
    /// <remarks>
    /// - Low:         ms-marco-MiniLM-L-6-v2 (22M params) — fast, English-only
    /// - Medium:      bge-reranker-base (278M params) — balanced, multilingual
    /// - High, Ultra: bge-reranker-v2-m3 (568M params) — 100+ languages, 8K context
    /// High and Ultra resolved to bge-reranker-large before 0.68.0. v2-m3 is the same size, reads further and covers more
    /// languages; both rank a Korean query correctly where the English-only models do not.
    /// </remarks>
    internal static RerankerModelInfo ForTier(PerformanceTier tier) => tier switch
    {
        PerformanceTier.Ultra or PerformanceTier.High => RerankerModels.BgeRerankerV2M3,
        PerformanceTier.Medium => RerankerModels.BgeRerankerBase,
        _ => RerankerModels.MsMarcoMiniLML6V2
    };

    /// <summary>
    /// Creates a fallback model info for unknown model IDs (HuggingFace repos or local paths).
    /// </summary>
    protected override RerankerModelInfo CreateFallbackModelInfo(string modelId)
    {
        Trace.TraceInformation($"[RerankerModelRegistry] Creating fallback model info for: {modelId}");

        // Check if it's a local path with an ONNX file
        if (modelId.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase) ||
            Path.IsPathRooted(modelId) ||
            modelId.StartsWith("./", StringComparison.Ordinal) ||
            modelId.StartsWith("../", StringComparison.Ordinal) ||
            modelId.StartsWith(".\\", StringComparison.Ordinal) ||
            modelId.StartsWith("..\\", StringComparison.Ordinal))
        {
            return CreateLocalModelInfo(modelId);
        }

        return CreateHuggingFaceModelInfo(modelId);
    }

    private static RerankerModelInfo CreateLocalModelInfo(string path)
    {
        var fullPath = Path.GetFullPath(path);
        var directory = Path.GetDirectoryName(fullPath) ?? ".";
        var fileName = Path.GetFileName(fullPath);

        return new RerankerModelInfo
        {
            Id = fullPath,
            AliasName = "local",
            DisplayName = $"Local: {fileName}",
            Parameters = 0,
            MaxSequenceLength = 512,
            IsLengthAssumed = true,
            SizeBytes = CacheManager.TryGetContentLength(fullPath, out var size) ? size : 0,
            OnnxFile = fileName,
            TokenizerFile = "tokenizer.json",
            Description = $"Local model from {directory}",
            IsMultilingual = false
        };
    }

    private static RerankerModelInfo CreateHuggingFaceModelInfo(string modelId)
    {
        var parts = modelId.Split('/');
        var name = parts.Length > 1 ? parts[1] : modelId;

        return new RerankerModelInfo
        {
            Id = modelId,
            AliasName = modelId,
            DisplayName = name,
            Parameters = 0,
            MaxSequenceLength = 512,
            IsLengthAssumed = true,
            SizeBytes = 0,
            OnnxFile = "onnx/model.onnx",
            TokenizerFile = "tokenizer.json",
            Description = $"Custom model: {modelId}",
            IsMultilingual = false
        };
    }
}
