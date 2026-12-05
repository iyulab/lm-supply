using System.Diagnostics;

namespace LMSupply.ImageGenerator.Models;

/// <summary>
/// Model registry for the ImageGenerator domain.
/// </summary>
public sealed class ImageGeneratorModelRegistry : ModelRegistryBase<ImageGeneratorModelInfo>
{
    // COMPAT(remove-after: 0.150.0) — names retired in 0.145.0. They load nothing; the hint tells the person who typed one
    // what replaced it.
    private static readonly Dictionary<string, string> _retiredAliases = new(StringComparer.OrdinalIgnoreCase)
    {
        ["fast"] = "it was a step preset of 'default': load 'default' and set ImageGenerationOptions.Preset = ImageGenerationPreset.Fast",
        ["quality"] = "it was a step preset of 'default': load 'default' and set ImageGenerationOptions.Preset = ImageGenerationPreset.Quality",
        ["lcm-ssd-1b"] = "its repository (segmind/LCM-SSD-1B-onnx) is not publicly available and the model, an SDXL derivative with two text encoders, does not run in this pipeline; use 'default'",
    };

    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, string> RetiredAliases => _retiredAliases;

    /// <summary>
    /// Gets the default registry instance with built-in models.
    /// </summary>
    public static ImageGeneratorModelRegistry Default { get; } = CreateDefault();

    /// <summary>
    /// Builds the default registry: built-in models plus the user's
    /// ~/.lmsupply/aliases.json "imagegenerator" section (fail-soft).
    /// </summary>
    internal static ImageGeneratorModelRegistry CreateDefault()
        => AliasConfiguration.ApplyDomain(new ImageGeneratorModelRegistry(ImageGeneratorModels.All), AliasConfiguration.Domains.ImageGenerator);

    /// <summary>
    /// Initializes a new registry with the specified system models.
    /// </summary>
    /// <param name="systemModels">Models to register as system defaults.</param>
    public ImageGeneratorModelRegistry(IEnumerable<ImageGeneratorModelInfo> systemModels)
        : base(systemModels) { }

    /// <summary>
    /// <c>auto</c> is the default model: the domain has one model that runs here, and how fast it generates is the request's
    /// <see cref="ImageGenerationOptions.Preset"/>, not the hardware's (a slow machine asks for
    /// <see cref="ImageGenerationPreset.Fast"/>).
    /// </summary>
    protected override ImageGeneratorModelInfo GetAutoModel()
    {
        var model = ImageGeneratorModels.Default;
        return new ImageGeneratorModelInfo
        {
            ModelId = model.ModelId,
            AliasName = "auto",
            ModelName = model.ModelName,
            Description = model.Description,
            Architecture = model.Architecture,
            Provider = model.Provider,
            IsFp16 = model.IsFp16,
            DefaultWidth = model.DefaultWidth,
            DefaultHeight = model.DefaultHeight,
            Presets = model.Presets
        };
    }

    /// <summary>
    /// Creates a fallback model info for unknown model IDs (HuggingFace repos or local paths).
    /// </summary>
    protected override ImageGeneratorModelInfo CreateFallbackModelInfo(string modelId)
    {
        Trace.TraceInformation($"[ImageGeneratorModelRegistry] Creating fallback model info for: {modelId}");

        var parts = modelId.Split('/');
        var name = parts.Length > 1 ? parts[1] : modelId;

        return new ImageGeneratorModelInfo
        {
            ModelId = modelId,
            AliasName = modelId,
            ModelName = name,
            Description = $"Custom model: {modelId}",
            Architecture = "LCM",
            Provider = ExecutionProvider.Auto,
            IsFp16 = false,
            DefaultWidth = 512,
            DefaultHeight = 512,
            // A model this library does not list is taken for an LCM like the default one, with its presets.
            Presets = ImageGeneratorModels.LcmDreamshaperV7Presets
        };
    }

    /// <summary>
    /// Converts an <see cref="ImageGeneratorModelInfo"/> to a <see cref="ModelDefinition"/>
    /// for use with the internal inference pipeline.
    /// </summary>
    internal static ModelDefinition ToModelDefinition(ImageGeneratorModelInfo info)
    {
        return new ModelDefinition(info.ModelId, info.ModelName, info.Presets);
    }
}
