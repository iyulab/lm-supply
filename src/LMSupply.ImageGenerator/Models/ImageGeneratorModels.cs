using System.Collections.ObjectModel;
using LMSupply.Core;

namespace LMSupply.ImageGenerator.Models;

/// <summary>
/// Provides definitions for built-in supported image generation models.
/// All models use Latent Consistency Model (LCM) for fast inference (2-8 steps). How fast and how detailed one image is
/// generated is <see cref="ImageGenerationOptions.Preset"/>, not a model name.
/// </summary>
public static class ImageGeneratorModels
{
    /// <summary>
    /// Gets the default model.
    /// </summary>
    public static ImageGeneratorModelInfo Default => LcmDreamshaperV7;

    /// <summary>
    /// The presets of LCM-Dreamshaper-V7: 2, 4 and 8 steps, with more guidance for <see cref="ImageGenerationPreset.Quality"/>
    /// (the steps and guidance the <c>fast</c>, <c>default</c> and <c>quality</c> aliases recorded up to 0.144.0).
    /// </summary>
    // Read-only: every model info that names this model shares the one instance, so no caller can change another's presets.
    internal static IReadOnlyDictionary<ImageGenerationPreset, ImageGenerationSettings> LcmDreamshaperV7Presets { get; } =
        new ReadOnlyDictionary<ImageGenerationPreset, ImageGenerationSettings>(new Dictionary<ImageGenerationPreset, ImageGenerationSettings>
        {
            [ImageGenerationPreset.Fast] = new(2, 1.0f),
            [ImageGenerationPreset.Balanced] = new(4, 1.0f),
            [ImageGenerationPreset.Quality] = new(8, 1.5f),
        });

    /// <summary>
    /// LCM-Dreamshaper-V7 - Default model.
    /// 512x512, ~1GB; presets 2, 4 and 8 steps (<see cref="LcmDreamshaperV7Presets"/>).
    /// </summary>
    public static ImageGeneratorModelInfo LcmDreamshaperV7 { get; } = new()
    {
        ModelId = "TheyCallMeHex/LCM-Dreamshaper-V7-ONNX",
        AliasName = "default",
        Tier = ModelTier.Basic,
        ModelName = "LCM-Dreamshaper-V7",
        Description = "Default: LCM-Dreamshaper-V7",
        Architecture = "LCM",
        Provider = ExecutionProvider.Auto,
        IsFp16 = false,
        DefaultWidth = 512,
        DefaultHeight = 512,
        Presets = LcmDreamshaperV7Presets
    };

    /// <summary>
    /// LCM-Dreamshaper-V7 by its model name: the same model and presets as <see cref="LcmDreamshaperV7"/>.
    /// </summary>
    public static ImageGeneratorModelInfo LcmDreamshaperV7Direct { get; } = new()
    {
        ModelId = "TheyCallMeHex/LCM-Dreamshaper-V7-ONNX",
        AliasName = "lcm-dreamshaper-v7",
        ModelName = "LCM-Dreamshaper-V7",
        Description = "LCM-Dreamshaper-V7 (direct reference)",
        Architecture = "LCM",
        Provider = ExecutionProvider.Auto,
        IsFp16 = false,
        DefaultWidth = 512,
        DefaultHeight = 512,
        Presets = LcmDreamshaperV7Presets
    };

    /// <summary>
    /// LCM-SSD-1B - Smaller, faster alternative (1B params).
    /// </summary>
    public static ImageGeneratorModelInfo LcmSsd1B { get; } = new()
    {
        ModelId = "segmind/LCM-SSD-1B-onnx",
        AliasName = "lcm-ssd-1b",
        ModelName = "LCM-SSD-1B",
        Description = "LCM-SSD-1B: Smaller, faster alternative (1B params)",
        Architecture = "LCM",
        Provider = ExecutionProvider.Auto,
        IsFp16 = false,
        DefaultWidth = 512,
        DefaultHeight = 512,
        // The only guidance recorded for this model is 1.0, so only the steps change between presets.
        Presets = new Dictionary<ImageGenerationPreset, ImageGenerationSettings>
        {
            [ImageGenerationPreset.Fast] = new(2, 1.0f),
            [ImageGenerationPreset.Balanced] = new(4, 1.0f),
            [ImageGenerationPreset.Quality] = new(8, 1.0f),
        }
    };

    /// <summary>
    /// Gets all built-in models.
    /// </summary>
    public static IReadOnlyList<ImageGeneratorModelInfo> All { get; } =
    [
        LcmDreamshaperV7,       // default
        LcmDreamshaperV7Direct, // lcm-dreamshaper-v7
        LcmSsd1B                // lcm-ssd-1b
    ];
}
