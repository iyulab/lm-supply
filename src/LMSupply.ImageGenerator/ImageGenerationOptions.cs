namespace LMSupply.ImageGenerator;

/// <summary>
/// Options for a single image generation request.
/// </summary>
public sealed class ImageGenerationOptions
{
    /// <summary>
    /// Negative prompt to specify what to avoid in the generated image.
    /// Used only with a model that needs a second, unconditional pass for guidance; a latent consistency model that takes the
    /// guidance weight as an input (such as the registry's LCM-Dreamshaper-V7) runs on the prompt alone and ignores it.
    /// </summary>
    public string? NegativePrompt { get; set; }

    /// <summary>
    /// Width of the generated image in pixels.
    /// Must be divisible by 8. Default: 512
    /// </summary>
    public int Width { get; set; } = 512;

    /// <summary>
    /// Height of the generated image in pixels.
    /// Must be divisible by 8. Default: 512
    /// </summary>
    public int Height { get; set; } = 512;

    /// <summary>
    /// The trade between speed and quality to generate with: the model turns it into steps and a guidance scale
    /// (<see cref="Models.ImageGeneratorModelInfo.Presets"/>). <see cref="Steps"/> and <see cref="GuidanceScale"/>, when
    /// given, take precedence over the preset's values. Default: <see cref="ImageGenerationPreset.Balanced"/>
    /// </summary>
    public ImageGenerationPreset Preset { get; set; } = ImageGenerationPreset.Balanced;

    /// <summary>
    /// Number of inference steps, 1 to 50, or <see langword="null"/> for the steps of <see cref="Preset"/> on the loaded
    /// model. Default: null
    /// </summary>
    public int? Steps { get; set; }

    /// <summary>
    /// How strongly the image follows the prompt; 1.0 adds no guidance and higher values follow the prompt more closely.
    /// A latent consistency model distilled with guidance (the registry's LCM-Dreamshaper-V7) takes <c>GuidanceScale - 1</c>
    /// as an input and runs once per step, as the reference pipeline does (its default is 8.5). Any other model uses the
    /// classic classifier-free guidance scale: a value above 1 runs a second, unconditional pass and uses
    /// <see cref="NegativePrompt"/>. <see langword="null"/> takes the guidance of <see cref="Preset"/> on the loaded
    /// model; any value given, 0 included, is used as it is. Default: null
    /// </summary>
    public float? GuidanceScale { get; set; }

    /// <summary>
    /// Random seed for reproducible generation.
    /// Default: null (random seed)
    /// </summary>
    public int? Seed { get; set; }

    /// <summary>
    /// Whether to generate step-by-step preview images.
    /// Default: false (faster without previews)
    /// </summary>
    public bool GeneratePreviews { get; set; }

    /// <summary>
    /// Validates the options and throws if invalid.
    /// </summary>
    internal void Validate()
    {
        if (Width <= 0 || Width % 8 != 0)
            throw new ArgumentException("Width must be a positive multiple of 8.", nameof(Width));

        if (Height <= 0 || Height % 8 != 0)
            throw new ArgumentException("Height must be a positive multiple of 8.", nameof(Height));

        if (Steps is < 1 or > 50)
            throw new ArgumentException("Steps must be between 1 and 50.", nameof(Steps));

        if (GuidanceScale < 0)
            throw new ArgumentException("GuidanceScale must be non-negative.", nameof(GuidanceScale));

        if (!Enum.IsDefined(Preset))
            throw new ArgumentException($"Preset {(int)Preset} is not an {nameof(ImageGenerationPreset)}.", nameof(Preset));
    }

    /// <summary>
    /// The settings this request generates with on a model whose presets are <paramref name="presets"/>: a value given
    /// in <see cref="Steps"/> or <see cref="GuidanceScale"/>, else the one of <see cref="Preset"/>.
    /// </summary>
    internal ImageGenerationSettings Resolve(IReadOnlyDictionary<ImageGenerationPreset, ImageGenerationSettings> presets)
    {
        if (!presets.TryGetValue(Preset, out var preset))
            throw new ArgumentException($"The model defines no {Preset} preset.", nameof(presets));
        return new ImageGenerationSettings(Steps ?? preset.Steps, GuidanceScale ?? preset.GuidanceScale);
    }

    /// <summary>
    /// Creates a copy of these options with a specific seed.
    /// </summary>
    internal ImageGenerationOptions WithSeed(int seed) => new()
    {
        NegativePrompt = NegativePrompt,
        Width = Width,
        Height = Height,
        Preset = Preset,
        Steps = Steps,
        GuidanceScale = GuidanceScale,
        Seed = seed,
        GeneratePreviews = GeneratePreviews
    };
}
