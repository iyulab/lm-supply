namespace LMSupply.ImageGenerator;

/// <summary>
/// The trade between speed and image quality a request asks for. What each preset means (its steps and guidance) is the
/// model's: see <see cref="Models.ImageGeneratorModelInfo.Presets"/>. A value given in
/// <see cref="ImageGenerationOptions.Steps"/> or <see cref="ImageGenerationOptions.GuidanceScale"/> takes precedence.
/// </summary>
public enum ImageGenerationPreset
{
    /// <summary>The model's usual settings. The default.</summary>
    Balanced = 0,

    /// <summary>Fewer steps: faster, and the image is softer and less detailed.</summary>
    Fast = 1,

    /// <summary>More steps (and, where the model says so, more guidance): slower, and the image is more detailed.</summary>
    Quality = 2,
}

/// <summary>
/// The steps and guidance scale one preset stands for on one model.
/// </summary>
/// <param name="Steps">Number of inference steps.</param>
/// <param name="GuidanceScale">Guidance scale (see <see cref="ImageGenerationOptions.GuidanceScale"/>).</param>
public readonly record struct ImageGenerationSettings(int Steps, float GuidanceScale);
