namespace LMSupply.ImageGenerator.Models;

/// <summary>
/// Definition of a known image generation model.
/// </summary>
/// <param name="RepoId">HuggingFace repository ID.</param>
/// <param name="FriendlyName">Human-readable model name.</param>
/// <param name="Presets">The steps and guidance scale each <see cref="ImageGenerationPreset"/> stands for on this model.</param>
public readonly record struct ModelDefinition(
    string RepoId,
    string? FriendlyName,
    IReadOnlyDictionary<ImageGenerationPreset, ImageGenerationSettings> Presets);
