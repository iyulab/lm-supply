using LMSupply.Core.Download;
using LMSupply.Hardware;

namespace LMSupply.Translator.Models;

/// <summary>
/// What a translation model runs on.
/// </summary>
public enum TranslatorModelFormat
{
    /// <summary>An encoder-decoder model on ONNX Runtime (OPUS-MT), one model per language pair.</summary>
    Onnx,

    /// <summary>A multilingual translation model in one GGUF file, on llama-server.</summary>
    Gguf
}

/// <summary>
/// Information about a translation model.
/// </summary>
public sealed class TranslatorModelInfo : IModelInfoBase, IModelMemoryInfo
{
    /// <summary>
    /// Gets or sets the model identifier (HuggingFace repo or local path).
    /// </summary>
    public required string Id { get; init; }

    /// <summary>
    /// Gets or sets the short alias name for the model.
    /// </summary>
    public required string AliasName { get; init; }

    /// <summary>
    /// Gets or sets the display name.
    /// </summary>
    public required string DisplayName { get; init; }

    /// <summary>
    /// Gets or sets the model architecture (e.g., "MarianMT", "NLLB").
    /// </summary>
    public required string Architecture { get; init; }

    /// <summary>
    /// Gets or sets the source language code; <c>auto</c> for a multilingual model, which reads it from the text.
    /// </summary>
    public required string SourceLanguage { get; init; }

    /// <summary>
    /// Gets or sets the target language code; <c>auto</c> for a multilingual model loaded by name, which needs
    /// <see cref="TranslatorOptions.TargetLanguage"/>.
    /// </summary>
    public required string TargetLanguage { get; init; }

    /// <summary>
    /// Gets or sets what the model runs on.
    /// </summary>
    public TranslatorModelFormat Format { get; init; }

    /// <summary>
    /// Gets or sets the number of parameters in millions.
    /// </summary>
    public float ParametersM { get; init; }

    /// <summary>
    /// Gets or sets the size in bytes of the model's full-precision export (encoder + merged decoder) — the figure memory
    /// estimates are based on. It is not what a load downloads: with auto-discovery the load takes the quantization
    /// <see cref="LMSupplyOptionsBase.QuantizationHint"/> or the hardware tier picks (fp16 or int8 where the repository
    /// publishes them, often half of this or less). For a GGUF model it is the file a load takes when no quantization is named.
    /// </summary>
    public long SizeBytes { get; init; }

    /// <summary>
    /// Gets or sets the BLEU score on the benchmark dataset; 0 when none is recorded. The figures come from each model's
    /// publisher and different test sets, so they do not compare one model with another.
    /// </summary>
    public float BleuScore { get; init; }

    /// <summary>
    /// Gets or sets the maximum sequence length.
    /// </summary>
    public int MaxLength { get; init; } = 512;

    /// <inheritdoc />
    int? IModelInfoBase.ContextLength => MaxLength;

    /// <summary>
    /// Gets or sets the vocabulary size.
    /// </summary>
    public int VocabSize { get; init; }

    /// <summary>
    /// Gets or sets the subfolder within the repository where model files are located.
    /// </summary>
    public string? Subfolder { get; init; }

    /// <summary>
    /// Gets or sets whether to use auto-discovery for ONNX files.
    /// When true, encoder and decoder files are automatically discovered.
    /// When false, explicit EncoderFile and DecoderFile are used.
    /// </summary>
    public bool UseAutoDiscovery { get; init; } = true;

    /// <summary>
    /// Gets or sets the preferred decoder variant when using auto-discovery.
    /// </summary>
    public DecoderVariant PreferredDecoderVariant { get; init; } = DecoderVariant.Merged;

    /// <summary>
    /// Gets or sets the ONNX encoder file name (used when UseAutoDiscovery is false).
    /// </summary>
    public string? EncoderFile { get; init; }

    /// <summary>
    /// Gets or sets the ONNX decoder file name (used when UseAutoDiscovery is false).
    /// </summary>
    public string? DecoderFile { get; init; }

    /// <summary>
    /// Gets or sets the tokenizer model file name (ONNX models; a GGUF file holds its tokenizer).
    /// </summary>
    public string TokenizerFile { get; init; } = "source.spm";

    /// <summary>
    /// Gets or sets the model description.
    /// </summary>
    public string Description { get; init; } = "";

    /// <summary>
    /// The licence of the model's weights as curated in the catalog (for a converted build, the licence of the model it
    /// was made from), or <see langword="null"/> when nobody declared one — a user-registered model reports no licence
    /// rather than a guessed default.
    /// </summary>
    public string? License { get; init; }

    /// <summary>The same model under another alias or with its language pair decided.</summary>
    internal TranslatorModelInfo With(string? aliasName = null, string? sourceLanguage = null, string? targetLanguage = null) => new()
    {
        Id = Id,
        AliasName = aliasName ?? AliasName,
        DisplayName = DisplayName,
        Architecture = Architecture,
        SourceLanguage = sourceLanguage ?? SourceLanguage,
        TargetLanguage = targetLanguage ?? TargetLanguage,
        Format = Format,
        ParametersM = ParametersM,
        SizeBytes = SizeBytes,
        BleuScore = BleuScore,
        MaxLength = MaxLength,
        VocabSize = VocabSize,
        Subfolder = Subfolder,
        UseAutoDiscovery = UseAutoDiscovery,
        PreferredDecoderVariant = PreferredDecoderVariant,
        EncoderFile = EncoderFile,
        DecoderFile = DecoderFile,
        TokenizerFile = TokenizerFile,
        Description = Description,
        License = License
    };

    // IModelMemoryInfo explicit implementation
    long? IModelMemoryInfo.EstimatedSizeBytes => SizeBytes;
    long IModelMemoryInfo.ParameterCount => (long)(ParametersM * 1_000_000);
    string? IModelMemoryInfo.QuantizationType => null;
}
