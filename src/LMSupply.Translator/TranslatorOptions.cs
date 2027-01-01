using LMSupply.Llama.Server;

namespace LMSupply.Translator;

/// <summary>
/// Configuration options for the translator.
/// </summary>
public sealed class TranslatorOptions : LMSupplyOptionsBase
{
    /// <summary>
    /// Gets or sets the model identifier.
    /// <para>Supports:</para>
    /// <list type="bullet">
    /// <item>Preset aliases: "default", "ko-en", "ja-en", "zh-en", "en-ko", "index-translate-2b", "opus-mt-ko-en"</item>
    /// <item>HuggingFace model IDs: "Helsinki-NLP/opus-mt-ko-en"</item>
    /// <item>Local file paths: "/path/to/model.onnx", "/path/to/Index-Translate-2B.Q4_K_M.gguf"</item>
    /// </list>
    /// <para>Default: "default" (Korean to English)</para>
    /// </summary>
    public string ModelId { get; set; } = "default";

    /// <summary>
    /// Gets or sets the language of the text, as a code such as <c>ko</c>. A multilingual model reads it from the text when this
    /// is null. For a model of one language pair it must be that pair's, or the load throws.
    /// </summary>
    public string? SourceLanguage { get; set; }

    /// <summary>
    /// Gets or sets the language to translate into, as a code such as <c>en</c>. A multilingual model loaded by name
    /// (<c>index-translate-2b</c>) needs it. For a model of one language pair it must be that pair's, or the load throws.
    /// </summary>
    public string? TargetLanguage { get; set; }

    /// <summary>
    /// Gets or sets whether to disable automatic model download.
    /// When true, throws an exception if the model is not found locally.
    /// This covers model files only. The native ONNX Runtime an ONNX model runs on is provisioned separately; to keep
    /// it off the network too, see <see cref="LMSupply.Runtime.RuntimeManager.Configure"/>. The llama-server a GGUF model runs on
    /// comes from the cache only as well.
    /// <para>Default: false</para>
    /// </summary>
    public bool DisableAutoDownload { get; set; }

    /// <summary>
    /// Gets or sets the maximum length of generated text, in tokens. A translation that reaches it is cut there
    /// (<see cref="TranslationResult.IsTruncated"/> says so for a GGUF model).
    /// <para>Default: 512</para>
    /// </summary>
    public int MaxLength { get; set; } = 512;

    /// <summary>
    /// Gets or sets the beam width for beam search decoding. A GGUF model always decodes greedily: this,
    /// <see cref="UseGreedyDecoding"/>, <see cref="LengthPenalty"/> and <see cref="RepetitionPenalty"/> are for ONNX models.
    /// <para>Default: 4</para>
    /// </summary>
    public int BeamWidth { get; set; } = 4;

    /// <summary>
    /// Gets or sets whether to use greedy decoding instead of beam search.
    /// Faster but may produce lower quality translations.
    /// <para>Default: false</para>
    /// </summary>
    public bool UseGreedyDecoding { get; set; }

    /// <summary>
    /// Gets or sets the length penalty for beam search (alpha parameter): a finished hypothesis
    /// scores the sum of its log-probabilities divided by its length raised to this value.
    /// 1.0 scores the mean per token; larger values favor longer sequences, 0 sums without normalization.
    /// <para>Default: 1.0</para>
    /// </summary>
    public float LengthPenalty { get; set; } = 1.0f;

    /// <summary>
    /// Gets or sets the repetition penalty for beam search.
    /// Values greater than 1.0 penalize repeated tokens.
    /// <para>Default: 1.0</para>
    /// </summary>
    public float RepetitionPenalty { get; set; } = 1.0f;

    /// <summary>
    /// Gets or sets llama-server acquisition policy for a GGUF model (version pinning, a pre-provisioned binary path,
    /// auto-update behavior). If null, the process-wide default (<see cref="LlamaServerUpdateService.Instance"/>) is used.
    /// </summary>
    public LlamaServerUpdateOptions? ServerUpdateOptions { get; set; }

    /// <summary>
    /// Creates a copy of these options.
    /// </summary>
    public TranslatorOptions Clone() => new()
    {
        ModelId = ModelId,
        CacheDirectory = CacheDirectory,
        Provider = Provider,
        LogLevel = LogLevel,
        DisableAutoDownload = DisableAutoDownload,
        ThreadCount = ThreadCount,
        MaxLength = MaxLength,
        BeamWidth = BeamWidth,
        UseGreedyDecoding = UseGreedyDecoding,
        LengthPenalty = LengthPenalty,
        RepetitionPenalty = RepetitionPenalty,
        QuantizationHint = QuantizationHint,
        SourceLanguage = SourceLanguage,
        TargetLanguage = TargetLanguage,
        ServerUpdateOptions = ServerUpdateOptions
    };
}
