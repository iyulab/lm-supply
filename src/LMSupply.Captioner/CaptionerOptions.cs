namespace LMSupply.Captioner;

/// <summary>
/// Configuration options for the image captioner.
/// </summary>
public sealed class CaptionerOptions : LMSupplyOptionsBase
{
    /// <summary>
    /// Maximum number of tokens to generate in the caption.
    /// Default is 50.
    /// </summary>
    public int MaxLength { get; set; } = 50;

    /// <summary>
    /// Number of beams for beam search. 1 (the default) decodes greedily; 2 or more keeps that many candidate captions
    /// per step and returns the best by mean token log-probability, with the runners-up in
    /// <see cref="CaptionResult.AlternativeCaptions"/>. Each beam costs one decoder pass per step. Less than 1 is
    /// refused at load.
    /// </summary>
    public int NumBeams { get; set; } = 1;

    /// <summary>
    /// Sampling temperature. Null (the default) decodes deterministically (greedy, or beam search with
    /// <see cref="NumBeams"/>); a value samples each token at that temperature — lower is closer to greedy. Refused at
    /// load when not positive, or together with <see cref="NumBeams"/> above 1.
    /// </summary>
    public float? Temperature { get; set; }

    /// <summary>
    /// Optional text the caption starts with (conditional captioning). The decoder continues from it, so the returned
    /// caption begins with the prompt — e.g. <c>"a photo of"</c> yields <c>"a photo of a dog on a couch"</c>. Null or
    /// whitespace captions freely.
    /// </summary>
    public string? Prompt { get; set; }

    /// <summary>
    /// How long the caption is, not how much it names: <see cref="CaptionDetail.Detailed"/> can be less specific than
    /// <see cref="CaptionDetail.Brief"/>. <see cref="CaptionDetail.Brief"/> (the default) is one sentence; the other levels are
    /// read by models that caption at several levels of detail (Florence-2, alias <c>quality</c>). A model that captions
    /// at one level only refuses any other value at load with <see cref="NotSupportedException"/> rather than ignoring it.
    /// A paragraph needs more tokens than the default <see cref="MaxLength"/>; raise it (about 150) for
    /// <see cref="CaptionDetail.Paragraph"/>.
    /// </summary>
    public CaptionDetail Detail { get; set; } = CaptionDetail.Brief;

    /// <summary>
    /// Gets or sets whether to disable automatic model download.
    /// When true, loading uses only the local cache and throws <see cref="LMSupply.Exceptions.ModelNotFoundException"/>
    /// if a model file is not there, writing nothing to the cache.
    /// This covers model files only. The native ONNX Runtime an ONNX model runs on is provisioned separately; to keep
    /// it off the network too, see <see cref="LMSupply.Runtime.RuntimeManager.Configure"/>.
    /// <para>Default: false</para>
    /// </summary>
    public bool DisableAutoDownload { get; set; }

    /// <summary>
    /// Creates a copy of these options. <see cref="LocalCaptioner"/> works on a copy, so a load never changes the
    /// instance it was given (a <c>:variant</c> qualifier no longer lands in the caller's
    /// <see cref="LMSupplyOptionsBase.QuantizationHint"/>).
    /// </summary>
    public CaptionerOptions Clone() => (CaptionerOptions)MemberwiseClone();
}

/// <summary>
/// How long a caption is.
/// </summary>
public enum CaptionDetail
{
    /// <summary>One sentence naming the main subject.</summary>
    Brief = 0,

    /// <summary>
    /// A longer description of the scene. It can name less than <see cref="Brief"/>: on photographs of plates of food, 8% of
    /// these captions named a food, 50% of the brief ones and 57% of the paragraphs.
    /// </summary>
    Detailed = 1,

    /// <summary>A paragraph.</summary>
    Paragraph = 2
}
