namespace LMSupply.Ocr;

/// <summary>
/// Configuration options for the OCR engine.
/// </summary>
public sealed class OcrOptions : LMSupplyOptionsBase
{
    /// <summary>
    /// Language hint for recognition model selection: a BCP 47 tag or POSIX locale name (<c>"ko"</c>, <c>"ko-KR"</c>,
    /// <c>"ko_KR.UTF-8"</c>, <c>"sr-Latn"</c>). Default is "en" (English).
    /// </summary>
    /// <remarks>
    /// A language that has no recognition model is refused with <see cref="UnsupportedOcrLanguageException"/> when the load
    /// chooses the recognizer from the hint; it is never read with the English recognizer instead.
    /// </remarks>
    public string LanguageHint { get; set; } = "en";

    /// <summary>
    /// Gets or sets whether to disable automatic model download.
    /// When true, loading uses only the local cache and throws <see cref="LMSupply.Exceptions.ModelNotFoundException"/>
    /// if a model file is not there. <see cref="LocalOcr.GetCacheStatusForLanguage"/> tells in advance whether it is.
    /// This covers model files only. The native ONNX Runtime an ONNX model runs on is provisioned separately; to keep
    /// it off the network too, see <see cref="LMSupply.Runtime.RuntimeManager.Configure"/>.
    /// <para>Default: false</para>
    /// </summary>
    public bool DisableAutoDownload { get; set; }

    /// <summary>
    /// Minimum confidence threshold for text detection.
    /// Detections below this threshold are discarded.
    /// Default is 0.5.
    /// </summary>
    public float DetectionThreshold { get; set; } = 0.5f;

    /// <summary>
    /// Minimum confidence threshold for text recognition.
    /// Regions whose recognition confidence (the mean probability of their characters) is below this
    /// are dropped from the result. Set to 0 to keep every region.
    /// Default is 0.5.
    /// </summary>
    public float RecognitionThreshold { get; set; } = 0.5f;

    /// <summary>
    /// Binarization threshold for DBNet post-processing.
    /// Default is 0.3.
    /// </summary>
    public float BinarizationThreshold { get; set; } = 0.3f;

    /// <summary>
    /// Maximum number of candidates for NMS.
    /// Default is 1000.
    /// </summary>
    public int MaxCandidates { get; set; } = 1000;

    /// <summary>
    /// Unclip ratio for polygon expansion in DBNet.
    /// Default is 1.5.
    /// </summary>
    public float UnclipRatio { get; set; } = 1.5f;

    /// <summary>
    /// Minimum area (in pixels) for detected text boxes.
    /// Smaller boxes are filtered out.
    /// Default is 10.
    /// </summary>
    public int MinBoxArea { get; set; } = 10;

    /// <summary>
    /// Whether detected and recognized regions carry their polygon (<see cref="DetectedRegion.Polygon"/>,
    /// <see cref="TextRegion.Polygon"/>) — the rotated quadrilateral around the text — in addition to the axis-aligned
    /// <c>BoundingBox</c> every region always has. <c>false</c> leaves <c>Polygon</c> null. Detection and recognition
    /// are the same either way. Default is true.
    /// </summary>
    public bool UsePolygon { get; set; } = true;

    /// <summary>
    /// How much to raise local contrast before detection and recognition, for letters that have the color of what they stand on
    /// and show by their shadow alone: embossed, engraved or stamped ones. The image is turned to grey and its difference from
    /// a blurred copy is multiplied by this number; 4 is a good first value. 0 reads the image as it is. The default models are made
    /// for letters on documents, and the effect on those is not measured, so keep 0 there. Default is 0.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative or not a finite number.</exception>
    public float LocalContrastGain
    {
        get;
        set
        {
            if (!float.IsFinite(value) || value < 0)
                throw new ArgumentOutOfRangeException(nameof(value), value, "LocalContrastGain must be 0 or a positive number.");
            field = value;
        }
    }

    /// <summary>A copy of these options, for an operation that must not modify the caller's instance.</summary>
    public OcrOptions Clone() => (OcrOptions)MemberwiseClone();
}
