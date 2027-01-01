using LMSupply.Detector.Models;

namespace LMSupply.Detector;

/// <summary>
/// Configuration options for the object detector.
/// </summary>
public sealed class DetectorOptions : LMSupplyOptionsBase
{
    /// <summary>
    /// Gets or sets the model identifier.
    /// <para>Supports:</para>
    /// <list type="bullet">
    /// <item>Rung aliases: "basic" ("default"), "balanced", "advanced", "frontier" (no "entry" detector); "rt-detr-v2-r34", which holds no rung; "face" and "plate";
    /// "pose", "pose-quality" and "pose-multi" for human pose (17 COCO keypoints)</item>
    /// <item>HuggingFace model IDs: "PekingU/rtdetr_r18vd"</item>
    /// <item>Local file paths: "/path/to/model.onnx"</item>
    /// </list>
    /// <para>Default: "default" (RT-DETR R18)</para>
    /// </summary>
    public string ModelId { get; set; } = "default";

    /// <summary>
    /// Gets or sets the confidence threshold for detections.
    /// Detections with confidence below this value are filtered out.
    /// <para>Default: 0.25</para>
    /// </summary>
    public float ConfidenceThreshold { get; set; } = 0.25f;

    /// <summary>
    /// Gets or sets the IoU threshold for Non-Maximum Suppression.
    /// Only applies to models that require NMS (not RT-DETR).
    /// <para>Default: 0.45</para>
    /// </summary>
    public float IouThreshold { get; set; } = 0.45f;

    /// <summary>
    /// Gets or sets the maximum number of detections to return.
    /// <para>Default: 100</para>
    /// </summary>
    public int MaxDetections { get; set; } = 100;

    /// <summary>
    /// Gets or sets whether to disable automatic model download.
    /// When true, throws an exception if the model is not found locally.
    /// This covers model files only. The native ONNX Runtime an ONNX model runs on is provisioned separately; to keep
    /// it off the network too, see <see cref="LMSupply.Runtime.RuntimeManager.Configure"/>.
    /// <para>Default: false</para>
    /// </summary>
    public bool DisableAutoDownload { get; set; }

    /// <summary>
    /// Gets or sets class labels to filter. If null or empty, all classes are returned.
    /// <para>Default: null (return all classes)</para>
    /// </summary>
    public IReadOnlySet<int>? ClassFilter { get; set; }

    /// <summary>
    /// Overrides the output layout the registry inferred for this model.
    /// <para>Default: null (use the registry value)</para>
    /// </summary>
    /// <remarks>
    /// Needed for a model the registry cannot recognise - a local <c>.onnx</c> path, or a repository whose
    /// name says nothing about its architecture. This replaces the previous <c>NumKeypoints</c> override:
    /// a keypoint count only ever stood in for "decode this as a pose model", and stating it that way let
    /// the count and the decoder disagree.
    /// </remarks>
    public DetectorOutputLayout? OutputLayout { get; set; }

    /// <summary>
    /// Overrides the input format the registry inferred for this model.
    /// <para>Default: null (use the registry value)</para>
    /// </summary>
    public DetectorInputFormat? InputFormat { get; set; }

    /// <summary>
    /// Gets or sets whether a single-person pose model (<c>pose</c>, <c>pose-quality</c>) looks at the person a second time:
    /// after the first run it runs once more on the square around the person (<see cref="DetectionResult.GetPoseRegion"/>),
    /// and the keypoints come from that run. Twice the inference time, and clearly better keypoints for a person who does
    /// not fill the picture.
    /// <para>Default: false. Another model refuses it with <see cref="NotSupportedException"/>.</para>
    /// </summary>
    public bool PoseSecondLook { get; set; }

    /// <summary>
    /// Creates a copy of these options.
    /// </summary>
    public DetectorOptions Clone() => new()
    {
        ModelId = ModelId,
        ConfidenceThreshold = ConfidenceThreshold,
        IouThreshold = IouThreshold,
        MaxDetections = MaxDetections,
        CacheDirectory = CacheDirectory,
        Provider = Provider,
        LogLevel = LogLevel,
        DisableAutoDownload = DisableAutoDownload,
        ThreadCount = ThreadCount,
        ClassFilter = ClassFilter is not null ? new HashSet<int>(ClassFilter) : null,
        QuantizationHint = QuantizationHint,
        OutputLayout = OutputLayout,
        InputFormat = InputFormat,
        PoseSecondLook = PoseSecondLook
    };
}
