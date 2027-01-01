using LMSupply.Detector.Models;
using LMSupply.Vision;

namespace LMSupply.Detector;

/// <summary>
/// Interface for object detection models.
/// </summary>
public interface IDetectorModel : IAsyncDisposable
{
    /// <summary>
    /// Gets the model identifier.
    /// </summary>
    string ModelId { get; }

    /// <summary>
    /// Gets whether GPU acceleration is being used for inference.
    /// </summary>
    bool IsGpuActive { get; }

    /// <summary>
    /// Gets the list of active execution providers.
    /// </summary>
    IReadOnlyList<string> ActiveProviders { get; }

    /// <summary>
    /// Gets the execution provider that was requested.
    /// </summary>
    ExecutionProvider RequestedProvider { get; }

    /// <summary>
    /// Gets the estimated memory usage of this model in bytes.
    /// Based on ONNX model file size with overhead factor.
    /// </summary>
    long? EstimatedMemoryBytes { get; }

    /// <summary>
    /// Detects objects in an image file.
    /// </summary>
    /// <param name="imagePath">Path to the image file.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>List of detected objects sorted by confidence (highest first).</returns>
    Task<IReadOnlyList<DetectionResult>> DetectAsync(
        string imagePath,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Detects objects in an image stream.
    /// </summary>
    /// <param name="imageStream">Stream containing image data.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>List of detected objects sorted by confidence (highest first).</returns>
    Task<IReadOnlyList<DetectionResult>> DetectAsync(
        Stream imageStream,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Detects objects in an image byte array.
    /// </summary>
    /// <param name="imageData">Byte array containing image data.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>List of detected objects sorted by confidence (highest first).</returns>
    Task<IReadOnlyList<DetectionResult>> DetectAsync(
        byte[] imageData,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Detects objects in one region of an image file, as if the rest were not there: the region fills the model's
    /// input, so what stands in it is seen larger. Coordinates in the results are those of the whole image.
    /// </summary>
    /// <remarks>
    /// For a person followed through the frames of a video, pass <see cref="DetectionResult.GetPoseRegion"/> of the
    /// previous frame's result: one run per frame, on the person instead of on the whole picture.
    /// </remarks>
    /// <param name="imagePath">Path to the image file.</param>
    /// <param name="region">
    /// The region, in pixels of the image. It may reach past the border; what lies outside is black. It has to touch the
    /// image and be at most four times its longer side.
    /// </param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>List of detected objects sorted by confidence (highest first).</returns>
    /// <exception cref="ArgumentOutOfRangeException">The region is empty, misses the image, or is far larger than it.</exception>
    Task<IReadOnlyList<DetectionResult>> DetectInRegionAsync(
        string imagePath,
        BoundingBox region,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Detects objects in one region of an image stream, as if the rest were not there: the region fills the model's
    /// input, so what stands in it is seen larger. Coordinates in the results are those of the whole image.
    /// </summary>
    /// <remarks>
    /// For a person followed through the frames of a video, pass <see cref="DetectionResult.GetPoseRegion"/> of the
    /// previous frame's result: one run per frame, on the person instead of on the whole picture.
    /// </remarks>
    /// <param name="imageStream">Stream containing image data.</param>
    /// <param name="region">
    /// The region, in pixels of the image. It may reach past the border; what lies outside is black. It has to touch the
    /// image and be at most four times its longer side.
    /// </param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>List of detected objects sorted by confidence (highest first).</returns>
    /// <exception cref="ArgumentOutOfRangeException">The region is empty, misses the image, or is far larger than it.</exception>
    Task<IReadOnlyList<DetectionResult>> DetectInRegionAsync(
        Stream imageStream,
        BoundingBox region,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Detects objects in one region of an image, as if the rest were not there: the region fills the model's
    /// input, so what stands in it is seen larger. Coordinates in the results are those of the whole image.
    /// </summary>
    /// <remarks>
    /// For a person followed through the frames of a video, pass <see cref="DetectionResult.GetPoseRegion"/> of the
    /// previous frame's result: one run per frame, on the person instead of on the whole picture.
    /// </remarks>
    /// <param name="imageData">Byte array containing image data.</param>
    /// <param name="region">
    /// The region, in pixels of the image. It may reach past the border; what lies outside is black. It has to touch the
    /// image and be at most four times its longer side.
    /// </param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>List of detected objects sorted by confidence (highest first).</returns>
    /// <exception cref="ArgumentOutOfRangeException">The region is empty, misses the image, or is far larger than it.</exception>
    Task<IReadOnlyList<DetectionResult>> DetectInRegionAsync(
        byte[] imageData,
        BoundingBox region,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Detects objects in multiple images from file paths.
    /// </summary>
    /// <param name="imagePaths">Paths to image files.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Detection results for each image.</returns>
    Task<IReadOnlyList<IReadOnlyList<DetectionResult>>> DetectBatchAsync(
        IEnumerable<string> imagePaths,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Detects objects in multiple images from byte arrays.
    /// Useful for in-memory image processing (e.g., video frames).
    /// </summary>
    /// <param name="imageDataList">Collection of byte arrays containing image data.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Detection results for each image.</returns>
    Task<IReadOnlyList<IReadOnlyList<DetectionResult>>> DetectBatchAsync(
        IEnumerable<byte[]> imageDataList,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Detects objects in multiple images from streams.
    /// </summary>
    /// <param name="imageStreams">Collection of streams containing image data.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Detection results for each image.</returns>
    Task<IReadOnlyList<IReadOnlyList<DetectionResult>>> DetectBatchAsync(
        IEnumerable<Stream> imageStreams,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Pre-loads the model to avoid cold start latency on first inference.
    /// </summary>
    /// <param name="cancellationToken">Cancellation token.</param>
    Task WarmupAsync(CancellationToken cancellationToken = default);

    /// <summary>
    /// Gets information about the loaded model.
    /// </summary>
    /// <returns>Model information, or null if not yet loaded.</returns>
    DetectorModelInfo? GetModelInfo();

    /// <summary>
    /// Gets the COCO class labels supported by this model.
    /// </summary>
    IReadOnlyList<string> ClassLabels { get; }
}
