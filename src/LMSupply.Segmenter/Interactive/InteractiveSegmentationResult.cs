using LMSupply.Vision;

namespace LMSupply.Segmenter.Interactive;

/// <summary>
/// Result of interactive segmentation using SAM-like models.
/// </summary>
public sealed class InteractiveSegmentationResult
{
    /// <summary>
    /// Gets the segmentation masks (may contain multiple candidates).
    /// Ordered by quality score (best first).
    /// </summary>
    public required IReadOnlyList<SegmentationMask> Masks { get; init; }

    /// <summary>
    /// Gets the IoU (Intersection over Union) scores for each mask.
    /// Higher scores indicate better mask quality.
    /// </summary>
    public required IReadOnlyList<float> IoUScores { get; init; }

    /// <summary>
    /// Gets the original image width.
    /// </summary>
    public int ImageWidth { get; init; }

    /// <summary>
    /// Gets the original image height.
    /// </summary>
    public int ImageHeight { get; init; }

    /// <summary>
    /// Gets the inference time in milliseconds.
    /// </summary>
    public double InferenceTimeMs { get; init; }

    /// <summary>
    /// Gets the best mask (highest IoU score).
    /// </summary>
    public SegmentationMask BestMask => Masks.Count > 0 ? Masks[0] : throw new InvalidOperationException("No masks available");

    /// <summary>
    /// Gets the best IoU score.
    /// </summary>
    public float BestScore => IoUScores.Count > 0 ? IoUScores[0] : 0;

    // The decoder's own low-resolution logits of each mask, in the order of Masks; empty when the decoder gave none.
    internal IReadOnlyList<float[]> LowResLogits { get; init; } = [];

    /// <summary>
    /// A mask of this result as the prompt that <see cref="IInteractiveSession.RefineAsync"/> refines. It carries what the model
    /// itself predicted for every place, which says more than the yes/no mask; use it in a session of the same image.
    /// </summary>
    /// <param name="maskIndex">The index in <see cref="Masks"/>; 0 is the best one.</param>
    /// <returns>The mask prompt.</returns>
    public MaskPrompt ToMaskPrompt(int maskIndex = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maskIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(maskIndex, Masks.Count);

        return maskIndex < LowResLogits.Count
            ? new MaskPrompt(Masks[maskIndex].Mask, LowResLogits[maskIndex], ImageWidth, ImageHeight)
            : new MaskPrompt(Masks[maskIndex].Mask);
    }
}

/// <summary>
/// An interactive segmentation session that caches the image embedding.
/// </summary>
public interface IInteractiveSession : IDisposable, IAsyncDisposable
{
    /// <summary>
    /// Gets the original image width.
    /// </summary>
    int ImageWidth { get; }

    /// <summary>
    /// Gets the original image height.
    /// </summary>
    int ImageHeight { get; }

    /// <summary>
    /// Gets whether this session is ready for segmentation.
    /// </summary>
    bool IsReady { get; }

    /// <summary>
    /// Performs segmentation with point prompts.
    /// </summary>
    /// <param name="points">Point prompts.</param>
    /// <param name="multimask">If true, returns multiple mask candidates.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Segmentation result with mask(s).</returns>
    Task<InteractiveSegmentationResult> SegmentAsync(
        IEnumerable<PointPrompt> points,
        bool multimask = false,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Performs segmentation with a box prompt.
    /// </summary>
    /// <param name="box">Box prompt defining the region of interest.</param>
    /// <param name="multimask">If true, returns multiple mask candidates.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Segmentation result with mask(s).</returns>
    Task<InteractiveSegmentationResult> SegmentAsync(
        BoxPrompt box,
        bool multimask = false,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Performs segmentation with combined prompts (points and box).
    /// </summary>
    /// <param name="points">Point prompts (can be empty).</param>
    /// <param name="box">Box prompt (can be null).</param>
    /// <param name="multimask">If true, returns multiple mask candidates.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Segmentation result with mask(s).</returns>
    Task<InteractiveSegmentationResult> SegmentAsync(
        IEnumerable<PointPrompt> points,
        BoxPrompt? box,
        bool multimask = false,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Performs segmentation with previous mask for refinement.
    /// </summary>
    /// <param name="points">Every point so far, the ones that made the previous mask and the correcting ones.</param>
    /// <param name="previousMask">
    /// Previous mask to refine: <see cref="InteractiveSegmentationResult.ToMaskPrompt"/> of an earlier result, or a mask of your own
    /// that covers the whole image.
    /// </param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>Refined segmentation result.</returns>
    Task<InteractiveSegmentationResult> RefineAsync(
        IEnumerable<PointPrompt> points,
        MaskPrompt previousMask,
        CancellationToken cancellationToken = default);
}
