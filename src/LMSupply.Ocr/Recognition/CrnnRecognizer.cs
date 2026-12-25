using LMSupply.Inference;
using LMSupply.Ocr.Models;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using LMSupply.Vision;

namespace LMSupply.Ocr.Recognition;

/// <summary>
/// CRNN-based text recognition implementation with CTC decoding.
/// </summary>
internal sealed class CrnnRecognizer : IDisposable
{
    // Owns the ONNX session and recovers from a crashing or hanging execution provider by moving
    // to the next one in the fallback chain (see RecoverableOnnxSession).
    private readonly RecoverableOnnxSession _session;
    private readonly RecognitionModelInfo _modelInfo;
    private readonly CharacterDictionary _dictionary;
    private readonly float _confidenceThreshold;
    private readonly string _inputName;
    private readonly string _outputName;
    private bool _disposed;

    private CrnnRecognizer(
        RecoverableOnnxSession session,
        RecognitionModelInfo modelInfo,
        CharacterDictionary dictionary,
        OcrOptions options)
    {
        _session = session;
        _modelInfo = modelInfo;
        _dictionary = dictionary;
        _confidenceThreshold = options.RecognitionThreshold;

        // Get input/output names from the model
        _inputName = session.Session.InputNames[0];
        _outputName = session.Session.OutputNames[0];
    }

    /// <summary>
    /// Creates a new CRNN recognizer instance.
    /// </summary>
    public static async Task<CrnnRecognizer> CreateAsync(
        string modelPath,
        string dictPath,
        RecognitionModelInfo modelInfo,
        OcrOptions options,
        IProgress<DownloadProgress>? progress,
        CancellationToken cancellationToken)
    {
        Action<SessionOptions> configure = so => so.ApplyCommonOptions(options);

        var result = await OnnxSessionFactory.CreateWithInfoAsync(modelPath, options.Provider, configure, progress, cancellationToken)
            .ConfigureAwait(false);

        var dictionary = new CharacterDictionary(dictPath, modelInfo.UseSpace);

        return new CrnnRecognizer(
            RecoverableOnnxSession.FromResult(result, modelPath, configure, logPrefix: "[CrnnRecognizer]"),
            modelInfo,
            dictionary,
            options);
    }

    /// <summary>
    /// Gets the supported languages for this recognizer.
    /// </summary>
    public IReadOnlyList<string> SupportedLanguages => _modelInfo.LanguageCodes;

    /// <summary>
    /// Recognizes text in cropped image regions.
    /// </summary>
    /// <param name="image">The source image.</param>
    /// <param name="regions">Detected text regions.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>List of recognized text regions.</returns>
    public async Task<IReadOnlyList<TextRegion>> RecognizeAsync(
        RgbImage image,
        IReadOnlyList<DetectedRegion> regions,
        CancellationToken cancellationToken = default)
    {
        var results = new List<TextRegion>();

        foreach (var region in regions)
        {
            cancellationToken.ThrowIfCancellationRequested();

            // Crop the region from the image
            var cropped = CropRegion(image, region);

            // Recognize text in the cropped region
            var (text, confidence) = await RecognizeSingleAsync(cropped, cancellationToken)
                .ConfigureAwait(false);

            if (!string.IsNullOrWhiteSpace(text) && confidence >= _confidenceThreshold)
            {
                results.Add(new TextRegion(
                    text.Trim(),
                    confidence,
                    region.BoundingBox,
                    region.Polygon));
            }
        }

        return results;
    }

    /// <summary>
    /// Recognizes text in a single cropped image.
    /// </summary>
    public async Task<(string text, float confidence)> RecognizeSingleAsync(
        RgbImage image,
        CancellationToken cancellationToken = default)
    {
        // Resize to target height while maintaining aspect ratio
        var targetHeight = _modelInfo.InputHeight;
        var targetWidth = InputWidth(image.Width, image.Height, targetHeight, _modelInfo.MaxWidthRatio);

        var resized = image.Resize(targetWidth, targetHeight);

        // Convert to tensor
        var inputTensor = PreprocessImage(resized);

        // Bounded run: if the native call hangs (e.g. a cold GPU kernel init) or the
        // provider crashes, the session moves to the next provider and the run is retried once.
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(_inputName, inputTensor)
        };
        var logits = await _session.RunWithRecoveryAsync((session, runOptions) =>
            {
                using var results = session.Run(inputs, [_outputName], runOptions);
                return ExtractLogits(results[0].AsTensor<float>());
            }, cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        // A model's output has one class for the CTC blank and one for each character of its dictionary. When the two disagree
        // the dictionary belongs to another model (or was read wrongly), and every class after the first difference would decode
        // as its neighbour: wrong text with no error. Refuse it instead.
        if (logits.GetLength(1) != _dictionary.Count)
        {
            throw new InvalidDataException(
                $"The recognition model '{_modelInfo.AliasName}' has {logits.GetLength(1)} output classes but its dictionary has {_dictionary.Count} " +
                "(the CTC blank, each character and the space); the dictionary does not belong to this model.");
        }

        // CTC decode
        return CtcDecoder.GreedyDecode(logits, _dictionary);
    }

    /// <summary>
    /// The share of its own width a long line keeps. Measured on 110 lines of Korean body text, 34 times as wide as high: at
    /// 70 % the digits are read best (99.9 %, against 98.8 % unsqueezed, where 0 becomes O), and the words as well as unsqueezed.
    /// Below that the spaces go first, then the letters: at 26 % one letter in six is wrong.
    /// </summary>
    private const double MinWidthShare = 0.7;

    /// <summary>The widest input, whatever the line: the limit PaddleOCR itself sets.</summary>
    private const int MaxInputWidth = 3200;

    /// <summary>
    /// The width a line is resized to: its own proportions up to <paramref name="maxWidthRatio"/>, squeezed beyond that.
    /// </summary>
    internal static int InputWidth(int width, int height, int targetHeight, int maxWidthRatio)
    {
        var natural = (double)targetHeight * width / height;
        var squeezed = Math.Max(targetHeight * (double)maxWidthRatio, natural * MinWidthShare);
        var target = (int)Math.Clamp(Math.Min(natural, squeezed), targetHeight, MaxInputWidth);

        // Round to multiple of 4 for efficiency
        return ((target + 3) / 4) * 4;
    }

    private static RgbImage CropRegion(RgbImage image, DetectedRegion region)
    {
        // A line tilted beyond a fraction of a degree is straightened; the box around it would hold its neighbours.
        var straightened = RotatedCrop.TryExtract(image, region.Polygon);
        if (straightened is not null)
            return straightened;

        var box = region.BoundingBox;

        // Whole pixels covering the box, clamped to the image
        var x = Math.Max(0, (int)MathF.Floor(box.X));
        var y = Math.Max(0, (int)MathF.Floor(box.Y));
        var width = Math.Min((int)MathF.Ceiling(box.Right) - x, image.Width - x);
        var height = Math.Min((int)MathF.Ceiling(box.Bottom) - y, image.Height - y);

        if (width <= 0 || height <= 0)
        {
            // Return a minimal image if region is invalid
            return new RgbImage(1, 1);
        }

        return image.Crop(x, y, width, height);
    }

    private DenseTensor<float> PreprocessImage(RgbImage image)
    {
        var height = image.Height;
        var width = image.Width;
        var tensor = new DenseTensor<float>([1, 3, height, width]);

        var mean = _modelInfo.Mean;
        var std = _modelInfo.Std;

        for (var y = 0; y < height; y++)
        {
            var row = image.GetRow(y);
            for (var x = 0; x < width; x++)
            {
                // Normalize to [0, 1] then apply mean/std
                tensor[0, 0, y, x] = (row[x * 3] / 255f - mean[0]) / std[0];
                tensor[0, 1, y, x] = (row[x * 3 + 1] / 255f - mean[1]) / std[1];
                tensor[0, 2, y, x] = (row[x * 3 + 2] / 255f - mean[2]) / std[2];
            }
        }

        return tensor;
    }

    private static float[,] ExtractLogits(Tensor<float> outputTensor)
    {
        var dims = outputTensor.Dimensions;

        // Output shape is typically [B, T, V] or [T, V]
        int seqLength, vocabSize;

        if (dims.Length == 3)
        {
            seqLength = dims[1];
            vocabSize = dims[2];

            var logits = new float[seqLength, vocabSize];
            for (var t = 0; t < seqLength; t++)
            {
                for (var v = 0; v < vocabSize; v++)
                {
                    logits[t, v] = outputTensor[0, t, v];
                }
            }
            return logits;
        }
        else if (dims.Length == 2)
        {
            seqLength = dims[0];
            vocabSize = dims[1];

            var logits = new float[seqLength, vocabSize];
            for (var t = 0; t < seqLength; t++)
            {
                for (var v = 0; v < vocabSize; v++)
                {
                    logits[t, v] = outputTensor[t, v];
                }
            }
            return logits;
        }
        else
        {
            throw new InvalidOperationException($"Unexpected output tensor shape: [{string.Join(", ", dims.ToArray())}]");
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _session.Dispose();
        _disposed = true;
    }
}
