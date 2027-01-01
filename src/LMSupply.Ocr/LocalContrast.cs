using LMSupply.Vision;

namespace LMSupply.Ocr;

/// <summary>
/// Turns an image into grey and keeps only what differs from its surroundings, amplified: letters that show by their shadow alone
/// stand out, and an even background becomes mid-grey whatever its brightness.
/// </summary>
internal static class LocalContrast
{
    // The surroundings of a pixel, as the sigma of a Gaussian over the longer side of the image.
    private const double SigmaPerSide = 1.0 / 32;

    /// <summary>A new image: <c>128 + gain * (grey - blurred grey)</c>, clipped to 0..255, in all three channels.</summary>
    public static RgbImage Raise(RgbImage image, float gain, CancellationToken cancellationToken = default)
    {
        var (width, height) = (image.Width, image.Height);
        var grey = new float[width * height];
        var source = image.Pixels;
        for (var i = 0; i < grey.Length; i++)
            grey[i] = 0.299f * source[i * 3] + 0.587f * source[i * 3 + 1] + 0.114f * source[i * 3 + 2];

        var blurred = Blur(grey, width, height, Math.Max(width, height) * SigmaPerSide, cancellationToken);
        var raised = new RgbImage(width, height);
        var target = raised.Pixels;
        for (var i = 0; i < grey.Length; i++)
        {
            var value = (byte)Math.Clamp(MathF.Round(128 + gain * (grey[i] - blurred[i])), 0, 255);
            target[i * 3] = target[i * 3 + 1] = target[i * 3 + 2] = value;
        }

        return raised;
    }

    /// <summary>Three box blurs in each direction, which come close to a Gaussian in a time that does not grow with sigma.</summary>
    private static float[] Blur(float[] pixels, int width, int height, double sigma, CancellationToken cancellationToken)
    {
        // Three boxes of width w have the variance of a Gaussian when w = sqrt(4 sigma^2 + 1).
        var radius = Math.Max(1, (int)Math.Round((Math.Sqrt(4 * sigma * sigma + 1) - 1) / 2));
        var from = (float[])pixels.Clone();
        var to = new float[pixels.Length];
        for (var pass = 0; pass < 3; pass++)
        {
            for (var y = 0; y < height; y++)
                Box(from, to, y * width, 1, width, radius);
            (from, to) = (to, from);
            cancellationToken.ThrowIfCancellationRequested();
            for (var x = 0; x < width; x++)
                Box(from, to, x, width, height, radius);
            (from, to) = (to, from);
            cancellationToken.ThrowIfCancellationRequested();
        }

        return from;
    }

    /// <summary>The running mean of one row or column; beyond its ends the edge pixel repeats.</summary>
    private static void Box(float[] from, float[] to, int start, int step, int count, int radius)
    {
        float At(int i) => from[start + Math.Clamp(i, 0, count - 1) * step];

        var sum = 0.0;
        for (var i = -radius; i <= radius; i++)
            sum += At(i);
        for (var i = 0; i < count; i++)
        {
            to[start + i * step] = (float)(sum / (2 * radius + 1));
            sum += At(i + radius + 1) - At(i - radius);
        }
    }
}
