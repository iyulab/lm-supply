using LMSupply.Segmenter.Interactive;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LMSupply.Segmenter.Core;

/// <summary>
/// The decoder's <c>mask_input</c>: 256x256 logits over the square the encoder saw — the image with its longest side scaled to
/// fill it, the rest padding.
/// </summary>
internal static class MaskInput
{
    /// <summary>The side of the decoder's mask frame.</summary>
    internal const int Size = 256;

    /// <summary>The logit written for a pixel of a yes/no mask that is part of the object; its negative for one that is not.</summary>
    internal const float Certain = 8f;

    /// <summary>The values of <paramref name="prompt"/> for an image of this size, row by row.</summary>
    internal static float[] Prepare(MaskPrompt prompt, int imageWidth, int imageHeight)
    {
        if (prompt.LowResLogits is { } logits)
        {
            if (prompt.ImageWidth != imageWidth || prompt.ImageHeight != imageHeight)
                throw new ArgumentException(
                    $"The mask comes from a {prompt.ImageWidth}x{prompt.ImageHeight} image; this session's image is {imageWidth}x{imageHeight}.",
                    nameof(prompt));
            return logits;
        }

        var maskHeight = prompt.Mask.GetLength(0);
        var maskWidth = prompt.Mask.GetLength(1);
        if (maskHeight == 0 || maskWidth == 0)
            throw new ArgumentException("The mask is empty.", nameof(prompt));

        var values = new float[Size * Size];
        Array.Fill(values, -Certain);
        var imagePixelsPerCell = (double)Math.Max(imageWidth, imageHeight) / Size;
        for (var y = 0; y < Size; y++)
        {
            var imageY = (y + 0.5) * imagePixelsPerCell;
            if (imageY >= imageHeight)
                break; // padding from here down

            var maskY = Math.Min((int)(imageY * maskHeight / imageHeight), maskHeight - 1);
            for (var x = 0; x < Size; x++)
            {
                var imageX = (x + 0.5) * imagePixelsPerCell;
                if (imageX >= imageWidth)
                    break;

                if (prompt.Mask[maskY, Math.Min((int)(imageX * maskWidth / imageWidth), maskWidth - 1)])
                    values[y * Size + x] = Certain;
            }
        }

        return values;
    }

    /// <summary>One mask of the decoder's low-resolution output, row by row.</summary>
    internal static float[] Copy(Tensor<float> lowRes, int maskIndex)
    {
        var values = new float[Size * Size];
        for (var y = 0; y < Size; y++)
            for (var x = 0; x < Size; x++)
                values[y * Size + x] = lowRes[0, maskIndex, y, x];
        return values;
    }
}
