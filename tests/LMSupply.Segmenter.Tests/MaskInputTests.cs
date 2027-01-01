using LMSupply.Segmenter.Core;
using LMSupply.Segmenter.Interactive;
using LMSupply.Vision;

namespace LMSupply.Segmenter.Tests;

/// <summary>
/// A previous mask reaches the decoder in the frame the encoder saw (longest side fills the square, the rest is padding) and as
/// logits, so that «not part of the object» is said and not left at zero.
/// </summary>
public class MaskInputTests
{
    private static float At(float[] values, int x, int y) => values[y * MaskInput.Size + x];

    private static bool[,] Box(int width, int height, int left, int top, int right, int bottom)
    {
        var mask = new bool[height, width];
        for (var y = top; y < bottom; y++)
            for (var x = left; x < right; x++)
                mask[y, x] = true;
        return mask;
    }

    [Theory]
    [InlineData(512, 256)]
    [InlineData(256, 512)]
    public void AMaskOfANonSquareImage_IsNotStretched(int width, int height)
    {
        // The lower right quarter of the image.
        var values = MaskInput.Prepare(new MaskPrompt(Box(width, height, width / 2, height / 2, width, height)), width, height);

        int w = width / 2, h = height / 2; // the image inside the 256 square
        for (var y = 0; y < MaskInput.Size; y++)
            for (var x = 0; x < MaskInput.Size; x++)
            {
                var inside = x >= w / 2 && x < w && y >= h / 2 && y < h;
                Assert.Equal(inside ? MaskInput.Certain : -MaskInput.Certain, At(values, x, y));
            }
    }

    [Fact]
    public void AMaskSmallerThanTheImage_CoversTheWholeImage()
    {
        var values = MaskInput.Prepare(new MaskPrompt(new[,] { { false, true } }), 1024, 512);

        Assert.Equal(-MaskInput.Certain, At(values, 127, 127));
        Assert.Equal(MaskInput.Certain, At(values, 128, 127));
        Assert.Equal(-MaskInput.Certain, At(values, 128, 128)); // padding
    }

    [Fact]
    public void AnEmptyMask_IsRefused() =>
        Assert.Throws<ArgumentException>(() => MaskInput.Prepare(new MaskPrompt(new bool[0, 0]), 10, 10));

    private static InteractiveSegmentationResult Result(params float[][] logits) => new()
    {
        Masks = [new SegmentationMask(new bool[5, 8], 0), new SegmentationMask(new bool[5, 8], 0)],
        IoUScores = [0.9f, 0.8f],
        ImageWidth = 8,
        ImageHeight = 5,
        LowResLogits = logits,
    };

    [Fact]
    public void AResultsMask_KeepsTheLogitsOfThatMask()
    {
        float[] first = new float[MaskInput.Size * MaskInput.Size], second = new float[MaskInput.Size * MaskInput.Size];
        var result = Result(first, second);

        Assert.Same(first, MaskInput.Prepare(result.ToMaskPrompt(), 8, 5));
        Assert.Same(second, MaskInput.Prepare(result.ToMaskPrompt(1), 8, 5));
        Assert.Throws<ArgumentOutOfRangeException>(() => result.ToMaskPrompt(2));
        Assert.Throws<ArgumentException>(() => MaskInput.Prepare(result.ToMaskPrompt(), 5, 8));
    }

    [Fact]
    public void AResultWithoutLogits_FallsBackToItsYesNoMask() =>
        Assert.All(MaskInput.Prepare(Result().ToMaskPrompt(), 8, 5), v => Assert.Equal(-MaskInput.Certain, v));
}
