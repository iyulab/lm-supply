using LMSupply.Segmenter;
using LMSupply.Segmenter.Interactive;
using LMSupply.Vision;

namespace LMSupply.Integration.Tests.Functional;

/// <summary>
/// The interactive (MobileSAM) segmenter segments what a point is on. The image is a black disc on a white, non-square canvas —
/// non-square so that a resize that ignores the aspect ratio (the encoder expects the longest side scaled to 1024) shows up as a
/// misplaced mask.
/// </summary>
[Trait("Category", "Integration")]
public sealed class InteractiveSegmenterFunctionalTests
{
    private const int Width = 800, Height = 500, CenterX = 520, CenterY = 250, Radius = 120;

    private static byte[] DiscImage()
    {
        var image = RgbImage.Filled(Width, Height, 255, 255, 255);
        for (var y = 0; y < Height; y++)
        for (var x = 0; x < Width; x++)
            if (InDisc(x, y))
                image[x, y] = (0, 0, 0);
        return ImageLoader.EncodePng(image);
    }

    private static bool InDisc(int x, int y) => (x - CenterX) * (x - CenterX) + (y - CenterY) * (y - CenterY) <= Radius * Radius;

    [Fact]
    public async Task APointOnTheDisc_SegmentsTheDisc()
    {
        await using var segmenter = await LocalSegmenter.LoadInteractiveAsync(cancellationToken: TestContext.Current.CancellationToken);
        await using var session = await segmenter.CreateSessionAsync(DiscImage(), TestContext.Current.CancellationToken);

        var result = await session.SegmentAsync([new PointPrompt(CenterX, CenterY, PointLabel.Foreground)], cancellationToken: TestContext.Current.CancellationToken);

        var iou = DiscIou(result);
        Assert.True(iou > 0.8, $"mask/disc IoU {iou:F3} (mask pixels {result.BestMask.PixelCount}, disc ≈ {Math.PI * Radius * Radius:F0})");
    }

    [Fact]
    public async Task RefiningWithACorrectingClick_IsNotWorseThanBothClicksAfresh()
    {
        await using var segmenter = await LocalSegmenter.LoadInteractiveAsync(cancellationToken: TestContext.Current.CancellationToken);
        await using var session = await segmenter.CreateSessionAsync(DiscImage(), TestContext.Current.CancellationToken);
        var first = PointPrompt.Foreground(CenterX, CenterY);
        PointPrompt[] both = [first, PointPrompt.Background(CenterX - Radius - 60, CenterY)];

        var start = await session.SegmentAsync([first], cancellationToken: TestContext.Current.CancellationToken);
        var afresh = DiscIou(await session.SegmentAsync(both, cancellationToken: TestContext.Current.CancellationToken));
        var refined = DiscIou(await session.RefineAsync(both, start.ToMaskPrompt(), TestContext.Current.CancellationToken));
        var refinedFromOwnMask = DiscIou(await session.RefineAsync(both, new MaskPrompt(start.BestMask.Mask), TestContext.Current.CancellationToken));

        Assert.True(refined >= afresh - 0.01, $"refined {refined:F3}, afresh {afresh:F3}");
        Assert.True(refinedFromOwnMask >= afresh - 0.01, $"refined from a yes/no mask {refinedFromOwnMask:F3}, afresh {afresh:F3}");
    }

    private static double DiscIou(InteractiveSegmentationResult result)
    {
        var mask = result.BestMask;
        int both = 0, either = 0;
        for (var y = 0; y < Height; y++)
        for (var x = 0; x < Width; x++)
        {
            var m = mask.Mask[y, x];
            var d = InDisc(x, y);
            if (m && d) both++;
            if (m || d) either++;
        }

        return (double)both / either;
    }
}
