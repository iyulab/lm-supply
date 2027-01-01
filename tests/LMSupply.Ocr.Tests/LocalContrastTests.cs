using AwesomeAssertions;
using LMSupply.Vision;
using Xunit;

namespace LMSupply.Ocr.Tests;

/// <summary>Raising local contrast: an even area becomes mid-grey, and a small step in brightness a large one.</summary>
public class LocalContrastTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    [Theory]
    [InlineData(30)]
    [InlineData(230)]
    public void AnEvenImage_BecomesMidGrey_WhateverItsBrightness(byte level) =>
        LocalContrast.Raise(RgbImage.Filled(40, 20, level, level, level), 4, Ct).Pixels.ToArray().Should().OnlyContain(p => p == 128);

    [Fact]
    public void AFaintMark_StandsOutByTheGain_AndTheSourceStaysAsItIs()
    {
        var image = RgbImage.Filled(640, 320, 150, 150, 150);
        image[320, 160] = (140, 140, 140);

        var raised = LocalContrast.Raise(image, 4, Ct);

        // 10 levels darker than an all but even surrounding, times four.
        ((int)raised[320, 160].R).Should().BeInRange(87, 89);
        ((int)raised[0, 0].R).Should().Be(128);
        image[320, 160].Should().Be(((byte)140, (byte)140, (byte)140));
    }

    [Fact]
    public void ASlowChangeOfLight_IsTakenOut_AndTheResultDoesNotDependOnTheSize()
    {
        static int Step(int side)
        {
            var image = new RgbImage(side, side);
            for (var y = 0; y < side; y++)
                for (var x = 0; x < side; x++)
                {
                    var light = (byte)(100 + 50 * x / side);
                    image[x, y] = (light, light, light);
                }
            return LocalContrast.Raise(image, 4, Ct)[side / 2, side / 2].R;
        }

        Step(320).Should().BeInRange(122, 134);
        Step(960).Should().BeInRange(122, 134);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(1, 50)]
    [InlineData(700, 2)]
    public void AThinImage_IsHandled(int width, int height) =>
        LocalContrast.Raise(RgbImage.Filled(width, height, 9, 9, 9), 4, Ct)[0, 0].R.Should().Be(128);

    [Fact]
    public void TheOption_IsOffByDefault_KeptByAClone_AndRefusesANegativeNumber()
    {
        var options = new OcrOptions();
        options.LocalContrastGain.Should().Be(0);
        options.LocalContrastGain = 4;
        options.Clone().LocalContrastGain.Should().Be(4);
        options.Invoking(o => o.LocalContrastGain = -1).Should().Throw<ArgumentOutOfRangeException>();
        options.Invoking(o => o.LocalContrastGain = float.NaN).Should().Throw<ArgumentOutOfRangeException>();
    }

    [Fact]
    [Trait("Category", "Integration")]
    [Trait("Category", "LocalOnly")]
    [Trait("Axis", "KnownAnswer")]
    public async Task EmbossedLetters_AreReadWithIt()
    {
        string[] lines = ["KEEP DRY 4071", "LOT 58 BRAVO"];
        var png = KnownAnswerPage.RenderEmbossed(lines);
        await using var plain = await LocalOcr.LoadAsync(cancellationToken: Ct);
        await using var raised = await LocalOcr.LoadAsync(options: new OcrOptions { LocalContrastGain = 4 }, cancellationToken: Ct);

        var without = (await plain.RecognizeAsync(png, Ct)).FullText;
        var with = (await raised.RecognizeAsync(png, Ct)).FullText;

        var before = KnownAnswerPage.CharacterErrorRate(string.Concat(lines), without);
        var after = KnownAnswerPage.CharacterErrorRate(string.Concat(lines), with);
        after.Should().BeLessThan(before, $"without it the page was read as «{without}», with it as «{with}»");
        after.Should().BeLessThanOrEqualTo(0.25, $"the page was read as «{with}»");
        (await raised.DetectAsync(new MemoryStream(png), Ct)).Should().HaveCountGreaterThan(0);
    }
}
