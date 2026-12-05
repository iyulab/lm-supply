using AwesomeAssertions;
using LMSupply.Exceptions;
using LMSupply.Ocr.Models;

namespace LMSupply.Ocr.Tests;

/// <summary>A retired detection alias, or a user alias that points at one, loads nothing and names what replaced it.</summary>
public class RetiredDetectionAliasTests
{
    [Fact]
    public async Task RetiredName_SaysWhatReplacedIt()
    {
        var act = () => LocalOcr.LoadAsync("fast");

        (await act.Should().ThrowAsync<ModelNotFoundException>())
            .WithMessage("*'fast' is no longer an alias; it is now 'entry'*");
    }

    [Fact]
    public async Task UserAliasToARetiredName_SaysWhereItPointsAndWhatReplacedIt()
    {
        OcrDetectionModelRegistry.Default.RegisterAlias("my-retired-detector", "fast");

        var act = () => LocalOcr.LoadAsync("my-retired-detector");

        (await act.Should().ThrowAsync<ModelNotFoundException>())
            .WithMessage("*'my-retired-detector' points at 'fast', which is no longer an alias; it is now 'entry'*");
    }
}
