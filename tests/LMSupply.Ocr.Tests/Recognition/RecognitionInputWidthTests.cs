using AwesomeAssertions;
using LMSupply.Ocr.Recognition;

namespace LMSupply.Ocr.Tests.Recognition;

public class RecognitionInputWidthTests
{
    [Theory]
    [InlineData(20, 40, 48)]        // no narrower than high
    [InlineData(400, 40, 480)]      // its own proportions
    [InlineData(1000, 40, 1200)]    // 25 times as wide as high: the limit
    [InlineData(1360, 40, 1200)]    // squeezed to 74 %
    [InlineData(2600, 40, 2184)]    // 65 times: 70 % of 3120, where the limit would leave 38 %
    [InlineData(8000, 40, 3200)]    // never wider than this
    public void InputWidth_SqueezesALongLine_ButNotBelowSeventyPercent(int width, int height, int expected) =>
        CrnnRecognizer.InputWidth(width, height, targetHeight: 48, maxWidthRatio: 25).Should().Be(expected);
}
