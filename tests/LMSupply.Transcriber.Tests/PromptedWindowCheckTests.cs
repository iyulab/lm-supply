using AwesomeAssertions;
using LMSupply.Transcriber.Decoding;

namespace LMSupply.Transcriber.Tests;

public sealed class PromptedWindowCheckTests
{
    private const string First = "Let us begin the weekly meeting.";
    private const string Second = "There are a hundred and twenty filters left.";
    private const string Third = "That is fewer than I expected.";

    [Theory]
    [InlineData(14.0, true)]
    [InlineData(9.2, false)]
    [InlineData(13.98, false)]
    public void OnlyAnEndOnAWholeSecond_AsksForASecondDecode(double end, bool expected)
        => PromptedWindowCheck.ClosesOnAWholeSecond(Window(1, (0, end, First))).Should().Be(expected);

    [Fact]
    public void AnOpenSegment_IsNotAnEnd()
        => PromptedWindowCheck.ClosesOnAWholeSecond(Window(0, (0, 30, First))).Should().BeFalse();

    [Fact]
    public void ASentenceMissingBeforeTheEnd_IsSpeechLeftOut()
    {
        var prompted = Window(1, (0, 14.0, First));
        var plain = Window(2, (0, 9.2, First), (9.2, 14.4, Second), (14.4, 30, Third));

        PromptedWindowCheck.LeftSpeechOut(prompted, plain, moreFollows: true).Should().BeTrue();
    }

    [Fact]
    public void TextAfterThePromptedEnd_IsNotMissing_BecauseTheNextWindowReadsIt()
    {
        var prompted = Window(1, (0, 9.0, First));
        var plain = Window(2, (0, 9.2, First), (9.2, 14.4, Second), (14.4, 30, Third));

        PromptedWindowCheck.LeftSpeechOut(prompted, plain, moreFollows: true).Should().BeFalse();
    }

    [Fact]
    public void AnotherSpelling_KeepsThePromptedText()
    {
        var prompted = Window(1, (0, 14.0, "Meena and Joon count the filters. " + Second));
        var plain = Window(2, (0, 7.2, "Mina and June count the filters."), (7.2, 14.1, Second));

        PromptedWindowCheck.LeftSpeechOut(prompted, plain, moreFollows: true).Should().BeFalse();
    }

    [Fact]
    public void InTheLastWindow_TheOpenSegmentCounts()
    {
        var prompted = Window(1, (0, 9.0, First), (9.0, 20.0, Second));
        var plain = Window(2, (0, 9.2, First), (9.2, 19.8, Second));

        PromptedWindowCheck.LeftSpeechOut(prompted, plain, moreFollows: false).Should().BeFalse();
        PromptedWindowCheck.LeftSpeechOut(Window(1, (0, 20.0, First)), plain, moreFollows: false).Should().BeTrue();
    }

    [Fact]
    public void APlainDecodeWithoutTimestamps_CannotSayWhereToGoOn()
    {
        var plain = Window(0, (0, 30, First + Second + Third));

        PromptedWindowCheck.LeftSpeechOut(Window(1, (0, 14.0, First)), plain, moreFollows: true).Should().BeFalse();
    }

    private static DecodingResult Window(int closed, params (double Start, double End, string Text)[] segments) => new()
    {
        Text = string.Concat(segments.Select(s => s.Text)),
        Language = "en",
        Segments = [.. segments.Select((s, i) => new TranscriptionSegment { Id = i, Start = s.Start, End = s.End, Text = s.Text })],
        ClosedSegmentCount = closed,
        LastClosedSegmentEnd = closed == 0 ? null : segments[closed - 1].End
    };
}
