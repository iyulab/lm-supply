using AwesomeAssertions;
using LMSupply.Transcriber.Internal;

namespace LMSupply.Transcriber.Tests;

/// <summary>
/// Whisper writes what it heard that is not speech as an annotation (<c>[BLANK_AUDIO]</c>, <c>[Music]</c>,
/// <c>(applause)</c>, <c>♪</c>). Such a segment is marked <see cref="TranscriptionSegment.IsNonSpeech"/> and left out
/// of <see cref="TranscriptionResult.Text"/> unless <see cref="TranscribeOptions.KeepNonSpeechAnnotations"/> is set.
/// </summary>
public class NonSpeechAnnotationTests
{
    [Theory]
    [InlineData("[BLANK_AUDIO]")]
    [InlineData(" [Music] ")]
    [InlineData("(applause)")]
    [InlineData("[Music] [Applause]")]
    [InlineData("（拍手）")]
    [InlineData("♪")]
    [InlineData("♪ ♪ ♫")]
    public void A_segment_that_is_only_an_annotation_is_non_speech(string text)
        => Segment(text).IsNonSpeech.Should().BeTrue();

    [Theory]
    [InlineData("Hello")]
    [InlineData("(laughs) yes, that's right")]
    [InlineData("the [sic] word")]
    [InlineData("♪ la la la ♪")]
    [InlineData("[unclosed")]
    [InlineData("")]
    [InlineData("   ")]
    public void A_segment_with_words_outside_brackets_is_speech(string text)
        => Segment(text).IsNonSpeech.Should().BeFalse();

    [Fact]
    public void The_text_leaves_annotations_out_and_the_segments_keep_them_with_their_timing()
    {
        var (segments, text) = SegmentPostProcessor.Process(
        [
            new() { Id = 0, Start = 0, End = 2, Text = "Hello there" },
            new() { Id = 1, Start = 2, End = 5, Text = "[Music]" },
            new() { Id = 2, Start = 5, End = 7, Text = "Goodbye" },
        ], null);

        text.Should().Be("Hello there Goodbye");
        segments.Select(s => s.IsNonSpeech).Should().Equal(false, true, false);
        segments[1].Start.Should().Be(2);
    }

    [Fact]
    public void A_recording_with_only_annotations_has_empty_text()
    {
        var (_, text) = SegmentPostProcessor.Process([new() { Id = 0, Start = 0, End = 30, Text = "[BLANK_AUDIO]" }], null);

        text.Should().BeEmpty();
    }

    [Fact]
    public void The_option_keeps_annotations_in_the_text()
    {
        var (_, text) = SegmentPostProcessor.Process(
        [
            new() { Id = 0, Start = 0, End = 2, Text = "Hello" },
            new() { Id = 1, Start = 2, End = 5, Text = "(applause)" },
        ], new TranscribeOptions { KeepNonSpeechAnnotations = true });

        text.Should().Be("Hello (applause)");
    }

    private static TranscriptionSegment Segment(string text) => new() { Id = 0, Start = 0, End = 1, Text = text };
}
