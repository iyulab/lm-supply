using AwesomeAssertions;
using LMSupply.Transcriber.Vad;

namespace LMSupply.Transcriber.Tests.Vad;

public sealed class SpeechOnlyStageTests
{
    private static readonly SpeechSegment[] s_speech = [new(135.0, 137.4), new(138.1, 139.0), new(139.2, 139.9)];

    [Theory]
    [InlineData(137.3, 139.8, true)]   // a spoken line, 1.6 s of 2.5 s
    [InlineData(139.8, 140.8, false)]  // a line over the music, 0.1 s of 1.0 s
    [InlineData(139.6, 166.0, false)]  // a line stamped over a long stretch of noise, 0.3 s of 26 s
    [InlineData(150.0, 160.0, false)]  // no speech at all
    [InlineData(138.8, 139.1, true)]   // a short word: 0.2 s, most of the segment
    [InlineData(138.6, 168.6, true)]   // a sentence stamped to the end of its window: a small share, enough time
    [InlineData(150.0, 150.0, false)]  // no length, no speech
    public void A_segment_stays_when_enough_of_it_is_speech(double start, double end, bool stays)
    {
        var segment = new TranscriptionSegment { Id = 0, Start = start, End = end, Text = "Thank you for watching the news." };

        SpeechOnlyStage.Keeps(segment, s_speech).Should().Be(stays);
        SpeechOnlyStage.Keeps(segment, speech: null).Should().BeTrue("the filter was not asked for");
    }

    [Theory]
    [InlineData(292.88, 295.88, "No.", true)]                       // 0.22 s of speech in a segment stamped 3 s long
    [InlineData(293.40, 294.10, "No.", true)]                       // stamped just past the span the detector heard
    [InlineData(292.88, 295.88, "아니요.", true)]
    [InlineData(292.88, 300.88, "Yeah, that sounds very good to me.", false)]   // more than can be said in that time
    [InlineData(292.88, 300.88, "시청해주셔서 감사합니다.", false)]
    [InlineData(292.88, 295.88, "[silence]", false)]                // a note is not an answer
    [InlineData(292.88, 295.88, "...", false)]
    [InlineData(296.00, 297.00, "No.", false)]                      // no speech near it
    public void A_short_answer_stays_when_the_speech_around_it_is_long_enough_to_say_it(double start, double end, string text, bool stays)
    {
        SpeechSegment[] speech = [new(280.0, 282.0), new(293.12, 293.34)];

        SpeechOnlyStage.Keeps(new TranscriptionSegment { Id = 0, Start = start, End = end, Text = text }, speech).Should().Be(stays);
    }

    [Fact]
    public void Spans_that_run_into_each_other_when_widened_are_counted_once()
    {
        // Three clicks 0.1 s apart hold 0.09 s of sound; widened they cover 0.79 s, not 3 x 0.53 s.
        SpeechSegment[] speech = [new(10.0, 10.03), new(10.13, 10.16), new(10.26, 10.29)];

        SpeechOnlyStage.Keeps(new TranscriptionSegment { Id = 0, Start = 5, End = 15, Text = "Thank you for it all" }, speech).Should().BeFalse();
        SpeechOnlyStage.Keeps(new TranscriptionSegment { Id = 0, Start = 5, End = 15, Text = "Thank you" }, speech).Should().BeTrue();
    }

    [Fact]
    public async Task Nothing_is_detected_or_downloaded_unless_asked()
    {
        await using var stage = new SpeechOnlyStage(new TranscriberOptions { CacheDirectory = "does-not-exist", DisableAutoDownload = true });

        (await stage.DetectAsync(new float[16000], null, TestContext.Current.CancellationToken)).Should().BeNull();
        (await stage.DetectAsync(new float[16000], new TranscribeOptions(), TestContext.Current.CancellationToken)).Should().BeNull();
        var asked = () => stage.DetectAsync(new float[16000], new TranscribeOptions { SpeechOnly = true }, TestContext.Current.CancellationToken);
        await asked.Should().ThrowAsync<Exception>("the detector is not on disk and may not be downloaded");
    }
}
