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
