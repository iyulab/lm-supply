using LMSupply.Exceptions;
using LMSupply.Synthesizer;

namespace LMSupply.Integration.Tests.Functional;

/// <summary>
/// The multilingual voice as an application uses it, with the real model. Not in the local cache, it is skipped, not
/// downloaded. How well its Korean is understood is measured in <see cref="SynthesizerKoreanAcceptanceTests"/>.
/// </summary>
[Trait("Category", "Integration")]
[Trait("Category", "LocalOnly")]
[Trait("Domain", "Synthesizer")]
public sealed class SynthesizerSupertonicTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    private static async Task<ISynthesizerModel> LoadAsync()
    {
        try
        {
            return await LocalSynthesizer.LoadAsync("supertonic", new SynthesizerOptions { DisableAutoDownload = true }, cancellationToken: Ct);
        }
        catch (ModelNotFoundException ex)
        {
            Assert.Skip($"Not in the local model cache: {ex.Message}");
            throw;
        }
    }

    [Fact]
    public async Task TheChunksOfAStream_AreTheWholeAudio_AndTheSameEveryTime()
    {
        await using var voice = await LoadAsync();
        const string text = "첫 줄입니다.\n둘째 줄입니다.";

        var whole = await voice.SynthesizeAsync(text, cancellationToken: Ct);
        var chunks = new List<AudioChunk>();
        await foreach (var chunk in voice.SynthesizeStreamingAsync(text, cancellationToken: Ct))
            chunks.Add(chunk);

        Assert.Equal(44100, whole.SampleRate);
        Assert.Equal(10, voice.GetModelInfo()!.NumSpeakers);
        Assert.Equal([false, true], chunks.Select(c => c.IsFinal));
        Assert.Equal(whole.AudioSamples, chunks.SelectMany(c => c.Samples));
        Assert.Contains(whole.AudioSamples, s => Math.Abs(s) > 0.05f);
    }

    [Fact]
    public async Task SpeakerSpeedAndLanguage_ChangeTheAudio_AndWhatItCannotDoIsRefused()
    {
        await using var voice = await LoadAsync();
        const string text = "The meeting starts at nine.";
        Task<SynthesisResult> Say(SynthesizeOptions options) => voice.SynthesizeAsync(text, options, Ct);

        var normal = await Say(new() { Language = "en" });
        var fast = await Say(new() { Language = "en", Speed = 1.5f });
        var male = await Say(new() { Language = "en-US", SpeakerId = 9 });

        Assert.InRange(fast.DurationSeconds / normal.DurationSeconds, 0.6, 0.75);
        Assert.NotEqual(normal.AudioSamples, male.AudioSamples);
        await Assert.ThrowsAsync<NotSupportedException>(() => Say(new() { Language = "zh" }));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => Say(new() { SpeakerId = 10 }));
        await Assert.ThrowsAsync<ArgumentException>(() => voice.SynthesizeAsync("...", cancellationToken: Ct));
    }
}
